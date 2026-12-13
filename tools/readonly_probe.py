#!/usr/bin/env python3
"""tools/readonly_probe.py — 实机只读连通性自检（Phase 8 联调用）。

**严格只读**：本脚本只做 attach/读取，绝不发送任何游戏按键。

* SHM：``SharedMemory(create=False)`` 只读 attach，读 64B 头 + 防撕裂取帧；
* HID：仅 ``socket.create_connection`` 测 TCP 可达（零字节发送），
  ``--hid-ping`` 才会发一行 ``{"op":"ping"}``；
* 不构造 ``RuntimeEngine``、不启动战斗/导航/接管线程、不写共享内存。

它回答四个问题：

1. 配置口径是否自洽（SHM 名 / 分辨率 / HID 地址 / 权重路径 / ROI）；
2. 画面是否真的在流、尺寸是否匹配、各 ROI 裁片能否目视对齐；
3. 定位出的 ``(wx, wy)`` 是否踩在平台/绳索上（量化误差 px）；
4. YOLO 权重与推理后端是否就绪（缺权重时明确报 FAIL）。

用法：
    python tools/readonly_probe.py --map-id 100040101
    python tools/readonly_probe.py --map-id 100040101 --seconds 5 --hid-ping
    python tools/readonly_probe.py                     # 只查采集/HID，不查定位

产出：
    .workbuddy/tmp/probe/full.png              工作网格整帧
    .workbuddy/tmp/probe/minimap.png           小地图 ROI 裁片
    .workbuddy/tmp/probe/status_bar.png        状态栏 ROI 裁片
    .workbuddy/tmp/probe/status_hp|mp|exp.png  三条带裁片
    .workbuddy/tmp/probe/boxes.png             YOLO 标注（权重可用时）
    .workbuddy/tmp/probe/report.json           机器可读汇总
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OK = "OK  "
WARN = "WARN"
FAIL = "FAIL"

DEFAULT_OUT = Path(".workbuddy/tmp/probe")


# ---------------------------------------------------------------------------
# 报告收集
# ---------------------------------------------------------------------------
class Report:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.items: List[Dict[str, str]] = []
        self.data: Dict[str, Any] = {}
        self.saved: List[Path] = []

    def add(self, level: str, name: str, detail: str) -> None:
        self.items.append({"level": level, "name": name, "detail": str(detail)})
        print(f"  [{level}] {name:<16} {detail}", flush=True)

    def section(self, title: str) -> None:
        print(f"\n{title}", flush=True)

    def save_png(self, name: str, image: Any) -> Optional[Path]:
        """保存裁片；失败只记 WARN，不中断检查。"""
        try:
            import cv2
        except Exception as exc:  # pragma: no cover - 无 cv2 时跳过
            self.add(WARN, "裁片保存", f"{name}: cv2 不可用 {exc!r}")
            return None
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / name
            # cv2.imwrite 走窄字符 fopen，中文路径会静默返回 False；
            # 用 imencode + Path.write_bytes 才能保证有非 ASCII 路径也能落盘。
            ok, buf = cv2.imencode(".png", image)
            if not ok:
                self.add(WARN, "裁片保存", f"{name}: imencode 失败")
                return None
            path.write_bytes(buf.tobytes())
            self.saved.append(path)
            return path
        except Exception as exc:  # pragma: no cover
            self.add(WARN, "裁片保存", f"{name}: {exc!r}")
            return None

    def worst(self) -> str:
        levels = {it["level"] for it in self.items}
        if FAIL in levels:
            return FAIL
        if WARN in levels:
            return WARN
        return OK

    def finish(self, exit_code_fail: int = 3) -> int:
        bad = [it for it in self.items if it["level"] == FAIL]
        warn = [it for it in self.items if it["level"] == WARN]
        print("\n" + "=" * 74)
        print(f"汇总：{len(self.items)} 项 / 失败 {len(bad)} / 警告 {len(warn)}")
        for it in bad:
            print(f"  FAIL {it['name']}：{it['detail']}")
        if self.saved:
            print("裁片：")
            for p in self.saved:
                print(f"  {p}")
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "items": self.items,
            "worst": self.worst(),
            "data": self.data,
            "saved": [str(p) for p in self.saved],
        }
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / "report.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"报告：{path}")
        except Exception as exc:  # pragma: no cover
            print(f"报告写入失败：{exc!r}")
        return 0 if not bad else exit_code_fail


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        return str(path)


def check_config(rep: Report, cfg: Any, bot: Dict[str, Any]) -> None:
    rep.section("1) 配置口径（config/bot_config.json）")
    cap = bot.get("capture") or {}
    hid = bot.get("hid") or {}
    is_window = bool(getattr(cfg, "capture_is_window", False))
    if is_window:
        win_w, win_h = cfg.window_size()
        rep.add(
            "OK  ",
            "帧源后端",
            f"window（关键词 {list(cfg.window_title_keywords)}，抓取 "
            f"{getattr(cfg, 'window_grabber', 'auto')}，{win_w}x{win_h}）",
        )
    else:
        rep.add(
            "OK  ",
            "帧源后端",
            f"shm {cfg.shm_name} {cfg.work_width}x{cfg.work_height}"
            + ("" if cap.get("shm_name") else "（配置文件无 capture 段，取自内置默认值）"),
        )
    if str(cfg.hid_backend).strip().lower() == "tcp":
        rep.add(
            "OK  ",
            "键鼠输出",
            f"backend=tcp {cfg.hid_host}:{cfg.hid_port}"
            + ("" if hid else "（配置文件无 hid 段，取自内置默认值）")
            + ("，auth_token 已配置" if cfg.hid_token else "，无 auth_token"),
        )
    else:
        rep.add(
            "OK  ",
            "键鼠输出",
            f"backend=local driver={getattr(cfg, 'hid_local_driver', 'auto')}"
            f" target_window={getattr(cfg, 'hid_local_target_window', True)}"
            f" require_foreground={getattr(cfg, 'hid_local_require_foreground', True)}",
        )

    # 权重
    vision = bot.get("vision") or {}
    weights_raw = str(vision.get("weights_path") or "models/monster_yolo.onnx")
    weights = resolve(PROJECT_ROOT, weights_raw)
    if weights.is_file():
        size_mb = weights.stat().st_size / 1048576
        rep.add("OK  ", "YOLO 权重", f"{_relative(PROJECT_ROOT, weights)} ({size_mb:.1f} MB)")
    else:
        rep.add(
            FAIL,
            "YOLO 权重",
            f"缺失：{_relative(PROJECT_ROOT, weights)}（vision.backend={vision.get('backend', 'auto')}）",
        )

    # 键位：本机只发符号名，绑定在游戏机侧网关
    skills = ((bot.get("combat") or {}).get("skills") or {})
    syms = []
    for slot in ("single", "aoe"):
        key = (skills.get(slot) or {}).get("key")
        if key:
            syms.append(f"{slot}={key}")
    rep.add(
        "OK  ",
        "键位符号",
        ("，".join(syms) or "未配置技能")
        + "；本机只发符号键名，实际键码由游戏机侧网关映射，需在网关侧核对",
    )

    # ROI 换算到像素
    sb_roi = (bot.get("status_bar") or {}).get("roi") or {}
    nx, ny = float(sb_roi.get("nx", 0.06)), float(sb_roi.get("ny", 0.83))
    nw, nh = float(sb_roi.get("nw", 0.30)), float(sb_roi.get("nh", 0.10))
    w, h = (
        (int(cfg.window_size()[0]), int(cfg.window_size()[1])) if is_window
        else (int(cfg.work_width), int(cfg.work_height))
    )
    rep.add(
        "OK  ",
        "状态栏 ROI",
        f"归一化 ({nx:.2f},{ny:.2f},{nw:.2f},{nh:.2f}) -> 像素 "
        f"({int(nx * w)},{int(ny * h)},{int(nw * w)}x{int(nh * h)})",
    )
    rep.add(
        "OK  ",
        "小地图 ROI",
        f"({0:.2f},{0:.2f},{0.22:.2f},{0.30:.2f}) -> 像素 "
        f"(0,0,{int(0.22 * w)}x{int(0.30 * h)})",
    )
    rep.data["config"] = {
        "capture_backend": getattr(cfg, "capture_backend", "shm"),
        "shm_name": cfg.shm_name,
        "work_size": [w, h],
        "hid": [cfg.hid_host, cfg.hid_port, cfg.hid_backend],
        "weights": _relative(PROJECT_ROOT, weights),
        "weights_exists": weights.is_file(),
    }


# ---------------------------------------------------------------------------
# SHM 头 / 采集
# ---------------------------------------------------------------------------
def check_shm_header(rep: Report, name: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
    rep.section("2) SHM 共享内存（只读 attach）")
    try:
        from multiprocessing.shared_memory import SharedMemory
    except Exception as exc:  # pragma: no cover
        rep.add(FAIL, "SHM 头", f"shared_memory 不可用：{exc!r}")
        return False, None
    try:
        shm = SharedMemory(name=name, create=False)
    except FileNotFoundError:
        rep.add(
            FAIL,
            "SHM 头",
            f"未找到共享内存 '{name}'：写入端未启动，或名字与写入端不一致（--shm-name 可覆盖）",
        )
        return False, None
    except Exception as exc:
        rep.add(FAIL, "SHM 头", f"attach 失败：{exc!r}")
        return False, None

    header = None
    try:
        from kvm.shm_capture import FMT_BGR, FMT_NV12, FMT_YUY2, unpack_header

        raw = bytes(shm.buf[:64])
        hdr = unpack_header(raw)
        fmt_name = {FMT_YUY2: "YUY2", FMT_BGR: "BGR", FMT_NV12: "NV12"}.get(hdr.fmt_code, "?")
        age_ms = (time.time_ns() - int(hdr.timestamp_ns)) / 1e6
        ok = hdr.magic == b"LKVM" and hdr.version == 1
        level = OK if ok else FAIL
        rep.add(
            level,
            "SHM 头",
            f"magic={hdr.magic!r} v{hdr.version} {hdr.width}x{hdr.height} {fmt_name} "
            f"slot={hdr.active_slot} data_len={hdr.data_len} seq={hdr.seq} "
            f"age={age_ms:.1f}ms pid={hdr.writer_pid}",
        )
        header = {
            "width": int(hdr.width),
            "height": int(hdr.height),
            "fmt": fmt_name,
            "seq": int(hdr.seq),
            "timestamp_ns": int(hdr.timestamp_ns),
            "writer_pid": int(hdr.writer_pid),
            "slot_size": int(hdr.slot_size),
        }
        if ok and (hdr.width <= 0 or hdr.height <= 0):
            rep.add(FAIL, "SHM 尺寸", "写入端上报的分辨率为 0")
    except Exception as exc:
        rep.add(FAIL, "SHM 头", f"解析失败：{exc!r}")
    finally:
        try:
            shm.close()
        except Exception:
            pass
    return True, header


def check_capture(
    rep: Report,
    cfg: Any,
    header: Optional[Dict[str, Any]],
    seconds: float,
    shm_exists: bool = True,
) -> Any:
    rep.section(f"3) 采集流（采样 {seconds:.1f}s）")
    is_window = bool(getattr(cfg, "capture_is_window", False))
    if not shm_exists and not is_window:
        rep.add(WARN, "采集流", "SHM 未建立，采集检查跳过")
        return None
    w, h = (
        (int(cfg.window_size()[0]), int(cfg.window_size()[1]))
        if is_window
        else (int(cfg.work_width), int(cfg.work_height))
    )
    source = None
    if is_window:
        try:
            from kvm.shm_capture import KvmFrameGrabber
            from kvm.window_capture import WindowFrameSource

            source = WindowFrameSource(
                width=w,
                height=h,
                title_keywords=getattr(cfg, "window_title_keywords", ("Moonlight",)),
                hwnd=getattr(cfg, "window_hwnd", None),
                scale_mode=str(getattr(cfg, "window_scale_mode", "stretch")),
                grabber=str(getattr(cfg, "window_grabber", "auto")),
                client_only=bool(getattr(cfg, "window_client_only", True)),
            )
            rep.add(OK, "窗口帧源", f"grabber={source.grabber_name}，目标 {w}x{h}")
        except Exception as exc:
            rep.add(FAIL, "采集", f"窗口帧源打开失败：{exc!r}")
            return None
    else:
        try:
            from kvm.shm_capture import KvmFrameGrabber, ShmFrameSource

            source = ShmFrameSource(cfg.shm_name)
        except Exception as exc:
            rep.add(FAIL, "采集", f"帧源打开失败：{exc!r}")
            return None

    grabber = None
    frame = None
    try:
        import numpy as np

        grabber = KvmFrameGrabber(source, width=w, height=h)
        t_end = time.monotonic() + max(0.4, float(seconds))
        times: List[float] = []
        shapes: Dict[Tuple[int, int], int] = {}
        samples: List[Any] = []
        last_bgr = None
        while time.monotonic() < t_end:
            raw = grabber.read_raw()
            now = time.monotonic()
            if raw is None:
                time.sleep(0.004)
                continue
            times.append(now)
            try:
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                last_bgr = arr
                if len(samples) < 8:
                    samples.append(arr.copy())
                shapes[(arr.shape[1], arr.shape[0])] = shapes.get(
                    (arr.shape[1], arr.shape[0]), 0
                ) + 1
            except Exception:
                pass

        if not times:
            rep.add(
                FAIL,
                "采集流",
                "在采样窗口内没有取到任何帧：写入端可能未推帧，或帧格式/尺寸校验未通过",
            )
            return None

        span = max(1e-6, times[-1] - times[0])
        fps = (len(times) - 1) / span
        level = OK if fps >= 20.0 else (WARN if fps >= 5.0 else FAIL)
        rep.add(level, "采集帧率", f"{fps:.1f} Hz（{len(times)} 帧 / {span:.2f}s）")
        rep.add(OK, "抓取器自报", f"capture_fps={float(getattr(grabber, 'capture_fps', 0.0) or 0.0):.1f} Hz")

        if shapes:
            (sw, sh), cnt = max(shapes.items(), key=lambda kv: kv[1])
            want = (w, h)
            match = (sw, sh) == want
            rep.add(
                OK if match else FAIL,
                "工作网格",
                f"实际 {sw}x{sh}（{cnt} 帧）；配置期望 {want[0]}x{want[1]}"
                + ("" if match else " -> 缩放链路与配置不一致"),
            )
        if header and not is_window:
            same = (header["width"], header["height"]) == (w, h)
            rep.add(
                OK if same else WARN,
                "SHM vs 配置",
                f"写入端 {header['width']}x{header['height']} / 配置 "
                f"{w}x{h}"
                + ("" if same else "；抓取器会强制缩放，但标定值需按写入端分辨率核对"),
            )
            age_ms = (time.time_ns() - int(header["timestamp_ns"])) / 1e6
            rep.add(
                OK if age_ms < 120 else WARN,
                "帧龄",
                f"{age_ms:.1f} ms（>120ms 说明写入端掉帧或不同步）",
            )

        stats = getattr(source, "stats", None)
        if callable(stats):
            st = stats()
            rep.add(
                OK if st.get("hwnd") else WARN,
                "窗口绑定",
                f"hwnd=0x{int(st.get('hwnd') or 0):X} {st.get('title', '')!r} "
                f"客户区 {st.get('client')} · grabber={st.get('grabber')} "
                f"· 前台={'是' if st.get('foreground') else '否'} "
                f"· 失败 {st.get('failures', 0)} 次",
            )
            rep.data["window"] = st

        if last_bgr is not None:
            path = rep.save_png("full.png", last_bgr)
            if path:
                rep.add(OK, "整帧裁片", f"{path}（{last_bgr.shape[1]}x{last_bgr.shape[0]}）")
            rep.data["frame"] = {
                "fps": round(fps, 1),
                "size": [int(last_bgr.shape[1]), int(last_bgr.shape[0])],
            }
        return {"last": last_bgr, "samples": samples}
    finally:
        try:
            if grabber is not None:
                grabber.set_paused(True)
                grabber.close()
            elif source is not None:
                source.close()
        except Exception:
            pass
        try:
            source.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# ROI 裁片
# ---------------------------------------------------------------------------
def crop_roi(frame: Any, roi: Sequence[float]) -> Any:
    h, w = frame.shape[:2]
    nx, ny, nw, nh = [float(v) for v in roi]
    x0 = max(0, min(w - 1, int(round(nx * w))))
    y0 = max(0, min(h - 1, int(round(ny * h))))
    x1 = max(x0 + 1, min(w, int(round((nx + nw) * w))))
    y1 = max(y0 + 1, min(h, int(round((ny + nh) * h))))
    return frame[y0:y1, x0:x1]


def check_roi(rep: Report, frame: Any, bot: Dict[str, Any]) -> None:
    rep.section("4) ROI 裁片（目视对齐用）")
    try:
        import numpy as np
    except Exception:
        np = None

    mm = crop_roi(frame, (0.0, 0.0, 0.22, 0.30))
    rep.save_png("minimap.png", mm)
    rep.add(
        OK,
        "小地图裁片",
        f"{mm.shape[1]}x{mm.shape[0]}；看左上角是否完整包住小地图边框（多留白/切边都要调 minimap_roi）",
    )

    sb_cfg = (bot.get("status_bar") or {}).get("roi") or {}
    roi = (
        float(sb_cfg.get("nx", 0.06)),
        float(sb_cfg.get("ny", 0.83)),
        float(sb_cfg.get("nw", 0.30)),
        float(sb_cfg.get("nh", 0.10)),
    )
    sb = crop_roi(frame, roi)
    rep.save_png("status_bar.png", sb)
    bands = (
        ("hp", (0.0, 0.34)),
        ("mp", (0.34, 0.67)),
        ("exp", (0.67, 1.0)),
    )
    bh = sb.shape[0]
    for name, (lo, hi) in bands:
        strip = sb[int(bh * lo) : max(int(bh * lo) + 1, int(bh * hi)), :]
        rep.save_png(f"status_{name}.png", strip)
    rep.add(
        OK,
        "状态栏裁片",
        f"ROI {sb.shape[1]}x{sb.shape[0]}，已按 hp/mp/exp 三条带切出；"
        "若条带错位，调 status_bar.hp_band/mp_band/exp_band",
    )
    if np is not None:
        try:
            var = float(sb.reshape(-1, 3).std(axis=0).mean())
            rep.add(
                OK if var > 2.0 else WARN,
                "状态栏内容",
                f"像素标准差 {var:.1f}（<2 可能是纯色/黑边，ROI 多半没对准）",
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 定位（minimap_tracker）
# ---------------------------------------------------------------------------
def check_localization(
    rep: Report,
    samples: Sequence[Any],
    cfg: Any,
    bot: Dict[str, Any],
) -> None:
    rep.section("5) 定位：小地图匹配 + 黄点 -> (wx, wy) 与平台贴合")
    if not int(cfg.map_id):
        rep.add(WARN, "地图", "未指定 --map-id，跳过定位与平台贴合检查")
        return
    try:
        from map_data.map_loader import MapLoader
        from navigation.physics import PhysicsProfile
        from navigation.platform_graph import build_platform_graph
        from web.runtime_engine import MinimapLocalization
    except Exception as exc:
        rep.add(FAIL, "定位", f"导入失败：{exc!r}")
        return

    map_root = resolve(PROJECT_ROOT, str(cfg.map_root))
    try:
        md = MapLoader(str(map_root)).load_map(int(cfg.map_id))
    except Exception as exc:
        rep.add(FAIL, "地图", f"加载 {cfg.map_id} 失败：{exc!r}")
        return
    rep.add(
        OK,
        "地图",
        f"{md.map_id}: 平台 {len(md.footholds)} / 绳索 {len(md.ladder_ropes)} / "
        f"门 {len(md.portals)} / 刷怪 {len(md.mobs)}",
    )

    physics_path = resolve(PROJECT_ROOT, str(cfg.physics_path))
    try:
        physics = PhysicsProfile.from_json(str(physics_path))
        rep.add(
            OK,
            "物理档位",
            f"feet_offset={physics.feet_offset:.1f} walk={physics.walk_speed:.0f} "
            f"tp=({physics.teleport_dist_x:.0f},{physics.teleport_dist_y:.0f})",
        )
    except Exception as exc:
        rep.add(FAIL, "物理档位", f"{exc!r}")
        return

    try:
        loc = MinimapLocalization(
            md,
            physics,
            roi=(0.0, 0.0, 0.22, 0.30),
            canvas_source=str(cfg.canvas_source),
            work_size=(int(cfg.work_width), int(cfg.work_height)),
        )
    except Exception as exc:
        rep.add(FAIL, "定位装配", f"{exc!r}")
        return

    status = getattr(loc, "status", None)
    canvas_size = tuple(getattr(status, "canvas_size", (0, 0)) or (0, 0))
    rep.add(
        OK if getattr(status, "available", False) else FAIL,
        "画布",
        f"source={getattr(status, 'source', '?')} size={canvas_size} "
        f"reason={getattr(status, 'reason', '') or '-'}",
    )
    if not getattr(status, "available", False):
        return

    seen = 0
    last = None
    total = 0
    for sample in samples:
        total += 1
        est = loc.update(sample, timestamp=time.monotonic())
        if est is not None and getattr(est, "detected", False):
            seen += 1
            last = est
    ratio = seen / max(1, total)
    rep.add(
        OK if ratio >= 0.6 else (WARN if ratio > 0 else FAIL),
        "检测率",
        f"{seen}/{total} 帧检出（连续真实帧；0 说明黄点/画布对不上）",
    )
    if last is None:
        rep.add(
            FAIL,
            "定位结果",
            "未检出黄点：检查 minimap_roi 是否框住小地图、黄点 HSV 阈值、画布是否与实际缩略图同源",
        )
        return

    wx, wy = float(last.wx), float(last.wy)
    rep.add(
        OK,
        "位姿",
        f"wx={wx:.1f} wy={wy:.1f} vx={float(getattr(last, 'vx', 0.0)):.1f} "
        f"anchored={bool(getattr(last, 'anchored', False))} "
        f"detected={bool(getattr(last, 'detected', False))}",
    )
    rep.data["position"] = {"wx": round(wx, 2), "wy": round(wy, 2)}

    # 平台贴合：世界 y 与所在平台表面 y 的差
    try:
        graph = build_platform_graph(md, physics)
        node = graph.platform_at(wx)
        tol = max(8.0, float(getattr(physics, "cliff_margin_px", 10.0)) * 1.5)
        if node is None:
            rep.add(
                WARN,
                "平台贴合",
                f"wx={wx:.1f} 不在任何平台区间内（可能悬空/在绳索上/画布比例不对）",
            )
        else:
            y = float(node.y_at(wx))
            err = wy - y
            level = OK if abs(err) <= tol else WARN
            rep.add(
                level,
                "平台贴合",
                f"平台 {getattr(node, 'id', '?')} 表面 y={y:.1f}，位姿 wy={wy:.1f}，"
                f"误差 {err:+.1f} px（容差 {tol:.0f}）"
                + ("" if abs(err) <= tol else "；按 -err 调 physics.feet_offset 再测"),
            )
            rep.data["platform_fit"] = {
                "platform": str(getattr(node, "id", "")),
                "surface_y": round(y, 2),
                "error_px": round(err, 2),
                "tolerance_px": round(tol, 1),
            }
        # 绳索：横向距离
        best = None
        for rope in getattr(md, "ladder_ropes", []) or []:
            rx = getattr(rope, "x", getattr(rope, "wx", None))
            if rx is None:
                continue
            d = abs(float(rx) - wx)
            if best is None or d < best[1]:
                best = (float(rx), d)
        if best is not None:
            rep.add(
                OK if best[1] <= 12.0 else WARN,
                "绳索距离",
                f"最近绳索 x={best[0]:.1f}，横向 {best[1]:.1f} px（≤12 可视为在绳上）",
            )
    except Exception as exc:
        rep.add(WARN, "平台贴合", f"计算失败：{exc!r}")


# ---------------------------------------------------------------------------
# 状态栏数值
# ---------------------------------------------------------------------------
def check_status_bar(rep: Report, frame: Any, bot: Dict[str, Any]) -> None:
    rep.section("6) 状态栏读取（HP/MP/EXP）")
    try:
        from vision.status_bar_reader import StatusBarConfig, StatusBarReader
    except Exception as exc:
        rep.add(FAIL, "状态栏", f"导入失败：{exc!r}")
        return
    try:
        sb_cfg = StatusBarConfig.from_dict(bot.get("status_bar") or {})
        reader = StatusBarReader(sb_cfg)
        reading = reader.poll(frame, now=time.monotonic())
        rep.add(
            OK,
            "读数",
            f"HP={float(getattr(reading, 'hp_pct', 0.0)):.1f}% "
            f"MP={float(getattr(reading, 'mp_pct', 0.0)):.1f}% "
            f"EXP={float(getattr(reading, 'exp_pct', 0.0)):.1f}% "
            f"source={getattr(reading, 'source', '?')}",
        )
        met = getattr(reader, "metrics", {}) or {}
        rep.add(
            OK if int(met.get("empty_rows", 0)) == 0 else WARN,
            "采样质量",
            f"polls={met.get('polls', 0)} empty_rows={met.get('empty_rows', 0)}"
            "（empty_rows>0 说明条带 ROI 打空）",
        )
        if float(getattr(reading, "hp_pct", 0.0)) == 0.0:
            rep.add(
                WARN,
                "HP 读数",
                "HP=0%：满血也可能读到 0（颜色阈值/条带未对准），以 status_bar.png 目视为准",
            )
    except Exception as exc:
        rep.add(FAIL, "状态栏", f"{exc!r}")


# ---------------------------------------------------------------------------
# YOLO
# ---------------------------------------------------------------------------
def check_vision(rep: Report, frame: Any, bot: Dict[str, Any]) -> None:
    rep.section("7) YOLO 权重与推理后端")
    vision = bot.get("vision") or {}
    weights = resolve(
        PROJECT_ROOT, str(vision.get("weights_path") or "models/monster_yolo.onnx")
    )
    if not weights.is_file():
        rep.add(
            FAIL,
            "权重文件",
            f"{_relative(PROJECT_ROOT, weights)} 不存在：放好 onnx 后重跑；"
            "缺失时视觉会降级关闭、战斗无目标（不阻断启动）",
        )
        return
    backend = "onnxruntime" if _can_import("onnxruntime") else (
        "torch" if _can_import("torch") else "none"
    )
    rep.add(OK if backend != "none" else FAIL, "推理后端", backend)
    if backend == "none":
        return
    try:
        from vision.yolo_detector import DetectorConfig, YoloDetector

        det = YoloDetector(DetectorConfig.from_dict(vision))
        from web.runtime_engine import _detector_ready

        ready = _detector_ready(det)
        rep.add(
            OK if ready else FAIL,
            "检测器就绪",
            f"backend={getattr(det, 'backend', '?')} notes="
            f"{'; '.join(getattr(det, 'fallback_notes', []) or []) or '-'}",
        )
        if not ready:
            return
        t0 = time.perf_counter()
        boxes = det.detect(frame) or []
        ms = (time.perf_counter() - t0) * 1000.0
        counts: Dict[str, int] = {}
        for box in boxes:
            name = str(getattr(box, "label", getattr(box, "class_name", "?")))
            counts[name] = counts.get(name, 0) + 1
        rep.add(
            OK,
            "单帧推理",
            f"{len(boxes)} 框 / {ms:.1f} ms / 类别 {counts or '{}'}",
        )
        rep.data["vision"] = {"backend": backend, "boxes": len(boxes), "ms": round(ms, 1)}
        _save_boxes(rep, frame, boxes)
    except Exception as exc:
        rep.add(FAIL, "推理", f"{exc!r}")


def _can_import(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _save_boxes(rep: Report, frame: Any, boxes: Any) -> None:
    try:
        import cv2

        img = frame.copy()
        for box in boxes:
            xyxy = _box_xyxy(box)
            if xyxy is None:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 1)
            label = str(getattr(box, "label", getattr(box, "class_name", "")))
            if label:
                cv2.putText(
                    img, label, (x1 + 2, max(10, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA,
                )
        rep.save_png("boxes.png", img)
        rep.add(OK, "标注图", "boxes.png（框是否贴合角色/怪物，目视即可）")
    except Exception as exc:
        rep.add(WARN, "标注图", f"{exc!r}")


def _box_xyxy(box: Any) -> Optional[Tuple[float, float, float, float]]:
    for attr in ("xyxy", "box", "rect"):
        val = getattr(box, attr, None)
        if isinstance(val, (tuple, list)) and len(val) == 4:
            try:
                return tuple(float(v) for v in val)  # type: ignore[return-value]
            except Exception:
                return None
    try:
        x1 = float(getattr(box, "x1"))
        y1 = float(getattr(box, "y1"))
        x2 = float(getattr(box, "x2"))
        y2 = float(getattr(box, "y2"))
        return (x1, y1, x2, y2)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# HID
# ---------------------------------------------------------------------------
def check_hid(rep: Report, cfg: Any, do_ping: bool) -> None:
    rep.section("8) 键鼠输出端（零按键）")
    if str(cfg.hid_backend).strip().lower() != "tcp":
        try:
            from kvm.local_input import probe_local_input

            info = probe_local_input(
                str(getattr(cfg, "hid_local_driver", "auto")),
                target_hwnd=None,
                require_foreground=bool(getattr(cfg, "hid_local_require_foreground", True)),
            )
        except Exception as exc:
            rep.add(FAIL, "本地键鼠", f"探测失败：{exc!r}")
            return
        rep.add(OK if info.get("ok") else FAIL, "本地键鼠", str(info.get("detail", "")))
        rep.add(
            WARN if info.get("require_foreground") else OK,
            "前台约束",
            "要求目标窗口在前台（否则丢弃事件）" if info.get("require_foreground")
            else "不校验前台（可能打进其它窗口，慎用）",
        )
        rep.data["hid"] = info
        return
    host, port = str(cfg.hid_host), int(cfg.hid_port)
    t0 = time.perf_counter()
    sock = None
    try:
        sock = socket.create_connection((host, port), timeout=1.5)
        rtt = (time.perf_counter() - t0) * 1000.0
        rep.add(OK, "TCP 可达", f"{host}:{port} 握手 {rtt:.1f} ms（未发送任何按键）")
        rep.data["hid"] = {"host": host, "port": port, "connect_ms": round(rtt, 1)}
        if do_ping:
            try:
                sock.settimeout(0.8)
                sock.sendall(b'{"op":"ping"}\n')
                data = sock.recv(4096)
                rep.add(
                    OK if data else WARN,
                    "ping",
                    f"回包 {data[:120]!r}" if data else "无回包（网关可能不实现 ping，属正常）",
                )
            except Exception as exc:
                rep.add(WARN, "ping", f"{exc!r}（网关可能不实现 ping）")
    except Exception as exc:
        rep.add(
            FAIL,
            "TCP 可达",
            f"{host}:{port} 连接失败：{exc!r}；确认游戏机侧 HID 网关已启动并放行回环端口",
        )
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="readonly_probe",
        description="实机只读连通性自检（不发任何游戏按键）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "bot_config.json"))
    p.add_argument("--map-id", type=int, default=0, help="地图 ID；0 表示跳过定位检查")
    p.add_argument("--map-root", default=None)
    p.add_argument("--physics", default=None)
    p.add_argument("--shm-name", default=None)
    p.add_argument("--width", type=int, default=None, help="覆盖工作网格宽")
    p.add_argument("--height", type=int, default=None, help="覆盖工作网格高")
    p.add_argument("--capture-backend", choices=("shm", "window"), default=None)
    p.add_argument("--window-title", action="append", default=None)
    p.add_argument("--window-hwnd", type=int, default=None)
    p.add_argument("--hid-host", default=None)
    p.add_argument("--hid-port", type=int, default=None)
    p.add_argument("--hid-ping", action="store_true", help="发一行 ping 探测网关（默认不发送）")
    p.add_argument("--no-hid", action="store_true", help="跳过 HID 连通性检查")
    p.add_argument("--seconds", type=float, default=3.0, help="采集采样时长")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="裁片与报告输出目录")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    from web.runtime_engine import RuntimeConfig

    cfg = RuntimeConfig.from_json(args.config)
    bot = load_json(Path(args.config))
    if args.map_id:
        cfg.map_id = int(args.map_id)
    if args.map_root:
        cfg.map_root = str(args.map_root)
    if args.physics:
        cfg.physics_path = str(args.physics)
    if args.shm_name:
        cfg.shm_name = str(args.shm_name)
    if args.width:
        cfg.work_width = int(args.width)
    if args.height:
        cfg.work_height = int(args.height)
    if args.capture_backend:
        cfg.capture_backend = str(args.capture_backend)
    if args.window_title:
        cfg.window_title_keywords = tuple(str(k) for k in args.window_title if str(k).strip())
    if args.window_hwnd:
        cfg.window_hwnd = int(args.window_hwnd)
    if args.hid_host:
        cfg.hid_host = str(args.hid_host)
    if args.hid_port:
        cfg.hid_port = int(args.hid_port)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    rep = Report(out_dir)

    print("=" * 74)
    print("实机只读连通性自检（零按键：仅 attach SHM 与 TCP 连接）")
    print("=" * 74)

    check_config(rep, cfg, bot)
    if cfg.capture_is_window:
        rep.section("2) SHM 共享内存（窗口模式跳过）")
        rep.add(OK, "SHM", "capture.backend=window，本节不适用")
        shm_exists, header = False, None
    else:
        shm_exists, header = check_shm_header(rep, str(cfg.shm_name))
    grabbed = check_capture(rep, cfg, header, float(args.seconds), shm_exists)
    frame = grabbed["last"] if grabbed else None
    if frame is not None:
        check_roi(rep, frame, bot)
        check_localization(rep, grabbed["samples"] or [frame], cfg, bot)
        check_status_bar(rep, frame, bot)
        check_vision(rep, frame, bot)
    else:
        rep.section("4~7) 画面相关检查")
        rep.add(WARN, "画面相关", "未取到帧，ROI/定位/状态栏/视觉检查已跳过")

    if not args.no_hid:
        check_hid(rep, cfg, bool(args.hid_ping))

    return rep.finish()


if __name__ == "__main__":
    raise SystemExit(main())
