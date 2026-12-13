#!/usr/bin/env python3
"""run_bot.py — 总启动入口（Phase 8-1）。

把 Phase 1~5 串起来跑：

    config/*.json -> kvm(SHM/HID) -> map_data(加载/定位) -> navigation(物理/图/FSM)
                  -> vision(检测/朝向/状态栏) -> combat(巡逻/战斗) -> web(runtime_engine)

用法：
    # 实机（双机：本机跑 Web/算法，游戏机跑 SHM 写入端与 HID 网关）
    python run_bot.py --map-id 100040100 --auto-combat

    # 干跑（无游戏、无 SHM、无网关、无权重，验证全链路装配）
    python run_bot.py --map-id 100040100 --dry-run --duration 8

    # 交付门禁（隔离扫描/编译/静态资源/配置/JS 语法，不起引擎）
    python run_bot.py --selfcheck

约定：
* **零本地合成输入**：本文件不 import 任何 Win32 输入/截屏 API；所有按键都经
  ``HidClient`` -> TCP 网关。``--dry-run`` 使用注入的 no-op sender，不触达 OS。
* **优雅停机**：SIGINT/SIGTERM 触发 ``RuntimeEngine.stop()``，其 ``finally``
  保证 ``release_all()``（``CharacterActions``/``HidClient`` 双重兜底）；
  再按一次 Ctrl-C 则升级为「跳过等待」的快速停机（按键仍会释放）。
* **退出码**：0 正常 / 2 预检失败 / 3 运行期有 error 级诊断 / 4 自检未通过。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.runtime_engine import RuntimeConfig, RuntimeEngine  # noqa: E402

EXIT_OK = 0
EXIT_PREFLIGHT = 2
EXIT_RUNTIME = 3
EXIT_SELFCHECK = 4


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_bot",
        description="冒险岛 KVM 双机自动化 Bot 总入口（Phase 1~5 串联）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "bot_config.json"),
                   help="bot_config.json 路径")
    p.add_argument("--map-id", type=int, default=None, help="目标地图 ID（必填）")
    p.add_argument("--map-root", default=None, help="地图 JSON 根目录")
    p.add_argument("--physics", default=None, help="physics_profile.json 路径")

    p.add_argument("--shm-name", default=None, help="共享内存名")
    p.add_argument("--work-width", type=int, default=None, help="工作网格宽")
    p.add_argument("--work-height", type=int, default=None, help="工作网格高")
    p.add_argument("--capture-backend", choices=("shm", "window"), default=None,
                   help="帧源后端：shm=双机写入端；window=单机窗口直采")
    p.add_argument("--window-title", action="append", default=None,
                   help="窗口标题关键词（可多次，先写先匹配）")
    p.add_argument("--window-hwnd", type=int, default=None, help="直接指定目标窗口句柄")
    p.add_argument("--window-grabber", default=None,
                   help="窗口抓取后端：auto / wgc / dxcam / gdi（桌面复制后端见配置 capture.window.grabber）")
    p.add_argument("--window-scale-mode", choices=("stretch", "fit", "crop"),
                   default=None, help="窗口画面缩放到工作网格的方式")
    p.add_argument("--focus-window", action="store_true",
                   help="启动时把目标窗口提到前台（默认不抢焦点）")

    p.add_argument("--hid-backend", choices=("tcp", "local"), default=None,
                   help="HID 后端：tcp=双机网关；local=单机键鼠注入")
    p.add_argument("--hid-host", default=None)
    p.add_argument("--hid-port", type=int, default=None)
    p.add_argument("--hid-token", default=None)
    p.add_argument("--hid-local-driver",
                   choices=("auto", "interception", "postmessage", "sendinput"),
                   default=None, help="单机键鼠驱动（auto: interception>postmessage>sendinput）")
    p.add_argument("--hid-allow-background", action="store_true",
                   help="local 后端不要求目标窗口在前台（危险：可能打进其它窗口）")

    p.add_argument("--canvas-source", choices=("auto", "export", "synthesized", "none"),
                   default=None, help="小地图画布来源")
    p.add_argument("--weights", default=None,
                   help="YOLO 权重路径（默认取 vision.weights_path）")
    p.add_argument("--readonly", action="store_true",
                   help="只读体检：跳过 YOLO 推理与自动战斗，保留采集/识别/定位/网页单键")
    p.add_argument("--map-autodetect", dest="map_autodetect", action="store_true",
                   default=None, help="未给 --map-id 时按标题 OCR 自动识别地图")
    p.add_argument("--no-map-autodetect", dest="map_autodetect", action="store_false",
                   help="关闭自动识别，强制要求 --map-id")
    p.add_argument("--no-map-title", action="store_true",
                   help="关闭地图标题识别（不装配 MapTitleReader）")
    p.add_argument("--no-vision", action="store_true", help="关闭视觉")
    p.add_argument("--no-localization", action="store_true", help="关闭小地图定位")
    p.add_argument("--auto-combat", action="store_true", help="启动即开启自动战斗")
    p.add_argument("--ocr", action="store_true", help="启用隔离 OCR worker")
    p.add_argument("--override-port", type=int, default=None,
                   help="小游戏高优接管监听端口（默认 24910，仅 loopback）")
    p.add_argument("--no-override", action="store_true", help="关闭小游戏高优接管服务")
    p.add_argument("--web-port", type=int, default=None,
                   help="本地 Web 控制台端口（仅回环；0=随机端口）")
    p.add_argument("--no-web", action="store_true", help="不启动 Web 控制台")

    p.add_argument("--dry-run", action="store_true",
                   help="干跑：合成帧源 + 完美定位器 + 脚本检测器 + no-op HID")
    p.add_argument("--duration", type=float, default=0.0, help="运行秒数后自动停机（0=常驻）")
    p.add_argument("--status-interval", type=float, default=2.0, help="状态打印间隔（0=不打印）")
    p.add_argument("--state-out", default="", help="退出时把最终状态 JSON 写到该路径")
    p.add_argument("--quiet", action="store_true", help="只输出最终摘要")
    p.add_argument("--selfcheck", action="store_true",
                   help="只跑交付门禁（隔离扫描/编译/静态资源/配置/JS 语法）后退出")
    return p


def apply_overrides(cfg: RuntimeConfig, args: argparse.Namespace) -> RuntimeConfig:
    if args.map_id is not None:
        cfg.map_id = int(args.map_id)
    if args.map_root:
        cfg.map_root = str(args.map_root)
    if args.physics:
        cfg.physics_path = str(args.physics)
    if args.shm_name:
        cfg.shm_name = str(args.shm_name)
    if args.work_width:
        cfg.work_width = int(args.work_width)
    if args.work_height:
        cfg.work_height = int(args.work_height)
    if args.hid_backend:
        cfg.hid_backend = str(args.hid_backend)
    if args.hid_host:
        cfg.hid_host = str(args.hid_host)
    if args.hid_port:
        cfg.hid_port = int(args.hid_port)
    if args.hid_token:
        cfg.hid_token = str(args.hid_token)
    if args.capture_backend:
        cfg.capture_backend = str(args.capture_backend)
    if args.window_title:
        cfg.window_title_keywords = tuple(str(k) for k in args.window_title if str(k).strip())
    if args.window_hwnd:
        cfg.window_hwnd = int(args.window_hwnd)
    if args.window_grabber:
        cfg.window_grabber = str(args.window_grabber)
    if args.window_scale_mode:
        cfg.window_scale_mode = str(args.window_scale_mode)
    if args.focus_window:
        cfg.window_focus_on_start = True
    if getattr(args, "hid_local_driver", None):
        cfg.hid_local_driver = str(args.hid_local_driver)
    if getattr(args, "hid_allow_background", False):
        cfg.hid_local_require_foreground = False
    if args.canvas_source:
        cfg.canvas_source = str(args.canvas_source)
    if args.weights:
        cfg.weights_path = str(args.weights)
    if args.readonly:
        # 只读体检：不推理、不打怪，把 CPU/显存和按键面全留给诊断。
        cfg.readonly_mode = True
        cfg.vision_enabled = False
        cfg.autostart_combat = False
    if getattr(args, "map_autodetect", None) is not None:
        cfg.map_autodetect = bool(args.map_autodetect)
    if getattr(args, "no_map_title", False):
        cfg.map_title_enabled = False
    if args.no_vision:
        cfg.vision_enabled = False
    if args.no_localization:
        cfg.localization_enabled = False
    if args.auto_combat:
        cfg.autostart_combat = True
    if args.ocr:
        cfg.ocr_enabled = True
    if args.override_port is not None:
        cfg.override_port = int(args.override_port)
    if args.no_override:
        cfg.override_enabled = False
    return cfg


def build_web_config(args: argparse.Namespace) -> Optional[Any]:
    """装配 Web 控制平面配置；``--no-web`` 返回 ``None``。"""
    if getattr(args, "no_web", False):
        return None
    from web.server import WebConfig

    wcfg = WebConfig.from_json(args.config)
    if getattr(args, "web_port", None) is not None:
        wcfg = WebConfig(
            host=wcfg.host,
            port=int(args.web_port),
            static_root=wcfg.static_root,
            max_body_bytes=wcfg.max_body_bytes,
            max_workers=wcfg.max_workers,
        )
    root = Path(wcfg.static_root)
    if not root.is_absolute():
        wcfg.static_root = str((PROJECT_ROOT / root).resolve())
    return wcfg


def probe_loopback_port(port: int, host: str = "127.0.0.1") -> Tuple[bool, str]:
    """探测 ``host:port`` 是否真的可用。

    不能无条件设 ``SO_REUSEADDR``：Windows 上该选项允许绑定**他人正在监听**
    的端口（端口劫持），会让预检把「已被占用」误报成「可绑定」，随后控制台
    静默抢占别的进程的端口。因此：

    * Windows：默认（排他）绑定，占用即失败 —— 这才是真实结论；
    * POSIX：``SO_REUSEADDR`` 只影响 ``TIME_WAIT``，不会绕过 ``LISTEN``。

    返回 ``(可用, 说明)``；``port=0`` 视为随机端口，直接判可用。
    """
    if int(port) == 0:
        return True, "随机端口（启动后打印实际端口）"
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((str(host), int(port)))
        return True, f"{host}:{port} 可绑定"
    except (OSError, ValueError, OverflowError) as exc:
        # OverflowError：端口超出 0..65535 时 bind 抛的是它，不是 ValueError；
        # 预检若漏掉这一个，用户一个手误的端口号就能把入口直接打崩。
        return False, f"{host}:{port} 不可用: {exc!r}"
    finally:
        sock.close()


def install_signal_handlers(
    stop_flag: threading.Event,
    force_flag: Optional[threading.Event] = None,
) -> List[str]:
    """安装 SIGINT/SIGTERM；第二次信号置 ``force_flag``（跳过等待、快速停机）。

    返回实际安装成功的信号名列表。非主线程调用时 ``signal.signal`` 会抛
    ``ValueError``，此时静默跳过（调用方本就在测试或嵌入场景）。
    """
    installed: List[str] = []

    def _on_signal(signum: int, _frame: Any) -> None:
        if stop_flag.is_set():
            if force_flag is not None:
                force_flag.set()
                print(
                    f"\n再次收到信号 {signum}：跳过等待，立即停机（按键仍会释放）…",
                    flush=True,
                )
            return
        print(f"\n收到信号 {signum}，准备优雅停机…", flush=True)
        stop_flag.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError, RuntimeError):
            continue
        installed.append(sig_name)
    return installed


def graceful_stop(
    web_server: Any,
    engine: RuntimeEngine,
    *,
    timeout: float = 3.0,
) -> Dict[str, Any]:
    """按「先 Web、后引擎」的顺序收尾，任一步失败都不阻断后续释放。

    顺序不可颠倒：控制平面还在跑时停引擎，会让请求打到半关闭的引擎上；
    而任何一步抛异常都不能让 ``engine.stop()`` 被跳过——那意味着夹具/按键
    不释放、线程残留。返回值是尽力取到的最终状态（失败时可能为 ``{}``）。
    """
    if web_server is not None:
        try:
            web_server.shutdown(timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - 停机路径不得二次抛出
            print(f"  Web 停机异常：{exc!r}", flush=True)
    try:
        engine.stop(timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - 同上，且必须继续取终态
        print(f"  引擎停机异常：{exc!r}", flush=True)
    try:
        return dict(engine.state())
    except Exception as exc:  # noqa: BLE001
        print(f"  终态读取失败：{exc!r}", flush=True)
        return {}


# ---------------------------------------------------------------------------
# 预检
# ---------------------------------------------------------------------------
def _check(label: str, ok: bool, detail: str = "", *, fatal: bool = False) -> Tuple[bool, str]:
    mark = "OK  " if ok else ("FAIL" if fatal else "WARN")
    line = f"  [{mark}] {label:<26} {detail}"
    return (ok or not fatal), line


def preflight(
    cfg: RuntimeConfig,
    *,
    dry_run: bool,
    web_port: Optional[int] = None,
    web_static: Optional[str] = None,
) -> Tuple[bool, List[str], List[str]]:
    """环境预检。返回 (是否有致命问题, 输出行, 致命项列表)。"""
    lines: List[str] = []
    fatal: List[str] = []

    def add(label: str, ok: bool, detail: str = "", is_fatal: bool = False) -> None:
        passed, line = _check(label, ok, detail, fatal=is_fatal)
        lines.append(line)
        if not passed:
            fatal.append(label)

    # 1) 可选依赖
    for mod in ("numpy", "cv2"):
        try:
            m = __import__(mod)
            add(f"依赖 {mod}", True, str(getattr(m, "__version__", "")))
        except Exception:
            add(f"依赖 {mod}", False, "缺失：视觉/预览/状态栏将降级", False)

    # 2) 配置文件
    cfg_path = Path(cfg.physics_path)
    add("物理档位文件", cfg_path.exists(), str(cfg_path), True)
    add("地图根目录", Path(cfg.map_root).exists(), str(cfg.map_root), True)
    if cfg.map_id:
        add("目标地图 ID", True, str(cfg.map_id), True)
    elif cfg.map_autodetect and cfg.map_title_enabled and cfg.ocr_enabled:
        add("目标地图 ID", True, "未指定：启动时按标题 OCR 自动识别（--map-id 可兜底）")
    elif cfg.map_autodetect and cfg.map_title_enabled:
        add("目标地图 ID", True, "未指定：自动识别需 --ocr，否则退化为无地图模式")
    else:
        add("目标地图 ID", False,
            "未指定（--map-id 必填，或开 --map-autodetect 并加 --ocr）", True)
    if cfg.readonly_mode:
        add("运行模式", True, "只读体检：跳过 YOLO 推理与自动战斗")

    # 3) 地图可加载
    if cfg.map_id and Path(cfg.map_root).exists():
        try:
            from map_data.map_loader import MapLoader

            md = MapLoader(cfg.map_root).load_map(int(cfg.map_id))
            add(
                "地图解析",
                True,
                f"平台 {len(md.footholds)} / 绳索 {len(md.ladder_ropes)} / "
                f"传送门 {len(md.portals)} / 刷怪 {len(md.mobs)}"
                f" / minimap {'有效' if md.minimap.is_valid() else '无效'}",
            )
            if not md.minimap.is_valid():
                add("小地图元数据", False, "miniMap 无效，定位不可用", False)
            elif not md.minimap.canvas_raw:
                add(
                    "小地图画布",
                    False,
                    f"导出无 canvas，将使用合成画布（source={cfg.canvas_source}）",
                    False,
                )
        except Exception as exc:
            add("地图解析", False, f"{exc!r}", True)

    # 4) YOLO 权重（缺失允许降级：只读体检/无权重模式下不阻断）
    if cfg.vision_enabled and not dry_run:
        weights = Path(cfg.weights_path)
        if not weights.is_absolute():
            weights = PROJECT_ROOT / weights
        if weights.exists():
            add("YOLO 权重", True, str(weights))
        elif cfg.allow_missing_weights:
            add(
                "YOLO 权重",
                False,
                f"{weights} 缺失：跳过 YOLO 推理（采集/识别/定位/单键测试不受影响）",
                False,
            )
        else:
            add("YOLO 权重", False, f"{weights} 缺失且 allow_missing_weights=false", True)
        try:
            import onnxruntime  # noqa: F401

            add("onnxruntime", True, "已安装")
        except Exception:
            try:
                import torch  # noqa: F401

                add("onnxruntime", True, "缺失但 torch 可用（回退 torch 后端）", False)
            except Exception:
                add("推理后端", False, "onnxruntime 与 torch 都缺失，视觉不可用", False)
    elif cfg.readonly_mode and not dry_run:
        add("YOLO 推理", True, "只读体检：已跳过（--readonly）")

    # 5) 帧源 / 键鼠：window+local 走单机直采，不再要求 SHM 与 24900 端口
    win_info: Dict[str, Any] = {}
    if dry_run:
        add("SHM 写入端", True, "干跑跳过（使用合成帧源）")
        add("HID 网关", True, "干跑跳过（no-op sender）")
    else:
        if cfg.capture_is_window:
            try:
                from kvm.window_capture import probe_window

                w, h = cfg.window_size()
                win_info = probe_window(
                    cfg.window_title_keywords,
                    hwnd=cfg.window_hwnd,
                    width=int(w),
                    height=int(h),
                    grabber=str(cfg.window_grabber),
                )
                add("目标窗口", bool(win_info.get("ok")), str(win_info.get("detail", "")), True)
            except Exception as exc:
                add("目标窗口", False, f"窗口探测失败: {exc!r}", True)
        else:
            try:
                from kvm.shm_capture import ShmFrameSource

                src = ShmFrameSource(cfg.shm_name)
                src.close()
                add("SHM 写入端", True, cfg.shm_name)
            except Exception as exc:
                add("SHM 写入端", False, f"{cfg.shm_name}: {exc!r}", True)

        if cfg.hid_backend == "tcp":
            try:
                from kvm.hid_client import HidClient

                hid = HidClient(backend="tcp", host=cfg.hid_host, port=cfg.hid_port,
                                auth_token=cfg.hid_token)
                ok = hid.connect()
                hid.close()
                add("HID 网关", ok, f"{cfg.hid_host}:{cfg.hid_port}", True)
            except Exception as exc:
                add("HID 网关", False, f"{exc!r}", True)
        else:
            try:
                from kvm.local_input import probe_local_input

                target = 0
                if bool(cfg.hid_local_target_window) and win_info:
                    target = int(win_info.get("hwnd") or 0)
                info = probe_local_input(
                    str(cfg.hid_local_driver),
                    target_hwnd=target or None,
                    require_foreground=bool(cfg.hid_local_require_foreground),
                )
                add("键鼠注入", bool(info.get("ok")), str(info.get("detail", "")), True)
                if (
                    info.get("ok")
                    and info.get("require_foreground")
                    and target
                    and not info.get("foreground")
                ):
                    add(
                        "键鼠前台",
                        False,
                        "目标窗口当前不在前台：单键测试会被丢弃（先点一下游戏窗口）",
                        False,
                    )
            except Exception as exc:
                add("键鼠注入", False, f"本地键鼠探测失败: {exc!r}", True)

    # 6) 小游戏高优接管端口（非致命：绑定失败只降级该功能）
    if not cfg.override_enabled:
        add("接管服务", True, "已禁用")
    else:
        port_ok, detail = probe_loopback_port(cfg.override_port, cfg.override_host)
        add(
            "接管服务",
            port_ok,
            detail if port_ok else f"{detail}（小游戏接管将失效）",
            False,
        )

    # 7) 本地 Web 控制台（非致命：绑定失败只是没有面板，算法链路照常）
    if web_port is None:
        add("Web 控制台", True, "已禁用")
    else:
        if web_static:
            static_path = Path(web_static)
            exists = static_path.exists()
            add(
                "Web 静态资源",
                exists,
                str(static_path) if exists else f"{static_path} 缺失（面板不可打开）",
                False,
            )
        port_ok, detail = probe_loopback_port(int(web_port), "127.0.0.1")
        add("Web 端口", port_ok, detail, False)

    return (not fatal), lines, fatal


# ---------------------------------------------------------------------------
# 干跑装配
# ---------------------------------------------------------------------------
def build_dry_run_engine(cfg: RuntimeConfig, args: argparse.Namespace) -> RuntimeEngine:
    """干跑：合成帧源 + 跟随式定位器 + 脚本检测器 + no-op HID。"""
    from tools.synthetic_harness import (
        ScriptedDetector,
        SteeringLocalization,
        SyntheticFrameSource,
    )
    from kvm.hid_client import HidClient
    from navigation.physics import PhysicsProfile
    from navigation.platform_graph import build_platform_graph
    from vision.cv_interframe_tracker import InterframeTracker
    from vision.hybrid_pipeline import HybridPipeline, PipelineConfig
    from vision.yolo_detector import DetectorConfig, YoloDetector

    w, h = int(cfg.work_width), int(cfg.work_height)
    source = SyntheticFrameSource(w, h)
    loc = SteeringLocalization(speed=125.0)

    graph = None
    first_wp_x = None
    try:
        from map_data.map_loader import MapLoader
        from combat.combat_engine import derive_patrol_waypoints

        md = MapLoader(cfg.map_root).load_map(int(cfg.map_id))
        graph = build_platform_graph(md, PhysicsProfile.from_json(cfg.physics_path))
        spawn = {m.foothold_id for m in md.mobs if m.foothold_id}
        wps = derive_patrol_waypoints(graph, spawn)
        if wps:
            first_wp_x = float(graph.nodes[wps[0]].center_x)
    except Exception:
        graph = None

    def _y_at(x: float) -> float:
        if graph is None:
            return 0.0
        node = graph.platform_at(float(x))
        return float(node.y_at(x)) if node is not None else 0.0

    # 视觉：注入脚本检测器，走真实的 letterbox/NMS/后处理路径
    pipeline = None
    if cfg.vision_enabled:
        det = DetectorConfig(weights_path="<injected>", imgsz=640, conf_thr=0.3)
        detector = YoloDetector(det, infer_fn=ScriptedDetector(w, h, every=2))
        pipeline = HybridPipeline(
            detector,
            InterframeTracker(),
            PipelineConfig(target_fps=30.0, cap_fps_30=False),
        )

    hid = HidClient(backend="local", sender_fn=lambda events: True)

    # 干跑只验证协议与暂停/恢复语义：接管期间的鼠标输出不能真的动本机光标。
    from kvm.override_server import NullMouseSink

    engine = RuntimeEngine(
        cfg,
        frame_source=source,
        hid_client=hid,
        pipeline=pipeline,
        localization=loc,
        override_mouse_sink=NullMouseSink(),
        log_sink=None if args.quiet else (lambda line: print(line, flush=True)),
    )

    def _node_y(node_id: Optional[str], x: float) -> Optional[float]:
        if graph is None or not node_id:
            return None
        node = graph.nodes.get(str(node_id))
        if node is None:
            return None
        try:
            return float(node.y_at(float(x)))
        except Exception:
            return float(node.top_y)

    # 非「地面行走」类边：完美执行者在空中/传送中一次到位。若仍按 125px/s
    # 走过去，VERIFY 的落点判定必然失败（实测传送 step 会无限 replan）。
    _INSTANT_KINDS = frozenset({
        "JUMP_UP", "JUMP_SIDE", "JUMP_DROP", "CLIMB",
        "ROPE_TRANSFER", "TELEPORT_UP", "TELEPORT_SIDE", "TELEPORT_DOWN", "PORTAL",
    })

    def _target_fn():
        """模拟「完美执行者」的二维目标点。

        对齐段走向起跳点，其余段走向落点，并按图节点给出精确站立 y，
        使跳跃/绳索/传送步也能在位姿上闭环。第三项 ``snap`` 表示该步
        应瞬移到位（非地面行走类边），供干跑定位器区分执行方式。
        """
        cmb = getattr(engine, "_combat", None)
        if cmb is None:
            return None
        state = getattr(getattr(cmb, "state", None), "value", "")
        if state not in ("patrol", "chase"):
            return None
        nav = cmb.navigator
        active = getattr(nav, "_active", None)
        nav_state = getattr(getattr(nav, "state", None), "value", "")
        if active is not None:
            step = active.step
            if nav_state == "align":
                # 复刻 navigator 的悬崖内缩：对齐目标是 clamp 后的点，
                # 直接用 step.from_x 会永远差出 margin 量级（实测 dx≈7 > tol 6）。
                fx = float(getattr(step, "from_x", 0.0))
                from_node = graph.nodes.get(getattr(step, "from_node", "")) if graph else None
                if from_node is not None and from_node.is_platform:
                    margin = float(nav.physics.cliff_margin_px)
                    if fx >= from_node.center_x:
                        fx = min(fx, from_node.hi - margin)
                    else:
                        fx = max(fx, from_node.lo + margin)
                return (fx, _node_y(getattr(step, "from_node", None), fx), False)
            tx = float(getattr(step, "to_x", 0.0))
            snap = getattr(step, "kind", "") in _INSTANT_KINDS
            # 提交后才瞬移：ALIGN 阶段必须真的走到起跳点。
            return (tx, _node_y(getattr(step, "to_node", None), tx),
                    bool(snap and nav_state in ("commit", "settle", "verify")))
        goal = getattr(nav, "_goal_x", None)
        if goal is None:
            return None
        return (float(goal), _y_at(float(goal)), False)

    loc.bind(_target_fn, _y_at)
    # 起始位置对齐首个巡逻平台：必须在 start() 之前设定，否则首帧会从 0 起步，
    # 使导航从错误平台规划出路径并因目标未变而永不重规划。
    if first_wp_x is not None:
        loc.set_position(first_wp_x, _y_at(first_wp_x))
    return engine


# ---------------------------------------------------------------------------
# 状态打印
# ---------------------------------------------------------------------------
def format_status(st: Dict[str, Any]) -> str:
    cap = st.get("capture") or {}
    loc = st.get("localization") or {}
    pos = st.get("position") or {}
    combat = st.get("combat") or {}
    status = st.get("status") or {}
    vision = st.get("vision") or {}
    counters = st.get("counters") or {}
    return (
        f"cap={cap.get('fps', 0):>5.1f}Hz "
        f"main={counters.get('main_ticks', 0):>4d} "
        f"pos=({pos.get('wx', 0):>8.1f},{pos.get('wy', 0):>7.1f}) "
        f"loc={loc.get('source', '-'):<11} "
        f"mob={vision.get('mobs', 0):>2d} "
        f"hp={status.get('hp_pct', 0):>5.1f}% "
        f"combat={combat.get('state', '-'):<7} "
        f"wp={combat.get('sweep_index', 0)}/{combat.get('waypoint_total', 0)} "
        f"cmd={counters.get('cmds_executed', 0):>4d}"
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.selfcheck:
        from tools.selfcheck import run_selfcheck

        ok, lines = run_selfcheck(PROJECT_ROOT)
        print("=" * 78)
        print(f"自检：{PROJECT_ROOT}")
        print("=" * 78)
        for line in lines:
            print(line)
        print("=" * 78)
        print("结论：" + ("通过（可交付）" if ok else "未通过（见上 FAIL 项）"))
        return EXIT_OK if ok else EXIT_SELFCHECK

    cfg = RuntimeConfig.from_json(args.config)
    cfg = apply_overrides(cfg, args)
    if args.physics:
        cfg.physics_path = str(Path(args.physics))
    else:
        cfg.physics_path = str(PROJECT_ROOT / "config" / "physics_profile.json")
    if not Path(cfg.physics_path).exists():
        cfg.physics_path = str(PROJECT_ROOT / "config" / "physics_profile.json")

    print("=" * 78)
    print("冒险岛 KVM 双机自动化 Bot — 全链路启动（配置 → 帧源/键鼠 → 地图/定位 → 导航 → 视觉 → 战斗 → Web）")
    print(f"  模式: {'干跑 (dry-run)' if args.dry_run else '实机'}")
    print(f"  配置: {args.config}")
    if cfg.capture_is_window and not args.dry_run:
        show_w, show_h = cfg.window_size()
        src_desc = f"window（标题关键词 {list(cfg.window_title_keywords)}）"
    else:
        show_w, show_h = int(cfg.work_width), int(cfg.work_height)
        src_desc = f"shm {cfg.shm_name}" if not args.dry_run else "synthetic（干跑）"
    print(f"  地图: {cfg.map_id}  帧源: {src_desc} -> {show_w}x{show_h}")
    if cfg.hid_backend == "tcp":
        print(f"  HID : tcp {cfg.hid_host}:{cfg.hid_port}")
    else:
        print(f"  HID : local（单机注入, driver={cfg.hid_local_driver}）")
    print("=" * 78)

    print("预检：")
    web_cfg = build_web_config(args)
    ok, lines, fatal = preflight(
        cfg,
        dry_run=args.dry_run,
        web_port=None if web_cfg is None else int(web_cfg.port),
        web_static=None if web_cfg is None else str(web_cfg.static_root),
    )
    for line in lines:
        print(line)
    if not ok:
        print("\n预检失败，以下项必须先解决：")
        for item in fatal:
            print(f"  - {item}")
        print("\n提示：先用 `--dry-run` 验证算法链路，再解决硬件/数据接入。")
        return EXIT_PREFLIGHT

    print("\n装配引擎…")
    engine = (
        build_dry_run_engine(cfg, args)
        if args.dry_run
        else RuntimeEngine(cfg, log_sink=None if args.quiet else (lambda line: print(line, flush=True)))
    )

    stop_flag = threading.Event()
    force_flag = threading.Event()
    install_signal_handlers(stop_flag, force_flag)

    started = engine.start()
    if not started:
        print("\n引擎启动失败（帧源不可用）。查看上方诊断。", flush=True)

    web_server: Any = None
    if web_cfg is not None:
        try:
            from web.server import WebControlServer

            web_server = WebControlServer(engine, web_cfg)
            web_server.start()
            print(f"\nWeb 控制台：{web_server.url}", flush=True)
        except Exception as exc:
            web_server = None
            print(f"\nWeb 控制台启动失败：{exc!r}", flush=True)

    t0 = time.monotonic()
    next_status = t0 + max(0.0, float(args.status_interval))
    try:
        while not stop_flag.is_set():
            if args.duration and (time.monotonic() - t0) >= float(args.duration):
                print(f"\n已运行 {args.duration:.1f}s，按 --duration 停机。", flush=True)
                break
            if args.status_interval > 0 and time.monotonic() >= next_status:
                print(format_status(engine.state()), flush=True)
                next_status = time.monotonic() + float(args.status_interval)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nCtrl-C", flush=True)
    finally:
        # 先摘掉控制平面，避免停机过程中还有请求打到半关闭的引擎；
        # 第二次信号则缩短等待上限（按键释放仍由引擎 finally 保证）。
        final = graceful_stop(
            web_server, engine, timeout=0.2 if force_flag.is_set() else 3.0
        )

    print("\n" + "=" * 78)
    print("最终状态：")
    print(f"  运行时长     : {final.get('uptime_s')} s")
    print(f"  捕获帧数     : {(final.get('capture') or {}).get('frame_seq')}")
    print(f"  主循环 tick  : {(final.get('counters') or {}).get('main_ticks')}")
    print(f"  HID 指令执行 : {(final.get('counters') or {}).get('cmds_executed')}")
    print(f"  定位来源     : {(final.get('localization') or {}).get('source')}")
    print(f"  战斗末态     : {(final.get('combat') or {}).get('state')}")
    threads = final.get("threads") or {}
    print(f"  线程残留     : {[k for k, v in threads.items() if v] or '无'}")
    if web_server is not None:
        print(f"  Web 请求数   : {web_server.info().get('requests', 0)}")
    diags = final.get("diagnostics") or []
    if diags:
        print("  诊断：")
        for d in diags[:12]:
            print(f"    [{d.get('level')}] {d.get('component')}: {d.get('message')}")
    errors = final.get("errors") or []
    if errors:
        print(f"  错误 {len(errors)} 条（首条：{errors[0]}）")
    print("=" * 78)

    if args.state_out:
        out = Path(args.state_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"状态已写入 {out}")

    if errors:
        return EXIT_RUNTIME
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
