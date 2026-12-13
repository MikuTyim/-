"""web/runtime_engine.py
===================================================================
运行时编排器：把 Phase 1~5 的模块串成一条可运行、可观测、可安全中断的流水线。

设计要点（对应 SKILL.md Step 1 的并发/延迟/按键安全不变量）：

1. **线程划分**：``capture``（60Hz 读帧 + 小地图定位）、``main``（30Hz 视觉 /
   状态栏 / 战斗决策）、``actuator``（HID 指令串行执行）、``preview``（按租约
   编码 JPEG）。慢速 I/O 绝不落在 60Hz 捕获与 30Hz 主循环上。
2. **零空转**：预览编码仅在 Web 端持有短租约（默认 2.5s）时进行；接管期间
   捕获、定位、视觉、OCR、预览全部挂起。
3. **高优接管**：``set_override(True)`` 立即 ``grabber.set_paused(True)`` +
   取消预览租约 + ``hid.set_override(True)``（内部 release_all），所有线程
   在 ``_resume_event`` 上睡眠；退出接管后自动恢复并清理瞬态。
   回环 TCP 接管服务（``kvm/override_server``）由 ``_setup_override`` 装配，
   其 ``start``/``end`` 经 ``bot_pause_callback`` 单向驱动上述暂停/恢复。
4. **优雅降级**：任意子系统缺失（无 SHM 写入端、无 HID 网关、无 YOLO 权重、
   无小地图 canvas、无 OCR 引擎）都不会让引擎崩溃，而是记录到
   ``diagnostics`` 并在 ``state()`` 中暴露 ``degraded`` 原因。
5. **可注入**：帧源、HID、视觉管线、定位器均可外部注入，便于无硬件单测与
   干跑（``run_bot.py --dry-run``）。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from kvm.override_server import DEFAULT_OVERRIDE_HOST, DEFAULT_OVERRIDE_PORT, KvmOverrideServer
from kvm.shm_capture import CapturedFrame, KvmFrameGrabber, ShmFrameSource

from combat.attack_skills import CombatTarget, SkillBook
from combat.combat_engine import (
    CombatConfig,
    CombatEngine,
    CombatObservation,
    derive_patrol_waypoints,
)
from map_data.map_loader import MapData, MapLoader, MiniMapMeta
from map_data.map_reader import (
    MapTitleReader,
    candidates_from_titles,
    index_titles_from_maps,
    load_title_index,
    save_title_index,
)
from map_data.minimap_tracker import MinimapTracker, world_inversion
from navigation.physics import (
    SPEED_PCT_MAX,
    SPEED_PCT_MIN,
    TELEPORT_MAX,
    TELEPORT_MIN,
    PhysicsProfile,
    clamp as clamp_physics,
)
from navigation.platform_graph import PlatformGraph, build_platform_graph
from vision.facing_detector import FacingConfig, FacingDetector
from vision.hybrid_pipeline import HybridPipeline, PipelineConfig
from vision.status_bar_reader import StatusBarConfig, StatusBarReader
from vision.yolo_detector import DetectorConfig

__all__ = [
    "RuntimeConfig",
    "PositionEstimate",
    "LocalizationStatus",
    "NullLocalization",
    "MinimapLocalization",
    "synthesize_minimap_canvas",
    "RuntimeEngine",
]

#: 工程根目录（相对路径配置项的解析基准；入口脚本与本模块同层）。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _dataclass_from_dict(cls: Any, data: Optional[Dict[str, Any]]) -> Any:
    """按 dataclass 字段名过滤后构造；未知键静默丢弃，避免配置漂移报错。"""
    if not isinstance(data, dict):
        return cls()
    allowed = {f for f in getattr(cls, "__dataclass_fields__", {}) if f != "log"}
    kwargs = {k: v for k, v in data.items() if k in allowed}
    try:
        return cls(**kwargs)
    except TypeError:
        return cls()


def _detector_ready(detector: Any) -> bool:
    """检测器是否真的可推理（构造成功不等于就绪）。"""
    if detector is None:
        return False
    if getattr(detector, "_infer_fn", None) is not None:
        return True
    if getattr(detector, "_session", None) is not None:
        return True
    if getattr(detector, "_torch_model", None) is not None:
        return True
    return False


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class RuntimeConfig:
    """运行时配置；可由 ``config/bot_config.json`` 覆盖。"""

    # -- 捕获 --
    shm_name: str = "LocalKVM_Frame_v1"
    work_width: int = 1280
    work_height: int = 720
    capture_hz: float = 60.0
    # 帧源后端：shm（双机写入端，生产） / window（单机窗口直采）
    capture_backend: str = "shm"
    window_title_keywords: Tuple[str, ...] = ("Moonlight", "MapleStory", "冒险岛")
    window_hwnd: Optional[int] = None
    window_width: int = 0          # 0 = 沿用 work_width
    window_height: int = 0
    window_scale_mode: str = "stretch"   # stretch / fit / crop
    window_grabber: str = "auto"         # auto / wgc / dxcam / 桌面复制 / gdi
    window_client_only: bool = True
    window_focus_on_start: bool = False
    window_dpi_aware: bool = True

    # -- HID --
    hid_backend: str = "tcp"
    hid_host: str = "127.0.0.1"
    hid_port: int = 24900
    hid_token: Optional[str] = None
    # 单机键鼠后端（backend="local"）：auto / interception / postmessage / sendinput
    hid_local_driver: str = "auto"
    hid_local_target_window: bool = True
    hid_local_require_foreground: bool = True
    hid_key_map: Optional[Dict[str, int]] = None

    # -- 地图 / 物理 --
    map_root: str = "map_data/maps_json"
    map_id: int = 0
    physics_path: str = "config/physics_profile.json"

    # -- 地图标题识别（OCR -> 模糊匹配；`map_id` 为手动兜底）--
    map_title_enabled: bool = False
    map_autodetect: bool = False
    map_title_index: str = "map_data/map_title_index.json"
    map_title_roi: Tuple[float, float, float, float] = (0.0, 0.005, 0.36, 0.075)
    map_title_hz: float = 0.5
    map_title_threshold: float = 0.55
    map_title_max_seconds: float = 6.0
    map_title_learn: bool = True

    # -- 定位 --
    minimap_roi: Tuple[float, float, float, float] = (0.0, 0.0, 0.22, 0.30)
    canvas_source: str = "auto"          # auto / export / synthesized / none
    localization_enabled: bool = True

    # -- 主循环 --
    main_hz: float = 30.0
    preview_hz: float = 10.0

    # -- 小游戏高优接管（Phase 6，回环 NDJSON）--
    override_enabled: bool = True
    override_host: str = DEFAULT_OVERRIDE_HOST
    override_port: int = DEFAULT_OVERRIDE_PORT
    override_watchdog_ms: float = 30.0

    # -- 视觉 --
    vision_enabled: bool = True
    weights_path: str = "models/monster_yolo.onnx"
    allow_missing_weights: bool = True
    facing_enabled: bool = True

    # -- OCR（可选，缺失自动降级）--
    ocr_enabled: bool = False

    # -- 只读体检：跳过 YOLO 推理与自动战斗，只保留采集/识别/定位/手动单键 --
    readonly_mode: bool = False

    # -- 巡   --
    autostart_combat: bool = False

    # -- 屏幕 -> 世界 换算（视觉框是屏幕坐标，战斗层要世界坐标）--
    screen_world_scale: float = 1.0      # 1 世界 px 对应的屏幕 px；实机需标定
    player_screen_y_ratio: float = 0.62  # 角色脚底在画面中的纵向位置比例

    @property
    def capture_is_window(self) -> bool:
        return str(self.capture_backend or "shm").strip().lower() == "window"

    def window_size(self) -> Tuple[int, int]:
        """窗口模式的目标工作网格：``window.width/height`` 优先，否则沿用工作网格。"""
        w = int(self.window_width or 0) or int(self.work_width)
        h = int(self.window_height or 0) or int(self.work_height)
        return (max(1, w), max(1, h))

    @classmethod
    def from_json(cls, path: str | Path) -> "RuntimeConfig":
        """从 ``bot_config.json`` 的 ``capture/hid/navigation/combat/web`` 段装载。"""
        cfg = cls()
        p = Path(path)
        if not p.exists():
            return cfg
        try:
            with p.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            # 配置文件损坏不能让启动直接崩：退回安全默认值，由上层日志提示。
            return cfg
        if not isinstance(data, dict):
            return cfg

        cap = data.get("capture") or {}
        for key in ("shm_name", "work_width", "work_height", "capture_hz"):
            if key in cap and cap[key] is not None:
                setattr(cfg, key, cap[key])
        if "backend" in cap and cap["backend"] is not None:
            cfg.capture_backend = str(cap["backend"]).strip().lower() or "shm"
        win = cap.get("window") or {}
        if isinstance(win, dict):
            raw_keys = win.get("title_keywords")
            if isinstance(raw_keys, str):
                parts = [p.strip() for p in raw_keys.split(",")]
                cfg.window_title_keywords = tuple([p for p in parts if p]) or cfg.window_title_keywords
            elif isinstance(raw_keys, (list, tuple)):
                cfg.window_title_keywords = tuple(
                    str(p) for p in raw_keys if str(p).strip()
                ) or cfg.window_title_keywords
            if win.get("hwnd") is not None:
                try:
                    raw_hwnd = win["hwnd"]
                    # 允许 "0x1A2B3C" 这种十六进制写法（窗口工具里常见）
                    parsed = int(raw_hwnd, 0) if isinstance(raw_hwnd, str) else int(raw_hwnd)
                    cfg.window_hwnd = parsed or None
                except (TypeError, ValueError):
                    cfg.window_hwnd = None
            for key in ("width", "height"):
                if win.get(key) is not None:
                    try:
                        setattr(cfg, f"window_{key}", int(win[key]))
                    except (TypeError, ValueError):
                        pass
            for key in ("scale_mode", "grabber"):
                if win.get(key):
                    setattr(cfg, f"window_{key}", str(win[key]).strip().lower())
            for key in ("client_only", "focus_on_start", "dpi_aware"):
                if win.get(key) is not None:
                    setattr(cfg, f"window_{key}", bool(win[key]))

        hid = data.get("hid") or {}
        if "backend" in hid:
            cfg.hid_backend = str(hid["backend"])
        if "host" in hid:
            cfg.hid_host = str(hid["host"])
        if "port" in hid:
            cfg.hid_port = int(hid["port"])
        if "auth_token" in hid:
            cfg.hid_token = hid["auth_token"] or None
        loc = hid.get("local") or {}
        if isinstance(loc, dict):
            if loc.get("driver"):
                cfg.hid_local_driver = str(loc["driver"]).strip().lower()
            for key in ("target_window", "require_foreground"):
                if loc.get(key) is not None:
                    setattr(cfg, f"hid_local_{key}", bool(loc[key]))
            km = loc.get("key_map")
            if isinstance(km, dict) and km:
                parsed: Dict[str, int] = {}
                for k, v in km.items():
                    try:
                        parsed[str(k).strip().lower()] = int(v)
                    except (TypeError, ValueError):
                        continue
                cfg.hid_key_map = parsed or None

        nav = data.get("navigation") or {}
        for key in ("map_root", "map_id", "physics_path", "canvas_source",
                    "map_title_index"):
            if key in nav and nav[key] is not None:
                setattr(cfg, key, nav[key])
        for key in ("screen_world_scale", "player_screen_y_ratio",
                    "map_title_hz", "map_title_threshold", "map_title_max_seconds"):
            if key in nav and nav[key] is not None:
                setattr(cfg, key, float(nav[key]))
        roi = nav.get("minimap_roi")
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            cfg.minimap_roi = tuple(float(v) for v in roi)  # type: ignore[assignment]
        title_roi = nav.get("map_title_roi")
        if isinstance(title_roi, (list, tuple)) and len(title_roi) == 4:
            cfg.map_title_roi = tuple(float(v) for v in title_roi)  # type: ignore[assignment]
        for key in ("localization_enabled", "map_title_enabled", "map_autodetect",
                    "map_title_learn"):
            if key in nav:
                setattr(cfg, key, bool(nav[key]))

        vision = data.get("vision") or {}
        if "weights_path" in vision and vision["weights_path"]:
            cfg.weights_path = str(vision["weights_path"])
        if "allow_missing_weights" in vision:
            cfg.allow_missing_weights = bool(vision["allow_missing_weights"])

        web = data.get("web") or {}
        if "main_hz" in web:
            cfg.main_hz = float(web["main_hz"])
        if "preview_hz" in web:
            cfg.preview_hz = float(web["preview_hz"])

        ovr = data.get("override_server") or {}
        if isinstance(ovr, dict):
            if "enabled" in ovr:
                cfg.override_enabled = bool(ovr["enabled"])
            if "host" in ovr and ovr["host"] is not None:
                cfg.override_host = str(ovr["host"])
            if "port" in ovr and ovr["port"] is not None:
                cfg.override_port = int(ovr["port"])
            if "watchdog_ms" in ovr and ovr["watchdog_ms"] is not None:
                cfg.override_watchdog_ms = float(ovr["watchdog_ms"])
        return cfg


# ---------------------------------------------------------------------------
# 位置与定位
# ---------------------------------------------------------------------------
@dataclass
class PositionEstimate:
    """一次定位结果（世界坐标 + 诊断）。"""

    wx: float
    wy: float
    vx: float = 0.0
    detected: bool = True
    anchored: bool = False
    rejected: bool = False
    source: str = ""
    at: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "wx": round(float(self.wx), 2),
            "wy": round(float(self.wy), 2),
            "vx": round(float(self.vx), 2),
            "detected": bool(self.detected),
            "anchored": bool(self.anchored),
            "source": self.source,
        }


@dataclass
class LocalizationStatus:
    """定位子系统状态。"""

    available: bool = False
    source: str = "none"
    reason: str = ""
    map_id: int = 0
    canvas_size: Tuple[int, int] = (0, 0)


class NullLocalization:
    """不可用时的占位定位器：永远返回 None，永不抛错。"""

    available = False
    status = LocalizationStatus(available=False, source="none", reason="disabled")

    def update(self, frame: Any, **kwargs: Any) -> Optional[PositionEstimate]:
        return None

    def reset(self) -> None:
        return None


def synthesize_minimap_canvas(
    map_data: MapData, meta: Optional[MiniMapMeta] = None
) -> Optional[Any]:
    """由 footholds 光栅化一张小地图灰度画布（导出缺失 canvas 时的兜底）。

    WZ ``miniMap`` 的 canvas 是「地图缩略图」——平台线画在暗底上。本函数按
    反演公式 ``px = (world + center) / 2^mag`` 把每条 foothold 画回画布，
    得到一张结构等价、像素近似（而非逐字节一致）的模板。

    返回 ``numpy.ndarray``（grayscale），依赖缺失时返回 ``None``。
    """
    mm = meta or (map_data.minimap if map_data is not None else None)
    if mm is None or not mm.is_valid():
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    cw, ch = int(mm.canvas_width), int(mm.canvas_height)
    if cw <= 0 or ch <= 0:
        return None
    scale = float(2 ** int(mm.magnification))
    if scale <= 0:
        return None

    img = np.full((ch, cw), 18, dtype=np.uint8)

    def _px(world_x: float) -> int:
        return int(round((float(world_x) + float(mm.center_x)) / scale))

    def _py(world_y: float) -> int:
        return int(round((float(world_y) + float(mm.center_y)) / scale))

    for fh in map_data.footholds:
        try:
            x1, y1 = float(fh.x1), float(fh.y1)
            x2, y2 = float(fh.x2), float(fh.y2)
        except AttributeError:
            continue
        ax, ay, bx, by = _px(x1), _py(y1), _px(x2), _py(y2)
        # Bresenham，避免依赖 cv2
        dx = abs(bx - ax)
        dy = -abs(by - ay)
        sx = 1 if ax < bx else -1
        sy = 1 if ay < by else -1
        err = dx + dy
        cx, cy = ax, ay
        for _ in range(abs(dx) + abs(dy) + 2):
            if 0 <= cy < ch and 0 <= cx < cw:
                img[cy, cx] = 190
            if cx == bx and cy == by:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                cx += sx
            if e2 <= dx:
                err += dx
                cy += sy
    return img


def _make_cv2_match_fn(min_score: float = 0.30, min_interval_s: float = 1.0 / 30.0):
    """构造灰度模板匹配函数（注入 ``MinimapTracker``）。

    ``cv2.matchTemplate`` 是整个定位链最贵的一步（滚动视口下尤其明显）。
    这里按 ``min_interval_s`` 节流并缓存上次偏移：**黄点质心与卡尔曼仍然
    60Hz 更新**，只有「滚动视口 offset」降到 ~30Hz，肉眼无感而 CPU 减半。
    """
    cache: Dict[str, Any] = {"at": -1e9, "res": None}

    def _match(canvas: Any, crop: Any, mask: Any = None):
        try:
            import cv2
            import numpy as np  # noqa: F401
        except ImportError:
            return None
        if canvas is None or crop is None:
            return None
        now = time.monotonic()
        if cache["res"] is not None and (now - float(cache["at"])) < float(min_interval_s):
            return cache["res"]
        result = None
        try:
            tmpl = canvas
            view = crop
            if getattr(view, "ndim", 0) == 3:
                view = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            if getattr(tmpl, "ndim", 0) == 3:
                tmpl = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
            th, tw = tmpl.shape[:2]
            vh, vw = view.shape[:2]
            if th > 0 and tw > 0 and vh > 0 and vw > 0:
                if vh > th or vw > tw:
                    # 视口比画布大：整图显示，offset 恒为 (0,0)，只需验证相关性
                    small = cv2.resize(view, (tw, th), interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(tmpl, small, cv2.TM_CCOEFF_NORMED)
                    _mn, max_v, _ml, _mxl = cv2.minMaxLoc(res)
                    if float(max_v) >= float(min_score):
                        result = (float(max_v), (0.0, 0.0))
                else:
                    res = cv2.matchTemplate(tmpl, view, cv2.TM_CCOEFF_NORMED)
                    _mn, max_v, _ml, max_l = cv2.minMaxLoc(res)
                    if float(max_v) >= float(min_score):
                        result = (float(max_v), (float(max_l[0]), float(max_l[1])))
        except Exception:
            result = None
        cache["at"] = now
        cache["res"] = result
        return result

    return _match


def _make_cv2_dot_filter_fn():
    """构造玩家黄点分割函数（注入 ``MinimapTracker``）。"""

    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        return None

    def _filter(crop: Any, background: Any = None):
        try:
            import cv2
            import numpy as _np
        except ImportError:
            return None
        try:
            if crop is None or getattr(crop, "size", 0) == 0:
                return None
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # 冒险岛玩家黄点：亮黄（H≈25~38，高饱和高亮）
            mask = cv2.inRange(
                hsv, _np.array([22, 110, 150], _np.uint8), _np.array([40, 255, 255], _np.uint8)
            )
            if mask.size == 0:
                return None
            # 去掉外圈 3px（边框铬 / 滚动条 / 频道文字）
            b = 3
            mask[:b, :] = 0
            mask[-b:, :] = 0
            mask[:, :b] = 0
            mask[:, -b:] = 0
            n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
            best = None
            best_area = 0.0
            bg_mean = None
            if background is not None and getattr(background, "shape", None) == crop.shape:
                bg_mean = float(background.reshape(-1, 3).mean())
            for i in range(1, n):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area < 3.0 or area > 220.0:
                    continue
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                if area <= best_area:
                    continue
                best_area = area
                ys, xs = (labels == i).nonzero()
                if bg_mean is not None and xs.size:
                    bgr = crop[ys, xs].astype(_np.float32)
                    delta = float(abs(float(bgr.mean()) - bg_mean))
                else:
                    delta = 128.0
                best = (
                    area,
                    bw,
                    bh,
                    max(18.0, delta),
                    area / max(1.0, float(bw * bh)),
                    float(cents[i][0]),
                    float(cents[i][1]),
                )
            if best is None:
                return None
            from map_data.minimap_tracker import DotEvidence

            return DotEvidence(
                area=best[0],
                bbox_width=best[1],
                bbox_height=best[2],
                color_delta=min(255.0, best[3]),
                fill_ratio=best[4],
                center=(best[5], best[6]),
            )
        except Exception:
            return None

    return _filter


class MinimapLocalization:
    """基于小地图画布匹配 + 黄点分割的 60Hz 定位器（Phase 2 装配层）。"""

    def __init__(
        self,
        map_data: MapData,
        physics: PhysicsProfile,
        roi: Sequence[float] = (0.0, 0.0, 0.22, 0.30),
        *,
        canvas_source: str = "auto",
        work_size: Tuple[int, int] = (1280, 720),
        clock: Callable[[], float] = time.monotonic,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.map_data = map_data
        self.physics = physics
        self.roi = tuple(float(v) for v in roi)
        self.work_w, self.work_h = int(work_size[0]), int(work_size[1])
        self._clock = clock
        self._log = log or (lambda _m: None)
        self.status = LocalizationStatus(map_id=int(map_data.map_id))

        meta = map_data.minimap
        if not meta.is_valid():
            self.status = LocalizationStatus(
                available=False,
                source="none",
                reason="miniMap 元数据无效（width/height/canvas 缺失）",
                map_id=int(map_data.map_id),
            )
            self._tracker = None
            return

        canvas, used = self._build_canvas(meta, canvas_source)
        self.status.canvas_size = (int(meta.canvas_width), int(meta.canvas_height))
        if canvas is None:
            self.status = LocalizationStatus(
                available=False,
                source="none",
                reason="无可用小地图画布（导出缺失且合成失败）",
                map_id=int(map_data.map_id),
                canvas_size=(int(meta.canvas_width), int(meta.canvas_height)),
            )
            self._tracker = None
            return

        crop_w, crop_h = self._crop_size()
        # 画布与显示视口尺寸差 -> canvas_scale（反演时除回原生格）
        self._canvas_scale = float(crop_w) / float(max(1, meta.canvas_width))
        try:
            import numpy as np

            bg = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        except ImportError:
            bg = None

        self._tracker = MinimapTracker(
            center_x=float(meta.center_x),
            center_y=float(meta.center_y),
            magnification=int(meta.magnification),
            feet_offset=float(physics.feet_offset),
            canvas_scale=self._canvas_scale,
            match_fn=_make_cv2_match_fn(),
            dot_filter_fn=_make_cv2_dot_filter_fn(),
            canvas=canvas,
            background=bg,
        )
        self._last_pos: Optional[PositionEstimate] = None
        self.status = LocalizationStatus(
            available=True,
            source=used,
            reason="",
            map_id=int(map_data.map_id),
            canvas_size=(int(meta.canvas_width), int(meta.canvas_height)),
        )
        self._log(f"定位就绪: 画布来源={used} scale={self._canvas_scale:.3f}")

    # -- 内部 --------------------------------------------------------------
    def _crop_size(self) -> Tuple[int, int]:
        nx, ny, nw, nh = self.roi
        cw = max(8, int(round(float(nw) * self.work_w)))
        ch = max(8, int(round(float(nh) * self.work_h)))
        return cw, ch

    def _build_canvas(self, meta: MiniMapMeta, source: str) -> Tuple[Optional[Any], str]:
        want = str(source or "auto").lower()
        if want in ("export", "auto") and meta.canvas_raw:
            try:
                import cv2
                import numpy as np

                buf = np.frombuffer(meta.canvas_raw, dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if img is not None and img.size:
                    return img, "export"
            except Exception as exc:
                self._log(f"导出 canvas 解码失败: {exc!r}")
        if want in ("synthesized", "auto"):
            img = synthesize_minimap_canvas(self.map_data, meta)
            if img is not None:
                return img, "synthesized"
        if want == "none":
            return None, "none"
        return None, "none"

    # -- 公共 --------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._tracker is not None

    def crop(self, frame: Any) -> Any:
        """按 ROI 裁出小地图视口；非 ndarray 帧原样返回（由注入函数处理）。"""
        if not hasattr(frame, "__getitem__"):
            return frame
        nx, ny, nw, nh = self.roi
        y0 = max(0, int(round(float(ny) * self.work_h)))
        y1 = min(self.work_h, y0 + max(8, int(round(float(nh) * self.work_h))))
        x0 = max(0, int(round(float(nx) * self.work_w)))
        x1 = min(self.work_w, x0 + max(8, int(round(float(nw) * self.work_w))))
        try:
            return frame[y0:y1, x0:x1]
        except Exception:
            return frame

    def update(
        self,
        frame: Any,
        *,
        dir_cmd: int = 0,
        ladder_id: Optional[int] = None,
        rope_x: Optional[float] = None,
        exec_climb: bool = False,
        timestamp: Optional[float] = None,
    ) -> Optional[PositionEstimate]:
        if self._tracker is None or frame is None:
            return None
        crop = self.crop(frame)
        try:
            obs = self._tracker.update(
                crop,
                dir_cmd=int(dir_cmd),
                ladder_id=ladder_id,
                rope_x=rope_x,
                exec_climb=bool(exec_climb),
                timestamp=timestamp if timestamp is not None else self._clock(),
            )
        except Exception as exc:
            self._log(f"定位异常: {exc!r}")
            return None
        if not obs.detected:
            if obs.rejected and self._last_pos is not None:
                # 误检被拒：沿用上一次结果但标记
                return PositionEstimate(
                    wx=self._last_pos.wx,
                    wy=self._last_pos.wy,
                    vx=self._last_pos.vx,
                    detected=True,
                    anchored=self._last_pos.anchored,
                    rejected=True,
                    source=self.status.source,
                    at=self._clock(),
                )
            return None
        wx = float(obs.filtered_x if obs.filtered_x is not None else obs.world_x)
        pos = PositionEstimate(
            wx=wx,
            wy=float(obs.world_y) + float(self.physics.feet_offset)
            if float(obs.world_y) < 1e-6
            else float(obs.world_y),
            vx=0.0,
            detected=True,
            anchored=bool(obs.anchored),
            source=self.status.source,
            at=self._clock(),
        )
        if self._last_pos is not None:
            dt = max(1e-6, pos.at - self._last_pos.at)
            pos.vx = (pos.wx - self._last_pos.wx) / dt
        self._last_pos = pos
        return pos

    def reset(self) -> None:
        if self._tracker is not None:
            self._tracker.reset()
        self._last_pos = None


# ---------------------------------------------------------------------------
# 运行时引擎
# ---------------------------------------------------------------------------
class RuntimeEngine:
    """编排 Phase 1~5 的运行时长生命周期。"""

    LOG_CAP = 400
    DIAG_CAP = 200
    PREVIEW_LEASE_S = 2.5

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        *,
        frame_source: Any = None,
        hid_client: Optional[HidClient] = None,
        pipeline: Optional[HybridPipeline] = None,
        localization: Any = None,
        ocr_worker: Any = None,
        override_server: Any = None,
        override_mouse_sink: Any = None,
        clock: Callable[[], float] = time.monotonic,
        log_sink: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        self._clock = clock
        self._log_sink = log_sink

        self._lock = threading.RLock()
        self._logs: Deque[str] = deque(maxlen=self.LOG_CAP)
        self._errors: Deque[str] = deque(maxlen=100)
        self.diagnostics: List[Dict[str, str]] = []

        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()          # 默认允许运行
        self._threads: Dict[str, threading.Thread] = {}
        self._started = False
        self._started_at = 0.0
        self._stopped_at = 0.0

        # -- 帧 --
        self._frame_source = frame_source
        self._frame_source_injected = frame_source is not None
        self._window_source: Optional[Any] = None
        self._grabber: Optional[KvmFrameGrabber] = None
        self._frame_lock = threading.Lock()
        self._frame_bgr: Optional[bytes] = None
        self._frame_w = 0
        self._frame_h = 0
        self._frame_seq = 0
        self._frame_at = 0.0
        self._frame_index = 0

        # -- HID / 动作 --
        self._hid: Optional[HidClient] = hid_client
        self._hid_injected = hid_client is not None
        self._local_input: Optional[Any] = None
        self._actions: Optional[CharacterActions] = None

        # -- 地图 / 导航 / 战斗 --
        self._map: Optional[MapData] = None
        self._graph: Optional[PlatformGraph] = None
        self._physics: Optional[PhysicsProfile] = None
        self._skills: Optional[SkillBook] = None
        self._combat: Optional[CombatEngine] = None

        # -- 定位 --
        self._loc = localization
        self._loc_injected = localization is not None
        self._position: Optional[PositionEstimate] = None

        # -- 视觉 --
        self._pipeline = pipeline
        self._pipeline_injected = pipeline is not None
        self._facing: Optional[FacingDetector] = None
        self._vision_result: Optional[Any] = None

        # -- 状态栏 --
        self._status_bar: Optional[StatusBarReader] = None
        self._status_reading: Any = None

        # -- OCR --
        self._ocr = ocr_worker
        self._ocr_injected = ocr_worker is not None

        # -- 接管 --
        self._override_active = False
        self._override_game_type = ""
        self._override_phase = ""
        self._override_started_at = 0.0
        # 接管服务（Phase 6）：由 _setup_override 装配；注入实例不由引擎关闭。
        self._override_server: Any = override_server
        self._override_server_injected = override_server is not None
        # 鼠标输出端：None 时由 HID 后端决定；干跑/单测注入 NullMouseSink，
        # 避免模拟接管时真的移动本机光标。
        self._override_mouse_sink = override_mouse_sink
        self._override_bound_port = 0
        # OCR 去陈旧：override 前发出的请求，结果一律丢弃（小游戏期间画面已变）
        self._ocr_last_request_id = 0
        self._ocr_block_before = 0
        self._ocr_dropped = 0
        # OCR 是单 worker、latest-wins：状态栏读数与地图标题识别必须互斥，
        # 否则后提交的请求会让前一个结果在 poll 时被丢弃。
        self._ocr_lock = threading.RLock()

        # -- 地图标题识别（Phase 2 MapTitleReader 装配层）--
        self._title_reader: Any = None
        self._title_titles: Dict[int, List[str]] = {}
        self._title_lock = threading.Lock()
        self._title_status: Dict[str, Any] = {
            "raw_title": "",
            "matched_id": 0,
            "matched_name": "",
            "score": 0.0,
            "method": "",
            "at": 0.0,
            "index_size": 0,
            "learned": False,
            "reason": "",
        }

        # -- 预览租约 --
        self._lease_lock = threading.Lock()
        self._lease_expiry = 0.0
        self._preview_jpeg: Optional[bytes] = None
        self._preview_at = 0.0
        self._preview_seq = -1

        # -- 小地图预览（Phase 7）：按需编码，同一帧只编一次 --
        self._mm_lock = threading.Lock()
        self._mm_seq = -1
        self._mm_jpeg: Optional[bytes] = None

        # -- 静态拓扑缓存（地图装载后不变；键含节点/边规模，重载即失效）--
        self._topology_cache: Optional[Tuple[Tuple[int, int, int], Dict[str, Any]]] = None

        # -- 最近一次朝向推断（供 /api/topology/live 只读复用，避免重叠推进）--
        self._facing_now = 0

        # -- 执行器 --
        self._cmd_queue: Deque[List[Any]] = deque(maxlen=8)
        self._cmd_lock = threading.Lock()
        self._cmds_executed = 0
        self._last_cmd_error = ""

        # -- 统计 --
        self._main_ticks = 0
        self._capture_ticks = 0
        self._no_frame_ticks = 0
        self._last_dir_cmd = 0
        self._timer_raised = False

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        with self._lock:
            self._logs.append(line)
        if self._log_sink is not None:
            try:
                self._log_sink(line)
            except Exception:
                pass

    def logs(self, limit: int = 200) -> List[str]:
        with self._lock:
            items = list(self._logs)
        return items[-limit:]

    def _diag(self, component: str, message: str, level: str = "warn") -> None:
        entry = {"component": component, "level": level, "message": message}
        with self._lock:
            self.diagnostics.append(entry)
            # 高频诊断（定位过期提示每 tick 一次）必须限长，否则常驻运行会
            # 稳定吃内存，并把 /api/state 撑到不可用的体积。
            overflow = len(self.diagnostics) - self.DIAG_CAP
            if overflow > 0:
                del self.diagnostics[:overflow]
            if level == "error":
                self._errors.append(f"{component}: {message}")
        self.log(f"{level.upper()} [{component}] {message}")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> bool:
        """装配各子系统并启动线程。返回是否成功启动（子项降级不算失败）。"""
        if self._started:
            return True
        self._stop_event.clear()
        self._resume_event.set()
        self._started_at = self._clock()
        self._raise_timer_resolution()

        ok_capture = self._setup_capture()
        self._setup_physics()
        # OCR 必须在标题识别之前装配：MapTitleReader 的 ocr_callable 依赖 worker。
        self._setup_ocr()
        self._setup_map_title()
        if not self.config.map_id and self.config.map_autodetect:
            # 只在没有 --map-id 时才自动识别；手动指定永远优先（兜底）。
            self._autodetect_map_startup()
        self._setup_map()
        self._setup_hid()
        self._setup_vision()
        self._setup_status_bar()
        self._setup_localization()
        self._setup_combat()
        self._setup_override()

        if not ok_capture:
            self._diag("capture", "帧源不可用，捕获线程未启动", "error")

        self._spawn("capture", self._capture_loop)
        if ok_capture:
            pass
        self._spawn("main", self._main_loop)
        self._spawn("actuator", self._actuator_loop)
        self._spawn("preview", self._preview_loop)
        if self._title_reader is not None:
            self._spawn("maptitle", self._map_title_loop)

        self._started = True
        self.log("引擎已启动")
        return ok_capture

    def stop(self, timeout: float = 3.0) -> None:
        """停止全部线程并释放所有按键（幂等）。"""
        if not self._started and not self._threads:
            self._safe_release_all()
            return
        self.log("引擎停止中…")
        if self._override_active:
            try:
                self.set_override(False)
            except Exception as exc:  # noqa: BLE001
                self._diag("override", f"停机前退出接管失败: {exc!r}")
        self._stop_event.set()
        self._resume_event.set()          # 唤醒睡眠中的线程
        # 先关接管服务，否则 accept 线程会卡在 accept 上直到超时才退出
        self._shutdown_override_server()
        for name, th in list(self._threads.items()):
            if th is not None and th.is_alive():
                th.join(timeout=timeout)
        self._threads.clear()
        self._safe_release_all()
        self._close_resources()
        self._restore_timer_resolution()
        self._started = False
        self._stopped_at = self._clock()
        self.log("引擎已停止")

    def run_forever(self, poll_s: float = 0.5) -> None:
        """阻塞运行直到 ``stop()`` 被调用（供 CLI 使用）。"""
        while not self._stop_event.is_set():
            time.sleep(poll_s)

    def _spawn(self, name: str, target: Callable[[], None]) -> None:
        th = threading.Thread(target=self._guarded(name, target), name=f"rt-{name}", daemon=True)
        self._threads[name] = th
        th.start()

    def _guarded(self, name: str, target: Callable[[], None]) -> Callable[[], None]:
        def _run() -> None:
            try:
                target()
            except Exception as exc:  # 线程不得静默死亡
                self._diag(name, f"线程异常终止: {exc!r}", "error")

        return _run

    def _safe_release_all(self) -> None:
        if self._hid is not None:
            try:
                self._hid.release_all(bypass_override=True)
            except Exception:
                pass

    def _shutdown_override_server(self) -> None:
        """关闭接管服务（幂等）：释放键鼠、恢复 mouse_mode、停 accept 线程。"""
        server = self._override_server
        if server is None:
            self._override_bound_port = 0
            return
        try:
            server.shutdown()
        except Exception as exc:  # noqa: BLE001
            self._diag("override", f"接管服务关闭异常: {exc!r}")
        self._override_server = None
        self._override_bound_port = 0

    def _close_resources(self) -> None:
        # 接管服务最先收尾：它还要通过 hid 释放按键、恢复 mouse_mode。
        self._shutdown_override_server()
        if self._grabber is not None:
            try:
                self._grabber.close()
            except Exception:
                pass
            self._grabber = None
        if self._pipeline is not None and not self._pipeline_injected:
            try:
                self._pipeline.close()
            except Exception:
                pass
            self._pipeline = None
        if self._ocr is not None and not self._ocr_injected:
            try:
                self._ocr.close()
            except Exception:
                pass
            self._ocr = None
        if self._hid is not None and not self._hid_injected:
            try:
                self._hid.close()
            except Exception:
                pass
            self._hid = None

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------
    def _setup_capture(self) -> bool:
        if self._frame_source is None:
            if self.config.capture_is_window:
                # 注意：这里不能直接 return，否则会跳过下面的抓帧器构造，
                # 结果是「帧源已绑定但 _grabber 仍是 None」，采集线程空转。
                if not self._setup_window_capture():
                    return False
            else:
                try:
                    self._frame_source = ShmFrameSource(self.config.shm_name)
                except Exception as exc:
                    self._diag("capture", f"SHM {self.config.shm_name} attach 失败: {exc!r}", "error")
                    return False
        try:
            self._grabber = KvmFrameGrabber(
                self._frame_source,
                width=int(self.config.work_width),
                height=int(self.config.work_height),
            )
        except Exception as exc:
            self._diag("capture", f"抓帧器构造失败: {exc!r}", "error")
            return False
        return True

    def _setup_window_capture(self) -> bool:
        """单机窗口直采：按标题关键词绑窗口，客户区缩放到目标工作网格。"""
        try:
            from kvm.window_capture import WindowFrameSource
        except Exception as exc:
            self._diag("capture", f"窗口直采模块不可用: {exc!r}", "error")
            return False
        w, h = self.config.window_size()
        self.config.work_width, self.config.work_height = int(w), int(h)
        try:
            self._window_source = WindowFrameSource(
                width=int(w),
                height=int(h),
                title_keywords=self.config.window_title_keywords,
                hwnd=self.config.window_hwnd,
                scale_mode=str(self.config.window_scale_mode),
                grabber=str(self.config.window_grabber),
                client_only=bool(self.config.window_client_only),
                dpi_aware=bool(self.config.window_dpi_aware),
                focus_on_start=bool(self.config.window_focus_on_start),
            )
        except Exception as exc:
            self._diag(
                "capture",
                f"窗口直采失败: {exc!r}（关键词 {list(self.config.window_title_keywords)}）",
                "error",
            )
            return False
        self._frame_source = self._window_source
        info = self._window_source.window_info
        if info is not None:
            self.log(
                f"窗口直采: hwnd=0x{int(info.hwnd):X} {info.title!r} "
                f"客户区 {info.client_w}x{info.client_h} -> 工作网格 {w}x{h} "
                f"(grabber={self._window_source.grabber_name})"
            )
            if info.minimized:
                self._diag("capture", "目标窗口已最小化，抓不到有效画面", "warn")
            if not bool(info.foreground):
                self._diag(
                    "capture",
                    "目标窗口不在前台：gdi/dxcam/桌面复制 会抓到被遮挡画面，"
                    "建议前置窗口或改用 grabber=wgc",
                    "warn",
                )
        return True

    def _setup_physics(self) -> None:
        try:
            self._physics = PhysicsProfile.from_json(self.config.physics_path)
        except Exception as exc:
            self._diag("physics", f"物理档位加载失败，使用默认值: {exc!r}")
            self._physics = PhysicsProfile()

    def _setup_map(self) -> None:
        if not self.config.map_id:
            self._diag(
                "map",
                "未指定/未识别地图，导航与战斗不可用（用 --map-id 手动指定，"
                "或补全标题索引后开 --map-autodetect）",
            )
            return
        try:
            loader = MapLoader(self.config.map_root, feet_offset=float(self._physics.feet_offset))
            self._map = loader.load_map(int(self.config.map_id))
        except Exception as exc:
            self._diag("map", f"地图 {self.config.map_id} 加载失败: {exc!r}", "error")
            return
        self.log(
            f"地图 {self._map.map_id}: 平台 {len(self._map.footholds)} / "
            f"绳索 {len(self._map.ladder_ropes)} / 传送门 {len(self._map.portals)} / "
            f"刷怪点 {len(self._map.mobs)}"
        )
        try:
            self._graph = build_platform_graph(self._map, self._physics)
            self.log(f"平台图: 节点 {len(self._graph.nodes)}，平台 {len(self._graph.platform_ids)}")
        except Exception as exc:
            self._diag("graph", f"平台图构建失败: {exc!r}", "error")

    # ------------------------------------------------------------------
    # 地图标题识别（Phase 2 MapTitleReader 装配）
    # ------------------------------------------------------------------
    def _setup_map_title(self) -> None:
        """装配 ``MapTitleReader``：标题索引 + ROI 裁剪 + 隔离 OCR 适配器。

        候选来自 ``map_title_index.json``（首次缺失时扫描地图 JSON 生成并
        缓存）；索引里没有标题的地图不会被猜出来 —— 此时网页端显示 OCR 原文
        并给出「索引未覆盖」的原因，另有学习模式在 ``--map-id`` 运行时补齐。
        """
        if not self.config.map_title_enabled:
            self._diag("map_title", "标题识别已禁用（navigation.map_title_enabled=false）")
            return
        if self._ocr is None:
            self._diag(
                "map_title",
                "OCR 未启用（--ocr），跳过地图标题识别；--map-id 手动指定仍可用",
            )
            return
        index_path = Path(self.config.map_title_index)
        try:
            titles = load_title_index(index_path)
        except Exception:
            titles = {}
        generated = False
        if not titles:
            try:
                titles = index_titles_from_maps(self.config.map_root)
            except Exception as exc:
                self._diag("map_title", f"标题索引扫描失败: {exc!r}")
                titles = {}
            if titles:
                generated = save_title_index(index_path, titles)
        self._title_titles = dict(titles)
        if titles:
            self.log(
                f"标题索引: {len(titles)} 张地图"
                + ("（已生成缓存）" if generated else "")
            )
        else:
            self._diag(
                "map_title",
                "标题索引为空：地图 JSON 不含 name/mapName 字段，仅显示 OCR 原文"
                "（--map-id 运行时可用学习模式补齐）",
            )
        try:
            self._title_reader = MapTitleReader(
                candidates_from_titles(titles),
                roi=tuple(self.config.map_title_roi),
                threshold=float(self.config.map_title_threshold),
                crop_fn=self._title_crop,
                ocr_callable=self._title_ocr,
            )
        except Exception as exc:
            self._title_reader = None
            self._diag("map_title", f"标题识别器构造失败: {exc!r}", "error")
            return
        with self._title_lock:
            self._title_status["index_size"] = len(titles)
            self._title_status["reason"] = "" if titles else "标题索引为空"

    def _title_crop(self, frame: Any, rect: Sequence[int]) -> Any:
        """按像素矩形裁剪标题 ROI；帧不是 ndarray（numpy 缺失）时返回 None。"""
        try:
            x, y, w, h = (int(v) for v in rect)
            if getattr(frame, "size", 0) == 0:
                return None
            return frame[y:y + h, x:x + w]
        except Exception:
            return None

    def _title_ocr(self, image: Any, *, timeout_s: float = 1.0) -> Sequence[Any]:
        """同步 OCR 适配器：向隔离 worker 提交一帧并等结果（仅标题线程调用）。

        与状态栏读数共用同一个 worker，必须持 ``_ocr_lock``：worker 是
        latest-wins，两个调用方并存会让彼此的结果在 ``poll`` 时被丢弃。
        超时/连线失败返回空序列，不抛异常、不阻塞主循环。
        """
        worker = self._ocr
        if worker is None or image is None:
            return ()
        if not self._ocr_lock.acquire(timeout=float(timeout_s)):
            return ()
        try:
            request_id = worker.submit(image)
            if request_id is None:
                return ()
            deadline = time.monotonic() + float(timeout_s)
            while time.monotonic() < deadline:
                if self._stop_event.is_set() or self._override_active:
                    return ()
                result = worker.poll()
                if result is not None and int(
                    getattr(result, "request_id", -1)
                ) == int(request_id):
                    return tuple(getattr(result, "lines", ()) or ())
                time.sleep(0.01)
            return ()
        except Exception:
            return ()
        finally:
            self._ocr_lock.release()

    def _decode_work_frame(self, raw: Optional[bytes]) -> Any:
        """把抓帧器返回的连续 BGR 字节还原成 ndarray（工作网格尺寸）。"""
        if not raw:
            return None
        try:
            import numpy as np

            w = int(self.config.work_width)
            h = int(self.config.work_height)
            return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
        except Exception:
            return None

    def _autodetect_map_startup(self) -> bool:
        """启动时用标题 OCR 自动判定地图；成功则写回 ``config.map_id``。

        仅在未提供 ``--map-id`` 且允许自动识别时调用，最多占用
        ``map_title_max_seconds`` 秒；失败只记诊断，不阻断启动（此时仍可
        做采集/定位/单键测试，只是没有导航与战斗）。
        """
        if self._title_reader is None:
            self._diag(
                "map_title",
                "未指定 --map-id 且标题识别不可用：以「无地图」模式启动",
            )
            return False
        if self._grabber is None:
            return False
        deadline = time.monotonic() + max(0.5, float(self.config.map_title_max_seconds))
        self.log(
            f"未指定 --map-id，尝试标题自动识别（最多 "
            f"{float(self.config.map_title_max_seconds):.0f}s）…"
        )
        attempts = 0
        empty_streak = 0
        while time.monotonic() < deadline and not self._stop_event.is_set():
            frame = self._decode_work_frame(self._grabber.read_raw())
            if frame is None:
                time.sleep(0.02)
                continue
            attempts += 1
            try:
                match = self._title_reader.identify(
                    frame, (int(self.config.work_width), int(self.config.work_height))
                )
            except Exception:
                match = None
            if match is not None:
                self.config.map_id = int(match.map_id)
                self._record_title(match)
                self.log(
                    f"标题识别命中: {match.raw_title!r} -> 地图 {match.map_id} "
                    f"(score={match.score:.2f})"
                )
                return True
            signature = str(getattr(self._title_reader, "last_signature", "") or "")
            empty_streak = empty_streak + 1 if not signature else 0
            if empty_streak >= 10:
                # 标题区连续无文字：多半是游戏没显示地图名/裁错了区，
                # 继续狂刷 OCR 只会拖慢启动并挤占状态栏读数。
                break
            # 限速：OCR 一次约 30~200ms，这里留出空档避免把 worker 打满。
            time.sleep(0.12)
        self._diag(
            "map_title",
            f"自动识别失败（{attempts} 次尝试）：请用 --map-id 指定，"
            "或在 --map-id 运行时由学习模式补齐标题索引",
        )
        return False

    def _map_title_loop(self) -> None:
        """低频标题识别线程：只更新展示状态，绝不改动已加载的地图。"""
        interval = 1.0 / max(0.05, float(self.config.map_title_hz))
        while not self._stop_event.is_set():
            if self._resume_event.is_set() and not self._override_active:
                reader = self._title_reader
                frame = self._frame_view()
                if reader is not None and frame is not None and getattr(frame, "size", 0):
                    match = None
                    try:
                        match = reader.identify(frame, (int(self._frame_w), int(self._frame_h)))
                    except Exception as exc:  # noqa: BLE001 - 识别失败不得杀线程
                        self._diag("map_title", f"标题识别异常: {exc!r}")
                    self._record_title(match)
                    self._learn_title(reader, match)
            if self._stop_event.wait(interval):
                break

    def _record_title(self, match: Any) -> None:
        """记录标题识别结果（供 ``state()`` 与网页端「当前地图识别」）。"""
        reader = self._title_reader
        raw = ""
        if reader is not None:
            raw = str(getattr(reader, "last_signature", "") or "").replace("|", " ").strip()
        with self._title_lock:
            self._title_status["raw_title"] = raw
            self._title_status["attempts"] = int(self._title_status.get("attempts") or 0) + 1
            if match is not None:
                self._title_status.update(
                    matched_id=int(getattr(match, "map_id", 0) or 0),
                    matched_name=str(getattr(match, "canonical", "") or ""),
                    score=round(float(getattr(match, "score", 0.0) or 0.0), 3),
                    method=str(getattr(match, "method", "") or ""),
                    at=float(self._clock()),
                    reason="",
                )
            elif raw:
                self._title_status.update(
                    matched_id=0, matched_name="", score=0.0, method="",
                    at=float(self._clock()),
                    reason="标题未命中索引（可用 --map-id 运行以学习）",
                )

    def _learn_title(self, reader: Any, match: Any) -> None:
        """学习模式：``--map-id`` 已指定且标题稳定出现两次时，写入索引。

        只在该标题没有匹配到任何地图（或匹配到了别的地图）时登记，避免把
        同一张地图的同名别名反复写回；写盘失败只记诊断。
        """
        if not self.config.map_title_learn or not self.config.map_id:
            return
        with self._title_lock:
            raw = str(self._title_status.get("raw_title", "") or "").strip()
            pending = self._title_status.get("_pending")
        if len(raw) < 2:
            self._title_status.pop("_pending", None)
            return
        if match is not None and int(getattr(match, "map_id", 0)) == int(self.config.map_id):
            self._title_status.pop("_pending", None)
            return
        if isinstance(pending, tuple) and pending[0] == raw:
            count = int(pending[1]) + 1
        else:
            count = 1
        self._title_status["_pending"] = (raw, count)
        if count < 2:
            return
        titles = dict(self._title_titles)
        names = list(titles.get(int(self.config.map_id), []))
        if raw in names:
            return
        names.append(raw)
        titles[int(self.config.map_id)] = names
        self._title_titles = titles
        saved = save_title_index(Path(self.config.map_title_index), titles)
        try:
            # 用更新后的候选表重建识别器：下一轮即可直接命中。
            self._title_reader = MapTitleReader(
                candidates_from_titles(titles),
                roi=tuple(self.config.map_title_roi),
                threshold=float(self.config.map_title_threshold),
                crop_fn=self._title_crop,
                ocr_callable=self._title_ocr,
            )
        except Exception as exc:
            self._diag("map_title", f"标题索引重建失败: {exc!r}")
            return
        with self._title_lock:
            self._title_status["index_size"] = len(titles)
            self._title_status["learned"] = True
            self._title_status.pop("_pending", None)
        self.log(
            f"标题学习: {raw!r} -> 地图 {int(self.config.map_id)}"
            + ("（已写入索引）" if saved else "（索引写盘失败，仅本次生效）")
        )

    def _title_status_dict(self, now: float) -> Dict[str, Any]:
        with self._title_lock:
            data = {
                k: v for k, v in self._title_status.items() if not k.startswith("_")
            }
        at = float(data.get("at") or 0.0)
        matched = int(data.get("matched_id") or 0)
        return {
            "enabled": self.config.map_title_enabled,
            "available": self._title_reader is not None,
            "raw_title": data.get("raw_title", ""),
            "matched_id": matched,
            "matched_name": data.get("matched_name", ""),
            "score": float(data.get("score") or 0.0),
            "method": data.get("method", ""),
            "age_ms": round((now - at) * 1000, 1) if at else None,
            "consistent": (matched == int(self._map.map_id)) if (matched and self._map) else None,
            "index_size": int(data.get("index_size") or 0),
            "learned": bool(data.get("learned")),
            "attempts": int(data.get("attempts") or 0),
            "reason": data.get("reason", ""),
        }


    def _setup_hid(self) -> None:
        if self._hid is None:
            backend = str(self.config.hid_backend or "tcp").strip().lower()
            if backend == "local":
                self._setup_local_input()
            else:
                try:
                    self._hid = HidClient(
                        backend="tcp",
                        host=str(self.config.hid_host),
                        port=int(self.config.hid_port),
                        auth_token=self.config.hid_token,
                    )
                except Exception as exc:
                    self._diag("hid", f"HID 客户端构造失败: {exc!r}", "error")
                    return
                if not self._hid.connect():
                    self._diag(
                        "hid",
                        f"连接网关 {self.config.hid_host}:{self.config.hid_port} 失败，"
                        "按键将不会真正下发",
                        "error",
                    )
                else:
                    self.log(
                        f"HID 已连接 {self.config.hid_host}:{self.config.hid_port} (tcp)"
                    )
        try:
            self._actions = CharacterActions(self._hid)
        except Exception as exc:
            self._diag("hid", f"CharacterActions 构造失败: {exc!r}", "error")

    def _setup_local_input(self) -> None:
        """单机键鼠：默认打到窗口直采绑定的那个窗口，且要求它在前台。"""
        try:
            from kvm.local_input import LocalInputBackend
        except Exception as exc:
            self._diag("hid", f"本地键鼠模块不可用: {exc!r}", "error")
            return
        target = 0
        if bool(self.config.hid_local_target_window) and self._window_source is not None:
            info = getattr(self._window_source, "window_info", None)
            if info is not None:
                target = int(info.hwnd)
        try:
            local = LocalInputBackend(
                driver=str(self.config.hid_local_driver),
                target_hwnd=int(target) or None,
                require_foreground=bool(self.config.hid_local_require_foreground),
                key_map=self.config.hid_key_map,
            )
        except Exception as exc:
            self._diag("hid", f"本地键鼠后端构造失败: {exc!r}", "error")
            return
        self._local_input = local
        try:
            self._hid = HidClient(backend="local", sender_fn=local.send)
        except Exception as exc:
            self._diag("hid", f"HID 客户端构造失败: {exc!r}", "error")
            return
        if not self._hid.connect():
            self._diag("hid", "本地键鼠后端 connect 失败", "error")
            return
        if not local.available():
            self._diag(
                "hid",
                f"本地键鼠驱动不可用：{local.describe()}；按键不会真正下发",
                "error",
            )
            return
        self.log(f"本地键鼠就绪: {local.describe()}")
        if local.require_foreground and target and not local.target_is_foreground():
            self._diag(
                "hid",
                "目标窗口不在前台：本地注入会被丢弃（避免打进其它窗口）",
                "warn",
            )

    def _weights_path(self) -> Path:
        """YOLO 权重绝对路径（相对路径按工程根解析）。"""
        raw = str(self.config.weights_path or "").strip()
        if not raw:
            return _PROJECT_ROOT / "models" / "monster_yolo.onnx"
        p = Path(raw)
        return p if p.is_absolute() else (_PROJECT_ROOT / p)

    def _setup_vision(self) -> None:
        if not self.config.vision_enabled:
            self._diag("vision", "视觉已禁用（--no-vision / 只读体检 --readonly）")
            return
        if self._pipeline is None:
            weights = self._weights_path()
            if not weights.is_file() and self.config.allow_missing_weights:
                # 无权重是「只读体检」的常规状态：显式跳过推理，比让检测器在
                # 内部回退到 stderr 噪点更可读，也更快（不加载 onnxruntime）。
                self._diag(
                    "vision",
                    f"权重缺失（{weights.name}），跳过 YOLO 推理；"
                    "采集/地图识别/小地图定位/网页单键测试不受影响",
                )
                return
        if self._pipeline is None:
            try:
                bot_cfg = self._load_bot_config()
                vision_cfg = (bot_cfg.get("vision") or {}) if bot_cfg else {}
                det = DetectorConfig.from_dict(vision_cfg)
                pipe_cfg = _dataclass_from_dict(
                    PipelineConfig, vision_cfg.get("pipeline") or {}
                )
                from vision.cv_interframe_tracker import InterframeTracker
                from vision.yolo_detector import YoloDetector

                detector = YoloDetector(det)
                detector._build_session()
                if not _detector_ready(detector):
                    self._diag(
                        "vision",
                        f"检测器未就绪（{'; '.join(getattr(detector, 'fallback_notes', []) or []) or '无可用后端'}），"
                        "视觉降级为关闭，战斗将无目标",
                    )
                    return
                self._pipeline = HybridPipeline(detector, InterframeTracker(), pipe_cfg)
                self.log(f"视觉管线就绪: backend={getattr(detector, 'backend', '?')}")
            except Exception as exc:
                self._diag("vision", f"视觉管线装配失败，战斗将无目标: {exc!r}")
                return
        if self.config.facing_enabled:
            try:
                bot_cfg = self._load_bot_config()
                fcfg = ((bot_cfg.get("vision") or {}).get("facing") or {}) if bot_cfg else {}
                self._facing = FacingDetector(_dataclass_from_dict(FacingConfig, fcfg))
            except Exception as exc:
                self._diag("facing", f"朝向检测器装配失败: {exc!r}")

    def _setup_status_bar(self) -> None:
        try:
            bot_cfg = self._load_bot_config()
            sb_cfg = StatusBarConfig.from_dict((bot_cfg.get("status_bar") or {}) if bot_cfg else None)
            self._status_bar = StatusBarReader(sb_cfg)
        except Exception as exc:
            self._diag("status_bar", f"状态栏读取器装配失败: {exc!r}")

    def _setup_ocr(self) -> None:
        if not self.config.ocr_enabled or self._ocr is not None:
            return
        try:
            from map_data.ocr_worker import IsolatedOcrWorker

            self._ocr = IsolatedOcrWorker()
            if not self._ocr.available:
                self._diag("ocr", "OCR worker 不可用，HP/MP/EXP 仅保留百分比")
                self._ocr = None
            else:
                self.log("OCR worker 已启动")
        except Exception as exc:
            self._diag("ocr", f"OCR worker 启动失败: {exc!r}")

    def _setup_localization(self) -> None:
        if self._loc is not None:
            return
        if not self.config.localization_enabled:
            self._loc = NullLocalization()
            return
        if self._map is None or self._physics is None:
            self._loc = NullLocalization()
            self._diag("localization", "缺少地图数据，定位不可用", "error")
            return
        try:
            self._loc = MinimapLocalization(
                self._map,
                self._physics,
                self.config.minimap_roi,
                canvas_source=self.config.canvas_source,
                work_size=(int(self.config.work_width), int(self.config.work_height)),
                clock=self._clock,
                log=self.log,
            )
            if not getattr(self._loc, "available", False):
                self._diag(
                    "localization",
                    getattr(self._loc, "status", None).reason
                    if getattr(self._loc, "status", None)
                    else "定位不可用",
                    "error",
                )
        except Exception as exc:
            self._loc = NullLocalization()
            self._diag("localization", f"定位器构造失败: {exc!r}", "error")

    def _setup_combat(self) -> None:
        if self._graph is None or self._actions is None or self._physics is None:
            return
        try:
            bot_cfg = self._load_bot_config()
            ccfg = CombatConfig.from_dict((bot_cfg.get("combat") or {}) if bot_cfg else None)
            scfg = (bot_cfg.get("combat") or {}).get("skills") if bot_cfg else None
            self._skills = SkillBook.from_dict(scfg)
            spawn = {m.foothold_id for m in (self._map.mobs if self._map else []) if m.foothold_id}
            self._combat = CombatEngine(
                self._actions,
                self._graph,
                self._skills,
                self._physics,
                ccfg,
                spawn_foothold_ids=spawn,
            )
            self._combat.set_auto_combat(bool(self.config.autostart_combat))
            self.log(
                f"战斗引擎就绪: 巡逻平台 {len(self._combat.waypoints)} 个，"
                f"自动战斗={'开' if self.config.autostart_combat else '关'}"
            )
        except Exception as exc:
            self._diag("combat", f"战斗引擎装配失败: {exc!r}", "error")

    def _setup_override(self) -> None:
        """装配小游戏高优接管服务（Phase 6-2）。

        服务只绑 loopback；绑定失败（端口被占/被防火墙拦）记录 WARN 后
        继续运行——接管是增强功能，不能阻断主流程。``bot_pause_callback``
        把 TCP 侧的 start/end 转成引擎级暂停/恢复，这是两条链路的唯一接点。
        """
        if self._override_server is not None:
            if not getattr(self._override_server, "listening", False):
                try:
                    self._override_server.start()
                except Exception as exc:
                    self._diag("override", f"注入的接管服务启动失败: {exc!r}")
                    return
            self._override_bound_port = int(
                getattr(self._override_server, "bound_port", 0) or 0
            )
            self._spawn("override", self._override_server.serve_forever)
            self.log(f"接管服务就绪（注入） 127.0.0.1:{self._override_bound_port}")
            return

        if not self.config.override_enabled:
            self.log("接管服务已禁用（override_server.enabled=false）")
            return
        if self._hid is None:
            self._diag("override", "无 HID 客户端，接管服务不可用")
            return

        host = str(self.config.override_host or DEFAULT_OVERRIDE_HOST)
        try:
            port = int(self.config.override_port)
        except (TypeError, ValueError):
            port = DEFAULT_OVERRIDE_PORT
        interval = max(0.02, min(0.05, float(self.config.override_watchdog_ms) / 1000.0))
        try:
            server = KvmOverrideServer(
                self._hid,
                host=host,
                port=port,
                mouse_sink=self._override_mouse_sink,
                bot_pause_callback=self._on_override_change,
                clock=self._clock,
                watchdog_interval_s=interval,
            )
            server.start()
        except Exception as exc:
            self._diag("override", f"接管服务启动失败 {host}:{port}: {exc!r}")
            return
        self._override_server = server
        self._override_bound_port = int(server.bound_port or port)
        # start() 只 bind/listen，accept 必须另有线程；否则端口可连但永远无回包。
        self._spawn("override", server.serve_forever)
        self.log(f"接管服务监听 127.0.0.1:{self._override_bound_port}")

    def _on_override_change(self, active: bool) -> None:
        """接管服务回调：把 TCP 侧的 start/end 同步成引擎级暂停/恢复。"""
        active = bool(active)
        game_type = ""
        phase = ""
        if self._override_server is not None:
            game_type = str(getattr(self._override_server, "override_game_type", "") or "")
            phase = str(getattr(self._override_server, "override_phase", "") or "")
        try:
            self.set_override(active, game_type=game_type, phase=phase)
        except Exception as exc:  # noqa: BLE001 - 回调不得把异常抛回服务线程
            self._diag("override", f"接管状态同步失败: {exc!r}")

    def _load_bot_config(self) -> Dict[str, Any]:
        cached = getattr(self, "_bot_cfg_cache", None)
        if cached is not None:
            return cached
        path = Path("config/bot_config.json")
        data: Dict[str, Any] = {}
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception as exc:
                self._diag("config", f"bot_config.json 解析失败: {exc!r}")
        self._bot_cfg_cache = data
        return data

    # ------------------------------------------------------------------
    # 线程：捕获 + 定位（60Hz）
    # ------------------------------------------------------------------
    def _capture_loop(self) -> None:
        period = 1.0 / max(1.0, float(self.config.capture_hz))
        while not self._stop_event.is_set():
            if not self._resume_event.is_set():
                self._resume_event.wait(0.05)
                continue
            t0 = self._clock()
            payload = None
            if self._grabber is not None:
                try:
                    payload = self._grabber.read_raw()
                except Exception as exc:
                    self._diag("capture", f"read_raw 异常: {exc!r}", "error")
                    payload = None
            if payload is None:
                self._no_frame_ticks += 1
                self._stop_event.wait(min(period, 0.02))
                continue

            with self._frame_lock:
                self._frame_bgr = payload
                self._frame_w = int(self._grabber.width)
                self._frame_h = int(self._grabber.height)
                self._frame_seq += 1
                self._frame_at = self._clock()
                self._frame_index += 1
                seq = self._frame_seq
            self._capture_ticks += 1

            # 60Hz 定位（不阻塞主循环）
            if self._loc is not None and getattr(self._loc, "available", True):
                view = self._frame_view(seq)
                if view is not None:
                    try:
                        hint = self._rope_hint()
                        pos = self._loc.update(
                            view,
                            dir_cmd=int(self._last_dir_cmd),
                            ladder_id=hint[0],
                            rope_x=hint[1],
                            exec_climb=hint[2],
                            timestamp=self._clock(),
                        )
                        if pos is not None:
                            with self._lock:
                                self._position = pos
                    except Exception as exc:
                        self._diag("localization", f"定位异常: {exc!r}")
            self._sleep_until(t0 + period)

    def _frame_view(self, seq: Optional[int] = None) -> Any:
        """把最新 BGR 字节转成 ndarray；numpy 缺失时返回轻量 shim。"""
        with self._frame_lock:
            data = self._frame_bgr
            w, h = self._frame_w, self._frame_h
        if data is None:
            return None
        try:
            import numpy as np

            return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        except Exception:
            return _FrameShim(data, w, h)

    def _rope_hint(self) -> Tuple[Optional[int], Optional[float], bool]:
        """从导航器当前步推断绳索锚定信息（拿不到则返回全空）。"""
        combat = self._combat
        if combat is None:
            return (None, None, False)
        try:
            active = getattr(combat.navigator, "_active", None)
            if active is None:
                return (None, None, False)
            step = active.step
            kind = str(getattr(step, "kind", "")).upper()
            if "CLIMB" not in kind:
                return (None, None, False)
            node = self.graph_node(getattr(step, "to_node", None))
            if node is None or not node.is_rope:
                return (None, None, False)
            return (int(node.ref_id), float(node.lo), True)
        except Exception:
            return (None, None, False)

    def graph_node(self, node_id: Optional[str]) -> Any:
        if self._graph is None or not node_id:
            return None
        return self._graph.nodes.get(str(node_id))

    def _sleep_until(self, deadline: float) -> None:
        """按绝对时间点睡眠（配合已提升的 Windows 定时器精度）。"""
        remaining = deadline - self._clock()
        if remaining > 0:
            self._stop_event.wait(remaining)

    def _raise_timer_resolution(self) -> None:
        """把 Windows 定时器精度提升到 1ms。

        默认粒度约 15.6ms 且 ``wait(15ms)`` 会被向上取整，导致 60Hz 捕获
        循环实测只跑到 ~37Hz。这是平台层问题，非算法问题，故在启动时统一
        提升并在 ``stop()`` 还原。
        """
        if self._timer_raised:
            return
        try:
            import ctypes
            import sys

            if sys.platform == "win32":
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._timer_raised = True
                self.log("已提升系统定时器精度到 1ms")
        except Exception as exc:
            self._diag("runtime", f"定时器精度提升失败（帧率可能不足 60Hz）: {exc!r}")

    def _restore_timer_resolution(self) -> None:
        if not self._timer_raised:
            return
        try:
            import ctypes

            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass
        self._timer_raised = False

    # ------------------------------------------------------------------
    # 线程：主循环（30Hz 视觉 / 状态栏 / 战斗）
    # ------------------------------------------------------------------
    def _main_loop(self) -> None:
        period = 1.0 / max(1.0, float(self.config.main_hz))
        while not self._stop_event.is_set():
            if not self._resume_event.is_set():
                self._resume_event.wait(0.05)
                continue
            t0 = self._clock()
            view = self._frame_view()
            if view is not None:
                self._main_ticks += 1
                self._tick_vision(view, t0)
                self._tick_status(view, t0)
                self._tick_combat(t0)
                self._tick_ocr(view, t0)
            self._sleep_until(t0 + period)

    def _tick_vision(self, view: Any, t0: float) -> None:
        if self._pipeline is None:
            return
        try:
            self._vision_result = self._pipeline.step(view, now=t0)
        except Exception as exc:
            self._diag("vision", f"管线 step 异常: {exc!r}")

    def _tick_status(self, view: Any, t0: float) -> None:
        if self._status_bar is None:
            return
        try:
            self._status_reading = self._status_bar.poll(view, now=t0)
        except Exception as exc:
            self._diag("status_bar", f"状态栏采样异常: {exc!r}")

    def _tick_combat(self, t0: float) -> None:
        if self._combat is None:
            return
        pos = self._position
        if pos is None:
            # 定位尚未就绪：**不能**用占位坐标喂导航，否则路径会从 (0,0)
            # 规划出来且因目标未变而永不重规划（实测会永久卡在 ALIGN）。
            return
        age = self._clock() - pos.at
        if age > 1.0:
            # 位置过期：只做状态机空转，不产出新移动指令，避免按旧坐标乱走
            try:
                self._combat.tick(CombatObservation(wx=float(pos.wx), feet_y=float(pos.wy)), now=t0)
            except Exception:
                pass
            self._diag("localization", f"定位已 {age:.2f}s 未更新，暂停导航决策")
            return
        mobs = self._combat_targets()
        reading = self._status_reading
        facing = int(self._facing_value(pos.vx))
        self._facing_now = facing
        obs = CombatObservation(
            wx=float(pos.wx),
            feet_y=float(pos.wy),
            vx=float(pos.vx),
            facing=facing,
            mobs=mobs,
            hp_ratio=float(getattr(reading, "hp_ratio", 1.0) or 1.0) if reading else 1.0,
            mp_ratio=float(getattr(reading, "mp_ratio", 1.0) or 1.0) if reading else 1.0,
        )
        try:
            intent = self._combat.tick(obs, now=t0)
            if intent.commands:
                self._enqueue(intent.commands)
        except Exception as exc:
            self._diag("combat", f"战斗 tick 异常: {exc!r}")

    def _combat_targets(self) -> List[CombatTarget]:
        """把视觉框（屏幕坐标）换算成世界坐标目标。

        换算假设：摄像机以角色为中心、``screen_world_scale`` 为「1 世界 px
        对应多少屏幕 px」。该系数与画面缩放强相关，**实机必须标定**，
        否则横向距离会被系统性放大或缩小（默认 1.0 对应 1:1 像素）。
        """
        res = self._vision_result
        pos = self._position
        if res is None or pos is None:
            return []
        scale = float(self.config.screen_world_scale) or 1.0
        cx = float(self.config.work_width) / 2.0
        cy = float(self.config.work_height) * float(self.config.player_screen_y_ratio)
        out: List[CombatTarget] = []
        for box in getattr(res, "tracks", ()) or ():
            label = str(getattr(box, "label", ""))
            if label not in ("mob", "dying"):
                continue
            x1 = float(getattr(box, "x1", 0.0))
            x2 = float(getattr(box, "x2", 0.0))
            y2 = float(getattr(box, "y2", 0.0))
            out.append(
                CombatTarget(
                    x=float(pos.wx) + ((x1 + x2) / 2.0 - cx) / scale,
                    y=float(pos.wy) + (y2 - cy) / scale,
                    label="mob" if label == "mob" else "dying",
                    score=float(getattr(box, "score", 0.0)),
                    track_id=int(getattr(box, "track_id", -1)),
                )
            )
        return out

    def _facing_value(self, vx: float) -> int:
        """把朝向估计归一化为战斗层约定的 -1/0/+1。"""
        if self._facing is None or self._vision_result is None:
            return 0
        player = getattr(self._vision_result, "player", None)
        pose = str(getattr(player, "label", "") or "") if player is not None else ""
        try:
            est = self._facing.update(self._clock(), pose_class=pose or None, vx=float(vx))
        except Exception:
            return 0
        facing = getattr(est, "facing", None)
        value = getattr(facing, "value", facing)
        return {"left": -1, "right": 1}.get(str(value), 0)

    def _tick_ocr(self, view: Any, t0: float) -> None:
        """解耦 OCR：按需提交 ROI 裁片 + 回灌精确 HP/MP/EXP。

        提交与回灌都走 ``IsolatedOcrWorker`` 的非阻塞接口，慢速推理不会
        落在 30Hz 主循环上；接管期间既不提交也不采纳结果。
        """
        if self._status_bar is None or self._ocr is None:
            return
        # 标题识别线程可能正持有同一个 worker（同步等结果）；此时跳过本 tick，
        # 否则 poll 会把对方在途的结果当陈旧消息丢掉。下一 tick（33ms 后）再来。
        if not self._ocr_lock.acquire(blocking=False):
            return
        try:
            self._tick_ocr_locked(view, t0)
        finally:
            self._ocr_lock.release()

    def _tick_ocr_locked(self, view: Any, t0: float) -> None:
        try:
            res = self._ocr.poll()
        except Exception as exc:  # noqa: BLE001 - OCR 故障不得打断主循环
            self._diag("ocr", f"OCR poll 异常: {exc!r}")
            res = None
        if res is not None:
            rid = int(getattr(res, "request_id", 0) or 0)
            if rid and rid <= self._ocr_block_before:
                # 接管前发出的请求：画面已切换，整条结果作废
                self._ocr_dropped += 1
            elif getattr(res, "ok", False):
                try:
                    texts = [ln.text for ln in (getattr(res, "lines", ()) or ())]
                    joined = " ".join(t for t in texts if t)
                    if joined:
                        self._status_bar.apply_ocr(
                            t0, hp_text=joined, mp_text=joined, exp_text=joined
                        )
                except Exception as exc:  # noqa: BLE001
                    self._diag("ocr", f"OCR 回灌异常: {exc!r}")

        if self._override_active:          # 接管期间零 OCR 提交
            return
        try:
            if not self._status_bar.needs_ocr(t0):
                return
        except Exception:  # noqa: BLE001
            return
        image = self._status_roi_image(view)
        if image is None:
            return
        try:
            request_id = self._ocr.submit(image)
        except Exception as exc:  # noqa: BLE001
            self._diag("ocr", f"OCR 提交异常: {exc!r}")
            return
        if request_id is None:
            return
        self._ocr_last_request_id = int(request_id)
        try:
            self._status_bar.mark_ocr_dispatched(t0)
        except Exception:  # noqa: BLE001
            pass

    def _status_roi_image(self, view: Any) -> Any:
        """裁出状态栏 ROI 作为 OCR 输入；无 numpy/ROI 非法时返回 None。"""
        if self._status_bar is None or view is None:
            return None
        try:
            import numpy as np
        except ImportError:
            return None
        height, width = int(self._frame_h), int(self._frame_w)
        if height <= 0 or width <= 0:
            return None
        try:
            rect = self._status_bar.config.roi.pixel_rect(width, height)
        except Exception:  # noqa: BLE001
            return None
        if rect is None:
            return None
        x, y, rw, rh = (int(v) for v in rect)
        if rw <= 0 or rh <= 0:
            return None
        try:
            crop = view[y:y + rh, x:x + rw]
            if getattr(crop, "size", 0) == 0:
                return None
            return np.ascontiguousarray(crop)
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # 线程：HID 执行器
    # ------------------------------------------------------------------
    def _enqueue(self, commands: Sequence[Any]) -> None:
        if not commands:
            return
        with self._cmd_lock:
            self._cmd_queue.append(list(commands))

    def _actuator_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._resume_event.is_set():
                self._resume_event.wait(0.05)
                continue
            batch = None
            with self._cmd_lock:
                if self._cmd_queue:
                    batch = self._cmd_queue.popleft()
            if not batch:
                self._stop_event.wait(0.004)
                continue
            if self._actions is None or self._actions.is_paused:
                continue
            for cmd in batch:
                if self._stop_event.is_set():
                    break
                try:
                    self._exec_one(cmd)
                    self._cmds_executed += 1
                except Exception as exc:
                    self._last_cmd_error = repr(exc)
                    self._diag("actuator", f"指令执行失败: {exc!r}")

    def _exec_one(self, cmd: Any) -> None:
        action = str(getattr(cmd, "action", "noop"))
        keys = tuple(getattr(cmd, "keys", ()) or ())
        hold = float(getattr(cmd, "hold_s", 0.0) or 0.0)
        if action == "noop" or not keys and action not in ("wait",):
            return
        for k in keys:
            if "right" in k:
                self._last_dir_cmd = 1
            elif "left" in k:
                self._last_dir_cmd = -1
        if action == "press":
            for k in keys:
                self._actions.press(k)
            if hold > 0:
                if not self._actions.wait(hold):
                    pass
            for k in keys:
                self._actions.release(k)
        elif action == "release":
            for k in keys:
                self._actions.release(k)
            self._last_dir_cmd = 0
        elif action == "tap":
            for k in keys:
                self._actions.tap(k, hold_ms=max(20, int(hold * 1000) or 40))
            self._last_dir_cmd = 0
        elif action == "combo":
            self._actions.combo(list(keys))
        elif action == "wait":
            self._actions.wait(hold)

    # ------------------------------------------------------------------
    # 线程：预览编码（仅租约期内）
    # ------------------------------------------------------------------
    def acquire_preview_lease(self) -> float:
        """获取/续约预览租约，返回到期时间戳（monotonic）。"""
        with self._lease_lock:
            self._lease_expiry = self._clock() + self.PREVIEW_LEASE_S
            return self._lease_expiry

    def release_preview_lease(self) -> None:
        with self._lease_lock:
            self._lease_expiry = 0.0
            self._preview_jpeg = None

    def _lease_valid(self) -> bool:
        with self._lease_lock:
            return self._lease_expiry > self._clock()

    def preview_jpeg(self) -> Optional[bytes]:
        with self._lease_lock:
            return self._preview_jpeg

    def preview_snapshot(self) -> Tuple[Optional[bytes], int, float]:
        """预览快照 ``(jpeg, seq, at)``：seq 供 HTTP 做「未变化 → 204」。"""
        with self._lease_lock:
            return self._preview_jpeg, int(self._preview_seq), float(self._preview_at)

    def frame_view(self) -> Any:
        """最新一帧的只读 BGR 视图（HTTP 线程用，不改任何运行态）。"""
        return self._frame_view()

    def minimap_jpeg(
        self, *, max_side: int = 480, quality: int = 70
    ) -> Optional[bytes]:
        """小地图裁片 JPEG（Phase 7 ``/api/minimap_frame``）。

        编码只发生在 HTTP 线程、只按请求发生（等价于租约语义），同一帧
        序号复用上次结果，因此没有观看者时为零开销。接管期间返回 ``None``，
        端点据此回 ``204 + X-Override-Active: 1``。任何编码失败同样返回
        ``None``：UI 的请求绝不能把异常抛进抓帧/主循环。
        """
        if self._override_active:
            return None
        with self._frame_lock:
            seq = self._frame_seq
            data = self._frame_bgr
        if data is None:
            return None
        with self._mm_lock:
            if seq == self._mm_seq and self._mm_jpeg is not None:
                return self._mm_jpeg
        view = self._frame_view()
        if view is None:
            return None
        try:
            import cv2

            crop = None
            loc = self._loc
            crop_fn = getattr(loc, "crop", None)
            if callable(crop_fn) and getattr(loc, "available", False):
                try:
                    crop = crop_fn(view)
                except Exception:
                    crop = None
            if crop is None:
                h, w = view.shape[:2]
                nx, ny, nw, nh = self.config.minimap_roi
                x0 = max(0, min(w - 1, int(round(float(nx) * w))))
                y0 = max(0, min(h - 1, int(round(float(ny) * h))))
                x1 = max(x0 + 1, min(w, int(round((float(nx) + float(nw)) * w))))
                y1 = max(y0 + 1, min(h, int(round((float(ny) + float(nh)) * h))))
                crop = view[y0:y1, x0:x1]
            if int(getattr(crop, "size", 0) or 0) <= 0:
                return None
            ch, cw = crop.shape[:2]
            longest = max(ch, cw)
            if max_side > 0 and longest > max_side:
                scale = float(max_side) / float(longest)
                crop = cv2.resize(
                    crop,
                    (max(1, int(cw * scale)), max(1, int(ch * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, buf = cv2.imencode(
                ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            )
            if not ok:
                return None
            jpeg = buf.tobytes()
        except Exception:  # noqa: BLE001 - 预览失败不得影响主流程
            with self._mm_lock:
                self._mm_seq = seq
                self._mm_jpeg = None
            return None
        with self._mm_lock:
            self._mm_seq = seq
            self._mm_jpeg = jpeg
        return jpeg

    def minimap_seq(self) -> int:
        """最近一次小地图编码对应的帧序号（供 HTTP 判「未变化 → 204」）。"""
        with self._mm_lock:
            return int(self._mm_seq)

    def _preview_loop(self) -> None:
        period = 1.0 / max(1.0, float(self.config.preview_hz))
        while not self._stop_event.is_set():
            if not self._resume_event.is_set() or not self._lease_valid():
                with self._lease_lock:
                    self._preview_jpeg = None
                self._stop_event.wait(0.05)
                continue
            t0 = self._clock()
            with self._frame_lock:
                seq = self._frame_seq
            if seq != self._preview_seq:
                view = self._frame_view()
                if view is not None:
                    try:
                        import cv2

                        ok, buf = cv2.imencode(
                            ".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
                        )
                        if ok:
                            with self._lease_lock:
                                self._preview_jpeg = buf.tobytes()
                                self._preview_at = t0
                            self._preview_seq = seq
                    except Exception as exc:
                        self._diag("preview", f"JPEG 编码失败: {exc!r}")
            self._sleep_until(t0 + period)

    # ------------------------------------------------------------------
    # 高优接管
    # ------------------------------------------------------------------
    def set_override(self, active: bool, *, game_type: str = "", phase: str = "") -> None:
        """进入/退出小游戏高优接管。

        进入时：暂停抓帧、取消预览租约、释放全部按键、各线程睡眠。
        退出时：恢复抓帧、唤醒线程、清理导航/战斗瞬态。
        """
        active = bool(active)
        with self._lock:
            if active == self._override_active:
                return
            self._override_active = active
            self._override_game_type = str(game_type or "")
            self._override_phase = str(phase or "")
            self._override_started_at = self._clock() if active else 0.0

        if active:
            self.log(f"进入高优接管 game_type={game_type} phase={phase}")
            self._resume_event.clear()
            # 小游戏期间画面/状态全变：拦掉进入前发出的 OCR 结果，避免用
            # 小游戏画面里的数字去污染 HP/MP/EXP 标定。
            self._ocr_block_before = self._ocr_last_request_id
            self._last_dir_cmd = 0
            if self._grabber is not None:
                try:
                    self._grabber.set_paused(True)
                    self._grabber.cancel()
                except Exception:
                    pass
            self.release_preview_lease()
            if self._hid is not None:
                try:
                    self._hid.set_override(True)
                except Exception:
                    pass
        else:
            self.log("退出高优接管，恢复运行")
            self._last_dir_cmd = 0
            if self._grabber is not None:
                try:
                    self._grabber.set_paused(False)
                    self._grabber.uncancel()
                except Exception:
                    pass
            if self._hid is not None:
                try:
                    self._hid.set_override(False)
                except Exception:
                    pass
            now = self._clock()
            if self._combat is not None:
                try:
                    self._combat.reset_transient_state_on_resume(now)
                except Exception:
                    pass
            with self._cmd_lock:
                self._cmd_queue.clear()
            self._resume_event.set()

    # ------------------------------------------------------------------
    # 控制指令
    # ------------------------------------------------------------------
    def override_status(self) -> Dict[str, Any]:
        """接管状态（``/api/state`` 与 ``/api/topology/live`` 共用）。"""
        server = self._override_server
        snap = None
        if server is not None:
            try:
                snap = server.snapshot()
            except Exception:  # noqa: BLE001
                snap = None
        return {
            "active": bool(self._override_active),
            "game_type": self._override_game_type,
            "phase": self._override_phase,
            "started_at": self._override_started_at,
            "enabled": server is not None,
            "host": str(self.config.override_host),
            "port": int(self._override_bound_port or 0),
            "session_seq": int(getattr(snap, "session_seq", 0) or 0) if snap else 0,
            "timeouts": int(getattr(snap, "timeouts", 0) or 0) if snap else 0,
            "moves_sent": int(getattr(snap, "moves_sent", 0) or 0) if snap else 0,
            "held_buttons": sorted(getattr(snap, "held_buttons", set()) or ()) if snap else [],
        }

    def frame_status(self) -> Dict[str, Any]:
        """帧端点决策快照：接管中应回 ``204 + X-Override-Active: 1``。"""
        with self._frame_lock:
            seq = self._frame_seq
            at = self._frame_at
            has_frame = self._frame_bgr is not None
        age_ms = round((self._clock() - at) * 1000.0, 1) if has_frame and at else None
        return {
            "override": bool(self._override_active),
            "has_frame": bool(has_frame),
            "seq": int(seq),
            "age_ms": age_ms,
        }

    # ------------------------------------------------------------------
    # 拓扑快照（Phase 7）
    # ------------------------------------------------------------------
    EDGE_CAP = 6000
    TARGET_CAP = 40

    def topology_static(self) -> Dict[str, Any]:
        """地图拓扑静态层（``/api/topology``）。

        平台/绳索/传送门/边在地图装载完成后不再变化，整体缓存；缓存键含
        ``(map_id, 节点数, 边数)``，地图重载后自动失效。
        """
        graph = self._graph
        if graph is None:
            return {
                "ok": False,
                "error": "no_map",
                "map_id": int(self._map.map_id) if self._map else 0,
                "physics": self._physics_dict(),
            }
        key = (
            int(self._map.map_id) if self._map else 0,
            len(graph.nodes),
            sum(len(v) for v in graph.edges.values()),
        )
        cached = self._topology_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        payload = self._build_topology_static(graph)
        self._topology_cache = (key, payload)
        return payload

    def _physics_dict(self) -> Dict[str, float]:
        ph = self._physics
        if ph is None:
            return {}
        return {
            "gravity": round(float(ph.gravity), 2),
            "jump_vy0": round(float(ph.jump_vy0), 2),
            "walk_speed": round(float(ph.walk_speed), 2),
            "speed_pct": round(float(ph.character_speed_pct), 1),
            "feet_offset": round(float(ph.feet_offset), 1),
            "obs_lag_sec": round(float(ph.obs_lag_sec), 3),
            "teleport_dist_x": round(float(ph.teleport_dist_x), 1),
            "teleport_dist_y": round(float(ph.teleport_dist_y), 1),
            "cliff_margin_px": round(float(ph.cliff_margin_px), 1),
        }

    def _skills_dict(self) -> Dict[str, Any]:
        book = self._skills
        if book is None:
            return {}

        def _one(skill: Any) -> Optional[Dict[str, Any]]:
            if skill is None:
                return None
            return {
                "name": str(skill.name),
                "key": str(skill.key),
                "reach_x": round(float(skill.reach_x), 1),
                "behind_x": round(float(skill.behind_x), 1),
                "reach_y_up": round(float(skill.reach_y_up), 1),
                "reach_y_down": round(float(skill.reach_y_down), 1),
                "cast_lock_ms": int(skill.cast_lock_ms),
                "cooldown_s": round(float(skill.cooldown_s), 2),
                "max_targets": int(skill.max_targets),
                "aoe": bool(skill.aoe),
            }

        return {
            "mode": str(book.mode),
            "single": _one(book.single),
            "aoe": _one(book.aoe),
        }

    def _build_topology_static(self, graph: PlatformGraph) -> Dict[str, Any]:
        md = self._map
        mob_by_fh: Dict[int, int] = {}
        for mob in (md.mobs if md else ()):
            fh = int(getattr(mob, "foothold_id", 0) or 0)
            if fh:
                mob_by_fh[fh] = mob_by_fh.get(fh, 0) + 1

        platforms: List[Dict[str, Any]] = []
        for nid in graph.platform_ids:
            node = graph.nodes[nid]
            mobs = sum(mob_by_fh.get(int(fh.id), 0) for fh in node.footholds)
            platforms.append({
                "id": nid,
                "lo": round(float(node.lo), 1),
                "hi": round(float(node.hi), 1),
                "y_lo": round(node.y_at(node.lo), 1),
                "y_hi": round(node.y_at(node.hi), 1),
                "narrow": bool(node.is_narrow()),
                "mobs": int(mobs),
            })

        ropes = [
            {
                "id": nid,
                "x": round(float(graph.nodes[nid].lo), 1),
                "top": round(float(graph.nodes[nid].top_y), 1),
                "bottom": round(float(graph.nodes[nid].bottom_y), 1),
                "ladder": bool(getattr(graph.nodes[nid].rope, "is_ladder", False)),
            }
            for nid in graph.rope_ids
        ]
        portals = [
            {
                "id": nid,
                "x": round(float(graph.nodes[nid].lo), 1),
                "y": round(float(graph.nodes[nid].bottom_y), 1),
                "name": str(getattr(graph.nodes[nid].portal, "portal_name", "") or ""),
            }
            for nid in graph.portal_ids
        ]

        edges: List[Dict[str, Any]] = []
        edge_total = 0
        for src, bucket in graph.edges.items():
            for edge in bucket:
                edge_total += 1
                if len(edges) >= self.EDGE_CAP:
                    continue
                edges.append({
                    "src": edge.src,
                    "dst": edge.dst,
                    "kind": edge.kind,
                    "cost": round(float(edge.cost), 1),
                    "meta": str(edge.meta or ""),
                })

        footholds = [
            [int(fh.x1), int(fh.y1), int(fh.x2), int(fh.y2)]
            for fh in (md.footholds if md else ())
        ]
        xs: List[float] = []
        ys: List[float] = []
        for fh in (md.footholds if md else ()):
            xs.extend((float(fh.x1), float(fh.x2)))
            ys.extend((float(fh.y1), float(fh.y2)))
        for r in (md.ladder_ropes if md else ()):
            xs.append(float(r.x))
            ys.extend((float(r.y1), float(r.y2)))
        if not xs:
            xs, ys = [0.0, 1.0], [0.0, 1.0]
        pad = 60.0
        bounds = {
            "left": round(min(xs) - pad, 1),
            "right": round(max(xs) + pad, 1),
            "top": round(min(ys) - pad, 1),
            "bottom": round(max(ys) + pad, 1),
        }

        mm = md.minimap if md else MiniMapMeta()
        combat = self._combat
        return {
            "ok": True,
            "version": 1,
            "map": {
                "id": int(md.map_id) if md else 0,
                "name": str(getattr(md, "name", "") or ""),
                "street": str(getattr(md, "street_name", "") or ""),
                "source": str(getattr(md, "source", "") or ""),
            },
            "minimap": {
                "width": int(mm.width),
                "height": int(mm.height),
                "center_x": int(mm.center_x),
                "center_y": int(mm.center_y),
                "magnification": int(mm.magnification),
                "canvas": list(
                    getattr(getattr(self._loc, "status", None), "canvas_size", (0, 0))
                ),
            },
            "physics": self._physics_dict(),
            "platforms": platforms,
            "footholds": footholds,
            "ropes": ropes,
            "portals": portals,
            "edges": edges,
            "edges_total": edge_total,
            "edges_truncated": edge_total > len(edges),
            "waypoints": list(combat.waypoints) if combat is not None else [],
            "skills": self._skills_dict(),
            "bounds": bounds,
        }

    def topology_live(self) -> Dict[str, Any]:
        """高频轻量动态层（``/api/topology/live``，可达 15Hz 以上）。

        只读运行态，不做任何推理/编码；朝向直接复用主循环最近一次推断结果，
        避免 HTTP 轮询重复推进朝向滞后状态机。
        """
        now = self._clock()
        pos = self._position
        combat = self._combat
        nav = getattr(combat, "navigator", None) if combat is not None else None

        route: List[Dict[str, Any]] = []
        node_seq: List[str] = []
        nav_state = ""
        goal_x: Optional[float] = None
        if nav is not None:
            nav_state = str(getattr(getattr(nav, "state", ""), "value", ""))
            gx = getattr(nav, "_goal_x", None)
            goal_x = round(float(gx), 1) if gx is not None else None
            path = getattr(nav, "path", None)
            for step in (getattr(path, "steps", None) or ()):
                if len(route) >= 64:
                    break
                fn = self.graph_node(getattr(step, "from_node", None))
                tn = self.graph_node(getattr(step, "to_node", None))
                fx = float(getattr(step, "from_x", 0.0))
                tx = float(getattr(step, "to_x", 0.0))
                route.append({
                    "kind": str(getattr(step, "kind", "")),
                    "x1": round(fx, 1),
                    "y1": round(fn.y_at(fx), 1) if fn is not None else None,
                    "x2": round(tx, 1),
                    "y2": round(tn.y_at(tx), 1) if tn is not None else None,
                })
            try:
                node_seq = list(path.node_sequence())[:64]
            except Exception:
                node_seq = []

        targets: List[List[Any]] = []
        for t in self._combat_targets()[: self.TARGET_CAP]:
            targets.append([
                round(float(t.x), 1),
                round(float(t.y), 1),
                str(getattr(t, "label", "mob")),
            ])

        with self._frame_lock:
            frame_seq = int(self._frame_seq)
            frame_at = float(self._frame_at)
        ph = self._physics
        return {
            "ok": True,
            "t": round(now, 3),
            "seq": frame_seq,
            "frame_age_ms": round((now - frame_at) * 1000.0, 1) if frame_at else None,
            "override": {
                "active": bool(self._override_active),
                "game_type": self._override_game_type,
                "phase": self._override_phase,
                "started_at": float(self._override_started_at),
            },
            "you": {
                "wx": round(float(pos.wx), 2) if pos else None,
                "wy": round(float(pos.wy), 2) if pos else None,
                "vx": round(float(pos.vx), 2) if pos else 0.0,
                "detected": bool(getattr(pos, "detected", False)) if pos else False,
                "anchored": bool(getattr(pos, "anchored", False)) if pos else False,
                "source": str(getattr(pos, "source", "")) if pos else "",
                "age_ms": round((now - pos.at) * 1000.0, 1) if pos else None,
                "facing": int(self._facing_now),
                "feet_offset": round(float(ph.feet_offset), 1) if ph else 56.0,
            },
            "nav": {"state": nav_state, "goal_x": goal_x, "node_ids": node_seq},
            "route": route,
            "targets": targets,
            "combat": (
                {
                    "state": str(getattr(combat.state, "value", "")),
                    "auto": bool(combat.config.auto_combat),
                    "mode": str(combat.skills.mode),
                    "waypoint": int(getattr(combat, "sweep_index", 0) or 0),
                    "waypoint_total": len(combat.waypoints),
                    "note": str(getattr(combat, "_note", "") or ""),
                }
                if combat is not None
                else None
            ),
            "capture": {
                "fps": round(
                    float(getattr(self._grabber, "capture_fps", 0.0) or 0.0), 1
                )
                if self._grabber is not None
                else 0.0,
                "paused": bool(getattr(self._grabber, "is_paused", False))
                if self._grabber is not None
                else False,
                **self._capture_status(),
            },
            # 世界 -> 屏幕映射参数（前端叠框用）：屏幕 x = (wx - you.wx)*scale + w/2
            "view": {
                "width": int(self.config.work_width),
                "height": int(self.config.work_height),
                "scale": float(self.config.screen_world_scale) or 1.0,
                "player_y_ratio": float(self.config.player_screen_y_ratio),
            },
        }

    def apply_command(self, action: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """执行 Web 控制指令（严格白名单）。"""
        payload = dict(payload or {})
        act = str(action or "").strip()

        if act == "combat.auto":
            if self._combat is None:
                return {"ok": False, "error": "no_combat"}
            self._combat.set_auto_combat(bool(payload.get("enabled", True)))
            return {"ok": True, "auto_combat": self._combat.config.auto_combat}

        if act == "combat.sweeps":
            if self._combat is None:
                return {"ok": False, "error": "no_combat"}
            self._combat.set_sweeps(int(payload.get("sweeps", 0)))
            return {"ok": True, "sweeps": self._combat.config.sweeps}

        if act == "combat.mode":
            if self._combat is None:
                return {"ok": False, "error": "no_combat"}
            self._combat.set_mode(str(payload.get("mode", "coexist")))
            return {"ok": True, "mode": self._combat.skills.mode}

        if act == "combat.waypoints":
            if self._combat is None:
                return {"ok": False, "error": "no_combat"}
            if payload.get("all"):
                if self._graph is None:
                    return {"ok": False, "error": "no_map"}
                spawn = {
                    m.foothold_id
                    for m in (self._map.mobs if self._map else ())
                    if m.foothold_id
                }
                self._combat.set_waypoints(
                    derive_patrol_waypoints(self._graph, spawn)
                )
                return {"ok": True, "waypoints": self._combat.waypoints, "all": True}
            ids = payload.get("ids")
            if ids is None:
                return {"ok": False, "error": "bad_ids"}
            if not isinstance(ids, (list, tuple)):
                return {"ok": False, "error": "bad_ids"}
            self._combat.set_waypoints([str(i) for i in ids])
            return {"ok": True, "waypoints": self._combat.waypoints}

        if act == "vision.config":
            if self._pipeline is None:
                return {"ok": False, "error": "no_vision"}
            kwargs: Dict[str, Any] = {}
            for key in (
                "target_fps",
                "cap_fps_30",
                "show_box_labels",
                "show_track_ids",
                "keyframe_interval_s",
            ):
                if key in payload and payload[key] is not None:
                    kwargs[key] = payload[key]
            if not kwargs:
                return {"ok": False, "error": "no_fields"}
            try:
                vcfg = self._pipeline.set_config(**kwargs)
            except Exception as exc:  # noqa: BLE001 - 非法参数不得打断主循环
                self._diag("vision", f"在线更新视觉参数失败: {exc!r}")
                return {"ok": False, "error": "update_failed"}
            return {
                "ok": True,
                "target_fps": round(float(vcfg.target_fps), 1),
                "cap_fps_30": bool(vcfg.cap_fps_30),
                "show_box_labels": bool(vcfg.show_box_labels),
                "keyframe_interval_s": round(float(vcfg.keyframe_interval_s), 3),
            }

        if act == "vision.facing":
            enabled = bool(payload.get("enabled", True))
            if not enabled:
                self._facing = None
                return {"ok": True, "enabled": False}
            if self._facing is None:
                try:
                    bot_cfg = self._load_bot_config()
                    fcfg = (
                        ((bot_cfg.get("vision") or {}).get("facing") or {})
                        if bot_cfg
                        else {}
                    )
                    self._facing = FacingDetector(
                        _dataclass_from_dict(FacingConfig, fcfg)
                    )
                except Exception as exc:  # noqa: BLE001
                    self._diag("facing", f"朝向检测器启用失败: {exc!r}")
                    return {"ok": False, "error": "facing_init_failed"}
            return {"ok": True, "enabled": True}

        if act == "skills.update":
            if self._skills is None or self._combat is None:
                return {"ok": False, "error": "no_combat"}
            slot = str(payload.get("slot", "single"))
            if slot not in ("single", "aoe"):
                return {"ok": False, "error": "bad_slot"}
            current = getattr(self._skills, slot, None)
            if current is None:
                return {"ok": False, "error": "no_slot"}
            fields: Dict[str, Any] = {}
            for key in ("name", "key"):
                if key in payload and payload[key] is not None:
                    fields[key] = str(payload[key])
            for key in ("reach_x", "behind_x", "reach_y_up", "reach_y_down"):
                if key in payload and payload[key] is not None:
                    try:
                        fields[key] = max(0.0, float(payload[key]))
                    except (TypeError, ValueError):
                        return {"ok": False, "error": f"bad_{key}"}
            for key in ("cast_lock_ms", "max_targets"):
                if key in payload and payload[key] is not None:
                    try:
                        fields[key] = max(0, int(float(payload[key])))
                    except (TypeError, ValueError):
                        return {"ok": False, "error": f"bad_{key}"}
            if payload.get("cooldown_s") is not None:
                try:
                    fields["cooldown_s"] = max(0.0, float(payload["cooldown_s"]))
                except (TypeError, ValueError):
                    return {"ok": False, "error": "bad_cooldown_s"}
            if not fields:
                return {"ok": False, "error": "no_fields"}
            try:
                updated = replace(current, **fields)
                book = replace(self._skills, **{slot: updated})
            except (TypeError, ValueError):
                return {"ok": False, "error": "bad_skill"}
            self._skills = book
            self._combat.skills = book
            return {"ok": True, "slot": slot, "skills": self._skills_dict()}

        if act == "physics.update":
            ph = self._physics
            if ph is None:
                return {"ok": False, "error": "no_physics"}
            try:
                if payload.get("speed_pct") is not None:
                    ph.character_speed_pct = clamp_physics(
                        float(payload["speed_pct"]), SPEED_PCT_MIN, SPEED_PCT_MAX
                    )
                if payload.get("teleport_dist_x") is not None:
                    ph.teleport_dist_x = clamp_physics(
                        float(payload["teleport_dist_x"]), TELEPORT_MIN, TELEPORT_MAX
                    )
                if payload.get("teleport_dist_y") is not None:
                    ph.teleport_dist_y = clamp_physics(
                        float(payload["teleport_dist_y"]), TELEPORT_MIN, TELEPORT_MAX
                    )
            except (TypeError, ValueError):
                return {"ok": False, "error": "bad_physics"}
            # 注意：平台图的 TP/JUMP 边是构建期用旧物理算出来的，改距离只影响
            # 运行期的按键时长与可达性判定；重建整图会打断正在执行的巡逻步。
            return {"ok": True, "physics": self._physics_dict(), "graph_rebuilt": False}

        if act == "keys.test":
            if self._override_active:
                return {"ok": False, "error": "override_active"}
            if self._actions is None:
                return {"ok": False, "error": "no_actions"}
            key = str(payload.get("key", "") or "").strip()
            if not key:
                return {"ok": False, "error": "bad_key"}
            try:
                hold_ms = int(payload.get("hold_ms", 60) or 60)
            except (TypeError, ValueError):
                return {"ok": False, "error": "bad_hold_ms"}
            hold_ms = max(20, min(500, hold_ms))
            ok = bool(self._actions.tap(key, hold_ms=hold_ms))
            return {"ok": ok, "key": key, "hold_ms": hold_ms}

        if act in ("engine.pause", "engine.resume"):
            if act == "engine.pause":
                self._resume_event.clear()
            else:
                self._resume_event.set()
            return {"ok": True, "resumed": self._resume_event.is_set()}

        if act == "keys.release_all":
            self._safe_release_all()
            return {"ok": True}

        if act == "localization.reset":
            if self._loc is not None:
                self._loc.reset()
            return {"ok": True}

        if act == "nav.goal":
            if self._combat is None:
                return {"ok": False, "error": "no_combat"}
            try:
                x = float(payload["x"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "bad_x"}
            self._combat.navigator.set_goal(x, payload.get("y"))
            return {"ok": True, "x": x}

        return {"ok": False, "error": "unknown_action"}

    # ------------------------------------------------------------------
    # 状态快照
    # ------------------------------------------------------------------
    def _capture_status(self) -> Dict[str, Any]:
        """帧源后端与窗口绑定状态（前端「帧源」指标用）。"""
        if self._frame_source_injected:
            backend = "injected"
        elif self.config.capture_is_window:
            backend = "window"
        else:
            backend = "shm"
        out: Dict[str, Any] = {
            "backend": backend,
            "source": str(getattr(self._frame_source, "source", "") or "none"),
        }
        stats = getattr(self._window_source, "stats", None)
        if callable(stats):
            try:
                out["window"] = stats()
            except Exception:
                out["window"] = None
        return out

    def _hid_status(self) -> Dict[str, Any]:
        """键鼠输出端状态；local 后端附带注入统计。"""
        out: Dict[str, Any] = {
            "backend": str(getattr(self._hid, "backend", self.config.hid_backend)),
            "connected": self._hid is not None,
        }
        if self._hid is not None:
            out["override_active"] = bool(getattr(self._hid, "override_active", False))
            out["human_paused"] = bool(getattr(self._hid, "human_paused", False))
        stats = getattr(self._local_input, "stats", None)
        if callable(stats):
            try:
                out["local"] = stats()
            except Exception:
                pass
        return out

    def state(self) -> Dict[str, Any]:
        now = self._clock()
        pos = self._position
        reading = self._status_reading
        vision = self._vision_result
        loc_status = getattr(self._loc, "status", None)
        capture_fps = 0.0
        stalled = False
        paused = False
        if self._grabber is not None:
            capture_fps = float(getattr(self._grabber, "capture_fps", 0.0) or 0.0)
            stalled = bool(getattr(self._grabber, "stalled", False))
            paused = bool(getattr(self._grabber, "is_paused", False))

        with self._frame_lock:
            frame_age = (now - self._frame_at) if self._frame_at else None
            frame_seq = self._frame_seq

        return {
            "running": bool(self._started),
            "uptime_s": round(
                ((self._stopped_at or now) - self._started_at), 2
            ) if self._started_at else 0.0,
            "override": self.override_status(),
            "capture": {
                "fps": round(capture_fps, 1),
                "paused": paused,
                "stalled": stalled,
                "frame_seq": frame_seq,
                "frame_age_ms": round(frame_age * 1000, 1) if frame_age is not None else None,
                "no_frame_ticks": self._no_frame_ticks,
                **self._capture_status(),
            },
            "hid": self._hid_status(),
            "position": pos.as_dict() if pos else None,
            "localization": {
                "available": bool(getattr(self._loc, "available", False)),
                "source": getattr(loc_status, "source", "none") if loc_status else "none",
                "reason": getattr(loc_status, "reason", "") if loc_status else "",
                "canvas": list(getattr(loc_status, "canvas_size", (0, 0))) if loc_status else [0, 0],
                "age_ms": round((now - pos.at) * 1000, 1) if pos else None,
            },
            "vision": {
                "enabled": self._pipeline is not None,
                "fps": round(float(getattr(vision, "fps", 0.0) or 0.0), 1) if vision else 0.0,
                "mobs": len(self._combat_targets()),
                "error": str(getattr(vision, "error", "")) if vision else "",
                "facing_enabled": self._facing is not None,
                "target_fps": round(
                    float(getattr(getattr(self._pipeline, "config", None), "target_fps", 0.0) or 0.0),
                    1,
                ) if self._pipeline is not None else 0.0,
                "cap_fps_30": bool(
                    getattr(getattr(self._pipeline, "config", None), "cap_fps_30", False)
                ),
                "show_box_labels": bool(
                    getattr(getattr(self._pipeline, "config", None), "show_box_labels", False)
                ),
                "keyframe_interval_s": round(
                    float(
                        getattr(
                            getattr(self._pipeline, "config", None),
                            "keyframe_interval_s",
                            0.0,
                        )
                        or 0.0
                    ),
                    3,
                ),
            },
            "status": {
                "hp_pct": round(float(getattr(reading, "hp_pct", 0.0) or 0.0), 1) if reading else 0.0,
                "mp_pct": round(float(getattr(reading, "mp_pct", 0.0) or 0.0), 1) if reading else 0.0,
                "exp_pct": round(float(getattr(reading, "exp_pct", 0.0) or 0.0), 1) if reading else 0.0,
                "exp_per_hour": round(float(getattr(reading, "exp_per_hour", 0.0) or 0.0), 0) if reading else 0.0,
                "source": str(getattr(reading, "source", "none") or "none") if reading else "none",
            },
            "combat": self._combat.as_dict() if self._combat is not None else None,
            "map": {
                "id": int(self._map.map_id) if self._map else 0,
                "name": str(getattr(self._map, "name", "") or "") if self._map else "",
                "street": str(getattr(self._map, "street_name", "") or "") if self._map else "",
                "footholds": len(self._map.footholds) if self._map else 0,
                "platforms": len(self._graph.platform_ids) if self._graph else 0,
                "mobs": len(self._map.mobs) if self._map else 0,
            },
            "map_title": self._title_status_dict(now),
            "counters": {
                "capture_ticks": self._capture_ticks,
                "main_ticks": self._main_ticks,
                "cmds_executed": self._cmds_executed,
                "ocr_dropped": self._ocr_dropped,
            },
            "threads": {n: bool(t.is_alive()) for n, t in self._threads.items()},
            "diagnostics": list(self.diagnostics),
            "errors": list(self._errors),
        }


class _FrameShim:
    """numpy 缺失时的最小帧视图（仅暴露 shape，供不支持像素的降级路径使用）。"""

    __slots__ = ("data", "width", "height")

    def __init__(self, data: bytes, width: int, height: int) -> None:
        self.data = data
        self.width = int(width)
        self.height = int(height)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.height, self.width, 3)

    def __len__(self) -> int:
        return len(self.data)

