"""map_data/minimap_tracker.py
=====================================================================
60Hz 小地图画布匹配与世界坐标定位（Phase 2 / Minimap Tracker）。

严格实现 SKILL.md Step 3 / Phase 2-2 的全部硬性算法：

1. **标准半进位缩放**：一律用 ``int(math.floor(x + 0.5))``，绝不用 Python
   ``round()``（银行家舍入会在 1.5x DPI 下对 ``n % 4 == 3`` 画布造成 1px
   模板偏移与系统性水平偏差）；
2. **alpha 感知模板匹配**：不透明核心掩码 + 边框铬惩罚（排除明亮抗锯齿
   边框），比对函数经 ``match_fn`` 注入；
3. **滚动视口 3 帧共识**：连续 3 帧一致的 offset 才接受滚动跳变；
4. **2^mag 世界坐标反演**：``scale = 2 ** mag``；X 加 ``+0.5`` 原生格中心
   ``(dx_native + 0.5) * scale - center_x``，Y 用 ``dy_native * scale -
   center_y`` 并校准 ``feet_offset``；
5. **黄点误检拒绝**：静态 canvas BGR 背景相减 + 目标面积/形状评分，
   拒绝黄色砂岩地砖与 NPC 任务灯泡；
6. **1D 输入感知卡尔曼 + 绳子锚定**：``dir_cmd`` 作为已知控制输入、
   原子 ``apply_tap_impulse``；静止/爬绳时把 X 干净锚定到 rope.x，
   地面行走保留亚像素滤波。

核心数学与决策均为纯 Python（不导入 numpy/cv2），无重型依赖即可单测；
图像侧（cv2 模板匹配、黄点分割）通过构造参数注入。
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "half_up_scale",
    "scaled_canvas_size",
    "native_to_world",
    "world_inversion",
    "DotEvidence",
    "reject_false_yellow_dot",
    "alpha_mask_penalty",
    "ScrollConsensus",
    "Kalman1D",
    "RopeAnchor",
    "MinimapObservation",
    "MinimapTracker",
]


# ---------------------------------------------------------------------------
# 1. 标准半进位缩放（Phase 2-2 硬性要求）
# ---------------------------------------------------------------------------
def half_up_scale(value: float) -> int:
    """标准四舍五入（half-up）：``floor(x + 0.5)``。

    禁止使用 Python 内建 ``round``——其银行家舍入会把 ``4.5`` 归到 ``4``，
    在 1.5x DPI 的 ``n % 4 == 3`` 画布上产生 1px 模板偏移。
    """
    return int(math.floor(float(value) + 0.5))


def scaled_canvas_size(width: float, height: float, scale: float) -> Tuple[int, int]:
    """按显示比例缩放画布尺寸，宽高均用半进位。"""
    s = float(scale)
    return (half_up_scale(width * s), half_up_scale(height * s))


# ---------------------------------------------------------------------------
# 4. 2^mag 世界坐标反演（Phase 2-2 硬性要求）
# ---------------------------------------------------------------------------
def native_to_world(
    dx_native: float,
    dy_native: float,
    center_x: float,
    center_y: float,
    magnification: int,
    *,
    feet_offset: float = 0.0,
) -> Tuple[float, float]:
    """把画布原生像素坐标反演为世界坐标。

    * ``scale = 2 ** mag``（WZ miniMap 每个原生格的世界像素数）；
    * X 加 ``+0.5`` 原生格中心校正（黄点落在格中心而非左上角）；
    * Y 用 ``dy_native * scale - center_y``，再叠加 ``feet_offset``
      校准（脚底相对观测点的垂直偏移）。
    """
    scale = float(2 ** int(magnification))
    wx = (float(dx_native) + 0.5) * scale - float(center_x)
    wy = float(dy_native) * scale - float(center_y) + float(feet_offset)
    return (wx, wy)


def world_inversion(
    native_point: Sequence[float],
    center_x: float,
    center_y: float,
    magnification: int,
    *,
    feet_offset: float = 0.0,
    canvas_scale: float = 1.0,
) -> Tuple[float, float]:
    """从缩放后的画布坐标反演世界坐标。

    ``canvas_scale`` 为显示缩放（如 1.5x DPI），先把显示像素除回原生格，
    再走 :func:`native_to_world`。原生坐标换算用半进位保证格中心对齐。
    """
    if canvas_scale <= 0:
        raise ValueError("canvas_scale 必须为正")
    dx_native = float(native_point[0]) / float(canvas_scale)
    dy_native = float(native_point[1]) / float(canvas_scale)
    return native_to_world(
        dx_native, dy_native, center_x, center_y, magnification, feet_offset=feet_offset
    )


# ---------------------------------------------------------------------------
# 5. 黄点误检拒绝
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DotEvidence:
    """黄点候选的形状/颜色证据（图像侧提取后传入，便于纯逻辑单测）。"""

    area: float                 # 连通域像素数
    bbox_width: int
    bbox_height: int
    color_delta: float          # 与静态 canvas BGR 背景的差异强度
    fill_ratio: float = 0.0     # area / (bbox_w * bbox_h)
    center: Tuple[float, float] = (0.0, 0.0)  # 候选质心（画布显示像素坐标）

    @property
    def aspect_ratio(self) -> float:
        h = max(1, self.bbox_height)
        return self.bbox_width / h


def reject_false_yellow_dot(
    evidence: DotEvidence,
    *,
    min_area: float = 3.0,
    max_area: float = 220.0,
    min_color_delta: float = 18.0,
    min_fill_ratio: float = 0.25,
    max_aspect: float = 3.0,
) -> bool:
    """返回 True 表示应拒绝该候选（误检）。

    黄色砂岩地砖通常面积大、宽高比极端、填充率高但颜色差小；NPC 任务灯泡
    是大面积高亮的黄色团。真正的玩家黄点是 compact 小团且明显偏离 canvas
    静态背景。
    """
    if evidence.area < float(min_area) or evidence.area > float(max_area):
        return True
    if evidence.color_delta < float(min_color_delta):
        return True
    if evidence.fill_ratio < float(min_fill_ratio):
        return True
    if evidence.aspect_ratio > float(max_aspect) or evidence.aspect_ratio < 1.0 / float(max_aspect):
        return True
    return False


def alpha_mask_penalty(
    opaque_mask: Sequence[Sequence[int]],
    border_width: int = 1,
) -> List[List[bool]]:
    """生成边框铬惩罚掩码：最外 ``border_width`` 圈视为不可信。

    DPI 缩放会把画布最外像素与明亮边框混合，导致暗色地图上的一行/列主导
    协方差。返回 2D bool 掩码（True=保留用于比对）。
    """
    rows = len(opaque_mask)
    if rows == 0:
        return []
    cols = len(opaque_mask[0])
    bw = max(0, int(border_width))
    keep: List[List[bool]] = []
    for r in range(rows):
        row: List[bool] = []
        for c in range(cols):
            border = r < bw or r >= rows - bw or c < bw or c >= cols - bw
            opaque = bool(opaque_mask[r][c]) if c < len(opaque_mask[r]) else False
            row.append(opaque and not border)
        keep.append(row)
    return keep


# ---------------------------------------------------------------------------
# 3. 滚动视口 3 帧共识
# ---------------------------------------------------------------------------
class ScrollConsensus:
    """滚动 offset 的 N 帧共识门（默认 3 帧）。

    只有当连续 N 帧的候选 offset 都相同（容差内）时才接受为真实滚动，
    避免单帧误匹配触发画布跳变。接收 ``None`` 会清空序列。
    """

    def __init__(self, window: int = 3, tol_px: float = 2.0) -> None:
        self.window = max(2, int(window))
        self.tol = float(tol_px)
        self._history: Deque[Tuple[float, float]] = deque(maxlen=self.window)

    @staticmethod
    def _close(a: Tuple[float, float], b: Tuple[float, float], tol: float) -> bool:
        return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol

    def update(self, offset: Optional[Sequence[float]]) -> Optional[Tuple[float, float]]:
        """喂入一帧候选 offset，达成共识则返回稳定 offset，否则 None。"""
        if offset is None:
            self._history.clear()
            return None
        candidate = (float(offset[0]), float(offset[1]))
        if self._history and not self._close(candidate, self._history[-1], self.tol):
            self._history.clear()
        self._history.append(candidate)
        if len(self._history) < self.window:
            return None
        first = self._history[0]
        if all(self._close(first, item, self.tol) for item in self._history):
            return first
        return None

    def reset(self) -> None:
        self._history.clear()


# ---------------------------------------------------------------------------
# 6a. 1D 输入感知卡尔曼（纯 Python 2x2 矩阵）
# ---------------------------------------------------------------------------
class Kalman1D:
    """输入感知的一维水平卡尔曼影子模型，状态 ``[x, vx]``。

    方向键 ``dir_cmd`` 不是观测而是已知控制输入：按住时按推力加速，
    松键时按阻力减速。黄点世界 X 是区间量化观测——同一量化格的 60Hz
    重复值不作为 60 份独立证据，只有越过量化区间边界才修正。
    ``apply_tap_impulse`` 把亚帧 tap 的水平冲量原子注入速度。
    """

    def __init__(
        self,
        *,
        base_speed_px_s: float = 125.0,
        speed_percent: float = 100.0,
        push_accel: float = 1500.0,
        drag_accel: float = 900.0,
        process_accel_noise: float = 520.0,
        measurement_noise: float = 4.0,
        measurement_step: float = 15.0,
    ) -> None:
        self.base_speed = float(base_speed_px_s)
        self.speed_percent = float(speed_percent)
        self.push_accel = float(push_accel)
        self.drag_accel = float(drag_accel)
        self.process_noise = float(process_accel_noise)
        self.measurement_noise = float(measurement_noise)
        self.measurement_step = float(measurement_step)
        self._lock = threading.RLock()
        self.reset()

    @property
    def v_max(self) -> float:
        return self.base_speed * max(0.0, self.speed_percent) / 100.0

    def reset(self, x: Optional[float] = None) -> None:
        with self._lock:
            self._x: Optional[float] = None
            self._vx = 0.0
            self._p00 = 1600.0
            self._p01 = 0.0
            self._p11 = 10000.0
            self._last_t: Optional[float] = None
            self._last_measurement: Optional[float] = None
            self._last_change_t = 0.0
            self._direction_zero_since: Optional[float] = None
            self.dir_cmd = 0
            if x is not None:
                self._x = float(x)
                self._p00 = max(1.0, self.measurement_step ** 2 / 12.0)

    @property
    def x(self) -> Optional[float]:
        with self._lock:
            return self._x

    @property
    def vx(self) -> float:
        with self._lock:
            return self._vx

    def set_measurement_step(self, step: float) -> None:
        if float(step) > 0:
            with self._lock:
                self.measurement_step = float(step)

    def set_direction(self, direction: int, timestamp: Optional[float] = None) -> None:
        now = float(timestamp if timestamp is not None else time.perf_counter())
        with self._lock:
            self._predict_locked(now)
            new_dir = max(-1, min(1, int(direction)))
            if new_dir == 0 and self.dir_cmd != 0:
                self._direction_zero_since = now
            elif new_dir != 0:
                self._direction_zero_since = None
            self.dir_cmd = new_dir

    def apply_tap_impulse(self, impulse: float) -> None:
        """原子注入水平 tap 冲量（亚帧按键，供 60Hz 卡尔曼使用）。"""
        with self._lock:
            self._vx = max(-self.v_max, min(self.v_max, self._vx + float(impulse) * self.base_speed * 0.25))

    def _accel(self, vx: float, dt: float) -> float:
        if self.dir_cmd:
            if vx * self.dir_cmd >= self.v_max:
                return 0.0
            return self.dir_cmd * self.push_accel
        if vx > 0:
            return -min(self.drag_accel, vx / max(dt, 1e-6))
        if vx < 0:
            return min(self.drag_accel, -vx / max(dt, 1e-6))
        return 0.0

    def _predict_locked(self, now: float) -> None:
        if self._last_t is None:
            self._last_t = now
            return
        dt = max(0.0, min(0.25, now - self._last_t))
        self._last_t = now
        if self._x is None or dt <= 0.0:
            return
        old_v = self._vx
        new_v = max(-self.v_max, min(self.v_max, old_v + self._accel(old_v, dt) * dt))
        self._x += 0.5 * (old_v + new_v) * dt
        self._vx = new_v
        # 协方差传播 F P F^T + Q（2x2 展开）
        p00, p01, p11 = self._p00, self._p01, self._p11
        self._p00 = p00 + dt * (p01 + p01) + dt * dt * p11
        self._p01 = p01 + dt * p11
        self._p11 = p11
        q = self.process_noise ** 2
        self._p00 += q * dt ** 4 / 4.0
        self._p01 += q * dt ** 3 / 2.0
        self._p11 += q * dt ** 2

    def correct(self, measured_x: float, timestamp: Optional[float] = None) -> float:
        """预测到当前时刻并吸收一次量化黄点世界 X 观测，返回滤波后 X。"""
        now = float(timestamp if timestamp is not None else time.perf_counter())
        measured = float(measured_x)
        with self._lock:
            self._predict_locked(now)
            if self._x is None:
                self._x = measured
                self._p00 = max(1.0, self.measurement_step ** 2 / 12.0)
                self._p11 = max(100.0, self.v_max ** 2)
                self._last_measurement = measured
                self._last_change_t = now
                return measured
            half = max(0.5, self.measurement_step * 0.5)
            low, high = measured - half, measured + half
            if self._x < low:
                boundary, innov = low, low - self._x
            elif self._x > high:
                boundary, innov = high, high - self._x
            else:
                innov = 0.0
                boundary = self._x
            reanchor_limit = max(60.0, self.measurement_step * 2.25)
            if abs(innov) >= reanchor_limit:
                self._x = measured
                self._vx = 0.0
                self._p00 = max(1.0, self.measurement_step ** 2 / 12.0)
                self._p11 = max(100.0, self.v_max ** 2)
                self._p01 = 0.0
                self._last_measurement = measured
                self._last_change_t = now
                return measured
            changed = self._last_measurement is None or abs(measured - self._last_measurement) >= 1e-6
            if changed:
                self._last_measurement = measured
                self._last_change_t = now
            if innov != 0.0:
                r = max(1.0, self.measurement_noise)
                s = self._p00 + r
                k = self._p00 / max(s, 1e-9)
                self._x += k * (boundary - self._x)
                self._p00 = (1.0 - k) * self._p00
                self._p01 = (1.0 - k) * self._p01
                self._x = max(low, min(high, self._x))
            # 静止 + 量化格稳定：施加 Vx=0 约束，保留格内 X。
            stable_from = max(self._direction_zero_since or now, self._last_change_t or now)
            if self.dir_cmd == 0 and now - stable_from >= 0.15:
                self._vx = 0.0
                self._p01 = 0.0
                self._p11 = min(self._p11, 4.0)
            return self._x

    def predict(self, timestamp: Optional[float] = None) -> Optional[float]:
        now = float(timestamp if timestamp is not None else time.perf_counter())
        with self._lock:
            self._predict_locked(now)
            return self._x


# ---------------------------------------------------------------------------
# 6b. 绳子锚定
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RopeAnchor:
    """绳子锚定决策器。"""

    ladder_id: Optional[int] = None
    rope_x: Optional[float] = None
    exec_climb: bool = False
    dir_cmd: int = 0
    raw_wx: float = 0.0
    step_x: float = 15.0

    def should_anchor(self) -> bool:
        """静止/爬绳时把 X 锚定到 rope.x；地面行走保留亚像素滤波。"""
        if self.rope_x is None:
            return False
        # 稳定 ladder_id：正在爬绳，直接锚定。
        if self.ladder_id is not None:
            return True
        # EXEC_CLIMB 且无水平输入且黄点靠近绳子：锚定。
        if self.exec_climb and self.dir_cmd == 0 and abs(self.rope_x - self.raw_wx) <= self.step_x:
            return True
        return False

    def anchored_x(self) -> Optional[float]:
        return float(self.rope_x) if self.should_anchor() and self.rope_x is not None else None


# ---------------------------------------------------------------------------
# 编排器
# ---------------------------------------------------------------------------
@dataclass
class MinimapObservation:
    """一次小地图观测结果。"""

    detected: bool
    native_x: float = 0.0
    native_y: float = 0.0
    world_x: float = 0.0
    world_y: float = 0.0
    filtered_x: Optional[float] = None
    scroll_offset: Optional[Tuple[float, float]] = None
    anchored: bool = False
    rejected: bool = False


class MinimapTracker:
    """60Hz 小地图定位编排器。

    注入点（保持核心零 cv2/numpy 依赖）：

    * ``match_fn(canvas, crop, mask) -> Optional[(score, (x, y))]``：
      alpha 感知模板匹配，返回画布内 offset；
    * ``dot_filter_fn(frame, background_bgr) -> Optional[DotEvidence]``：
      黄点分割并给出形状/颜色证据；
    * ``canvas`` / ``background``：预缩放的画布灰度与静态 BGR 背景。

    定位层每帧：滚动共识 -> 黄点拒绝 -> canvas offset -> 世界反演 ->
    卡尔曼修正 -> 绳子锚定。
    """

    def __init__(
        self,
        *,
        center_x: float = 0.0,
        center_y: float = 0.0,
        magnification: int = 0,
        feet_offset: float = 56.0,
        canvas_scale: float = 1.0,
        kalman: Optional[Kalman1D] = None,
        match_fn: Optional[Callable[[Any, Any, Any], Optional[Tuple[float, Tuple[float, float]]]]] = None,
        dot_filter_fn: Optional[Callable[[Any, Any], Optional[DotEvidence]]] = None,
        canvas: Any = None,
        background: Any = None,
        opaque_mask: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.magnification = int(magnification)
        self.feet_offset = float(feet_offset)
        self.canvas_scale = float(canvas_scale)
        self.kalman = kalman or Kalman1D()
        self.match_fn = match_fn
        self.dot_filter_fn = dot_filter_fn
        self.canvas = canvas
        self.background = background
        self.scroll = ScrollConsensus(window=3)
        self.opaque_keep = alpha_mask_penalty(opaque_mask) if opaque_mask is not None else None
        self._last: MinimapObservation = MinimapObservation(detected=False)

    @property
    def world_scale(self) -> float:
        return float(2 ** self.magnification)

    def update_scroll(self, offset: Optional[Sequence[float]]) -> Optional[Tuple[float, float]]:
        return self.scroll.update(offset)

    def update(
        self,
        frame: Any,
        *,
        dir_cmd: int = 0,
        ladder_id: Optional[int] = None,
        rope_x: Optional[float] = None,
        exec_climb: bool = False,
        timestamp: Optional[float] = None,
    ) -> MinimapObservation:
        """执行一帧定位。未检测到或候选被拒绝时返回上一次已检测结果。"""
        self.kalman.set_direction(dir_cmd, timestamp=timestamp)

        if self.dot_filter_fn is not None and self.background is not None:
            evidence = self.dot_filter_fn(frame, self.background)
        else:
            evidence = None
        if evidence is None:
            return self._last
        if reject_false_yellow_dot(evidence):
            result = MinimapObservation(detected=False, rejected=True)
            self._last = result
            return result

        # 模板匹配得到画布内 offset（滚动视口）；像素坐标已经过半进位缩放。
        offset: Optional[Tuple[float, float]] = None
        if self.match_fn is not None and self.canvas is not None:
            matched = self.match_fn(self.canvas, frame, self.opaque_keep)
            if matched is not None:
                offset = self.update_scroll(matched[1])
        else:
            offset = (0.0, 0.0)

        # dot 质心（显示像素）叠加滚动 offset 得到画布内坐标。
        px, py = float(evidence.center[0]), float(evidence.center[1])
        if offset is not None:
            px += float(offset[0])
            py += float(offset[1])

        wx, wy = world_inversion(
            (px, py),
            self.center_x,
            self.center_y,
            self.magnification,
            feet_offset=self.feet_offset,
            canvas_scale=self.canvas_scale,
        )
        filtered = self.kalman.correct(wx, timestamp=timestamp)

        anchor = RopeAnchor(
            ladder_id=ladder_id,
            rope_x=rope_x,
            exec_climb=exec_climb,
            dir_cmd=dir_cmd,
            raw_wx=wx,
            step_x=max(1.0, self.world_scale * 0.5),
        )
        anchored_x = anchor.anchored_x()
        if anchored_x is not None:
            filtered = anchored_x

        result = MinimapObservation(
            detected=True,
            native_x=px,
            native_y=py,
            world_x=wx,
            world_y=wy,
            filtered_x=filtered,
            scroll_offset=offset,
            anchored=anchored_x is not None,
            rejected=False,
        )
        self._last = result
        return result

    def reset(self) -> None:
        self.scroll.reset()
        self.kalman.reset()
        self._last = MinimapObservation(detected=False)

    @property
    def last(self) -> MinimapObservation:
        return self._last
