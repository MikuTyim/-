"""tools/synthetic_harness.py
===================================================================
**QA 专用**干跑脚手架：在无游戏、无 SHM 写入端、无 HID 网关、无模型权重的
条件下，让 ``RuntimeEngine`` 跑通 Phase 1~5 的完整链路。

隔离约束（SKILL.md Step 1-2）：本文件位于 ``tools/``，不属于生产包
（``kvm/ map_data/ navigation/ vision/ combat/ web/``）。生产包不得导入本
文件；``run_bot.py --dry-run`` 是唯一的懒加载入口。本文件**不创建也不
unlink 任何共享内存**——全部为进程内合成对象。

提供三件套：
* :class:`SyntheticFrameSource`：每秒 60 帧的确定性 BGR 画面（含小地图黄点
  与底部血色条），实现 ``read_frame(cancel_event)`` 协议；
* :class:`SyntheticLocalization`：沿真实平台做匀速往返的「完美定位器」，
  用于替代缺失 canvas 时的小地图定位；
* :class:`ScriptedDetector`：按脚本返回检测框（含朝右的怪），配合
  ``infer_fn`` 注入 ``YoloDetector``，让战斗层拿到真实目标。
"""

from __future__ import annotations

import math
import time
from typing import Any, List, Optional, Tuple

from kvm.shm_capture import FMT_BGR, CapturedFrame
from web.runtime_engine import PositionEstimate

__all__ = [
    "SyntheticFrameSource",
    "SyntheticLocalization",
    "SteeringLocalization",
    "ScriptedDetector",
    "ScriptedBox",
]


class SyntheticFrameSource:
    """确定性合成帧源（BGR，直接命中 ``_to_bgr`` 的快速路径）。"""

    def __init__(self, width: int = 1280, height: int = 720, *, seed: int = 7) -> None:
        self.width = int(width)
        self.height = int(height)
        self._seq = 0
        self._closed = False
        self._base = self._build_base(seed)

    def _build_base(self, seed: int) -> bytes:
        w, h = self.width, self.height
        buf = bytearray(w * h * 3)
        # 竖直渐变背景（模拟游戏画面明暗）
        for y in range(h):
            v = 24 + (y * 80) // max(1, h)
            row = bytes((v // 2, v // 2 + 6, v))
            buf[y * w * 3 : (y + 1) * w * 3] = row * w
        # 底部状态条：左侧 60% 纯红（HP 填充）
        y0 = int(h * 0.83)
        y1 = min(h, y0 + max(4, int(h * 0.05)))
        cut = int(w * 0.60)
        red = bytes((0, 0, 220))
        for y in range(y0, y1):
            buf[(y * w) * 3 : (y * w + cut) * 3] = red * cut
        # 小地图区域：暗底 + 中心黄点（供 HSV 黄点分割）
        mm_w = max(8, int(w * 0.22))
        mm_h = max(8, int(h * 0.30))
        for y in range(0, mm_h):
            off = (y * w) * 3
            buf[off : off + mm_w * 3] = bytes((40, 34, 28)) * mm_w
        dot_x, dot_y = int(mm_w * 0.55), int(mm_h * 0.45)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                px, py = dot_x + dx, dot_y + dy
                if 0 <= px < mm_w and 0 <= py < mm_h:
                    off = (py * w + px) * 3
                    buf[off : off + 3] = bytes((40, 230, 250))
        return bytes(buf)

    def read_frame(self, cancel_event: Optional[Any] = None) -> Optional[CapturedFrame]:
        if self._closed:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        self._seq += 1
        return CapturedFrame(
            seq=self._seq,
            timestamp_ns=time.time_ns(),
            width=self.width,
            height=self.height,
            fmt_code=FMT_BGR,
            payload=self._base,
            source="synthetic",
        )

    def close(self) -> None:
        self._closed = True


class SyntheticLocalization:
    """沿一条真实平台做往返行走的完美定位器（替代小地图定位）。"""

    available = True

    def __init__(
        self,
        lo: float,
        hi: float,
        y: float,
        *,
        speed: float = 125.0,
        clock=time.monotonic,
    ) -> None:
        self.lo = float(lo)
        self.hi = float(hi)
        self.y = float(y)
        self.speed = float(speed)
        self._clock = clock
        self._x = float(lo)
        self._dir = 1
        self._last_at = clock()

        class _Status:
            available = True
            source = "synthetic"
            reason = ""
            canvas_size = (0, 0)

        self.status = _Status()

    def update(self, frame: Any = None, **kwargs: Any) -> Optional[PositionEstimate]:
        now = self._clock()
        dt = max(1e-4, now - self._last_at)
        self._last_at = now
        self._x += self._dir * self.speed * dt
        if self._x >= self.hi:
            self._x = self.hi
            self._dir = -1
        elif self._x <= self.lo:
            self._x = self.lo
            self._dir = 1
        return PositionEstimate(
            wx=self._x,
            wy=self.y,
            vx=self._dir * self.speed,
            detected=True,
            source="synthetic",
            at=now,
        )

    def reset(self) -> None:
        self._x = self.lo
        self._dir = 1


class SteeringLocalization:
    """跟随导航 FSM 的二维「完美执行者」定位器。

    每帧读取 ``target_fn()`` 给出的 ``(x, y)`` 目标并移动过去：横向按
    ``speed`` 匀速，纵向在需要跨平台时**一拍到位**（模拟完美的跳跃/绳索/
    传送落地）。这样才能让 ``PlatformNavigator`` 的 ALIGN→COMMIT→SETTLE→
    VERIFY 全流程真正闭环，而不是卡在只能横移的牧偶上。
    """

    available = True

    def __init__(self, *, speed: float = 125.0, clock=time.monotonic) -> None:
        self.speed = float(speed)
        self._clock = clock
        self._x: Optional[float] = None
        self._y: Optional[float] = None
        self._last_at = clock()
        self._target_fn = None
        self._y_fn = None
        self._jumps = 0

        class _Status:
            available = True
            source = "synthetic"
            reason = ""
            canvas_size = (0, 0)

        self.status = _Status()

    def bind(self, target_fn, y_fn=None) -> None:
        self._target_fn = target_fn
        self._y_fn = y_fn

    def set_position(self, x: float, y: Optional[float] = None) -> None:
        """预设起始位置（避免首帧从 0 起跳造成路径错起点）。"""
        self._x = float(x)
        self._y = float(y) if y is not None else None

    def _snap_y(self, x: float, y: Optional[float]) -> float:
        if y is not None:
            return float(y)
        if self._y_fn is None:
            return float(self._y or 0.0)
        try:
            return float(self._y_fn(float(x)))
        except Exception:
            return float(self._y or 0.0)

    def update(self, frame: Any = None, **kwargs: Any) -> Optional[PositionEstimate]:
        now = self._clock()
        dt = max(1e-4, min(0.25, now - self._last_at))
        self._last_at = now

        target = None
        if self._target_fn is not None:
            try:
                target = self._target_fn()
            except Exception:
                target = None

        if self._x is None:
            if target is None:
                return None
            self._x = float(target[0])
            self._y = self._snap_y(self._x, float(target[1]) if target[1] is not None else None)
            self._jumps += 0
            return PositionEstimate(self._x, self._y, 0.0, True, source="synthetic", at=now)

        if target is None:
            return PositionEstimate(
                self._x, float(self._y or 0.0), 0.0, True, source="synthetic", at=now
            )

        tx, ty, snap = float(target[0]), target[1], False
        if len(target) > 2:
            snap = bool(target[2])
        vx = 0.0
        dx = tx - self._x
        step = self.speed * dt
        if snap and abs(dx) > step:
            # 跳跃/绳索/传送/门：完美执行者在空中一次到位，不在地上慢慢走。
            vx = dx / dt if dt > 0 else 0.0
            self._x = tx
        elif abs(dx) <= step:
            if dt > 0:
                vx = dx / dt
            self._x = tx
        else:
            vx = math.copysign(self.speed, dx)
            self._x += vx * dt

        want_y = self._snap_y(self._x, ty if ty is not None else None)
        cur_y = float(self._y if self._y is not None else want_y)
        if abs(want_y - cur_y) > 1.5:
            self._jumps += 1
            cur_y = want_y            # 跨平台：完美落地
        self._y = cur_y

        return PositionEstimate(
            wx=self._x,
            wy=cur_y,
            vx=vx,
            detected=True,
            source="synthetic",
            at=now,
        )

    def reset(self) -> None:
        self._x = None
        self._y = None


class ScriptedBox:
    """仿 ``TrackedBox`` 的最小检测框。"""

    __slots__ = ("track_id", "label", "score", "x1", "y1", "x2", "y2")

    def __init__(
        self,
        label: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        score: float = 0.9,
        track_id: int = 1,
    ) -> None:
        self.label = label
        self.x1, self.y1, self.x2, self.y2 = float(x1), float(y1), float(x2), float(y2)
        self.score = float(score)
        self.track_id = int(track_id)


class ScriptedDetector:
    """按脚本返回检测框的伪推理函数（注入 ``YoloDetector(infer_fn=...)``）。

    返回 **dict 形态**：``YoloDetector._coerce_injected`` 支持
    ``class_id/score/x1..y2``，从而复用真实的 letterbox 反变换、排除区与 NMS
    后处理路径，而不是绕过它们。
    """

    def __init__(self, width: int = 1280, height: int = 720, *, every: int = 2) -> None:
        self.width = int(width)
        self.height = int(height)
        self.every = max(1, int(every))
        self.calls = 0

    def __call__(self, frame: Any) -> List[dict]:
        self.calls += 1
        w, h = self.width, self.height
        cx = w / 2.0
        # 每 every 帧清空一次，用于验证 hold-attack-while-valid 的 100ms 宽限
        if self.calls % self.every == 0:
            return []
        return [
            {
                "class_id": 0, "score": 0.92,
                "x1": cx + 90, "y1": h * 0.52, "x2": cx + 150, "y2": h * 0.60,
            },
            {
                "class_id": 0, "score": 0.85,
                "x1": cx + 170, "y1": h * 0.53, "x2": cx + 230, "y2": h * 0.61,
            },
            {
                "class_id": 4, "score": 0.95,
                "x1": cx - 30, "y1": h * 0.50, "x2": cx + 30, "y2": h * 0.62,
            },
        ]
