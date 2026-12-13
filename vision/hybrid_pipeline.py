"""vision/hybrid_pipeline.py
=====================================================================
混合视觉管线（Phase 4-1 / Hybrid >=30 FPS）。

严格兑现 SKILL.md Step 3 / Phase 4-1 的硬性要求：

1. **异步关键帧 + 帧间桥接**：YOLO 推理提交到单工作线程池（latest-wins），
   主循环每个 tick 只做 O(1) 的“是否就绪”检查与位姿外推，绝不在
   30 FPS 主循环内同步等待 GPU/ONNX 推理；
2. **帧率上限**：``cap_fps_30`` 打开时按 ``1/target_fps`` 节流，
   重复调用直接返回上次结果并标记 ``skipped=True``；
3. **在线可调**：``target_fps`` / ``cap_fps_30`` / ``show_box_labels``
   支持运行期热更新（``set_config``），供 Web 面板“视觉与按键”页切换；
4. **调试叠加**：``draw_debug_overlay`` 惰性导入 cv2，按类别着色、
   可选标签/轨迹 id，便于面板预览；无 cv2 时安全跳过。

依赖注入：``detector`` 只需具备 ``detect(frame) -> Sequence[Detection]``；
``tracker`` 为 :class:`vision.cv_interframe_tracker.InterframeTracker`。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .cv_interframe_tracker import (
    CameraShift,
    InterframeTracker,
    TrackedBox,
    estimate_camera_delta,
)
from .yolo_detector import (
    CLASS_DROP,
    CLASS_DYING,
    CLASS_MOB,
    CLASS_PLAYER_C,
    CLASS_PLAYER_L,
    CLASS_PLAYER_R,
    set_cv2_single_thread,
)

__all__ = [
    "PipelineConfig",
    "FrameResult",
    "HybridPipeline",
    "DEFAULT_COLORS",
    "draw_debug_overlay",
]

# BGR 颜色：活怪红、死亡灰、掉落金、玩家三向青/蓝/紫。
DEFAULT_COLORS: Dict[str, Tuple[int, int, int]] = {
    CLASS_MOB: (40, 40, 230),
    CLASS_DYING: (150, 150, 150),
    CLASS_DROP: (40, 200, 240),
    CLASS_PLAYER_L: (230, 200, 60),
    CLASS_PLAYER_C: (200, 160, 40),
    CLASS_PLAYER_R: (200, 60, 200),
}


@dataclass
class PipelineConfig:
    """管线参数；``cap_fps_30`` 与 ``target_fps`` 运行期可热更新。"""

    target_fps: float = 30.0
    cap_fps_30: bool = True
    show_box_labels: bool = True
    show_track_ids: bool = True
    keyframe_interval_s: float = 0.125
    max_step_gap_s: float = 0.5
    fps_ema_alpha: float = 0.1
    log: Callable[[str], None] = field(default=lambda _m: None, repr=False, compare=False)

    def validate(self) -> "PipelineConfig":
        self.target_fps = min(max(float(self.target_fps), 1.0), 240.0)
        self.keyframe_interval_s = min(max(float(self.keyframe_interval_s), 0.016), 5.0)
        self.max_step_gap_s = min(max(float(self.max_step_gap_s), 0.02), 5.0)
        self.fps_ema_alpha = min(max(float(self.fps_ema_alpha), 0.01), 1.0)
        return self


@dataclass
class FrameResult:
    """单 tick 输出快照。"""

    tracks: List[TrackedBox] = field(default_factory=list)
    used_keyframe: bool = False
    skipped: bool = False
    pending_keyframe: bool = False
    fps: float = 0.0
    detector_ms: float = 0.0
    latency_ms: float = 0.0
    now: float = 0.0
    error: str = ""

    @property
    def mobs(self) -> List[TrackedBox]:
        return [t for t in self.tracks if t.label == CLASS_MOB]

    @property
    def player(self) -> Optional[TrackedBox]:
        for t in self.tracks:
            if t.label in (CLASS_PLAYER_L, CLASS_PLAYER_C, CLASS_PLAYER_R):
                return t
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tracks": len(self.tracks),
            "used_keyframe": self.used_keyframe,
            "skipped": self.skipped,
            "pending_keyframe": self.pending_keyframe,
            "fps": round(self.fps, 2),
            "detector_ms": round(self.detector_ms, 2),
            "latency_ms": round(self.latency_ms, 2),
            "error": self.error,
        }


class HybridPipeline:
    """异步 YOLO 关键帧 + 帧间 CV 桥接管线。

    ``executor`` 需具备 ``submit(fn, *args)`` 且返回带 ``done()/result()``
    的对象；默认惰性创建 ``ThreadPoolExecutor(max_workers=1)``，
    测试可注入同步假执行器。
    """

    def __init__(
        self,
        detector: Any,
        tracker: Optional[InterframeTracker] = None,
        config: Optional[PipelineConfig] = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        shift_fn: Optional[Callable[[Any, Any], Tuple[float, float, float]]] = None,
        executor: Any = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker or InterframeTracker()
        self.config = (config or PipelineConfig()).validate()
        self._clock = clock
        self._shift_fn = shift_fn
        self._executor = executor
        self._owns_executor = executor is None
        self._future: Any = None
        self._last_submit = -1e9
        self._last_step: Optional[float] = None
        self._prev_frame: Any = None
        self._last_result = FrameResult()
        self._fps_ema = 0.0
        self._closed = False
        self.metrics = {"steps": 0, "keyframes": 0, "skips": 0, "errors": 0}
        set_cv2_single_thread()

    # -- 生命周期 ----------------------------------------------------------
    def _ensure_executor(self) -> Any:
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor

            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-yolo")
        return self._executor

    def close(self) -> None:
        """释放工作线程池（幂等）。"""
        if self._closed:
            return
        self._closed = True
        if self._owns_executor and self._executor is not None:
            try:
                self._executor.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
        self._executor = None
        self._future = None

    def __enter__(self) -> "HybridPipeline":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -- 热更新 ------------------------------------------------------------
    def set_config(self, **kwargs: Any) -> PipelineConfig:
        """在线更新 ``target_fps`` / ``cap_fps_30`` / ``show_box_labels`` 等。"""
        allowed = {
            "target_fps",
            "cap_fps_30",
            "show_box_labels",
            "show_track_ids",
            "keyframe_interval_s",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"unsupported pipeline config keys: {sorted(unknown)}")
        for key, value in kwargs.items():
            if key == "cap_fps_30":
                setattr(self.config, key, bool(value))
            elif key in ("show_box_labels", "show_track_ids"):
                setattr(self.config, key, bool(value))
            else:
                setattr(self.config, key, float(value))
        self.config.validate()
        self.config.log(
            f"[vision] config updated: fps={self.config.target_fps:.1f} "
            f"cap={self.config.cap_fps_30} labels={self.config.show_box_labels}"
        )
        return self.config

    # -- 主入口 ------------------------------------------------------------
    def step(self, frame: Any, now: Optional[float] = None) -> FrameResult:
        """推进一帧，返回最新跟踪快照（永不阻塞于推理）。"""
        if self._closed:
            raise RuntimeError("HybridPipeline is closed")
        started = self._clock()
        current = self._clock() if now is None else float(now)
        self.metrics["steps"] += 1

        if self._should_skip(current):
            self.metrics["skips"] += 1
            cached = self._last_result
            return FrameResult(
                tracks=list(cached.tracks),
                used_keyframe=False,
                skipped=True,
                pending_keyframe=self._future is not None,
                fps=cached.fps,
                detector_ms=cached.detector_ms,
                latency_ms=cached.latency_ms,
                now=current,
                error=cached.error,
            )

        error = ""
        applied, drain_error = self._drain_future(current, frame)
        if drain_error:
            error = drain_error
        shift = self._estimate_shift(frame)
        submitted = self._maybe_submit(frame, current)
        # 同步假执行器（测试）可能立即完成，本 tick 就可用上关键帧。
        if submitted and self._future is not None and self._future.done():
            extra_applied, extra_error = self._drain_future(current, frame)
            applied = applied or extra_applied
            error = error or extra_error
        tracks = self.tracker.update(current, frame=frame, shift=shift)

        frame_age = current - self._last_submit if self._last_submit > -1e8 else 0.0
        detector_ms = float(getattr(self.detector, "last_infer_ms", 0.0))
        if error:
            self.metrics["errors"] += 1
        self._update_fps(current)
        result = FrameResult(
            tracks=tracks,
            used_keyframe=applied,
            skipped=False,
            pending_keyframe=self._future is not None and not self._future.done(),
            fps=self._fps_ema,
            detector_ms=detector_ms,
            latency_ms=(self._clock() - started) * 1000.0,
            now=current,
            error=error,
        )
        if frame_age > self.config.max_step_gap_s:
            self.config.log(f"[vision] keyframe gap {frame_age:.2f}s exceeds threshold")
        self._prev_frame = frame
        self._last_step = current
        self._last_result = result
        return result

    # -- 内部 --------------------------------------------------------------
    def _should_skip(self, current: float) -> bool:
        if not self.config.cap_fps_30 or self._last_step is None:
            return False
        min_dt = 1.0 / max(1.0, float(self.config.target_fps))
        return (current - self._last_step) < (min_dt * 0.9)

    def _estimate_shift(self, frame: Any) -> CameraShift:
        if self._prev_frame is None:
            return CameraShift()
        return estimate_camera_delta(
            self._prev_frame,
            frame,
            shift_fn=self._shift_fn,
            min_score=0.25,
        )

    def _maybe_submit(self, frame: Any, current: float) -> bool:
        if self._future is not None and not self._future.done():
            return False
        if (current - self._last_submit) < float(self.config.keyframe_interval_s):
            return False
        executor = self._ensure_executor()
        try:
            self._future = executor.submit(self.detector.detect, frame)
        except Exception as exc:  # noqa: BLE001
            self._future = None
            self.config.log(f"[vision] keyframe submit failed: {exc}")
            return False
        self._last_submit = current
        self.metrics["keyframes"] += 1
        return True

    def _drain_future(self, current: float, frame: Any) -> Tuple[bool, str]:
        """若有已完成的关键帧结果则应用（latest-wins）。

        返回 ``(是否应用, 错误信息)``；推理异常只记录错误、保留既有轨迹，
        绝不清空跟踪状态（避免一次失败导致画面清屏）。``frame`` 用于提供
        画面尺寸，关键帧结果按当前帧分辨率裁剪。
        """
        future = self._future
        if future is None or not future.done():
            return (False, "")
        self._future = None
        try:
            detections = future.result()
        except Exception as exc:  # noqa: BLE001
            message = f"keyframe detect failed: {exc}"
            self.config.log(f"[vision] {message}")
            return (False, message)
        if detections is None:
            detections = []
        self.tracker.update(current, frame=frame, detections=list(detections))
        return (True, "")

    def _update_fps(self, current: float) -> None:
        if self._last_step is not None:
            dt = current - self._last_step
            if dt > 1e-6:
                inst = 1.0 / dt
                alpha = float(self.config.fps_ema_alpha)
                self._fps_ema = inst if self._fps_ema <= 0.0 else (
                    alpha * inst + (1.0 - alpha) * self._fps_ema
                )
        elif self._fps_ema <= 0.0:
            self._fps_ema = float(self.config.target_fps)

    # -- 调试叠加 ----------------------------------------------------------
    def draw_debug_overlay(
        self,
        frame: Any,
        tracks: Optional[Sequence[TrackedBox]] = None,
        *,
        colors: Optional[Mapping[str, Tuple[int, int, int]]] = None,
    ) -> Any:
        """在原帧上绘制检测框（惰性 cv2，无 cv2 时原样返回）。"""
        return draw_debug_overlay(
            frame,
            tracks if tracks is not None else self._last_result.tracks,
            show_labels=self.config.show_box_labels,
            show_track_ids=self.config.show_track_ids,
            colors=colors,
        )


# ---------------------------------------------------------------------------
# 叠加绘制（惰性 cv2，支持注入绘制函数以便纯 Python 测试）
# ---------------------------------------------------------------------------
def draw_debug_overlay(
    frame: Any,
    tracks: Sequence[TrackedBox],
    *,
    show_labels: bool = True,
    show_track_ids: bool = True,
    colors: Optional[Mapping[str, Tuple[int, int, int]]] = None,
    draw_rect_fn: Optional[Callable[[Any, Tuple[int, int, int, int], Tuple[int, int, int], int], Any]] = None,
    put_text_fn: Optional[Callable[[Any, str, Tuple[int, int], Tuple[int, int, int], float], Any]] = None,
    thickness: int = 2,
    font_scale: float = 0.5,
) -> Any:
    """绘制包围盒与标签；``tracks`` 为空时直接返回原帧。"""
    if not tracks:
        return frame
    palette = dict(DEFAULT_COLORS)
    if colors:
        palette.update(dict(colors))
    rect_fn = draw_rect_fn or _cv2_rect(frame)
    text_fn = put_text_fn or _cv2_text(frame)
    if rect_fn is None:
        return frame
    # 绘制失败（frame 非 ndarray、只读视图、尺寸非法等）一律退回原帧：
    # 调试叠图属可选的诊断能力，绝不允许它把主链路打断。
    try:
        for track in tracks:
            color = palette.get(track.label, (0, 255, 0))
            box = (
                int(round(track.x1)),
                int(round(track.y1)),
                int(round(track.x2)),
                int(round(track.y2)),
            )
            rect_fn(frame, box, color, thickness)
            if not show_labels or text_fn is None:
                continue
            label = f"{track.label} {track.score:.2f}"
            if show_track_ids:
                label = f"#{track.track_id} {label}"
            text_fn(frame, label, (box[0], max(10, box[1] - 4)), color, font_scale)
    except Exception:  # noqa: BLE001 - 诊断绘制失败不影响定位主链路
        return frame
    return frame


def _cv2_rect(frame: Any) -> Optional[Callable[..., Any]]:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None

    def _draw(img: Any, box: Tuple[int, int, int, int], color: Tuple[int, int, int], thick: int) -> Any:
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, int(thick))
        return img

    return _draw


def _cv2_text(frame: Any) -> Optional[Callable[..., Any]]:
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None

    def _put(
        img: Any,
        text: str,
        origin: Tuple[int, int],
        color: Tuple[int, int, int],
        scale: float,
    ) -> Any:
        cv2.putText(
            img,
            text,
            (int(origin[0]), int(origin[1])),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(scale),
            color,
            1,
            cv2.LINE_AA,
        )
        return img

    return _put
