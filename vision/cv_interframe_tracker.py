"""vision/cv_interframe_tracker.py
=====================================================================
帧间 CV 桥接追踪（Phase 4-1 / Inter-frame Tracker）。

严格兑现 SKILL.md Step 3 / Phase 4-1 的硬性要求：

1. **全局相机位移估计**：关键帧之间用相位相关（phase correlation）估计
   摄像机整体平移 ``(dx, dy)``，据此整批平移既有包围盒，使 30 FPS 主循环
   在 YOLO 关键帧之间仍有连续目标；
2. **紧 ROI 模板匹配**：单一目标在平移后的搜索窗内做局部匹配，得到
   亚像素级修正 ``(dx, dy, score)``，避免仅靠全局位移导致的累积漂移；
3. **关键帧重锚**：YOLO 关键帧到达时按 IoU 贪心匹配既有轨迹，继承
   轨迹 id 并刷新速度估计，未匹配检测新建轨迹；
4. **过期淘汰**：连续未命中超过 ``max_miss_frames`` 或匹配得分低于
   ``min_score`` 的轨迹立即删除，防止幽灵目标吸引无谓单体施法。

核心匹配/平移/淘汰逻辑全部纯 Python（不导入 numpy/cv2），
图像侧函数（相位相关、模板匹配）经 ``shift_fn`` / ``match_fn`` 注入。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

__all__ = [
    "CameraShift",
    "TrackedBox",
    "TrackerConfig",
    "clamp_box",
    "shift_box",
    "greedy_match",
    "estimate_camera_delta",
    "InterframeTracker",
]

# 标记：用 ``None`` 表示“图像后端不可用”，与“位移为 0”区分。
_NO_SIGNAL: Optional[float] = None


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraShift:
    """画面**内容**位移（像素）。

    约定：``dx`` 表示画面内容从上一帧到当前帧移动了多少（``cv2.phaseCorrelate``
    的返回值即此语义），因此目标包围盒坐标应直接加上 ``(dx, dy)``；
    若需把当前帧对齐回上一帧，使用 :attr:`align_dx` / :attr:`align_dy`。
    """

    dx: float = 0.0
    dy: float = 0.0
    score: float = 0.0

    @property
    def align_dx(self) -> float:
        """把当前帧对齐到上一帧所需的平移量（内容位移取反）。"""
        return -self.dx

    @property
    def align_dy(self) -> float:
        return -self.dy

    @property
    def magnitude(self) -> float:
        return math.hypot(self.dx, self.dy)

    def is_trusted(self, min_score: float = 0.25) -> bool:
        return self.score >= float(min_score)

    def as_dict(self) -> dict:
        return {"dx": round(self.dx, 2), "dy": round(self.dy, 2), "score": round(self.score, 3)}


@dataclass
class TrackedBox:
    """跨帧存活的检测框；``track_id`` 在关键帧重锚后保持不变。"""

    track_id: int
    class_id: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    age: int = 0
    misses: int = 0
    hits: int = 1
    vx: float = 0.0
    vy: float = 0.0
    last_update: float = 0.0
    source: str = "keyframe"

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "label": self.label,
            "score": round(self.score, 3),
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "age": self.age,
            "misses": self.misses,
            "source": self.source,
        }


@dataclass
class TrackerConfig:
    """帧间追踪参数。"""

    max_miss_frames: int = 3
    min_score: float = 0.20
    match_iou_thr: float = 0.25
    min_shift_score: float = 0.25
    max_shift_px: float = 90.0
    search_pad_px: int = 24
    max_tracks: int = 120
    velocity_smoothing: float = 0.5
    roi_match_min_score: float = 0.45
    log: Callable[[str], None] = field(default=lambda _m: None, repr=False, compare=False)


# ---------------------------------------------------------------------------
# 纯几何
# ---------------------------------------------------------------------------
def clamp_box(
    x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int
) -> Tuple[float, float, float, float]:
    """把框裁剪回画面内，并保证 ``x1<=x2`` / ``y1<=y2``。"""
    max_w = float(max(0, int(frame_w) - 1))
    max_h = float(max(0, int(frame_h) - 1))
    ax1 = min(max(float(x1), 0.0), max_w)
    ax2 = min(max(float(x2), 0.0), max_w)
    ay1 = min(max(float(y1), 0.0), max_h)
    ay2 = min(max(float(y2), 0.0), max_h)
    if ax2 < ax1:
        ax1, ax2 = ax2, ax1
    if ay2 < ay1:
        ay1, ay2 = ay2, ay1
    return (ax1, ay1, ax2, ay2)


def shift_box(
    box: Tuple[float, float, float, float],
    dx: float,
    dy: float,
    frame_w: int,
    frame_h: int,
) -> Tuple[float, float, float, float]:
    """平移包围盒并裁剪（相机右移 ``dx>0`` 时目标左移，调用方传 ``-dx``）。"""
    return clamp_box(box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy, frame_w, frame_h)


def greedy_match(
    tracks: Sequence[TrackedBox],
    detections: Sequence[Any],
    iou_thr: float,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """IoU 贪心匹配。

    返回 ``(pairs, unmatched_tracks, unmatched_detections)``，其中
    ``pairs`` 元素为 ``(track_index, det_index, iou)``，按 IoU 降序。
    检测项只需具备 ``box`` 属性（:class:`~vision.yolo_detector.Detection`
    与 :class:`TrackedBox` 均满足）。
    """
    candidates: List[Tuple[int, int, float]] = []
    for ti, track in enumerate(tracks):
        for di, det in enumerate(detections):
            det_box = getattr(det, "box", None)
            if det_box is None:
                det_box = (det.x1, det.y1, det.x2, det.y2)
            score = _iou(track.box, det_box)
            if score >= float(iou_thr):
                candidates.append((ti, di, score))
    candidates.sort(key=lambda item: (-item[2], item[0], item[1]))
    used_tracks: set = set()
    used_dets: set = set()
    pairs: List[Tuple[int, int, float]] = []
    for ti, di, score in candidates:
        if ti in used_tracks or di in used_dets:
            continue
        used_tracks.add(ti)
        used_dets.add(di)
        pairs.append((ti, di, score))
    unmatched_tracks = [i for i in range(len(tracks)) if i not in used_tracks]
    unmatched_dets = [i for i in range(len(detections)) if i not in used_dets]
    return pairs, unmatched_tracks, unmatched_dets


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))
    ih = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


# ---------------------------------------------------------------------------
# 相机位移估计
# ---------------------------------------------------------------------------
def _to_gray(frame: Any) -> Any:
    """转灰度；cv2 缺失时返回 ``None``。"""
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    try:
        if getattr(frame, "ndim", 0) == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    except Exception:  # noqa: BLE001
        return None


def estimate_camera_delta(
    prev_frame: Any,
    curr_frame: Any,
    *,
    shift_fn: Optional[Callable[[Any, Any], Tuple[float, float, float]]] = None,
    max_shift_px: float = 90.0,
    min_score: float = 0.25,
) -> CameraShift:
    """估计两帧之间的画面内容位移。

    ``shift_fn(prev_frame, curr_frame) -> (dx, dy, score)`` 可注入（单测用），
    契约与 :class:`CameraShift` 一致：``(dx, dy)`` 为**内容位移**，可直接
    叠加到目标坐标。未注入时尝试 OpenCV 相位相关（``cv2.phaseCorrelate``），
    其返回值正是内容位移；库缺失或形状不一致时返回零位移且 ``score=0``，
    由调用方决定是否信任。

    ``score`` 取相位相关响应峰值的归一化近似（``1 - 1/(1+peak)``），
    越接近 1 表示平移估计越可靠。
    """
    if shift_fn is not None:
        raw = shift_fn(prev_frame, curr_frame)
        dx, dy, score = float(raw[0]), float(raw[1]), float(raw[2])
        return _finalize_shift(dx, dy, score, max_shift_px)
    if prev_frame is None or curr_frame is None:
        return CameraShift(0.0, 0.0, 0.0)
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return CameraShift(0.0, 0.0, 0.0)
    prev_gray = _to_gray(prev_frame)
    curr_gray = _to_gray(curr_frame)
    if prev_gray is None or curr_gray is None:
        return CameraShift(0.0, 0.0, 0.0)
    if prev_gray.shape != curr_gray.shape:
        return CameraShift(0.0, 0.0, 0.0)
    try:
        window = cv2.createHanningWindow(
            (prev_gray.shape[1], prev_gray.shape[0]), cv2.CV_32F
        )
        (dx, dy), response = cv2.phaseCorrelate(
            np.float32(prev_gray), np.float32(curr_gray), window
        )
    except Exception:  # noqa: BLE001
        return CameraShift(0.0, 0.0, 0.0)
    score = float(response) / (1.0 + float(response)) if response == response else 0.0
    return _finalize_shift(float(dx), float(dy), score, max_shift_px)


def _finalize_shift(dx: float, dy: float, score: float, max_shift_px: float) -> CameraShift:
    if not all(v == v and abs(v) != float("inf") for v in (dx, dy, score)):
        return CameraShift(0.0, 0.0, 0.0)
    clamped_score = min(max(score, 0.0), 1.0)
    limit = float(max_shift_px)
    if abs(dx) > limit or abs(dy) > limit:
        # 超限视为误估计（场景切图/全屏特效），拒绝而非截断。
        return CameraShift(0.0, 0.0, 0.0)
    return CameraShift(dx, dy, clamped_score)


# ---------------------------------------------------------------------------
# 追踪器
# ---------------------------------------------------------------------------
class InterframeTracker:
    """YOLO 关键帧 + 帧间位移/模板匹配的桥接追踪器。

    使用方式（由 :class:`vision.hybrid_pipeline.HybridPipeline` 驱动）::

        tracker = InterframeTracker()
        # 关键帧（async YOLO 结果回来时）
        tracks = tracker.update(now, frame=f, shift=shift, detections=dets)
        # 帧间
        tracks = tracker.update(now, frame=f, shift=shift)
    """

    def __init__(
        self,
        config: Optional[TrackerConfig] = None,
        *,
        match_fn: Optional[Callable[[Any, Any, Sequence[float], int], Tuple[float, float, float]]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.config = config or TrackerConfig()
        self._match_fn = match_fn
        self._tracks: List[TrackedBox] = []
        self._next_id = 1
        self._last_frame: Any = None
        self._frame_w = 0
        self._frame_h = 0
        self._cv2_ready: Optional[bool] = None
        self.metrics = {"keyframe_updates": 0, "interframe_updates": 0, "dropped": 0}

    @property
    def tracks(self) -> List[TrackedBox]:
        return list(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._last_frame = None
        self.metrics = {"keyframe_updates": 0, "interframe_updates": 0, "dropped": 0}

    # -- 主入口 ------------------------------------------------------------
    def update(
        self,
        now: float,
        *,
        frame: Any = None,
        shift: Optional[CameraShift] = None,
        detections: Optional[Sequence[Any]] = None,
    ) -> List[TrackedBox]:
        """推进一帧。

        ``detections`` 非 ``None`` 视为关键帧（可为空列表，表示“确实没有目标”），
        否则视为帧间外推。
        """
        if frame is not None:
            self._frame_w, self._frame_h = _shape_of(frame, self._frame_w, self._frame_h)
        if detections is not None:
            self._apply_keyframe(now, detections)
        else:
            self._apply_interframe(now, frame, shift or CameraShift(), frame is not None)
        self._last_frame = frame if frame is not None else self._last_frame
        return self.tracks

    # -- 关键帧 ------------------------------------------------------------
    def _apply_keyframe(self, now: float, detections: Sequence[Any]) -> None:
        cfg = self.config
        pairs, unmatched_tracks, unmatched_dets = greedy_match(
            self._tracks, detections, cfg.match_iou_thr
        )
        for ti, di, _score in pairs:
            track = self._tracks[ti]
            det = detections[di]
            dt = max(1e-3, float(now) - float(track.last_update))
            new_cx, new_cy = _det_center(det)
            vx = (new_cx - track.cx) / dt
            vy = (new_cy - track.cy) / dt
            alpha = min(max(cfg.velocity_smoothing, 0.0), 1.0)
            track.vx = alpha * vx + (1.0 - alpha) * track.vx
            track.vy = alpha * vy + (1.0 - alpha) * track.vy
            box = _det_box(det)
            bx1, by1, bx2, by2 = clamp_box(
                box[0], box[1], box[2], box[3], self._frame_w, self._frame_h
            )
            track.x1, track.y1, track.x2, track.y2 = bx1, by1, bx2, by2
            track.score = float(getattr(det, "score", track.score))
            track.class_id = int(getattr(det, "class_id", track.class_id))
            track.label = str(getattr(det, "label", track.label))
            track.age += 1
            track.hits += 1
            track.misses = 0
            track.last_update = float(now)
            track.source = "keyframe"
        for ti in unmatched_tracks:
            track = self._tracks[ti]
            track.misses += 1
            track.age += 1
            track.score *= 0.85
        for di in unmatched_dets:
            self._tracks.append(self._new_track(now, detections[di]))
        self._prune()
        self.metrics["keyframe_updates"] += 1

    def _new_track(self, now: float, det: Any) -> TrackedBox:
        box = _det_box(det)
        bx1, by1, bx2, by2 = clamp_box(box[0], box[1], box[2], box[3], self._frame_w, self._frame_h)
        track = TrackedBox(
            track_id=self._next_id,
            class_id=int(getattr(det, "class_id", 0)),
            label=str(getattr(det, "label", "unknown")),
            score=float(getattr(det, "score", 0.0)),
            x1=bx1,
            y1=by1,
            x2=bx2,
            y2=by2,
            last_update=float(now),
            source="keyframe",
        )
        self._next_id += 1
        return track

    # -- 帧间外推 ----------------------------------------------------------
    def _apply_interframe(
        self,
        now: float,
        frame: Any,
        shift: CameraShift,
        have_frame: bool,
    ) -> None:
        cfg = self.config
        trusted = shift.is_trusted(cfg.min_shift_score)
        # CameraShift 为“画面内容位移”，目标坐标直接叠加即可。
        base_dx = shift.dx if trusted else 0.0
        base_dy = shift.dy if trusted else 0.0
        # 无图像后端时无法做视觉确认，此时不应凭 miss 计数淘汰轨迹。
        can_verify = self._has_visual_backend() and have_frame and self._last_frame is not None
        for track in self._tracks:
            dx, dy = base_dx, base_dy
            score = track.score * 0.98
            confirmed = False
            if can_verify:
                refined = self._refine_by_template(track, frame)
                if refined is not None:
                    rdx, rdy, rscore = refined
                    if rscore >= cfg.roi_match_min_score:
                        dx += rdx
                        dy += rdy
                        score = max(score, rscore * 0.9)
                        confirmed = True
            bx1, by1, bx2, by2 = shift_box(
                track.box, dx, dy, self._frame_w, self._frame_h
            )
            track.x1, track.y1, track.x2, track.y2 = bx1, by1, bx2, by2
            track.score = min(max(score, 0.0), 1.0)
            track.age += 1
            track.misses += 0 if (confirmed or not can_verify) else 1
            track.last_update = float(now)
            track.source = "interframe"
        self._prune()
        self.metrics["interframe_updates"] += 1

    def _has_visual_backend(self) -> bool:
        """是否存在可用的图像匹配后端（注入函数或 cv2/numpy）。"""
        if self._match_fn is not None:
            return True
        if self._cv2_ready is None:
            try:
                import cv2  # noqa: F401
                import numpy  # noqa: F401

                self._cv2_ready = True
            except Exception:  # noqa: BLE001
                self._cv2_ready = False
        return bool(self._cv2_ready)

    def _refine_by_template(
        self, track: TrackedBox, frame: Any
    ) -> Optional[Tuple[float, float, float]]:
        """在紧 ROI 搜索窗内做模板匹配，返回局部修正位移。"""
        cfg = self.config
        if self._match_fn is not None:
            try:
                out = self._match_fn(
                    self._last_frame, frame, track.box, max(4, int(cfg.search_pad_px))
                )
                if out is None:
                    return None
                return (float(out[0]), float(out[1]), float(out[2]))
            except Exception:  # noqa: BLE001
                return None
        return self._match_with_cv2(track, frame)

    def _match_with_cv2(  # pragma: no cover - 需 cv2 + numpy
        self, track: TrackedBox, frame: Any
    ) -> Optional[Tuple[float, float, float]]:
        cfg = self.config
        prev = self._last_frame
        if prev is None:
            return None
        try:
            import cv2
            import numpy as np
        except Exception:  # noqa: BLE001
            return None
        x1, y1, x2, y2 = (int(round(v)) for v in track.box)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        pad = max(4, int(cfg.search_pad_px))
        sx1 = max(0, x1 - pad)
        sy1 = max(0, y1 - pad)
        sx2 = min(self._frame_w, x2 + pad)
        sy2 = min(self._frame_h, y2 + pad)
        try:
            template = prev[y1:y2, x1:x2]
            search = frame[sy1:sy2, sx1:sx2]
            if template.size == 0 or search.size == 0:
                return None
            tpl_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
            src_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY) if search.ndim == 3 else search
            if src_gray.shape[0] < tpl_gray.shape[0] or src_gray.shape[1] < tpl_gray.shape[1]:
                return None
            result = cv2.matchTemplate(src_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
        except Exception:  # noqa: BLE001
            return None
        if not max_val == max_val:
            return None
        dx = float(max_loc[0] + sx1 - x1)
        dy = float(max_loc[1] + sy1 - y1)
        return (dx, dy, float(max_val))

    # -- 淘汰 --------------------------------------------------------------
    def _prune(self) -> None:
        cfg = self.config
        survivors: List[TrackedBox] = []
        for track in self._tracks:
            if track.misses > int(cfg.max_miss_frames):
                self.metrics["dropped"] += 1
                continue
            if track.score < float(cfg.min_score):
                self.metrics["dropped"] += 1
                continue
            if track.width <= 1.0 or track.height <= 1.0:
                self.metrics["dropped"] += 1
                continue
            survivors.append(track)
        if len(survivors) > int(cfg.max_tracks):
            survivors.sort(key=lambda t: -t.score)
            self.metrics["dropped"] += len(survivors) - int(cfg.max_tracks)
            survivors = survivors[: int(cfg.max_tracks)]
        survivors.sort(key=lambda t: t.track_id)
        self._tracks = survivors


# ---------------------------------------------------------------------------
# 内部小工具
# ---------------------------------------------------------------------------
def _shape_of(frame: Any, fallback_w: int, fallback_h: int) -> Tuple[int, int]:
    shape = getattr(frame, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    try:
        if frame and isinstance(frame[0], (list, tuple)):
            return int(len(frame[0])), int(len(frame))
    except Exception:  # noqa: BLE001
        pass
    return int(fallback_w), int(fallback_h)


def _det_box(det: Any) -> Tuple[float, float, float, float]:
    box = getattr(det, "box", None)
    if box is not None:
        return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    return (float(det.x1), float(det.y1), float(det.x2), float(det.y2))


def _det_center(det: Any) -> Tuple[float, float]:
    cx = getattr(det, "cx", None)
    cy = getattr(det, "cy", None)
    if cx is not None and cy is not None:
        return (float(cx), float(cy))
    box = _det_box(det)
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)
