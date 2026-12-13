"""vision 包：YOLO 检测、帧间桥接、朝向与状态条（Phase 4）。

对外导出：
  * 检测：:class:`YoloDetector` / :class:`DetectorConfig` / :class:`Detection`
  * 桥接：:class:`InterframeTracker` / :class:`CameraShift` / :class:`TrackedBox`
  * 管线：:class:`HybridPipeline` / :class:`PipelineConfig` / :class:`FrameResult`
  * 朝向：:class:`FacingDetector` / :class:`Facing` / :class:`FacingEstimate`
  * 状态条：:class:`StatusBarReader` / :class:`StatusReading` / :class:`ExpRateTracker`
"""

from .yolo_detector import (
    CLASS_DROP,
    CLASS_DYING,
    CLASS_MOB,
    CLASS_PLAYER_C,
    CLASS_PLAYER_L,
    CLASS_PLAYER_R,
    Detection,
    DetectorConfig,
    ExclusionRect,
    YoloDetector,
    decode_predictions,
    letterbox_meta,
    nms,
    probe_backends,
    select_backend,
    unletterbox_box,
)
from .cv_interframe_tracker import (
    CameraShift,
    InterframeTracker,
    TrackedBox,
    TrackerConfig,
    estimate_camera_delta,
)
from .hybrid_pipeline import (
    FrameResult,
    HybridPipeline,
    PipelineConfig,
    draw_debug_overlay,
)
from .facing_detector import (
    Facing,
    FacingConfig,
    FacingDetector,
    FacingEstimate,
    fuse_signals,
    pose_to_facing,
)
from .status_bar_reader import (
    BarRanges,
    Calibration,
    DEFAULT_RANGES,
    ExpRateTracker,
    OcrCalibration,
    StatusBarConfig,
    StatusBarReader,
    StatusReading,
    StatusRoi,
    bar_fill_ratio,
    parse_int_lenient,
    parse_pair,
)

__all__ = [
    # 检测
    "YoloDetector",
    "DetectorConfig",
    "Detection",
    "ExclusionRect",
    "decode_predictions",
    "letterbox_meta",
    "unletterbox_box",
    "nms",
    "probe_backends",
    "select_backend",
    "CLASS_MOB",
    "CLASS_DYING",
    "CLASS_DROP",
    "CLASS_PLAYER_L",
    "CLASS_PLAYER_C",
    "CLASS_PLAYER_R",
    # 桥接
    "InterframeTracker",
    "TrackerConfig",
    "CameraShift",
    "TrackedBox",
    "estimate_camera_delta",
    # 管线
    "HybridPipeline",
    "PipelineConfig",
    "FrameResult",
    "draw_debug_overlay",
    # 朝向
    "FacingDetector",
    "FacingConfig",
    "Facing",
    "FacingEstimate",
    "fuse_signals",
    "pose_to_facing",
    # 状态条
    "StatusBarReader",
    "StatusBarConfig",
    "StatusReading",
    "StatusRoi",
    "Calibration",
    "OcrCalibration",
    "ExpRateTracker",
    "BarRanges",
    "DEFAULT_RANGES",
    "bar_fill_ratio",
    "parse_int_lenient",
    "parse_pair",
]
