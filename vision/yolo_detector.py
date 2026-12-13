"""vision/yolo_detector.py
=====================================================================
YOLO 推理封装（Phase 4-1 / Detection Backend）。

严格兑现 SKILL.md Step 3 / Phase 4-1 的硬性要求：

1. **后端优先级与降级**：优先 CUDA FP16（可选 CUDA Graph 固定矩形输入），
   再降级到 ONNX Runtime（DirectML / CPU），每次降级都记录原因而非静默失败；
2. **输入几何**：letterbox 前后必须可逆（半进位，禁止银行家舍入），
   反变换后严格 clamp 回源分辨率；
3. **排除区**：小地图与底部 HUD 矩形（归一化 ``nx/ny/nw/nh``）必须从
   怪物推理结果中剔除，中心点命中或重叠率超阈即丢弃；
4. **类别语义**：``mob`` / ``dying`` / ``drop`` / ``player_L|C|R`` 分离，
   死亡动画不得被当作可攻击目标（``dying`` 由上层过滤，保留类别标签）；
5. **入口单线程**：在视觉入口调用 ``cv2.setNumThreads(1)``，避免 OpenCV
   线程池造成 CPU 尖峰。

设计约束：核心几何、NMS、类别/排除区过滤、预测解码全部为纯 Python，
不导入 numpy / onnxruntime / torch，因此可在无重型依赖环境下单测；
真实推理路径经 ``infer_fn`` 注入或后端惰性创建。
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "half_up",
    "letterbox_meta",
    "unletterbox_box",
    "iou",
    "nms",
    "decode_predictions",
    "normalize_output_rows",
    "Detection",
    "RawDetection",
    "ExclusionRect",
    "DetectorConfig",
    "probe_backends",
    "select_backend",
    "set_cv2_single_thread",
    "YoloDetector",
    "CLASS_MOB",
    "CLASS_DYING",
    "CLASS_DROP",
    "CLASS_PLAYER_L",
    "CLASS_PLAYER_C",
    "CLASS_PLAYER_R",
]

# ---------------------------------------------------------------------------
# 类别常量（Phase 4-1：活怪 / 死亡动画 / 掉落物 / 玩家三向姿态分离）
# ---------------------------------------------------------------------------
CLASS_MOB = "mob"
CLASS_DYING = "dying"
CLASS_DROP = "drop"
CLASS_PLAYER_L = "player_L"
CLASS_PLAYER_C = "player_C"
CLASS_PLAYER_R = "player_R"

DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: CLASS_MOB,
    1: CLASS_DYING,
    2: CLASS_DROP,
    3: CLASS_PLAYER_L,
    4: CLASS_PLAYER_C,
    5: CLASS_PLAYER_R,
}

_BACKEND_CUDA = "cuda_fp16"
_BACKEND_DML = "onnx_dml"
_BACKEND_CPU = "onnx_cpu"
_BACKEND_TORCH = "torch"
_BACKEND_INJECTED = "injected"

_BACKEND_FALLBACK_ORDER: Tuple[str, ...] = (
    _BACKEND_CUDA,
    _BACKEND_DML,
    _BACKEND_CPU,
)

_ORT_PROVIDER_BY_BACKEND: Dict[str, Tuple[str, ...]] = {
    _BACKEND_CUDA: ("CUDAExecutionProvider", "CPUExecutionProvider"),
    _BACKEND_DML: ("DmlExecutionProvider", "CPUExecutionProvider"),
    _BACKEND_CPU: ("CPUExecutionProvider",),
}


# ---------------------------------------------------------------------------
# 几何与后处理（纯 Python）
# ---------------------------------------------------------------------------
def half_up(value: float) -> int:
    """标准半进位：``floor(x + 0.5)``。

    与 ``map_data.minimap_tracker.half_up_scale`` 保持同一舍入语义，
    禁止 Python ``round``（银行家舍入会在 .5 处产生不一致的 1px 偏差）。
    """
    return int(math.floor(float(value) + 0.5))


@dataclass(frozen=True)
class LetterboxMeta:
    """letterbox 变换参数，供反变换精确还原源坐标。"""

    scale: float
    pad_x: int
    pad_y: int
    new_w: int
    new_h: int
    imgsz: int

    def reverse(self, x: float, y: float) -> Tuple[float, float]:
        return ((float(x) - self.pad_x) / self.scale, (float(y) - self.pad_y) / self.scale)


def letterbox_meta(src_w: int, src_h: int, imgsz: int) -> LetterboxMeta:
    """计算等比缩放 + 居中填充参数（半进位，保持长宽比）。"""
    sw, sh, box = int(src_w), int(src_h), int(imgsz)
    if sw <= 0 or sh <= 0 or box <= 0:
        raise ValueError(f"invalid letterbox args: {(src_w, src_h, imgsz)}")
    scale = min(box / float(sw), box / float(sh))
    new_w = max(1, min(box, half_up(sw * scale)))
    new_h = max(1, min(box, half_up(sh * scale)))
    pad_x = (box - new_w) // 2
    pad_y = (box - new_h) // 2
    return LetterboxMeta(
        scale=scale, pad_x=pad_x, pad_y=pad_y, new_w=new_w, new_h=new_h, imgsz=box
    )


def unletterbox_box(
    box: Sequence[float],
    meta: LetterboxMeta,
    src_w: int,
    src_h: int,
) -> Tuple[float, float, float, float]:
    """把 letterbox 坐标系下的 ``(x1,y1,x2,y2)`` 还原并 clamp 到源图。"""
    if len(box) != 4:
        raise ValueError(f"box needs 4 values, got {len(box)}")
    x1, y1 = meta.reverse(box[0], box[1])
    x2, y2 = meta.reverse(box[2], box[3])
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    max_w = float(max(0, int(src_w) - 1))
    max_h = float(max(0, int(src_h) - 1))
    return (
        min(max(x1, 0.0), max_w),
        min(max(y1, 0.0), max_h),
        min(max(x2, 0.0), max_w),
        min(max(y2, 0.0), max_h),
    )


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 ``(x1,y1,x2,y2)`` 的交并比。"""
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def nms(
    detections: Sequence["Detection"],
    iou_thr: float = 0.45,
    *,
    class_aware: bool = True,
    max_det: int = 100,
) -> List["Detection"]:
    """贪心 NMS：按分数降序，抑制同类别（可选全局）高重叠框。"""
    if not detections:
        return []
    ordered = sorted(detections, key=lambda d: (-d.score, d.class_id, d.x1, d.y1))
    kept: List[Detection] = []
    for det in ordered:
        if max_det > 0 and len(kept) >= max_det:
            break
        suppressed = False
        for prev in kept:
            if class_aware and prev.class_id != det.class_id:
                continue
            if iou(det.box, prev.box) >= float(iou_thr):
                suppressed = True
                break
        if not suppressed:
            kept.append(det)
    return kept


@dataclass(frozen=True)
class RawDetection:
    """后端解码（letterbox 坐标系）后的原始框。"""

    class_id: int
    score: float
    cx: float
    cy: float
    w: float
    h: float

    def as_cxcywh(self) -> Tuple[float, float, float, float]:
        return (self.cx, self.cy, self.w, self.h)


def normalize_output_rows(
    output: Any,
    num_classes: int,
    *,
    transpose_fn: Optional[Callable[[Any], Any]] = None,
) -> List[Any]:
    """把后端原始输出规范为「按检测行排列」的嵌套列表。

    两种常见布局：

    * 已转置 ``(1, N, 4+nc)`` —— 直接逐行读取；
    * 未转置 ``(1, 4+nc, N)`` —— 必须先转置。YOLOv8 的 ONNX 默认导出即为此
      形状；若漏转置，行长度不等于 ``4+nc``/``5+nc``，``decode_predictions``
      会静默返回空列表，表现为"画面上没有怪"，属最难排查的静默失效。

    ``transpose_fn`` 供 torch 等后端注入（默认用 numpy）。
    """
    n = int(num_classes)
    if n <= 0:
        raise ValueError("num_classes must be positive")

    rows = output
    shape = getattr(rows, "shape", None)
    expected = (4 + n, 5 + n)
    if shape is not None:
        ndim = getattr(rows, "ndim", 0)
        need_transpose = False
        if ndim == 3 and len(shape) == 3:
            need_transpose = int(shape[2]) not in expected and int(shape[1]) in expected
        elif ndim == 2 and len(shape) == 2:
            # torch 路径 output[0] 取出后为 (4+nc, N)
            need_transpose = int(shape[1]) not in expected and int(shape[0]) in expected
        if need_transpose:
            if transpose_fn is not None:
                rows = transpose_fn(rows)
            else:
                import numpy as np

                rows = np.transpose(rows) if ndim == 2 else np.transpose(rows, (0, 2, 1))

    if hasattr(rows, "tolist"):
        rows = rows.tolist()
    if rows and isinstance(rows[0], list) and rows[0] and isinstance(rows[0][0], list):
        rows = rows[0]
    return rows


def decode_predictions(
    rows: Sequence[Sequence[float]],
    num_classes: int,
    conf_thr: float = 0.35,
    *,
    layout: str = "auto",
) -> List[RawDetection]:
    """解码 YOLOv8 / v5 输出行（纯 Python，输入为 ``.tolist()`` 后的嵌套列表）。

    行格式：
      * v8 ``[cx, cy, w, h, cls_0..cls_{n-1}]``（无 objectness）
      * v5 ``[cx, cy, w, h, obj, cls_0..cls_{n-1}]``

    ``layout="auto"`` 时按行长判定：``len == 4 + n`` 视为 v8，
    ``len == 5 + n`` 视为 v5。坐标单位与输入张量一致（letterbox 像素）。
    """
    n = int(num_classes)
    if n <= 0:
        raise ValueError("num_classes must be positive")
    out: List[RawDetection] = []
    for row in rows:
        values = [float(v) for v in row]
        if len(values) < 4:
            continue
        mode = layout
        if mode == "auto":
            if len(values) == 4 + n:
                mode = "v8"
            elif len(values) == 5 + n:
                mode = "v5"
            else:
                continue
        if mode == "v8":
            cls_start, objectness = 4, 1.0
        elif mode == "v5":
            cls_start, objectness = 5, values[4]
        else:
            raise ValueError(f"unknown layout: {layout!r}")
        scores = values[cls_start : cls_start + n]
        if not scores:
            continue
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        score = scores[best_idx] * objectness
        if score < float(conf_thr):
            continue
        out.append(
            RawDetection(
                class_id=int(best_idx),
                score=float(score),
                cx=values[0],
                cy=values[1],
                w=max(0.0, values[2]),
                h=max(0.0, values[3]),
            )
        )
    return out


# ---------------------------------------------------------------------------
# 检测结果与排除区
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    """源分辨率下的检测框。``label`` 为语义类别名。"""

    class_id: int
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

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

    @property
    def is_player(self) -> bool:
        return self.label in (CLASS_PLAYER_L, CLASS_PLAYER_C, CLASS_PLAYER_R)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "score": round(self.score, 4),
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
        }


@dataclass(frozen=True)
class ExclusionRect:
    """归一化排除区（小地图 / 底部 HUD），避免怪物推理浪费在 UI 上。"""

    nx: float
    ny: float
    nw: float
    nh: float
    tag: str = ""

    def clamp(self) -> "ExclusionRect":
        nx = min(max(float(self.nx), 0.0), 1.0)
        ny = min(max(float(self.ny), 0.0), 1.0)
        nw = min(max(float(self.nw), 0.0), 1.0 - nx)
        nh = min(max(float(self.nh), 0.0), 1.0 - ny)
        return ExclusionRect(nx, ny, nw, nh, self.tag)

    def pixel_rect(self, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        rect = self.clamp()
        x1 = rect.nx * float(frame_w)
        y1 = rect.ny * float(frame_h)
        x2 = (rect.nx + rect.nw) * float(frame_w)
        y2 = (rect.ny + rect.nh) * float(frame_h)
        return (x1, y1, x2, y2)

    def contains_point(self, px: float, py: float, frame_w: int, frame_h: int) -> bool:
        x1, y1, x2, y2 = self.pixel_rect(frame_w, frame_h)
        return x1 <= float(px) <= x2 and y1 <= float(py) <= y2

    def overlap_ratio(self, box: Sequence[float], frame_w: int, frame_h: int) -> float:
        """检测框面积被排除区覆盖的比例（0..1）。"""
        rx1, ry1, rx2, ry2 = self.pixel_rect(frame_w, frame_h)
        bx1, by1, bx2, by2 = (float(v) for v in box)
        iw = min(bx2, rx2) - max(bx1, rx1)
        ih = min(by2, ry2) - max(by1, ry1)
        if iw <= 0.0 or ih <= 0.0:
            return 0.0
        area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        if area <= 0.0:
            return 0.0
        return (iw * ih) / area


def is_excluded(
    det: Detection,
    rects: Sequence[ExclusionRect],
    frame_w: int,
    frame_h: int,
    *,
    center_hit: bool = True,
    min_overlap: float = 0.5,
) -> bool:
    """判断检测框是否落在排除区（中心命中或重叠率超阈）。"""
    for rect in rects:
        if center_hit and rect.contains_point(det.cx, det.cy, frame_w, frame_h):
            return True
        if rect.overlap_ratio(det.box, frame_w, frame_h) >= float(min_overlap):
            return True
    return False


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
@dataclass
class DetectorConfig:
    """检测器配置；字段可被 ``config/bot_config.json`` 的 ``vision`` 段覆盖。"""

    weights_path: str = "models/monster_yolo.onnx"
    imgsz: int = 640
    conf_thr: float = 0.35
    iou_thr: float = 0.45
    max_det: int = 100
    backend: str = "auto"
    half: bool = True
    cuda_graph: bool = False
    class_names: Dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))
    excluded: List[ExclusionRect] = field(
        default_factory=lambda: [
            ExclusionRect(0.0, 0.0, 0.22, 0.30, "minimap"),
            ExclusionRect(0.0, 0.80, 1.0, 0.20, "hud"),
        ]
    )
    keep_dying: bool = True
    log: Callable[[str], None] = field(default=lambda _msg: None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "DetectorConfig":
        """从 ``bot_config.json["vision"]`` 构造；未知键忽略，缺失键用默认值。"""
        cfg = cls()
        if not data:
            return cfg
        if "weights_path" in data:
            cfg.weights_path = str(data["weights_path"])
        for key in ("imgsz", "max_det"):
            if key in data:
                setattr(cfg, key, int(data[key]))
        for key in ("conf_thr", "iou_thr"):
            if key in data:
                setattr(cfg, key, float(data[key]))
        if "backend" in data:
            cfg.backend = str(data["backend"])
        for key in ("half", "cuda_graph", "keep_dying"):
            if key in data:
                setattr(cfg, key, bool(data[key]))
        if "class_names" in data and data["class_names"]:
            cfg.class_names = {int(k): str(v) for k, v in dict(data["class_names"]).items()}
        if "excluded" in data and data["excluded"] is not None:
            rects: List[ExclusionRect] = []
            for item in data["excluded"]:
                rect = dict(item)
                rects.append(
                    ExclusionRect(
                        nx=float(rect.get("nx", 0.0)),
                        ny=float(rect.get("ny", 0.0)),
                        nw=float(rect.get("nw", 0.0)),
                        nh=float(rect.get("nh", 0.0)),
                        tag=str(rect.get("tag", "")),
                    ).clamp()
                )
            cfg.excluded = rects
        return cfg


# ---------------------------------------------------------------------------
# 后端探测与选择（纯函数，便于注入伪造的可用性表）
# ---------------------------------------------------------------------------
def probe_backends(
    *,
    import_hook: Optional[Callable[[str], Any]] = None,
) -> Dict[str, bool]:
    """探测 ``cuda_fp16`` / ``onnx_dml`` / ``onnx_cpu`` / ``torch`` 可用性。"""
    hook = import_hook or __import__

    def _try(name: str) -> Any:
        try:
            return hook(name)
        except Exception:  # noqa: BLE001 - 探测失败即视为不可用
            return None

    available = {_BACKEND_CUDA: False, _BACKEND_DML: False, _BACKEND_CPU: False, _BACKEND_TORCH: False}
    ort = _try("onnxruntime")
    if ort is not None:
        providers = []
        try:
            providers = list(ort.get_available_providers())
        except Exception:  # noqa: BLE001
            providers = []
        available[_BACKEND_CPU] = True
        if "DmlExecutionProvider" in providers:
            available[_BACKEND_DML] = True
        if "CUDAExecutionProvider" in providers:
            available[_BACKEND_CUDA] = True
    torch = _try("torch")
    if torch is not None:
        try:
            available[_BACKEND_TORCH] = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            available[_BACKEND_TORCH] = False
    return available


def select_backend(preferred: str, available: Mapping[str, bool]) -> str:
    """按优先级选择后端；``auto`` 依次尝试 cuda → dml → cpu。"""
    pref = str(preferred or "auto").lower()
    if pref not in ("auto", *_BACKEND_FALLBACK_ORDER, _BACKEND_TORCH):
        raise ValueError(f"unknown backend: {preferred!r}")
    order = _BACKEND_FALLBACK_ORDER if pref == "auto" else (pref,)
    for name in order:
        if name == _BACKEND_TORCH:
            if available.get(_BACKEND_TORCH):
                return name
            continue
        if available.get(name):
            return name
    raise RuntimeError(
        "no usable inference backend: "
        + ", ".join(f"{k}={v}" for k, v in sorted(available.items()))
    )


def set_cv2_single_thread() -> bool:
    """视觉入口统一限制 OpenCV 线程池为 1，返回是否成功设置。"""
    try:
        import cv2  # 延迟导入，缺失时静默返回 False
    except Exception:  # noqa: BLE001
        return False
    try:
        cv2.setNumThreads(1)
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# 检测器
# ---------------------------------------------------------------------------
class YoloDetector:
    """YOLO 检测封装：后端降级 + letterbox 可逆 + 排除区 + 类别过滤 + NMS。

    真实推理路径三种：
      * ``infer_fn(frame_bgr) -> Sequence[Detection|Mapping]``：注入式，
        返回值按**源分辨率像素坐标**解释（单测与自定义后端走此路径）；
      * ``onnxruntime``：自动 letterbox → run → :func:`decode_predictions`
        → 反变换，覆盖 CUDA FP16 / DirectML / CPU 三种 provider；
      * ``torch``：加载 ``.pt`` 权重并以 half 推理（CUDA 可用时）。
    """

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        *,
        infer_fn: Optional[Callable[[Any], Sequence[Any]]] = None,
        session_factory: Optional[Callable[[str, DetectorConfig], Any]] = None,
        available: Optional[Mapping[str, bool]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or DetectorConfig()
        self._infer_fn = infer_fn
        self._session_factory = session_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._session: Any = None
        self._torch_model: Any = None
        self._graph: Any = None
        self._graph_input: Any = None
        self._graph_output: Any = None
        self.last_infer_ms: float = 0.0
        self.inference_count: int = 0
        self.fallback_notes: List[str] = []
        set_cv2_single_thread()

        if infer_fn is not None:
            self.backend = _BACKEND_INJECTED
        else:
            available_map = dict(available) if available is not None else dict(probe_backends())
            preferred = self.config.backend
            try:
                self.backend = select_backend(preferred, available_map)
            except RuntimeError as exc:
                self.backend = _BACKEND_CPU
                self.fallback_notes.append(str(exc))
                self.config.log(f"[yolo] backend unavailable: {exc}")
            if preferred not in ("auto", self.backend):
                note = f"requested {preferred} but using {self.backend}"
                self.fallback_notes.append(note)
                self.config.log(f"[yolo] {note}")

    # -- 后端构建 ----------------------------------------------------------
    @property
    def backend_is_injected(self) -> bool:
        return self._infer_fn is not None

    def _build_session(self) -> Any:
        """惰性创建推理会话（onnxruntime 或 torch）。"""
        if self._session is not None or self._torch_model is not None:
            return self._session if self._session is not None else self._torch_model
        if self._session_factory is not None:
            self._session = self._session_factory(self.backend, self.config)
            return self._session
        if self.backend == _BACKEND_TORCH:
            self._torch_model = self._build_torch_model()
            return self._torch_model
        self._session = self._build_ort_session()
        return self._session

    def _build_ort_session(self) -> Any:  # pragma: no cover - 需 onnxruntime
        import onnxruntime as ort

        providers = list(_ORT_PROVIDER_BY_BACKEND.get(self.backend, ("CPUExecutionProvider",)))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(self.config.weights_path, sess_options=opts, providers=providers)
        return session

    def _build_torch_model(self) -> Any:  # pragma: no cover - 需 torch
        import torch

        model = torch.load(self.config.weights_path, map_location="cuda" if self.config.half else "cpu")
        if hasattr(model, "eval"):
            model.eval()
        if self.config.half and hasattr(model, "half"):
            model = model.half()
        return model

    # -- 预热 --------------------------------------------------------------
    def warmup(self, width: int = 0, height: int = 0, runs: int = 2) -> float:
        """预热推理（首帧 CUDA 初始化/JIT 编译），返回耗时毫秒。"""
        w = int(width) or int(self.config.imgsz)
        h = int(height) or int(self.config.imgsz)
        started = self._clock()
        for _ in range(max(1, int(runs))):
            frame = self._blank_frame(w, h)
            if self.backend_is_injected:
                self._infer_fn(frame)
            else:  # pragma: no cover - 需真实后端
                self.detect(frame)
        elapsed_ms = (self._clock() - started) * 1000.0
        self.config.log(f"[yolo] warmup {runs}x{w}x{h} done in {elapsed_ms:.1f} ms")
        return elapsed_ms

    @staticmethod
    def _blank_frame(width: int, height: int) -> Any:
        """构造空白帧：优先 numpy，缺失时退化为纯 Python 嵌套列表。"""
        try:
            import numpy as np

            return np.zeros((int(height), int(width), 3), dtype=np.uint8)
        except Exception:  # noqa: BLE001 - 无 numpy 时仍可用于注入后端
            return [[[0, 0, 0] for _ in range(int(width))] for _ in range(int(height))]

    def _frame_shape(self, frame: Any) -> Tuple[int, int]:
        shape = getattr(frame, "shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[1]), int(shape[0])
        try:
            if frame and isinstance(frame[0], (list, tuple)):
                row = frame[0]
                return int(len(row)), int(len(frame))
        except Exception:  # noqa: BLE001
            pass
        raise ValueError("cannot infer frame shape from object")

    # -- 推理 --------------------------------------------------------------
    def detect(self, frame: Any) -> List[Detection]:
        """对单帧执行检测，返回源分辨率下过滤后的稳定结果。"""
        width, height = self._frame_shape(frame)
        started = self._clock()
        raw = self._raw_detections(frame, width, height)
        result = self._postprocess(raw, width, height)
        self.last_infer_ms = (self._clock() - started) * 1000.0
        self.inference_count += 1
        return result

    def _raw_detections(self, frame: Any, width: int, height: int) -> List[Detection]:
        if self._infer_fn is not None:
            items = self._infer_fn(frame) or []
            return self._coerce_injected(items, width, height)
        with self._lock:
            session = self._build_session()
        if self.backend == _BACKEND_TORCH:  # pragma: no cover - 需 torch
            return self._infer_torch(session, frame, width, height)
        return self._infer_onnx(session, frame, width, height)  # pragma: no cover

    def _coerce_injected(
        self, items: Sequence[Any], width: int, height: int
    ) -> List[Detection]:
        """归一化注入式返回值：支持 ``Detection`` 与 dict / 元组形态。"""
        out: List[Detection] = []
        names = self.config.class_names
        for item in items:
            if isinstance(item, Detection):
                out.append(item)
                continue
            if isinstance(item, Mapping):
                class_id = int(item.get("class_id", item.get("cls", 0)))
                label = str(item.get("label") or names.get(class_id, f"class_{class_id}"))
                score = float(item.get("score", item.get("conf", 0.0)))
                x1, y1, x2, y2 = self._box_from_mapping(item, width, height)
            elif isinstance(item, (list, tuple)):
                values = [float(v) for v in item]
                # 契约：元组注入形态为 (class_id, score, x1, y1, x2, y2)。
                if len(values) < 6:
                    continue
                class_id = int(values[0])
                score = float(values[1])
                x1, y1, x2, y2 = values[2], values[3], values[4], values[5]
                label = names.get(class_id, f"class_{class_id}")
            else:
                continue
            out.append(
                Detection(
                    class_id=class_id,
                    label=label,
                    score=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return out

    def _box_from_mapping(
        self, item: Mapping[str, Any], width: int, height: int
    ) -> Tuple[float, float, float, float]:
        if all(k in item for k in ("x1", "y1", "x2", "y2")):
            return (
                float(item["x1"]),
                float(item["y1"]),
                float(item["x2"]),
                float(item["y2"]),
            )
        if all(k in item for k in ("cx", "cy", "w", "h")):
            cx, cy = float(item["cx"]), float(item["cy"])
            bw, bh = float(item["w"]) / 2.0, float(item["h"]) / 2.0
            return (cx - bw, cy - bh, cx + bw, cy + bh)
        if all(k in item for k in ("nx1", "ny1", "nx2", "ny2")):
            return (
                float(item["nx1"]) * width,
                float(item["ny1"]) * height,
                float(item["nx2"]) * width,
                float(item["ny2"]) * height,
            )
        return (0.0, 0.0, 0.0, 0.0)

    def _ensure_cuda_graph(self, model: Any, sample: Any) -> Any:  # pragma: no cover - 需 CUDA
        """按需捕获固定矩形输入的 CUDA Graph；不可用或不满足条件时返回 None。

        仅当 ``config.cuda_graph`` 为真、输入位于 CUDA 且形状为固定矩形
        ``(1, 3, imgsz, imgsz)`` 时启用；其余情况走常规前向。
        """
        if not self.config.cuda_graph:
            return None
        import torch

        if self._graph is not None:
            return self._graph
        if not torch.cuda.is_available() or not getattr(sample, "is_cuda", False):
            return None
        expected = (1, 3, int(self.config.imgsz), int(self.config.imgsz))
        if tuple(sample.shape) != expected:
            return None
        dtype = sample.dtype
        static = torch.zeros(expected, dtype=dtype, device=sample.device)
        static.copy_(sample)
        for _ in range(3):
            with torch.no_grad():
                model(static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = model(static)
        self._graph = graph
        self._graph_input = static
        self._graph_output = graph_out
        self.config.log("[yolo] CUDA graph captured for fixed input")
        return self._graph

    def _infer_onnx(  # pragma: no cover - 需 onnxruntime + numpy
        self, session: Any, frame: Any, width: int, height: int
    ) -> List[Detection]:
        import cv2
        import numpy as np

        meta = letterbox_meta(width, height, self.config.imgsz)
        resized = cv2.resize(frame, (meta.new_w, meta.new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((meta.imgsz, meta.imgsz, 3), 114, dtype=np.uint8)
        canvas[meta.pad_y : meta.pad_y + meta.new_h, meta.pad_x : meta.pad_x + meta.new_w] = resized
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: blob})
        num_classes = len(self.config.class_names) or 1
        rows = normalize_output_rows(outputs[0], num_classes)
        raw = decode_predictions(rows, num_classes, self.config.conf_thr)
        out: List[Detection] = []
        for det in raw:
            x1, y1 = meta.reverse(det.cx - det.w / 2.0, det.cy - det.h / 2.0)
            x2, y2 = meta.reverse(det.cx + det.w / 2.0, det.cy + det.h / 2.0)
            bx1, by1, bx2, by2 = unletterbox_box((x1, y1, x2, y2), meta, width, height)
            out.append(
                Detection(
                    class_id=det.class_id,
                    label=self.config.class_names.get(det.class_id, f"class_{det.class_id}"),
                    score=det.score,
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2,
                )
            )
        return out

    def _infer_torch(  # pragma: no cover - 需 torch
        self, model: Any, frame: Any, width: int, height: int
    ) -> List[Detection]:
        import cv2
        import numpy as np
        import torch

        meta = letterbox_meta(width, height, self.config.imgsz)
        resized = cv2.resize(frame, (meta.new_w, meta.new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((meta.imgsz, meta.imgsz, 3), 114, dtype=np.uint8)
        canvas[meta.pad_y : meta.pad_y + meta.new_h, meta.pad_x : meta.pad_x + meta.new_w] = resized
        tensor = torch.from_numpy(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        tensor = tensor.float().div(255.0).unsqueeze(0)
        if self.config.half:
            tensor = tensor.half()
        tensor = tensor.cuda() if torch.cuda.is_available() else tensor
        graph = self._ensure_cuda_graph(model, tensor)
        if graph is not None:
            # 固定矩形输入：把本帧拷入静态缓冲后重放图，避免逐帧内核调度开销。
            self._graph_input.copy_(tensor)
            graph.replay()
            output = self._graph_output
        else:
            with torch.no_grad():
                output = model(tensor)
        torch_classes = len(self.config.class_names) or 1
        raw_output = output[0] if hasattr(output, "__getitem__") else []
        if hasattr(raw_output, "float"):
            # GPU 张量必须先回到 CPU 才能 tolist；对 CPU 张量是安全 no-op
            raw_output = raw_output.float().cpu()
        rows = normalize_output_rows(
            raw_output,
            torch_classes,
            transpose_fn=lambda t: t.transpose(-1, -2),
        )
        raw = decode_predictions(rows, torch_classes, self.config.conf_thr)
        result: List[Detection] = []
        for det in raw:
            x1, y1 = meta.reverse(det.cx - det.w / 2.0, det.cy - det.h / 2.0)
            x2, y2 = meta.reverse(det.cx + det.w / 2.0, det.cy + det.h / 2.0)
            coords = unletterbox_box((x1, y1, x2, y2), meta, width, height)
            result.append(
                Detection(
                    class_id=det.class_id,
                    label=self.config.class_names.get(det.class_id, f"class_{det.class_id}"),
                    score=det.score,
                    x1=coords[0],
                    y1=coords[1],
                    x2=coords[2],
                    y2=coords[3],
                )
            )
        return result

    # -- 后处理 ------------------------------------------------------------
    def _postprocess(
        self, detections: Sequence[Detection], width: int, height: int
    ) -> List[Detection]:
        cfg = self.config
        kept: List[Detection] = []
        for det in detections:
            if det.score < cfg.conf_thr:
                continue
            if not cfg.keep_dying and det.label == CLASS_DYING:
                continue
            clamped = self._clamp_detection(det, width, height)
            if clamped.width <= 0.5 or clamped.height <= 0.5:
                continue
            if cfg.excluded and is_excluded(clamped, cfg.excluded, width, height):
                continue
            kept.append(clamped)
        return nms(kept, cfg.iou_thr, class_aware=True, max_det=cfg.max_det)

    @staticmethod
    def _clamp_detection(det: Detection, width: int, height: int) -> Detection:
        max_w = float(max(0, width - 1))
        max_h = float(max(0, height - 1))
        x1 = min(max(det.x1, 0.0), max_w)
        x2 = min(max(det.x2, 0.0), max_w)
        y1 = min(max(det.y1, 0.0), max_h)
        y2 = min(max(det.y2, 0.0), max_h)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return Detection(det.class_id, det.label, det.score, x1, y1, x2, y2)

    # -- 便捷查询 ----------------------------------------------------------
    def detect_by_label(self, frame: Any, label: str) -> List[Detection]:
        return [d for d in self.detect(frame) if d.label == label]

    def live_mobs(self, frame: Any) -> List[Detection]:
        """活怪列表（排除 dying 与掉落物），供战斗层直接消费。"""
        return [d for d in self.detect(frame) if d.label == CLASS_MOB]
