"""vision/status_bar_reader.py
=====================================================================
血/蓝/经验状态条读取（Phase 4-3 / Status Bar + EXP Rate）。

严格兑现 SKILL.md Step 3 / Phase 4-3 的硬性要求：

1. **归一化 ROI**：底部 HUD 区域以 ``nx/ny/nw/nh`` 归一化存储，
   支持用户选择或自动探测；像素换算严格校验有限性与边界，
   非法 ROI 一律返回 ``None`` 而不是抛出；
2. **10 Hz 快速 HSV 测色**：按条带中位行采样，统计命中色域的列占比得到
   HP/MP/EXP 百分比，近零延迟；不依赖 OCR 即可驱动血蓝判断；
3. **解耦低频 OCR**：OCR 独立降频（默认 1 Hz、首次 10 s 标定窗口）运行，
   用于补齐精确分母（HP/MP 上限）与 EXP 整数；主循环只在
   ``needs_ocr()`` 为真时提交一次任务，绝不阻塞；
4. **异常值/数字插入拒绝**：OCR 文本解析容忍千分位与全角数字，拒绝
   非数字噪声；数值侧用中位数与跳变比双重门控，剔除“多识别一位”的
   错误（例如 ``12345`` 被读成 ``123456``）；
5. **10 分钟滚动 EXP/h**：``ExpRateTracker`` 维护滚动窗口，
   输出 EXP/h、EXP/min 与本次狩猎时长，等级提升（EXP 归零）自动新开一段。

颜色测量、数值门控与速率统计全部纯 Python；HSV 行采样经
``row_reader`` 注入（默认惰性使用 cv2/numpy）。
"""

from __future__ import annotations

import math
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from .yolo_detector import set_cv2_single_thread

__all__ = [
    "HsvRange",
    "BarRanges",
    "DEFAULT_RANGES",
    "StatusRoi",
    "StatusBarConfig",
    "StatusReading",
    "Calibration",
    "hsv_in_ranges",
    "bar_fill_ratio",
    "parse_int_lenient",
    "parse_pair",
    "band_rect",
    "ExpRateTracker",
    "OcrCalibration",
    "StatusBarReader",
]

HsvTriple = Tuple[float, float, float]
HsvRange = Tuple[HsvTriple, HsvTriple]


# ---------------------------------------------------------------------------
# 色域
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BarRanges:
    """三种条的 HSV 色域（每色域为 ``[(lo, hi), ...]``，支持色相环绕）。"""

    hp: Tuple[HsvRange, ...]
    mp: Tuple[HsvRange, ...]
    exp: Tuple[HsvRange, ...]

    def ranges_for(self, bar: str) -> Tuple[HsvRange, ...]:
        key = bar.lower()
        if key == "hp":
            return self.hp
        if key == "mp":
            return self.mp
        if key == "exp":
            return self.exp
        raise ValueError(f"unknown bar: {bar!r}")


# OpenCV HSV：H∈[0,180), S/V∈[0,255]。红色在色相轴两端，故 HP 两段。
DEFAULT_RANGES = BarRanges(
    hp=(((0.0, 80.0, 60.0), (12.0, 255.0, 255.0)), ((168.0, 80.0, 60.0), (180.0, 255.0, 255.0))),
    mp=(((100.0, 70.0, 60.0), (132.0, 255.0, 255.0)),),
    exp=(((18.0, 60.0, 90.0), (48.0, 255.0, 255.0)),),
)


def hsv_in_ranges(hsv: Sequence[float], ranges: Sequence[HsvRange]) -> bool:
    """单个 HSV 采样是否落在任一色域内。"""
    if len(hsv) < 3:
        return False
    h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])
    for lo, hi in ranges:
        if (
            float(lo[0]) <= h <= float(hi[0])
            and float(lo[1]) <= s <= float(hi[1])
            and float(lo[2]) <= v <= float(hi[2])
        ):
            return True
    return False


def bar_fill_ratio(row_hsv: Sequence[Sequence[float]], ranges: Sequence[HsvRange]) -> float:
    """条带命中占比（0..1）：命中采样数 / 有效采样数。

    采用占比而非“从左连续”判定，可容忍条带两端的描边高亮与掉血后的
    残留渐变；``row_hsv`` 为空时返回 0。
    """
    if not row_hsv:
        return 0.0
    matched = 0
    valid = 0
    for sample in row_hsv:
        if len(sample) < 3:
            continue
        valid += 1
        if hsv_in_ranges(sample, ranges):
            matched += 1
    if valid == 0:
        return 0.0
    return matched / float(valid)


# ---------------------------------------------------------------------------
# ROI
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StatusRoi:
    """归一化 HUD ROI；构造时自动 clamp 并校验有限性。"""

    nx: float = 0.06
    ny: float = 0.83
    nw: float = 0.30
    nh: float = 0.10

    def is_valid(self) -> bool:
        values = (self.nx, self.ny, self.nw, self.nh)
        if any(not math.isfinite(float(v)) for v in values):
            return False
        return self.nw > 0.0 and self.nh > 0.0

    def clamped(self) -> "StatusRoi":
        nx = min(max(float(self.nx), 0.0), 1.0)
        ny = min(max(float(self.ny), 0.0), 1.0)
        nw = min(max(float(self.nw), 0.0), 1.0 - nx)
        nh = min(max(float(self.nh), 0.0), 1.0 - ny)
        return StatusRoi(nx, ny, nw, nh)

    def pixel_rect(
        self, frame_w: int, frame_h: int, *, min_w: int = 8, min_h: int = 3
    ) -> Optional[Tuple[int, int, int, int]]:
        """换算为像素矩形；配置越界、非有限或过小一律返回 ``None``。

        这里刻意**不**静默裁剪越界 ROI：状态条位置配错会导致读到画面其它
        区域并给出错误血蓝比例，因此宁可报无效让上层回退到默认 ROI。
        """
        if not self.is_valid():
            return None
        values = (float(self.nx), float(self.ny), float(self.nw), float(self.nh))
        if any(v < 0.0 or v > 1.0 for v in values):
            return None
        if self.nx + self.nw > 1.0 + 1e-9 or self.ny + self.nh > 1.0 + 1e-9:
            return None
        fw, fh = int(frame_w), int(frame_h)
        if fw <= 0 or fh <= 0:
            return None
        rect = self.clamped()
        x = int(round(rect.nx * fw))
        y = int(round(rect.ny * fh))
        w = int(round(rect.nw * fw))
        h = int(round(rect.nh * fh))
        if x < 0 or y < 0 or x + w > fw or y + h > fh:
            return None
        if w < int(min_w) or h < int(min_h):
            return None
        return (x, y, w, h)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "StatusRoi":
        if not data:
            return cls()
        return cls(
            nx=float(data.get("nx", 0.06)),
            ny=float(data.get("ny", 0.83)),
            nw=float(data.get("nw", 0.30)),
            nh=float(data.get("nh", 0.10)),
        )


def band_rect(
    rect: Tuple[int, int, int, int], band: Tuple[float, float]
) -> Tuple[int, int, int, int]:
    """把 ROI 按垂直比例切出子条带 ``(x, y, w, h)``。"""
    x, y, w, h = rect
    lo = min(max(float(band[0]), 0.0), 1.0)
    hi = min(max(float(band[1]), 0.0), 1.0)
    if hi <= lo:
        hi = min(1.0, lo + 0.01)
    by = y + int(round(h * lo))
    bh = max(1, int(round(h * (hi - lo))))
    if by + bh > y + h:
        bh = max(1, (y + h) - by)
    return (x, by, w, bh)


# ---------------------------------------------------------------------------
# 配置与结果
# ---------------------------------------------------------------------------
@dataclass
class StatusBarConfig:
    """状态条配置；``bot_config.json["status_bar"]`` 可直接映射。"""

    roi: StatusRoi = field(default_factory=StatusRoi)
    hp_band: Tuple[float, float] = (0.0, 0.34)
    mp_band: Tuple[float, float] = (0.34, 0.67)
    exp_band: Tuple[float, float] = (0.67, 1.0)
    ranges: BarRanges = field(default_factory=lambda: DEFAULT_RANGES)
    read_hz: float = 10.0
    samples_per_bar: int = 24
    ocr_interval_s: float = 1.0
    calibration_window_s: float = 10.0
    ocr_max_jump_ratio: float = 3.0
    ocr_reject_ratio: float = 0.45
    exp_window_s: float = 600.0
    log: Callable[[str], None] = field(default=lambda _m: None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "StatusBarConfig":
        cfg = cls()
        if not data:
            return cfg
        if "roi" in data:
            cfg.roi = StatusRoi.from_dict(dict(data["roi"] or {}))
        for key in ("hp_band", "mp_band", "exp_band"):
            if key in data and data[key]:
                pair = tuple(float(v) for v in data[key])
                if len(pair) == 2:
                    setattr(cfg, key, (pair[0], pair[1]))
        for key in ("read_hz", "ocr_interval_s", "calibration_window_s", "exp_window_s"):
            if key in data:
                setattr(cfg, key, float(data[key]))
        if "samples_per_bar" in data:
            cfg.samples_per_bar = int(data["samples_per_bar"])
        for key in ("ocr_max_jump_ratio", "ocr_reject_ratio"):
            if key in data:
                setattr(cfg, key, float(data[key]))
        if "ranges" in data and data["ranges"]:
            rng = dict(data["ranges"])

            def _parse(name: str, fallback: Tuple[HsvRange, ...]) -> Tuple[HsvRange, ...]:
                raw = rng.get(name)
                if not raw:
                    return fallback
                parsed: List[HsvRange] = []
                for item in raw:
                    lo, hi = item
                    parsed.append(
                        (
                            (float(lo[0]), float(lo[1]), float(lo[2])),
                            (float(hi[0]), float(hi[1]), float(hi[2])),
                        )
                    )
                return tuple(parsed) or fallback

            cfg.ranges = BarRanges(
                hp=_parse("hp", DEFAULT_RANGES.hp),
                mp=_parse("mp", DEFAULT_RANGES.mp),
                exp=_parse("exp", DEFAULT_RANGES.exp),
            )
        return cfg


@dataclass(frozen=True)
class StatusReading:
    """一次状态读取快照。"""

    hp_pct: float = 0.0
    mp_pct: float = 0.0
    exp_pct: float = 0.0
    hp: int = 0
    mp: int = 0
    hp_max: int = 0
    mp_max: int = 0
    exp: int = -1
    exp_per_hour: float = 0.0
    exp_per_min: float = 0.0
    session_s: float = 0.0
    confidence: float = 0.0
    source: str = "none"
    now: float = 0.0

    @property
    def hp_ratio(self) -> float:
        return self.hp_pct / 100.0

    @property
    def mp_ratio(self) -> float:
        return self.mp_pct / 100.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "hp_pct": round(self.hp_pct, 1),
            "mp_pct": round(self.mp_pct, 1),
            "exp_pct": round(self.exp_pct, 1),
            "hp": self.hp,
            "mp": self.mp,
            "hp_max": self.hp_max,
            "mp_max": self.mp_max,
            "exp": self.exp,
            "exp_per_hour": round(self.exp_per_hour, 1),
            "exp_per_min": round(self.exp_per_min, 1),
            "session_s": round(self.session_s, 1),
            "confidence": round(self.confidence, 3),
            "source": self.source,
        }


@dataclass(frozen=True)
class Calibration:
    """OCR 标定结果：精确分母与 EXP 整数。"""

    hp_max: int = 0
    mp_max: int = 0
    exp: int = -1
    confidence: float = 0.0
    samples: int = 0
    note: str = ""

    @property
    def ready(self) -> bool:
        return self.confidence > 0.0


# ---------------------------------------------------------------------------
# 文本解析与异常值门控
# ---------------------------------------------------------------------------
def parse_int_lenient(text: Any) -> Optional[int]:
    """宽松解析 OCR 整数：容忍千分位、空格、全角数字与常见分隔符。

    明确拒绝：空串、非数字噪声、负数、超长（>9 位）串。
    """
    if text is None:
        return None
    raw = unicodedata.normalize("NFKC", str(text)).strip()
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace(" ", "").replace("_", "").replace("　", "")
    if not cleaned:
        return None
    if cleaned[0] in "+-":
        return None
    if not cleaned.isdigit():
        return None
    if len(cleaned) > 9:
        return None
    return int(cleaned)


def parse_pair(text: Any) -> Tuple[Optional[int], Optional[int]]:
    """解析 ``cur/max`` 形态（如 ``"1234/5678"``）；单值时第二项为 ``None``。"""
    if text is None:
        return (None, None)
    raw = unicodedata.normalize("NFKC", str(text)).strip()
    if not raw:
        return (None, None)
    for sep in ("/", "／"):
        if sep in raw:
            left, right = raw.split(sep, 1)
            return (parse_int_lenient(left), parse_int_lenient(right))
    return (parse_int_lenient(raw), None)


class OcrCalibration:
    """低频 OCR 标定器：分母校准 + EXP 异常值/数字插入拒绝。"""

    def __init__(self, config: Optional[StatusBarConfig] = None) -> None:
        self.config = config or StatusBarConfig()
        self._hp_max = 0
        self._mp_max = 0
        self._exp: int = -1
        self._exp_history: Deque[int] = deque(maxlen=5)
        self._hp_samples: List[int] = []
        self._mp_samples: List[int] = []
        self._started_at: Optional[float] = None
        self._samples = 0
        self.rejected = 0
        self.note = ""

    def reset(self) -> None:
        self._hp_max = 0
        self._mp_max = 0
        self._exp = -1
        self._exp_history.clear()
        self._hp_samples.clear()
        self._mp_samples.clear()
        self._started_at = None
        self._samples = 0
        self.rejected = 0
        self.note = ""

    @property
    def exp(self) -> int:
        return self._exp

    def snapshot(self) -> Calibration:
        """当前标定快照（置信度按分母与 EXP 两项各占 0.5 计）。"""
        confidence = 0.0
        if self._hp_max > 0:
            confidence += 0.5
        if self._exp >= 0:
            confidence += 0.5
        return Calibration(
            hp_max=self._hp_max,
            mp_max=self._mp_max,
            exp=self._exp,
            confidence=min(1.0, confidence),
            samples=self._samples,
            note=self.note,
        )

    def observe(
        self,
        now: float,
        *,
        hp_text: Any = None,
        mp_text: Any = None,
        exp_text: Any = None,
    ) -> Calibration:
        """吸收一次 OCR 结果；返回当前标定快照（永不抛异常）。"""
        current = float(now)
        if self._started_at is None:
            self._started_at = current
        self._samples += 1
        in_window = (current - self._started_at) <= float(self.config.calibration_window_s)

        hp_cur, hp_max = parse_pair(hp_text)
        mp_cur, mp_max = parse_pair(mp_text)
        if hp_max:
            self._hp_max = max(self._hp_max, hp_max)
        elif hp_cur and in_window:
            self._hp_samples.append(hp_cur)
            if len(self._hp_samples) >= 3:
                self._hp_max = max(self._hp_max, max(self._hp_samples))
        if mp_max:
            self._mp_max = max(self._mp_max, mp_max)
        elif mp_cur and in_window:
            self._mp_samples.append(mp_cur)
            if len(self._mp_samples) >= 3:
                self._mp_max = max(self._mp_max, max(self._mp_samples))

        exp_value = parse_int_lenient(exp_text)
        if exp_value is not None:
            self._accept_exp(exp_value)

        confidence = 0.0
        if self._hp_max > 0:
            confidence += 0.5
        if self._exp >= 0:
            confidence += 0.5
        return Calibration(
            hp_max=self._hp_max,
            mp_max=self._mp_max,
            exp=self._exp,
            confidence=min(1.0, confidence),
            samples=self._samples,
            note=self.note,
        )

    def _accept_exp(self, value: int) -> None:
        """EXP 接受策略：拒绝跳变（数字插入）与中位数离群。"""
        if value < 0:
            return
        if self._exp < 0:
            self._exp = value
            self._exp_history.append(value)
            return
        if value < self._exp:
            # 等级提升或换角色：EXP 归零，重新开窗。
            self.note = f"exp reset {self._exp} -> {value}"
            self._exp = value
            self._exp_history.clear()
            self._exp_history.append(value)
            return
        jump_ratio = (value / float(max(1, self._exp))) if self._exp > 0 else float("inf")
        if jump_ratio > float(self.config.ocr_max_jump_ratio) and self._exp > 0:
            self.rejected += 1
            self.note = f"reject exp jump x{jump_ratio:.1f}"
            return
        if len(self._exp_history) >= 3:
            ordered = sorted(self._exp_history)
            median = float(ordered[len(ordered) // 2])
            if median > 0 and abs(value - median) / median > float(self.config.ocr_reject_ratio):
                self.rejected += 1
                self.note = f"reject exp outlier {value} vs median {median:.0f}"
                return
        self._exp = value
        self._exp_history.append(value)


# ---------------------------------------------------------------------------
# EXP 速率
# ---------------------------------------------------------------------------
class ExpRateTracker:
    """10 分钟滚动 EXP/h、EXP/min 与狩猎时长统计。"""

    def __init__(self, window_s: float = 600.0, *, min_span_s: float = 5.0) -> None:
        self.window_s = max(1.0, float(window_s))
        self.min_span_s = max(0.1, float(min_span_s))
        self._samples: Deque[Tuple[float, int]] = deque()
        self._session_start: Optional[float] = None
        self._last_exp: int = -1
        self.resets = 0

    def reset(self) -> None:
        self._samples.clear()
        self._session_start = None
        self._last_exp = -1

    def add(self, now: float, exp: int) -> None:
        """记录 EXP 采样；负值忽略，回落视为新一段狩猎。"""
        if exp is None or int(exp) < 0:
            return
        current = float(now)
        value = int(exp)
        if self._session_start is None:
            self._session_start = current
        if self._last_exp >= 0 and value < self._last_exp:
            # EXP 归零：等级提升，重开窗口。
            self.resets += 1
            self._samples.clear()
            self._session_start = current
        self._last_exp = value
        self._samples.append((current, value))
        cutoff = current - self.window_s
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _span(self, now: float) -> Tuple[Optional[Tuple[float, int]], Optional[Tuple[float, int]], float]:
        if len(self._samples) < 2:
            return (None, None, 0.0)
        first = self._samples[0]
        last = self._samples[-1]
        span = float(last[0] - first[0])
        if span < self.min_span_s:
            return (None, None, span)
        return (first, last, span)

    def rate_per_hour(self, now: Optional[float] = None) -> float:
        first, last, span = self._span(float(now) if now is not None else time.monotonic())
        if first is None or last is None or span <= 0.0:
            return 0.0
        return (last[1] - first[1]) / span * 3600.0

    def rate_per_min(self, now: Optional[float] = None) -> float:
        return self.rate_per_hour(now) / 60.0

    def session_seconds(self, now: Optional[float] = None) -> float:
        if self._session_start is None:
            return 0.0
        current = float(now) if now is not None else time.monotonic()
        return max(0.0, current - self._session_start)

    def as_dict(self, now: Optional[float] = None) -> Dict[str, float]:
        return {
            "exp_per_hour": round(self.rate_per_hour(now), 1),
            "exp_per_min": round(self.rate_per_min(now), 1),
            "session_s": round(self.session_seconds(now), 1),
            "samples": len(self._samples),
        }


# ---------------------------------------------------------------------------
# 读取器
# ---------------------------------------------------------------------------
class StatusBarReader:
    """10 Hz 状态条读取 + 解耦 OCR 调度。

    ``row_reader(frame, rect) -> Sequence[(h, s, v)]`` 注入 HSV 行采样；
    缺省实现惰性使用 cv2/numpy（一次转换整行），无库时返回空序列，
    读取器自动降级为“沿用上次百分比”。
    """

    def __init__(
        self,
        config: Optional[StatusBarConfig] = None,
        *,
        row_reader: Optional[Callable[[Any, Tuple[int, int, int, int]], Sequence[Sequence[float]]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or StatusBarConfig()
        self._row_reader = row_reader
        self._clock = clock
        self._calibration = OcrCalibration(self.config)
        self._exp_rate = ExpRateTracker(self.config.exp_window_s)
        self._last_poll: Optional[float] = None
        self._last_ocr: Optional[float] = None
        self._hp_pct = 0.0
        self._mp_pct = 0.0
        self._exp_pct = 0.0
        self._reading = StatusReading()
        self._frame_w = 0
        self._frame_h = 0
        self.metrics = {"polls": 0, "ocr_requests": 0, "empty_rows": 0}
        set_cv2_single_thread()

    @property
    def calibration(self) -> Calibration:
        return self._calibration.snapshot()

    @property
    def exp_rate(self) -> ExpRateTracker:
        return self._exp_rate

    def reset(self) -> None:
        self._calibration.reset()
        self._exp_rate.reset()
        self._last_poll = None
        self._last_ocr = None
        self._hp_pct = 0.0
        self._mp_pct = 0.0
        self._exp_pct = 0.0
        self._reading = StatusReading()

    # -- 主入口 ------------------------------------------------------------
    def poll(self, frame: Any, now: Optional[float] = None) -> StatusReading:
        """按 10 Hz 节流读取条带；未到采样间隔时返回上次快照。"""
        current = self._clock() if now is None else float(now)
        min_dt = 1.0 / max(1.0, float(self.config.read_hz))
        if self._last_poll is not None and (current - self._last_poll) < (min_dt * 0.9):
            return self._reading
        self._last_poll = current
        self.metrics["polls"] += 1

        self._frame_w, self._frame_h = _shape_of(frame, self._frame_w, self._frame_h)
        rect = self.config.roi.pixel_rect(self._frame_w, self._frame_h)
        if rect is None:
            self.config.log("[status] invalid ROI, skip read")
            return self._reading

        hp_row = self._read_row(frame, band_rect(rect, self.config.hp_band))
        mp_row = self._read_row(frame, band_rect(rect, self.config.mp_band))
        exp_row = self._read_row(frame, band_rect(rect, self.config.exp_band))

        hp_pct = bar_fill_ratio(hp_row, self.config.ranges.hp) * 100.0
        mp_pct = bar_fill_ratio(mp_row, self.config.ranges.mp) * 100.0
        exp_pct = bar_fill_ratio(exp_row, self.config.ranges.exp) * 100.0
        sources: List[str] = []
        if hp_row:
            self._hp_pct = hp_pct
            sources.append("hp")
        if mp_row:
            self._mp_pct = mp_pct
            sources.append("mp")
        if exp_row:
            self._exp_pct = exp_pct
            sources.append("exp")
        else:
            self.metrics["empty_rows"] += 1

        calib = self.calibration
        hp_max = calib.hp_max
        mp_max = calib.mp_max
        hp = int(round(self._hp_pct / 100.0 * hp_max)) if hp_max > 0 else 0
        mp = int(round(self._mp_pct / 100.0 * mp_max)) if mp_max > 0 else 0
        exp_value = calib.exp
        if exp_value >= 0:
            self._exp_rate.add(current, exp_value)
        confidence = 0.0
        if sources:
            confidence = min(1.0, 0.5 + 0.5 * (len(sources) / 3.0))
        if calib.confidence > 0:
            confidence = min(1.0, confidence + 0.2)
        self._reading = StatusReading(
            hp_pct=self._hp_pct,
            mp_pct=self._mp_pct,
            exp_pct=self._exp_pct,
            hp=hp,
            mp=mp,
            hp_max=hp_max,
            mp_max=mp_max,
            exp=exp_value,
            exp_per_hour=self._exp_rate.rate_per_hour(current),
            exp_per_min=self._exp_rate.rate_per_min(current),
            session_s=self._exp_rate.session_seconds(current),
            confidence=confidence,
            source="+".join(sources) if sources else "none",
            now=current,
        )
        return self._reading

    # -- OCR 调度 ----------------------------------------------------------
    def needs_ocr(self, now: Optional[float] = None) -> bool:
        """是否需要提交一次低频 OCR（1 Hz 常规 + 10 s 标定窗口内加密）。"""
        current = self._clock() if now is None else float(now)
        if self._last_ocr is None:
            return True
        interval = float(self.config.ocr_interval_s)
        calib = self.calibration
        if calib.hp_max <= 0 or calib.exp < 0:
            interval = min(interval, float(self.config.calibration_window_s) / 10.0)
        return (current - self._last_ocr) >= max(0.1, interval)

    def mark_ocr_dispatched(self, now: Optional[float] = None) -> None:
        self._last_ocr = self._clock() if now is None else float(now)
        self.metrics["ocr_requests"] += 1

    def apply_ocr(
        self,
        now: float,
        *,
        hp_text: Any = None,
        mp_text: Any = None,
        exp_text: Any = None,
    ) -> Calibration:
        """吸收 OCR 文本并刷新快照（读条百分比不受影响）。"""
        calib = self._calibration.observe(
            now, hp_text=hp_text, mp_text=mp_text, exp_text=exp_text
        )
        if calib.exp >= 0:
            self._exp_rate.add(float(now), calib.exp)
        self._reading = StatusReading(
            hp_pct=self._reading.hp_pct,
            mp_pct=self._reading.mp_pct,
            exp_pct=self._reading.exp_pct,
            hp=int(round(self._reading.hp_pct / 100.0 * calib.hp_max)) if calib.hp_max else 0,
            mp=int(round(self._reading.mp_pct / 100.0 * calib.mp_max)) if calib.mp_max else 0,
            hp_max=calib.hp_max,
            mp_max=calib.mp_max,
            exp=calib.exp,
            exp_per_hour=self._exp_rate.rate_per_hour(float(now)),
            exp_per_min=self._exp_rate.rate_per_min(float(now)),
            session_s=self._exp_rate.session_seconds(float(now)),
            confidence=self._reading.confidence,
            source=self._reading.source,
            now=self._reading.now,
        )
        return calib

    # -- 采样 --------------------------------------------------------------
    def _read_row(
        self, frame: Any, rect: Tuple[int, int, int, int]
    ) -> Sequence[Sequence[float]]:
        if self._row_reader is not None:
            try:
                return self._row_reader(frame, rect) or []
            except Exception as exc:  # noqa: BLE001
                self.config.log(f"[status] row reader failed: {exc}")
                return []
        return _cv2_row_reader(frame, rect, int(self.config.samples_per_bar))


# ---------------------------------------------------------------------------
# 默认 HSV 行采样（惰性 cv2/numpy）
# ---------------------------------------------------------------------------
def _cv2_row_reader(
    frame: Any,
    rect: Tuple[int, int, int, int],
    samples: int,
) -> Sequence[Sequence[float]]:  # pragma: no cover - 需 cv2 + numpy
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return []
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return []
    mid_y = y + h // 2
    try:
        band = frame[y : y + h, x : x + w]
        if getattr(band, "size", 0) == 0:
            return []
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    except Exception:  # noqa: BLE001
        return []
    count = max(2, int(samples))
    step = max(1, w // count)
    out: List[Tuple[int, int, int]] = []
    row = hsv[mid_y - y]
    for i in range(0, w, step):
        pixel = row[i]
        out.append((int(pixel[0]), int(pixel[1]), int(pixel[2])))
    return out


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
