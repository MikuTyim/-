"""vision/facing_detector.py
=====================================================================
玩家朝向估计（Phase 4-2 / Visual Facing）。

严格兑现 SKILL.md Step 3 / Phase 4-2 的硬性要求：

1. **独立于定位源**：朝向只依赖视觉观测（YOLO 三向姿态类别、镜像模板
   匹配分、运动方向迟滞），不与小地图定位结果耦合，转身/被击退后仍能
   在数帧内纠正；
2. **多信号融合**：姿态类别给强先验，镜像 HOG/模板分差给方向证据，
   水平速度给弱先验；三者按置信度加权投票，缺信号时自动降权；
3. **迟滞防抖**：候选朝向必须持续 ``switch_dwell_s`` 且置信度不低于
   ``min_switch_confidence`` 才真正翻转，避免击退/受击动画造成左右抖动，
   从而把“反向单体施法”降到最低；
4. **失效可解释**：长时间无有效信号时返回 ``UNKNOWN`` 并给出
   ``source`` 与 ``confidence``，交由战斗层选择保守策略。

融合、迟滞与投票逻辑全部纯 Python，无 numpy/cv2 依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Optional, Tuple

from .yolo_detector import CLASS_PLAYER_C, CLASS_PLAYER_L, CLASS_PLAYER_R

__all__ = [
    "Facing",
    "FacingEstimate",
    "FacingConfig",
    "FacingDetector",
    "pose_to_facing",
    "fuse_signals",
    "FACING_TO_POSE",
]


class Facing(str, Enum):
    """角色朝向。"""

    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"

    @property
    def sign(self) -> int:
        return {Facing.LEFT: -1, Facing.RIGHT: 1}.get(self, 0)


FACING_TO_POSE: Dict[Facing, str] = {
    Facing.LEFT: CLASS_PLAYER_L,
    Facing.RIGHT: CLASS_PLAYER_R,
}


def pose_to_facing(pose_label: Optional[str]) -> Tuple[Facing, float]:
    """YOLO 玩家姿态类别 -> ``(朝向, 置信权重)``；``player_C`` 为中性无票。"""
    if pose_label == CLASS_PLAYER_L:
        return (Facing.LEFT, 1.0)
    if pose_label == CLASS_PLAYER_R:
        return (Facing.RIGHT, 1.0)
    return (Facing.UNKNOWN, 0.0)


@dataclass(frozen=True)
class FacingEstimate:
    """一次朝向估计结果。"""

    facing: Facing = Facing.UNKNOWN
    confidence: float = 0.0
    source: str = "none"
    switched: bool = False
    now: float = 0.0

    @property
    def is_known(self) -> bool:
        return self.facing is not Facing.UNKNOWN

    def as_dict(self) -> Dict[str, object]:
        return {
            "facing": self.facing.value,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "switched": self.switched,
        }


@dataclass
class FacingConfig:
    """融合与迟滞参数。"""

    pose_weight: float = 0.55
    template_weight: float = 0.35
    motion_weight: float = 0.10
    template_min_margin: float = 0.08
    template_full_margin: float = 0.30
    motion_deadband_px: float = 6.0
    motion_full_speed: float = 120.0
    switch_dwell_s: float = 0.12
    min_switch_confidence: float = 0.35
    unknown_timeout_s: float = 0.60
    log: Callable[[str], None] = field(default=lambda _m: None, repr=False, compare=False)


def _template_evidence(
    left_score: Optional[float],
    right_score: Optional[float],
    cfg: FacingConfig,
) -> Tuple[Facing, float]:
    """镜像模板分差 -> ``(朝向, 0..1 置信度)``。"""
    if left_score is None or right_score is None:
        return (Facing.UNKNOWN, 0.0)
    lv, rv = float(left_score), float(right_score)
    margin = lv - rv
    if abs(margin) < float(cfg.template_min_margin):
        return (Facing.UNKNOWN, 0.0)
    span = max(1e-6, float(cfg.template_full_margin) - float(cfg.template_min_margin))
    confidence = min(1.0, max(0.0, (abs(margin) - float(cfg.template_min_margin)) / span))
    # 保底置信度：刚过阈值的证据也应略高于 0。
    confidence = max(confidence, 0.25)
    return (Facing.LEFT if margin > 0.0 else Facing.RIGHT, confidence)


def _motion_evidence(vx: float, cfg: FacingConfig) -> Tuple[Facing, float]:
    """水平速度 -> ``(朝向, 0..1 置信度)``；死区内无票。"""
    speed = abs(float(vx))
    if speed < float(cfg.motion_deadband_px):
        return (Facing.UNKNOWN, 0.0)
    span = max(1e-6, float(cfg.motion_full_speed) - float(cfg.motion_deadband_px))
    confidence = min(1.0, (speed - float(cfg.motion_deadband_px)) / span)
    confidence = max(confidence, 0.2)
    return (Facing.LEFT if vx < 0 else Facing.RIGHT, confidence)


def fuse_signals(
    pose_label: Optional[str],
    template_left: Optional[float],
    template_right: Optional[float],
    vx: float,
    cfg: Optional[FacingConfig] = None,
) -> Tuple[Facing, float, str]:
    """加权投票融合三路信号。

    返回 ``(朝向, 置信度, 来源描述)``；置信度为 ``|加权票和| / 有效权重和``，
    因此单一信号源也能给出接近 1 的置信度，而相互矛盾时自然下降。
    """
    config = cfg or FacingConfig()
    votes: list = []

    pose_facing, pose_conf = pose_to_facing(pose_label)
    if pose_facing is not Facing.UNKNOWN and pose_conf > 0.0:
        votes.append(("pose", pose_facing, float(config.pose_weight) * pose_conf))

    tpl_facing, tpl_conf = _template_evidence(template_left, template_right, config)
    if tpl_facing is not Facing.UNKNOWN:
        votes.append(("template", tpl_facing, float(config.template_weight) * tpl_conf))

    mot_facing, mot_conf = _motion_evidence(vx, config)
    if mot_facing is not Facing.UNKNOWN:
        votes.append(("motion", mot_facing, float(config.motion_weight) * mot_conf))

    if not votes:
        return (Facing.UNKNOWN, 0.0, "none")

    signed = sum(direction.sign * weight for _src, direction, weight in votes)
    total = sum(weight for _src, _direction, weight in votes)
    confidence = 0.0 if total <= 0.0 else min(1.0, abs(signed) / total)
    sources = "+".join(src for src, _d, _w in votes)
    if abs(signed) < 1e-6:
        return (Facing.UNKNOWN, 0.0, f"tie({sources})")
    direction = Facing.RIGHT if signed > 0 else Facing.LEFT
    return (direction, confidence, sources)


class FacingDetector:
    """带迟滞的朝向估计器。

    典型调用（战斗层每 tick）::

        est = facing.update(now, pose_class="player_L", vx=-40.0)
        if est.facing is Facing.RIGHT and est.confidence > 0.5:
            cast_single_target()
    """

    def __init__(
        self,
        config: Optional[FacingConfig] = None,
        *,
        initial: Facing = Facing.UNKNOWN,
    ) -> None:
        self.config = config or FacingConfig()
        self._facing = initial
        self._candidate = Facing.UNKNOWN
        self._candidate_since: Optional[float] = None
        self._last_signal_at: Optional[float] = None
        self._last_confidence = 0.0
        self._last_source = "none"
        self.switches = 0

    @property
    def facing(self) -> Facing:
        return self._facing

    @property
    def confidence(self) -> float:
        return self._last_confidence

    def reset(self, *, initial: Facing = Facing.UNKNOWN) -> None:
        self._facing = initial
        self._candidate = Facing.UNKNOWN
        self._candidate_since = None
        self._last_signal_at = None
        self._last_confidence = 0.0
        self._last_source = "none"

    def update(
        self,
        now: float,
        *,
        pose_class: Optional[str] = None,
        template_left: Optional[float] = None,
        template_right: Optional[float] = None,
        vx: float = 0.0,
    ) -> FacingEstimate:
        """融合一次观测并推进迟滞状态机。

        三路信号：``pose_class``（YOLO 三向姿态）、``template_left/right``
        （镜像模板分）、``vx``（水平速度）。无任何有效信号时沿用当前朝向，
        直到超过 ``unknown_timeout_s`` 退化为 ``UNKNOWN``。
        """
        current = float(now)
        # 初始先验只在有限时间内有效：首次调用即建立基线，长时间无证据
        # 应退化为 UNKNOWN，而不是永久沿用陈旧朝向。
        if self._facing is not Facing.UNKNOWN and self._last_signal_at is None:
            self._last_signal_at = current
        facing, confidence, source = fuse_signals(
            pose_class, template_left, template_right, vx, self.config
        )

        self._last_confidence = confidence
        self._last_source = source
        if facing is not Facing.UNKNOWN:
            self._last_signal_at = current

        if self._facing is Facing.UNKNOWN:
            # 首次确认无需等待迟滞窗口，但必须有真信号。
            if facing is not Facing.UNKNOWN and confidence >= float(
                self.config.min_switch_confidence
            ):
                self._facing = facing
                self._candidate = Facing.UNKNOWN
                self._candidate_since = None
                return FacingEstimate(self._facing, confidence, source, True, current)
            return FacingEstimate(self._facing, confidence, source, False, current)

        if facing is Facing.UNKNOWN:
            if (
                self._last_signal_at is not None
                and (current - self._last_signal_at) > float(self.config.unknown_timeout_s)
            ):
                self._facing = Facing.UNKNOWN
                self._candidate = Facing.UNKNOWN
                self._candidate_since = None
                return FacingEstimate(self._facing, 0.0, "timeout", True, current)
            return FacingEstimate(self._facing, confidence, source, False, current)

        if facing is self._facing:
            self._candidate = Facing.UNKNOWN
            self._candidate_since = None
            return FacingEstimate(self._facing, confidence, source, False, current)

        if confidence < float(self.config.min_switch_confidence):
            return FacingEstimate(self._facing, confidence, source, False, current)

        if self._candidate is not facing:
            self._candidate = facing
            self._candidate_since = current
            return FacingEstimate(self._facing, confidence, source, False, current)

        since = self._candidate_since if self._candidate_since is not None else current
        if (current - since) + 1e-9 < float(self.config.switch_dwell_s):
            return FacingEstimate(self._facing, confidence, source, False, current)

        previous = self._facing
        self._facing = facing
        self._candidate = Facing.UNKNOWN
        self._candidate_since = None
        self.switches += 1
        self.config.log(f"[facing] switch {previous.value} -> {facing.value} ({source})")
        return FacingEstimate(self._facing, confidence, source, True, current)

    # -- 便捷 --------------------------------------------------------------
    def observe_pose(self, now: float, pose_label: Optional[str], *, vx: float = 0.0) -> FacingEstimate:
        return self.update(now, pose_class=pose_label, vx=vx)

    def as_dict(self) -> Dict[str, object]:
        return {
            "facing": self._facing.value,
            "confidence": round(self._last_confidence, 3),
            "source": self._last_source,
            "switches": self.switches,
        }
