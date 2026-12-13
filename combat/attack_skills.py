"""combat/attack_skills.py
===================================================================
技能模型与 AoE 站位求解（Phase 5-1）。

按 SKILL.md Phase 5-1 实现：

* ``SkillModel``：单点 / AoE 技能模型，独立可配 ``reach_x`` / ``behind_x`` /
  ``reach_y_up`` / ``reach_y_down`` / ``cast_lock_ms``；
* ``hitbox_rect``：把技能命中范围展开成世界坐标矩形（WZ hitbox 等价物），
  供调试叠图与命中判定共用同一份几何；
* ``find_best_aoe_stand_x``：**1D sweep-line** 求最优 AoE 站位——把每个目标
  反解成「能打到它的站位区间」，再对区间做扫描线取最大重叠点。复杂度
  O(n log n)，而非按像素穷举 O(n · range)；
* ``choose_aoe_plan``：在正反两个朝向下各求一次站位，按「命中数优先、
  走位距离次之、维持当前朝向再次之」择优。技能是**方向性**的
  （``reach_x`` 与 ``behind_x`` 不对称），只按一个朝向求解会把整窝怪
  拖到身后去打。

坐标系约定（全工程一致）：
* 世界 x 向右为正，世界 y **向下**为正（屏幕坐标）；
* ``facing = +1`` 朝右、``facing = -1`` 朝左、``0`` 视为朝右（未知按右处理，
  由上层 ``facing_detector`` 负责纠正）。

本模块纯标准库，可无 cv2/numpy 单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "MODE_COEXIST",
    "MODE_SINGLE_ONLY",
    "MODE_AOE_ONLY",
    "SKILL_MODES",
    "SkillModel",
    "SkillBook",
    "CombatTarget",
    "AoEPlan",
    "hitbox_rect",
    "covered_targets",
    "find_best_aoe_stand_x",
    "choose_aoe_plan",
    "normalize_mode",
]

MODE_COEXIST = "coexist"
MODE_SINGLE_ONLY = "single_only"
MODE_AOE_ONLY = "aoe_only"
SKILL_MODES: Tuple[str, ...] = (MODE_COEXIST, MODE_SINGLE_ONLY, MODE_AOE_ONLY)


def normalize_mode(mode: Optional[str], fallback: str = MODE_COEXIST) -> str:
    """把外部配置的 ``mode`` 归一化，非法值退回 ``fallback``。

    直接构造 :class:`SkillBook` 时非法 mode 仍然抛 ``ValueError``（错误应
    尽早暴露）；但从 JSON 配置装配时不能让一个拼写错误把整个战斗引擎
    静默停摆——非法 mode 会让 ``allows_single`` / ``allows_aoe`` 同时为
    假，表现为「巡逻正常、永不出手」，极难排查。
    """
    text = str(mode or "").strip().lower()
    return text if text in SKILL_MODES else fallback


# ---------------------------------------------------------------------------
# 技能模型
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SkillModel:
    """一个技能的几何与节奏参数。

    ``reach_x`` / ``behind_x`` 是**面朝方向的正前方 / 背后**水平覆盖；
    这样单点技能可以表达「只有身前 200px 打得到、背后 30px 也能蹭到」这类
    真实手感，而不必假设对称。
    """

    name: str
    key: str = "attack"
    reach_x: float = 120.0
    behind_x: float = 20.0
    reach_y_up: float = 60.0
    reach_y_down: float = 40.0
    cast_lock_ms: int = 320
    aoe: bool = False
    max_targets: int = 1
    cooldown_s: float = 0.0

    def __post_init__(self) -> None:
        if float(self.reach_x) < 0 or float(self.behind_x) < 0:
            raise ValueError("reach_x / behind_x 不能为负")
        if float(self.reach_y_up) < 0 or float(self.reach_y_down) < 0:
            raise ValueError("reach_y_up / reach_y_down 不能为负")
        if int(self.cast_lock_ms) < 0:
            raise ValueError("cast_lock_ms 不能为负")

    @property
    def cast_lock_s(self) -> float:
        return max(0.0, float(self.cast_lock_ms) / 1000.0)

    @property
    def total_width(self) -> float:
        return float(self.reach_x) + float(self.behind_x)

    def horizontal_span(self, stand_x: float, facing: int) -> Tuple[float, float]:
        """返回该技能在 ``stand_x`` 处展开的水平覆盖 ``(x_lo, x_hi)``。"""
        face = 1 if int(facing) >= 0 else -1
        if face > 0:
            return (float(stand_x) - float(self.behind_x), float(stand_x) + float(self.reach_x))
        return (float(stand_x) - float(self.reach_x), float(stand_x) + float(self.behind_x))

    def vertical_span(self, feet_y: float) -> Tuple[float, float]:
        """返回垂直覆盖 ``(y_lo, y_hi)``（y 向下为正，故上限是 feet_y - up）。"""
        return (float(feet_y) - float(self.reach_y_up), float(feet_y) + float(self.reach_y_down))

    def covers_point(
        self, stand_x: float, feet_y: float, facing: int, tx: float, ty: float
    ) -> bool:
        """判定站在 ``(stand_x, feet_y)`` 朝 ``facing`` 能否打到 ``(tx, ty)``。"""
        x_lo, x_hi = self.horizontal_span(stand_x, facing)
        if not (x_lo - 1e-9 <= float(tx) <= x_hi + 1e-9):
            return False
        y_lo, y_hi = self.vertical_span(feet_y)
        return (y_lo - 1e-9) <= float(ty) <= (y_hi + 1e-9)

    def stand_interval_for(self, target_x: float, facing: int) -> Tuple[float, float]:
        """反解：要打到 ``target_x``，站位必须落在的区间。

        与 :meth:`horizontal_span` 互为逆运算。面朝右时
        ``sx ∈ [tx - reach_x, tx + behind_x]``；面朝左时左右互换。
        """
        face = 1 if int(facing) >= 0 else -1
        tx = float(target_x)
        if face > 0:
            return (tx - float(self.reach_x), tx + float(self.behind_x))
        return (tx - float(self.behind_x), tx + float(self.reach_x))


@dataclass(frozen=True)
class CombatTarget:
    """战斗层的目标视图（由视觉管线投影而来，不依赖 vision 包类型）。"""

    x: float
    y: float
    label: str = "mob"
    score: float = 0.0
    track_id: int = -1

    @property
    def is_live_mob(self) -> bool:
        return self.label == "mob"


@dataclass(frozen=True)
class AoEPlan:
    """AoE 求解结果。"""

    stand_x: float
    target_count: int
    target_ids: Tuple[int, ...] = ()
    x_lo: float = 0.0
    x_hi: float = 0.0     # 最大重叠区间的右端（供调试叠图）
    facing: int = 1       # 该站位对应的攻击朝向（+1 右 / -1 左）

    @property
    def width(self) -> float:
        return max(0.0, float(self.x_hi) - float(self.x_lo))


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------
def hitbox_rect(
    skill: SkillModel, stand_x: float, feet_y: float, facing: int
) -> Tuple[float, float, float, float]:
    """技能命中框 ``(x1, y1, x2, y2)``（y 向下为正）。"""
    x_lo, x_hi = skill.horizontal_span(stand_x, facing)
    y_lo, y_hi = skill.vertical_span(feet_y)
    return (x_lo, y_lo, x_hi, y_hi)


def covered_targets(
    skill: SkillModel,
    stand_x: float,
    feet_y: float,
    facing: int,
    targets: Iterable[CombatTarget],
) -> List[CombatTarget]:
    """返回被该技能覆盖的目标列表（保持输入顺序）。"""
    return [
        t
        for t in targets
        if skill.covers_point(stand_x, feet_y, facing, t.x, t.y)
    ]


def _cluster_y(
    targets: Sequence[CombatTarget], band: float
) -> List[List[CombatTarget]]:
    """按 y 粗聚类；不同高度的怪无法被同一个 AoE 同时命中。"""
    if not targets:
        return []
    ordered = sorted(targets, key=lambda t: t.y)
    clusters: List[List[CombatTarget]] = [[ordered[0]]]
    for t in ordered[1:]:
        if abs(t.y - clusters[-1][-1].y) <= band:
            clusters[-1].append(t)
        else:
            clusters.append([t])
    return clusters


def find_best_aoe_stand_x(
    skill: SkillModel,
    feet_y: float,
    targets: Sequence[CombatTarget],
    *,
    facing: int = 1,
    x_lo: float,
    x_hi: float,
    prefer_x: Optional[float] = None,
    min_targets: int = 1,
) -> Optional[AoEPlan]:
    """1D sweep-line 求最优 AoE 站位。

    对每个落在垂直覆盖内的目标，反解出「能打到它」的站位区间；再对这些
    区间做扫描线求最大重叠点。返回的 ``stand_x`` 优先取 ``prefer_x``（通常
    是角色当前位置，以减少走动），否则取最大重叠区间内离 ``prefer_x``
    最近的点。

    返回 ``None`` 表示在 ``[x_lo, x_hi]`` 内达不到 ``min_targets``。
    """
    lo = float(x_lo)
    hi = float(x_hi)
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo <= 1e-9:
        hi = lo

    band_lo, band_hi = skill.vertical_span(feet_y)
    usable = [t for t in targets if band_lo - 1e-9 <= float(t.y) <= band_hi + 1e-9]
    if not usable:
        return None

    # 同一高度带内的目标才可能被同一个 AoE 一起打到。取重叠最多的那一簇。
    clusters = _cluster_y(usable, max(8.0, float(skill.reach_y_up) + float(skill.reach_y_down)))
    prefer = float(prefer_x) if prefer_x is not None else (lo + hi) / 2.0

    best: Optional[AoEPlan] = None
    for cluster in clusters:
        plan = _sweep_cluster(
            skill,
            cluster,
            facing=facing,
            lo=lo,
            hi=hi,
            prefer=prefer,
            min_targets=min_targets,
        )
        if plan is None:
            continue
        if best is None:
            best = plan
            continue
        # 目标数优先；同数时选更靠近 prefer 的站位
        if plan.target_count > best.target_count:
            best = plan
        elif plan.target_count == best.target_count and abs(plan.stand_x - prefer) < abs(
            best.stand_x - prefer
        ):
            best = plan
    return best


def _sweep_cluster(
    skill: SkillModel,
    cluster: Sequence[CombatTarget],
    *,
    facing: int,
    lo: float,
    hi: float,
    prefer: float,
    min_targets: int,
) -> Optional[AoEPlan]:
    """对单一高度簇做扫描线。"""
    events: List[Tuple[float, int]] = []
    for t in cluster:
        a, b = skill.stand_interval_for(float(t.x), facing)
        a = max(lo, a)
        b = min(hi, b)
        if b - a <= 1e-9:
            continue
        events.append((a, +1))
        events.append((b, -1))
    if not events:
        return None

    # 同一坐标上先处理后离开再处理进入，保证区间端点相接时算作重叠。
    events.sort(key=lambda e: (e[0], -e[1]))

    # 技能的 max_targets 是硬上限：一片 20 只怪的怪堆里，一个只能打 6 只的
    # AoE 不该被算成命中 20。若不做截断，aoe_min_targets 门控会永远成立，
    # 且上层会按错误的命中数做决策。
    cap = max(1, int(skill.max_targets))

    active = 0
    best_count = 0
    best_segments: List[Tuple[float, float]] = []
    prev_x: Optional[float] = None
    for pos, delta in events:
        if prev_x is not None and active > 0:
            effective = min(active, cap)
            if effective > best_count:
                best_count = effective
                best_segments = [(prev_x, pos)]
            elif effective == best_count:
                best_segments.append((prev_x, pos))
        active += delta
        prev_x = pos

    if best_count < max(1, int(min_targets)) or not best_segments:
        return None

    seg_lo, seg_hi = min(best_segments, key=lambda s: abs((s[0] + s[1]) / 2.0 - prefer))
    if seg_hi - seg_lo <= 1e-9:
        stand_x = seg_lo
    else:
        stand_x = min(max(prefer, seg_lo), seg_hi)

    # 簇内目标已通过垂直带过滤，此处只需按水平区间复算命中集合，
    # 避免用簇中位 y 冒充真实脚底 y 造成垂直误判。
    hit = [
        t
        for t in cluster
        if skill.stand_interval_for(float(t.x), facing)[0] - 1e-9
        <= stand_x
        <= skill.stand_interval_for(float(t.x), facing)[1] + 1e-9
    ]
    # 按 max_targets 截断，并优先保留离站位最近的目标（最可能真被命中）。
    picked = sorted(hit or list(cluster), key=lambda t: abs(float(t.x) - stand_x))[:cap]
    count = min(best_count, len(picked))
    return AoEPlan(
        stand_x=stand_x,
        target_count=count if count > 0 else min(best_count, cap),
        target_ids=tuple(t.track_id for t in picked),
        x_lo=seg_lo,
        x_hi=seg_hi,
        facing=1 if int(facing) >= 0 else -1,
    )


def choose_aoe_plan(
    skill: SkillModel,
    feet_y: float,
    targets: Sequence[CombatTarget],
    *,
    current_x: float,
    facing_now: int = 0,
    x_lo: float,
    x_hi: float,
    min_targets: int = 1,
) -> Optional[AoEPlan]:
    """正反两个朝向各解一次，择优返回带朝向的 AoE 站位。

    技能覆盖是方向性的（``reach_x`` 通常远大于 ``behind_x``）。只按
    「朝右」求解时，整窝落在身后的怪会被算成「需要绕到左边、再转身朝右
    打」——多走一段路，而且中间还有背身窗口。这里把两种朝向都算出来，
    按下列优先级择优：

    1. 命中目标数多者优先；
    2. 走位距离 ``|stand_x - current_x|`` 小者优先（少走就少暴露）；
    3. 与当前朝向一致者优先（省一次转身 tap）。

    返回 ``None`` 表示两个朝向都达不到 ``min_targets``。
    """
    best: Optional[AoEPlan] = None
    best_key: Optional[Tuple[int, float, int]] = None
    now = int(facing_now)
    now = now if now in (1, -1) else 0

    for face in (1, -1):
        plan = find_best_aoe_stand_x(
            skill,
            feet_y,
            targets,
            facing=face,
            x_lo=x_lo,
            x_hi=x_hi,
            prefer_x=current_x,
            min_targets=min_targets,
        )
        if plan is None:
            continue
        # 朝向标签以本次求解方向为准，避免上游 AoEPlan 复用时串味
        plan = replace(plan, facing=face)
        key = (
            int(plan.target_count),
            -abs(float(plan.stand_x) - float(current_x)),
            1 if (now != 0 and face == now) else 0,
        )
        if best_key is None or key > best_key:
            best, best_key = plan, key
    return best


# ---------------------------------------------------------------------------
# 技能书
# ---------------------------------------------------------------------------
@dataclass
class SkillBook:
    """单点 + AoE 技能组合，含模式选择。

    ``mode``：
    * ``coexist``：两者皆可用，由引擎按场面择优；
    * ``single_only``：只用单点；
    * ``aoe_only``：只用 AoE（无 AoE 技能时降级为单点并在 ``note`` 里说明）。
    """

    single: SkillModel = field(
        default_factory=lambda: SkillModel(name="basic", key="attack", reach_x=120.0)
    )
    aoe: Optional[SkillModel] = None
    mode: str = MODE_COEXIST

    def __post_init__(self) -> None:
        self.mode = str(self.mode or MODE_COEXIST)
        if self.mode not in SKILL_MODES:
            raise ValueError(f"未知技能模式 {self.mode!r}，可选 {SKILL_MODES}")

    def allows_single(self) -> bool:
        return self.mode in (MODE_COEXIST, MODE_SINGLE_ONLY)

    def allows_aoe(self) -> bool:
        return self.aoe is not None and self.mode in (MODE_COEXIST, MODE_AOE_ONLY)

    def primary(self) -> SkillModel:
        """无 AoE 可用时的兜底技能。"""
        return self.single

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "single": {
                "name": self.single.name,
                "key": self.single.key,
                "reach_x": self.single.reach_x,
                "behind_x": self.single.behind_x,
                "reach_y_up": self.single.reach_y_up,
                "reach_y_down": self.single.reach_y_down,
                "cast_lock_ms": self.single.cast_lock_ms,
                "cooldown_s": self.single.cooldown_s,
            },
            "aoe": (
                {
                    "name": self.aoe.name,
                    "key": self.aoe.key,
                    "reach_x": self.aoe.reach_x,
                    "behind_x": self.aoe.behind_x,
                    "reach_y_up": self.aoe.reach_y_up,
                    "reach_y_down": self.aoe.reach_y_down,
                    "cast_lock_ms": self.aoe.cast_lock_ms,
                    "max_targets": self.aoe.max_targets,
                    "cooldown_s": self.aoe.cooldown_s,
                }
                if self.aoe is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "SkillBook":
        """从配置字典构造；未知字段忽略，缺失字段用默认。"""
        if not isinstance(data, dict):
            return cls()
        single_raw = data.get("single") or {}
        aoe_raw = data.get("aoe") or {}

        def _skill(raw: dict, *, aoe: bool, default_key: str) -> SkillModel:
            return SkillModel(
                name=str(raw.get("name", "skill")),
                key=str(raw.get("key", default_key)),
                reach_x=float(raw.get("reach_x", 120.0)),
                behind_x=float(raw.get("behind_x", 20.0)),
                reach_y_up=float(raw.get("reach_y_up", 60.0)),
                reach_y_down=float(raw.get("reach_y_down", 40.0)),
                cast_lock_ms=int(raw.get("cast_lock_ms", 320)),
                aoe=aoe,
                max_targets=int(raw.get("max_targets", 1 if not aoe else 6)),
                cooldown_s=float(raw.get("cooldown_s", 0.0)),
            )

        return cls(
            single=_skill(single_raw, aoe=False, default_key="attack"),
            aoe=(
                _skill(aoe_raw, aoe=True, default_key="skill_1")
                if aoe_raw
                else None
            ),
            # 配置来自 JSON/Web，拼错 mode 时降级为 coexist 而不是让构造抛错
            mode=normalize_mode(data.get("mode")),
        )
