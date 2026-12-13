"""combat 包：技能模型与巡逻/战斗引擎（Phase 5）。"""

from .attack_skills import (
    AoEPlan,
    CombatTarget,
    SkillBook,
    SkillModel,
    choose_aoe_plan,
    covered_targets,
    find_best_aoe_stand_x,
    hitbox_rect,
    normalize_mode,
)
from .combat_engine import (
    CombatConfig,
    CombatEngine,
    CombatIntent,
    CombatObservation,
    CombatState,
    derive_patrol_waypoints,
)

__all__ = [
    "AoEPlan",
    "CombatTarget",
    "SkillBook",
    "SkillModel",
    "choose_aoe_plan",
    "covered_targets",
    "find_best_aoe_stand_x",
    "hitbox_rect",
    "normalize_mode",
    "CombatConfig",
    "CombatEngine",
    "CombatIntent",
    "CombatObservation",
    "CombatState",
    "derive_patrol_waypoints",
]
