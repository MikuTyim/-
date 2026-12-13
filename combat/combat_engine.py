"""combat/combat_engine.py
===================================================================
巡逻 + 战斗统一非阻塞 FSM（Phase 5-2）。

按 SKILL.md Phase 5-2 实现以下硬性约束：

1. **统一巡逻/战斗**：``patrol_platform_ids`` 为空时自动退化为「全部刷怪平台」；
   ``sweeps=0`` 表示无限循环；``auto_combat=False`` 时退化为纯平台巡逻，
   巡逻节拍与战斗态完全一致（同一套 ``PlatformNavigator``）。
2. **hold-attack-while-valid**：目标短暂丢失后在 ``empty_grace_ms``（默认
   100ms）内仍可继续出手，避免逐帧抖动导致普攻断档。
3. **CAST_LOCK 期间禁止移动键**：出手后 ``cast_lock_ms`` 内不下发方向键，
   防止攻击后摇被方向输入打断（也避免与 ``navigator`` 抢方向键）。
4. **TP 落地屏障**：检测到 ``teleport`` 指令后 ``tp_settle_ms``（默认 390ms）
   内不采信画面位移，避免落地前的陈旧帧把角色拉回原位。
5. **防振荡追击**：追击方向锁定 ``chase_lock_ttl_sec``，总预算
   ``chase_budget_sec``，超预算进入 ``chase_abort_cooldown_sec`` 冷却；
   同时把追击目标 clamp 在当前平台悬崖内缩范围内，绝不为追怪跳崖。
6. **瞬态清理**：``reset_transient_state_on_resume`` 与 ``navigator`` 对称，
   override / 人工优先结束时清空 cast lock、追击锁、速度估计与残留按键。

在此之上的几条「不空放」约束（均为静默失败，肉眼很难发现，故单列）：

7. **先转身后出手**：技能覆盖是方向性的，背身 ``covers_point`` 必然为假。
   朝向已知且与目标相反时只发一次转身 tap（``_TURN_MIN_INTERVAL_S`` 内
   不重发，防止视觉朝向延迟把方向键抖成噪声），下一帧再判定。
8. **AoE 双向择优**：``choose_aoe_plan`` 对左右两个朝向各解一次站位，
   命中数优先、走位距离次之、维持当前朝向再次之——整窝怪在身后时不会
   先绕过去再转身。
9. **只打够得着的怪**：单点选目标前按技能垂直覆盖过滤，隔层平台的怪不再
   骗走整段 ``chase_budget_sec``；爬绳状态直接让位给导航。
10. **技能冷却记账**：``SkillModel.cooldown_s`` 按技能键分别记账，冷却中
    ``coexist`` 降级普攻、``aoe_only`` 原地等待，不偷偷违约连放。

本模块纯标准库（依赖同工程的 navigation/combat 数据类），可无 cv2/numpy 单测。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from navigation.navigator import NavCommand, NavObservation, NavState, PlatformNavigator
from navigation.physics import PhysicsProfile
from navigation.platform_graph import PlatformGraph

from .attack_skills import (
    MODE_AOE_ONLY,
    AoEPlan,
    CombatTarget,
    SkillBook,
    SkillModel,
    choose_aoe_plan,
    normalize_mode,
)

__all__ = [
    "CombatState",
    "CombatConfig",
    "CombatObservation",
    "CombatIntent",
    "CombatEngine",
    "derive_patrol_waypoints",
]

# 转身 tap 的最短重发间隔：视觉朝向估计有 1~2 帧延迟，太密会把方向键抖成噪声。
_TURN_MIN_INTERVAL_S = 0.12
# 连续转身上限。视觉朝向若长期滞后（遮挡/特效/模型抖动），无限转身会变成
# 站桩挨打；超过该次数后放弃纠正，按「已经转身成功」继续判定与出手。
_TURN_MAX_ATTEMPTS = 3


class CombatState(str, Enum):
    """战斗 FSM 状态。"""

    IDLE = "idle"
    PATROL = "patrol"
    CHASE = "chase"
    CAST = "cast"
    SETTLE = "settle"
    PAUSED = "paused"
    BLOCKED = "blocked"
    DONE = "done"


@dataclass
class CombatConfig:
    """战斗引擎配置（对应 ``bot_config.json["combat"]``）。"""

    auto_combat: bool = True
    mode: str = "coexist"                     # 覆盖 SkillBook.mode
    sweeps: int = 0                           # 0 = 无限
    patrol_platform_ids: Tuple[str, ...] = ()

    empty_grace_ms: int = 100                 # hold-attack-while-valid
    tp_settle_ms: int = 390                   # 传送落地屏障
    cast_lock_ms: int = 0                     # 0 -> 用技能自身 cast_lock_ms

    chase_lock_ttl_sec: float = 0.35
    chase_budget_sec: float = 1.2
    chase_abort_cooldown_sec: float = 0.8
    chase_edge_margin_px: float = 12.0

    aoe_min_targets: int = 2
    aoe_search_radius: float = 320.0

    align_tolerance_px: float = 6.0
    arrive_tolerance_px: float = 18.0

    pot_hp_below: float = 0.35
    pot_mp_below: float = 0.20
    pot_cooldown_s: float = 1.2

    # 导航进入 BLOCKED（replan 预算耗尽）后，持续该时长即跳过当前巡点。
    # 没有这条兜底时，单个物理不可达的巡点会永久冻结整轮巡逻。
    nav_blocked_skip_sec: float = 2.5

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "CombatConfig":
        """从配置字典构造；未知键忽略。"""
        if not isinstance(data, dict):
            return cls()
        cfg = cls()
        for f_name in (
            "auto_combat",
            "mode",
            "sweeps",
            "empty_grace_ms",
            "tp_settle_ms",
            "cast_lock_ms",
            "chase_lock_ttl_sec",
            "chase_budget_sec",
            "chase_abort_cooldown_sec",
            "chase_edge_margin_px",
            "aoe_min_targets",
            "aoe_search_radius",
            "align_tolerance_px",
            "arrive_tolerance_px",
            "pot_hp_below",
            "pot_mp_below",
            "pot_cooldown_s",
            "nav_blocked_skip_sec",
        ):
            if f_name in data and data[f_name] is not None:
                setattr(cfg, f_name, data[f_name])
        pids = data.get("patrol_platform_ids")
        if isinstance(pids, (list, tuple)):
            cfg.patrol_platform_ids = tuple(str(p) for p in pids)
        return cfg


@dataclass
class CombatObservation:
    """一次战斗 tick 的观测（由 runtime_engine 汇总定位/视觉/状态栏）。"""

    wx: float
    feet_y: float
    vx: float = 0.0
    facing: int = 0
    on_rope: bool = False
    rope_x: Optional[float] = None
    mobs: Sequence[CombatTarget] = field(default_factory=tuple)
    hp_ratio: float = 1.0
    mp_ratio: float = 1.0

    def live_mobs(self) -> List[CombatTarget]:
        return [m for m in self.mobs if m.is_live_mob]


@dataclass
class CombatIntent:
    """一次 tick 的输出意图。"""

    state: CombatState
    commands: List[NavCommand] = field(default_factory=list)
    skill: Optional[str] = None
    target_count: int = 0
    waypoint: Optional[str] = None
    sweep_index: int = 0
    sweeps_done: int = 0
    nav_state: str = ""
    note: str = ""

    @property
    def is_cast(self) -> bool:
        return self.skill is not None


# ---------------------------------------------------------------------------
# 巡逻点推导
# ---------------------------------------------------------------------------
def derive_patrol_waypoints(
    graph: PlatformGraph,
    spawn_foothold_ids: Optional[Iterable[int]] = None,
    *,
    root: Optional[str] = None,
) -> List[str]:
    """推导巡逻平台序列。

    给 ``spawn_foothold_ids`` 就只保留含刷怪 foothold 的平台；否则全部平台。
    结果按 ``lo`` 从左到右排序，保证巡逻路径单调推进。

    **可达性过滤**：真实地图存在装饰性平台与只能靠跨图门往来的区域，
    它们从当前位置永远走不到。这里从 ``root``（缺省取排序后第一个候选）
    做一次可达性搜索，只保留同一连通域内的平台——否则巡逻会一直在
    ``BLOCKED`` 与重规划之间空转。
    """
    wanted: Optional[Set[int]] = (
        {int(f) for f in spawn_foothold_ids} if spawn_foothold_ids else None
    )
    picked: List[str] = []
    for nid in graph.platform_ids:
        node = graph.nodes[nid]
        if wanted is None:
            picked.append(nid)
            continue
        fids = {int(getattr(fh, "id", -1)) for fh in node.footholds}
        if fids & wanted:
            picked.append(nid)
    picked.sort(key=lambda n: (graph.nodes[n].lo, graph.nodes[n].hi))
    if not picked:
        return []

    start = root if (root and root in graph.nodes) else picked[0]
    reachable = set(graph.reachable_platform_ids(start))
    if not reachable:
        return picked
    filtered = [n for n in picked if n in reachable]
    # 起点本身不在可达集内（root 是装饰平台）时退回原序列，避免空巡逻
    return filtered or picked


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------
class CombatEngine:
    """巡逻 + 战斗统一 FSM；tick 永不阻塞。"""

    def __init__(
        self,
        actions,
        graph: PlatformGraph,
        skills: Optional[SkillBook] = None,
        physics: Optional[PhysicsProfile] = None,
        config: Optional[CombatConfig] = None,
        *,
        navigator: Optional[PlatformNavigator] = None,
        waypoints: Optional[Sequence[str]] = None,
        spawn_foothold_ids: Optional[Iterable[int]] = None,
    ) -> None:
        self.actions = actions
        self.graph = graph
        self.physics = physics or graph.physics
        self.config = config or CombatConfig()

        self.skills = skills or SkillBook()
        self._mode_note: str = ""
        # 配置里的 mode 优先于 SkillBook 自带 mode（Web 可实时改）。
        # 非法值退回 coexist：否则 allows_single/allows_aoe 同时为假，
        # 表现为「巡逻正常但永不出手」，静默且极难排查。
        if self.config.mode:
            wanted = str(self.config.mode)
            norm = normalize_mode(wanted)
            if norm != wanted.strip().lower():
                self._mode_note = f"mode-invalid:{wanted}"
            else:
                self._mode_note = ""
            self.config.mode = norm
            self.skills.mode = norm
        else:
            self._mode_note = ""

        self.navigator = navigator or PlatformNavigator(
            graph, actions, self.physics
        )

        if waypoints is not None:
            self._waypoints: List[str] = [str(w) for w in waypoints]
        elif self.config.patrol_platform_ids:
            self._waypoints = [
                str(p) for p in self.config.patrol_platform_ids if str(p) in graph.nodes
            ]
        else:
            self._waypoints = derive_patrol_waypoints(graph, spawn_foothold_ids)

        # -- 运行期状态 --
        self.state: CombatState = CombatState.IDLE
        self.sweep_index: int = 0
        self.sweeps_done: int = 0

        self._cast_lock_until: float = 0.0
        self._tp_settle_until: float = 0.0
        self._last_target_seen: float = float("-inf")
        self._last_cast_at: float = float("-inf")
        self._last_pot_at: float = float("-inf")
        self._last_mp_pot_at: float = float("-inf")

        self._chase_dir: Optional[int] = None
        self._chase_committed_at: float = 0.0
        self._chase_started_at: float = 0.0
        self._chase_cooldown_until: float = 0.0
        self._chase_target_x: Optional[float] = None

        # hold-attack-while-valid：缓存最近一次「真实存活」目标。
        # 不能用 obs.mobs 整包兜底——里面可能只剩 dying 动画，会对着尸体空放。
        self._last_live_mobs: Tuple[CombatTarget, ...] = ()
        # 技能自身冷却（cooldown_s）的就绪时刻，按技能键分别记账。
        self._skill_ready_at: Dict[str, float] = {}
        self._last_skill_key: Optional[str] = None
        self._turn_pending_until: float = 0.0
        self._turn_attempts: int = 0
        self._turn_dir: int = 0

        self._goal_waypoint: Optional[str] = None
        self._last_dir_cmd: int = 0
        self._last_nav_state: str = ""
        self._nav_blocked_since: Optional[float] = None
        self._note: str = ""
        self._was_paused: bool = False

        # 由 execute() 按下、尚未到达 hold_s 到期时刻的键 -> 到期时间戳。
        # 没有这张表就无法保证「攻击键最终被松开」：tick 只产出意图，
        # 真正的键状态只在 execute 侧存在。
        self._held_keys: Dict[str, float] = {}

        # aoe_only 却没有 AoE 技能时，引擎会降级为单点。这是配置层错误
        # （Web 上选了纯 AoE 却没配 AoE），必须留痕而不是静默降级。
        if self.skills.mode == MODE_AOE_ONLY and self.skills.aoe is None:
            self._mode_note = "aoe_only-without-aoe-skill:fallback-single"
            self._note = self._mode_note

    # -- 配置读写 ----------------------------------------------------------
    @property
    def waypoints(self) -> List[str]:
        return list(self._waypoints)

    def set_waypoints(self, waypoints: Sequence[str]) -> None:
        """整体替换巡逻序列（Web 端选点用）。"""
        self._waypoints = [str(w) for w in waypoints if str(w) in self.graph.nodes]
        self.sweep_index = 0
        self.sweeps_done = 0
        self._goal_waypoint = None
        self.state = CombatState.IDLE

    def set_auto_combat(self, enabled: bool) -> None:
        self.config.auto_combat = bool(enabled)

    def set_sweeps(self, sweeps: int) -> None:
        self.config.sweeps = max(0, int(sweeps))

    def set_mode(self, mode: str) -> None:
        """切换技能模式；非法值退回 coexist 并在 ``note`` 里留痕。"""
        wanted = str(mode or "")
        norm = normalize_mode(wanted)
        self.config.mode = norm
        self.skills.mode = norm
        if norm != wanted.strip().lower():
            self._mode_note = f"mode-invalid:{wanted}"
            self._note = self._mode_note
        else:
            self._mode_note = ""
            self._note = f"mode:{norm}"

    # -- 瞬态清理 ----------------------------------------------------------
    def reset_transient_state_on_resume(self, now: Optional[float] = None) -> None:
        """override / 人工优先结束后清空全部瞬态（与 navigator 对称）。"""
        t = float(now if now is not None else time.perf_counter())
        try:
            self.actions.hid.release_all(bypass_override=True)
        except Exception:
            pass
        self._cast_lock_until = 0.0
        self._tp_settle_until = 0.0
        self._chase_dir = None
        self._chase_target_x = None
        self._chase_cooldown_until = 0.0
        self._last_target_seen = float("-inf")
        self._last_live_mobs = ()
        self._skill_ready_at.clear()
        self._turn_pending_until = 0.0
        self._turn_attempts = 0
        self._turn_dir = 0
        self._last_dir_cmd = 0
        self._nav_blocked_since = None
        # release_all 已物理释放全部键，本地记账必须同步清空，
        # 否则下次 release_held 会对已松开的键重复下发 UP（无害但污染日志）。
        self._held_keys.clear()
        try:
            self.navigator.reset_transient_on_resume(t)
        except Exception:
            pass
        self._note = "resumed"
        if self.state in (CombatState.CAST, CombatState.CHASE, CombatState.SETTLE):
            self.state = CombatState.PATROL

    # -- 主 tick -----------------------------------------------------------
    def tick(self, observation: CombatObservation, *, now: Optional[float] = None) -> CombatIntent:
        """推进一帧战斗 FSM。"""
        t = float(now if now is not None else time.perf_counter())

        # 1) 暂停门控：override 或人工优先
        paused = bool(getattr(self.actions, "is_paused", False))
        if paused:
            self._was_paused = True
            self.state = CombatState.PAUSED
            return CombatIntent(CombatState.PAUSED, note="paused")
        if self._was_paused:
            self._was_paused = False
            self.reset_transient_state_on_resume(t)

        # 2) 已跑完所有扫点
        if self.state == CombatState.DONE:
            return CombatIntent(
                CombatState.DONE,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                note="tour-done",
            )

        commands: List[NavCommand] = []

        # 3) 喝药（安全优先，不受 cast lock 限制）
        pot_cmds = self._pot_commands(observation, t)
        commands.extend(pot_cmds)

        # 4) TP 落地屏障：落地稳定前一律不下发移动指令
        if t < self._tp_settle_until:
            self.state = CombatState.SETTLE
            return CombatIntent(
                CombatState.SETTLE,
                commands=commands,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                note="tp-settle",
            )

        # 5) CAST_LOCK：出手后摇内禁止移动键
        if t < self._cast_lock_until:
            self.state = CombatState.CAST
            return CombatIntent(
                CombatState.CAST,
                commands=commands,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                note="cast-lock",
            )

        # 6) 战斗决策（关闭自动战斗则纯巡逻）
        if self.config.auto_combat:
            combat = self._combat_step(observation, t)
            if combat is not None:
                commands.extend(combat.commands)
                return CombatIntent(
                    combat.state,
                    commands=commands,
                    skill=combat.skill,
                    target_count=combat.target_count,
                    waypoint=self._goal_waypoint,
                    sweep_index=self.sweep_index,
                    sweeps_done=self.sweeps_done,
                    nav_state=combat.nav_state,
                    note=combat.note,
                )

        # 7) 巡逻
        return self._patrol_step(observation, t, prefix=commands)

    # -- 战斗决策 ----------------------------------------------------------
    def _combat_step(self, obs: CombatObservation, t: float) -> Optional[CombatIntent]:
        # 挂在绳子/梯子上无法出招：把控制权交回巡逻 FSM，由 navigator 决定
        # 何时下绳。否则会在半空中对着够不到的怪反复出手。
        if bool(obs.on_rope):
            return None

        mobs = obs.live_mobs()
        if mobs:
            self._last_target_seen = t
            self._last_live_mobs = tuple(mobs)
        elif t - self._last_target_seen > self.config.empty_grace_ms / 1000.0:
            self._last_live_mobs = ()
            return None  # 宽限期已过，回到巡逻
        else:
            # hold-attack-while-valid：沿用最近一次「真实存活」目标。
            # 绝不能整包复用 obs.mobs——那里可能只剩 dying 动画，
            # 对着尸体出手等于白扔一次后摇（Phase 4 已把 dying 单独分类）。
            mobs = list(self._last_live_mobs)

        if not mobs:
            return None

        # AoE 优先：正反两个朝向各解一次站位，取命中最多且走位最省的那个
        if self.skills.allows_aoe():
            need = self._aoe_min_targets()
            if not self._skill_ready(self.skills.aoe, t):
                if self.skills.mode == MODE_AOE_ONLY:
                    # 纯 AoE 模式：宁可等冷却，也不偷偷降级为普攻
                    return CombatIntent(CombatState.CAST, note="aoe-cooldown")
            else:
                plan = self._plan_aoe(obs, mobs, need)
                if plan is not None and plan.target_count >= need:
                    skill = self.skills.aoe
                    # 背身出手必空：先转身，下一帧再打（不进入 cast lock）
                    turn = self._maybe_turn(
                        t, obs, plan.facing, plan.target_count, note="turn-to-aoe"
                    )
                    if turn is not None:
                        return turn
                    if abs(plan.stand_x - obs.wx) <= self.config.align_tolerance_px:
                        return self._cast(obs, skill, t, plan, plan.target_count)
                    return self._chase(obs, t, plan.stand_x, plan.target_count, reason="aoe-align")
                if self.skills.mode == MODE_AOE_ONLY:
                    # 无合格怪堆：原地等，不切普攻
                    return CombatIntent(CombatState.CAST, note="aoe-no-cluster")

        # 单点：就近且与角色同一高度带的目标
        skill = self.skills.single if self.skills.allows_single() else self.skills.primary()
        target = self._nearest_mob(obs, mobs, skill)
        if target is None:
            return None

        facing = self._facing_toward(obs, target.x)
        # 朝向不对时先转身再出手：单点技能 behind_x 通常只有几十像素，
        # 背身覆盖判定必然失败，先 cast 等于空放一次后摇。
        turn = self._maybe_turn(t, obs, facing, 1, note="turn-to-target")
        if turn is not None:
            return turn
        if not self._skill_ready(skill, t):
            return CombatIntent(CombatState.CAST, target_count=1, note="cooldown-hold")
        if skill.covers_point(obs.wx, obs.feet_y, facing, target.x, target.y):
            return self._cast(obs, skill, t, None, 1)
        return self._chase(obs, t, target.x, 1, reason="single-chase")

    def _aoe_min_targets(self) -> int:
        """AoE 起手门槛。

        ``aoe_only`` 下没有普攻兜底，门槛必须放宽到 1，否则只剩一只怪时
        引擎会永远「等怪堆」而站着挨打。
        """
        cfg = max(1, int(self.config.aoe_min_targets))
        return 1 if self.skills.mode == MODE_AOE_ONLY else max(2, cfg)

    def _plan_aoe(
        self, obs: CombatObservation, mobs: Sequence[CombatTarget], need: int = 1
    ) -> Optional[AoEPlan]:
        skill = self.skills.aoe
        if skill is None:
            return None
        radius = max(64.0, float(self.config.aoe_search_radius))
        return choose_aoe_plan(
            skill,
            obs.feet_y,
            mobs,
            current_x=obs.wx,
            facing_now=int(obs.facing),
            x_lo=obs.wx - radius,
            x_hi=obs.wx + radius,
            min_targets=max(1, int(need)),
        )

    def _nearest_mob(
        self, obs: CombatObservation, mobs: Sequence[CombatTarget], skill: SkillModel
    ) -> Optional[CombatTarget]:
        """就近取目标，但先按技能垂直覆盖过滤。

        不过滤时，正下方隔一层平台的怪会被当成「最近目标」，引擎于是朝它
        追满整个 ``chase_budget_sec`` 却永远打不到。垂直不可及的目标应直接
        忽略，让巡逻继续推进。
        """
        if not mobs:
            return None
        band_lo, band_hi = skill.vertical_span(obs.feet_y)
        slack = 8.0  # 检测框底边与脚底基准存在数像素抖动
        pool = [m for m in mobs if band_lo - slack <= float(m.y) <= band_hi + slack]
        if not pool:
            return None
        return min(pool, key=lambda m: (abs(float(m.x) - obs.wx), -float(m.score)))

    @staticmethod
    def _facing_toward(obs: CombatObservation, x: float) -> int:
        """目标在右则 +1，在左则 -1；恰好重合时用手观测朝向。"""
        dx = float(x) - float(obs.wx)
        if abs(dx) < 1.0:
            return 1 if int(obs.facing) >= 0 else -1
        return 1 if dx > 0 else -1

    @staticmethod
    def _facing_mismatch(obs: CombatObservation, want: int) -> bool:
        """当前朝向与期望朝向相反即视为背身。

        朝向未知（``0``）按工程约定视为「朝右」（与
        :meth:`SkillModel.covers_point` 一致）：此时若目标是朝左打，补一次
        向左 tap 是正确的；若目标在右，则不浪费一次转身。
        """
        now = 1 if int(obs.facing) >= 0 else -1
        return now != (1 if int(want) >= 0 else -1)

    def _maybe_turn(
        self, t: float, obs: CombatObservation, want: int, target_count: int, *, note: str
    ) -> Optional[CombatIntent]:
        """需要转身则返回转身意图；不需要或已放弃纠正则返回 ``None``。

        ``_TURN_MAX_ATTEMPTS`` 是安全阀：朝向估计坏掉时（例如角色模型被特效
        遮挡、持续判为朝右），一直转身就等于站桩，必须退回「直接判定」。
        """
        if not self._facing_mismatch(obs, want):
            self._turn_attempts = 0
            return None
        face = 1 if int(want) >= 0 else -1
        if self._turn_dir != face:
            self._turn_dir = face
            self._turn_attempts = 0
        if self._turn_attempts >= _TURN_MAX_ATTEMPTS:
            return None
        intent = self._turn(t, face, target_count, note=note)
        if intent is not None and intent.note != "turn-pending":
            self._turn_attempts += 1
        return intent

    def _turn(
        self, t: float, facing: int, target_count: int, *, note: str
    ) -> Optional[CombatIntent]:
        """原地转身：一次短 tap，不进入 cast lock，下一帧重新判定。

        ``facing`` 由视觉侧估计，存在 1~2 帧延迟。若不设最短间隔，转身的那
        几帧里每帧都会再补一次 tap，把方向键打成高频抖动。因此在
        ``_TURN_MIN_INTERVAL_S`` 内只回一条空意图等朝向落定。
        """
        if t < self._turn_pending_until:
            return CombatIntent(
                CombatState.CAST, target_count=target_count, note="turn-pending"
            )
        self._turn_pending_until = t + _TURN_MIN_INTERVAL_S
        key = "right" if int(facing) >= 0 else "left"
        return CombatIntent(
            CombatState.CAST,
            commands=[NavCommand(action="tap", keys=(key,), hold_s=0.06, reason="turn")],
            target_count=target_count,
            note=note,
        )

    def _skill_ready(self, skill: SkillModel, t: float) -> bool:
        return t >= self._skill_ready_at.get(skill.key, float("-inf"))

    def _cast(
        self,
        obs: CombatObservation,
        skill: SkillModel,
        t: float,
        plan: Optional[AoEPlan],
        target_count: int,
    ) -> CombatIntent:
        lock_s = (
            float(self.config.cast_lock_ms) / 1000.0
            if int(self.config.cast_lock_ms) > 0
            else skill.cast_lock_s
        )
        lock_s = max(0.05, lock_s)
        self._cast_lock_until = t + lock_s
        self._last_cast_at = t
        # 技能自带的 cooldown_s 必须记账：否则带冷却的 AoE 会被逐帧连放，
        # 服务端只认第一次，后续全部是无效输入 + 后摇。
        self._skill_ready_at[skill.key] = t + max(0.0, float(skill.cooldown_s))
        self._last_skill_key = skill.key
        # 一次出手后重置转身上限：若只是某次 tap 被系统吞掉，下一次仍有机会
        # 纠正朝向（自愈）；若朝向信号本身坏了，代价也只是每轮多 3 次无害 tap。
        self._turn_attempts = 0
        self.state = CombatState.CAST
        # 长按出手；release 由 runtime 在 hold_s 后自动补发，避免松键丢失
        cmd = NavCommand(
            action="press",
            keys=(skill.key,),
            hold_s=min(0.12, lock_s * 0.5),
            reason="cast",
        )
        self._note = f"cast:{skill.name}" if plan is None else (
            f"cast:{skill.name}@{plan.stand_x:.0f}"
        )
        return CombatIntent(
            CombatState.CAST,
            commands=[cmd],
            skill=skill.key,
            target_count=target_count,
            # AoE 站位是世界坐标，不能塞进 waypoint（那里语义是巡点 ID）
            waypoint=None,
            sweep_index=self.sweep_index,
            sweeps_done=self.sweeps_done,
            note=self._note,
        )

    # -- 追击 --------------------------------------------------------------
    def _chase(
        self, obs: CombatObservation, t: float, target_x: float, target_count: int, *, reason: str
    ) -> CombatIntent:
        # 冷却期内不追（防振荡）
        if t < self._chase_cooldown_until:
            self.state = CombatState.PATROL
            return CombatIntent(
                CombatState.PATROL, target_count=target_count, note="chase-cooldown"
            )

        if self._chase_target_x is None or t - self._chase_committed_at >= self.config.chase_lock_ttl_sec:
            self._chase_committed_at = t
            if self._chase_target_x is None:
                self._chase_started_at = t
            self._chase_target_x = float(target_x)

        # 预算超限 -> 放弃追击并进冷却
        if t - self._chase_started_at > self.config.chase_budget_sec:
            self._chase_target_x = None
            self._chase_dir = None
            self._chase_cooldown_until = t + self.config.chase_abort_cooldown_sec
            self.state = CombatState.PATROL
            return CombatIntent(
                CombatState.PATROL,
                target_count=target_count,
                note="chase-budget-exceeded",
            )

        # 悬崖保护：追击目标 clamp 在当前平台内缩范围内
        safe_x = self._clamp_to_platform(obs, float(target_x))
        dx = safe_x - obs.wx
        if abs(dx) <= self.config.align_tolerance_px:
            self._chase_target_x = None
            self.state = CombatState.CHASE
            return CombatIntent(
                CombatState.CHASE, target_count=target_count, note="chase-arrived"
            )

        direction = 1 if dx > 0 else -1
        if self._chase_dir != direction:
            self._chase_dir = direction
        key = "right" if direction > 0 else "left"
        self._last_dir_cmd = direction
        self.state = CombatState.CHASE
        return CombatIntent(
            CombatState.CHASE,
            commands=[NavCommand(action="press", keys=(key,), hold_s=0.05, reason=reason)],
            target_count=target_count,
            note=reason,
        )

    def _clamp_to_platform(self, obs: CombatObservation, x: float) -> float:
        node = self.graph.platform_at(obs.wx, obs.feet_y)
        if node is None:
            return x
        margin = max(0.0, float(self.config.chase_edge_margin_px))
        lo = node.lo + margin
        hi = node.hi - margin
        if hi < lo:
            mid = (node.lo + node.hi) / 2.0
            return mid
        return min(max(x, lo), hi)

    # -- 巡逻 --------------------------------------------------------------
    def _patrol_step(
        self, obs: CombatObservation, t: float, *, prefix: Optional[List[NavCommand]] = None
    ) -> CombatIntent:
        commands: List[NavCommand] = list(prefix or [])

        if not self._waypoints:
            self.state = CombatState.BLOCKED
            return CombatIntent(CombatState.BLOCKED, commands=commands, note="no-waypoints")

        if self.sweeps_done and self.config.sweeps > 0 and self.sweeps_done >= self.config.sweeps:
            self.state = CombatState.DONE
            return CombatIntent(
                CombatState.DONE,
                commands=commands,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                note="sweeps-complete",
            )

        wp = self._waypoints[self.sweep_index]
        node = self.graph.nodes.get(wp)
        if node is None:
            self._advance_waypoint()
            return CombatIntent(
                CombatState.PATROL,
                commands=commands,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                note="skip-missing-waypoint",
            )

        if self._goal_waypoint != wp:
            self._goal_waypoint = wp
            self.navigator.set_goal(node.center_x, node.y_at(node.center_x), goal_node=wp)

        nav_obs = NavObservation(
            wx=obs.wx,
            feet_y=obs.feet_y,
            vx=obs.vx,
            facing=obs.facing,
            on_rope=obs.on_rope,
            rope_x=obs.rope_x,
            dir_cmd=self._last_dir_cmd,
            timestamp=t,
        )
        intent = self.navigator.tick(nav_obs, now=t)
        self._last_nav_state = getattr(intent.state, "value", str(intent.state))
        for cmd in intent.commands:
            commands.append(cmd)
            if "teleport" in cmd.keys:
                self._tp_settle_until = t + self.config.tp_settle_ms / 1000.0
                # 传送是瞬移：旧方向键与旧追击目标落地后全部失效，
                # 留着会让落地后的第一帧按传送前的方向继续走。
                self._last_dir_cmd = 0
                self._chase_dir = None
                self._chase_target_x = None
            if cmd.action == "press" and cmd.keys:
                self._last_dir_cmd = 1 if "right" in cmd.keys else (-1 if "left" in cmd.keys else 0)

        arrived = bool(intent.goal_reached) or (
            abs(obs.wx - node.center_x) <= self.config.arrive_tolerance_px
            and intent.state == NavState.DONE
        )
        if arrived:
            self._advance_waypoint()
            self.state = CombatState.PATROL
            return CombatIntent(
                CombatState.PATROL,
                commands=commands,
                waypoint=wp,
                sweep_index=self.sweep_index,
                sweeps_done=self.sweeps_done,
                nav_state=self._last_nav_state,
                note=intent.note or self._note,
            )

        # 卡死兜底：导航重规划预算耗尽后进入 BLOCKED。若不处理，单个物理
        # 不可达的巡点会永久冻结整轮巡逻（干跑实测：传送步 VERIFY 连续失败）。
        if intent.state == NavState.BLOCKED:
            if self._nav_blocked_since is None:
                self._nav_blocked_since = t
            elif t - self._nav_blocked_since >= max(0.2, self.config.nav_blocked_skip_sec):
                blocked_for = t - self._nav_blocked_since
                self._nav_blocked_since = None
                self._advance_waypoint()
                self.state = CombatState.PATROL
                return CombatIntent(
                    CombatState.PATROL,
                    commands=commands,
                    waypoint=wp,
                    sweep_index=self.sweep_index,
                    sweeps_done=self.sweeps_done,
                    nav_state=self._last_nav_state,
                    note=f"skip-blocked-waypoint-{blocked_for:.1f}s",
                )
        else:
            self._nav_blocked_since = None

        self.state = CombatState.PATROL
        return CombatIntent(
            CombatState.PATROL,
            commands=commands,
            waypoint=wp,
            sweep_index=self.sweep_index,
            sweeps_done=self.sweeps_done,
            nav_state=self._last_nav_state,
            note=intent.note or self._note,
        )

    def _advance_waypoint(self) -> None:
        if not self._waypoints:
            return
        self.sweep_index += 1
        if self.sweep_index >= len(self._waypoints):
            self.sweep_index = 0
            self.sweeps_done += 1
        self._goal_waypoint = None
        self._nav_blocked_since = None
        self.navigator.reset_transient_on_resume()

    # -- 命令下发 ----------------------------------------------------------
    def execute(self, intent: CombatIntent, *, now: Optional[float] = None) -> None:
        """把 intent 中的命令实际下发，并登记带 ``hold_s`` 的按键到期时刻。

        与 :meth:`navigation.navigator.PlatformNavigator.execute` 保持同构：
        ``press`` 只按下、不阻塞；释放由 :meth:`release_held` 按到期时刻补发，
        从而让 60 Hz 主循环永不被 ``hold_s`` 阻塞。

        override / 人工优先门控由 HidClient 的网关守卫保证：此处的
        ``press`` 在门控激活时会被静默丢弃，不会产生「幽灵按键」。
        """
        t = float(now if now is not None else time.perf_counter())
        for cmd in intent.commands:
            expire = t + max(0.0, float(cmd.hold_s))
            if cmd.action == "press":
                for key in cmd.keys:
                    if self.actions.press(key):
                        # 仅登记真正下发成功的键：被门控丢弃的键不需要释放。
                        self._held_keys[str(key)] = expire
            elif cmd.action == "release":
                for key in cmd.keys:
                    self.actions.release(key)
                    self._held_keys.pop(str(key), None)
            elif cmd.action == "tap":
                for key in cmd.keys:
                    self.actions.tap(key)
            elif cmd.action == "combo":
                self.actions.combo(list(cmd.keys))
            elif cmd.action == "wait":
                self.actions.wait(cmd.hold_s)
            # noop 不执行

    def release_held(self, *, now: Optional[float] = None, force: bool = False) -> int:
        """释放已到期的按住键；``force=True`` 立即释放全部。

        返回本次实际释放的键数量。幂等：重复调用不会对同一键重复下发 UP。
        这是 CAST/CHASE 之后防止方向键或攻击键残留的**唯一**收口，
        因此必须由调用方在暂停、巡点结束、异常退出路径上都调用一次。
        """
        if not self._held_keys:
            return 0
        t = float(now if now is not None else time.perf_counter())
        expired = [k for k, at in self._held_keys.items() if force or t >= at]
        released = 0
        for key in expired:
            self._held_keys.pop(key, None)
            try:
                self.actions.release(key)
                released += 1
            except Exception:  # noqa: BLE001 - 释放失败不能让主循环崩溃
                continue
        return released

    # 这些状态下不存在「需要保持的按键」：立即全量释放，避免残留。
    _RELEASE_NOW_STATES = (
        CombatState.IDLE,
        CombatState.PAUSED,
        CombatState.SETTLE,
        CombatState.BLOCKED,
        CombatState.DONE,
    )

    def tick_and_execute(
        self, observation: CombatObservation, *, now: Optional[float] = None
    ) -> CombatIntent:
        """tick + execute + 到期释放的便捷组合（供 runtime 主循环直接调用）。

        短路状态（暂停/落地屏障/阻塞/结束）一律强制释放全部按住键：
        尤其 ``SETTLE``，传送落地期间任何残留方向键都会把角色带离落点。
        """
        t = float(now if now is not None else time.perf_counter())
        intent = self.tick(observation, now=t)
        self.execute(intent, now=t)
        force = intent.state in self._RELEASE_NOW_STATES
        self.release_held(now=t, force=force)
        return intent

    # -- 喝药 --------------------------------------------------------------
    def _pot_commands(self, obs: CombatObservation, t: float) -> List[NavCommand]:
        out: List[NavCommand] = []
        hp = float(obs.hp_ratio)
        mp = float(obs.mp_ratio)
        if 0.0 < self.config.pot_hp_below and hp < self.config.pot_hp_below:
            if t - self._last_pot_at >= self.config.pot_cooldown_s:
                self._last_pot_at = t
                out.append(NavCommand(action="tap", keys=("hp_pot",), hold_s=0.04, reason="low-hp"))
        if 0.0 < self.config.pot_mp_below and mp < self.config.pot_mp_below:
            if t - self._last_mp_pot_at >= self.config.pot_cooldown_s:
                self._last_mp_pot_at = t
                out.append(NavCommand(action="tap", keys=("mp_pot",), hold_s=0.04, reason="low-mp"))
        return out

    # -- 状态导出 ----------------------------------------------------------
    def as_dict(self) -> Dict[str, object]:
        """供 Web/日志读取的轻量快照。"""
        now = time.perf_counter()
        aoe = self.skills.aoe
        return {
            "state": self.state.value,
            "auto_combat": bool(self.config.auto_combat),
            "mode": self.skills.mode,
            "mode_note": self._mode_note,
            "sweeps": int(self.config.sweeps),
            "sweep_index": int(self.sweep_index),
            "sweeps_done": int(self.sweeps_done),
            "waypoint": self._goal_waypoint,
            "waypoint_total": len(self._waypoints),
            "cast_lock_s": max(0.0, self._cast_lock_until - now),
            "chase_cooldown_s": max(0.0, self._chase_cooldown_until - now),
            "last_skill": self._last_skill_key,
            "aoe_ready_s": max(0.0, self._skill_ready_at.get(aoe.key, float("-inf")) - now)
            if aoe is not None
            else None,
            "live_targets": len(self._last_live_mobs),
            "nav_state": self._last_nav_state,
            "note": self._note,
        }
