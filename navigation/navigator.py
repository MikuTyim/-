"""navigation/navigator.py
===================================================================
非阻塞平台导航 FSM（Phase 3 / PlatformNavigator）。

按 SKILL.md Phase 3-2 实现 tick 状态机：

    idle/plan -> align/approach takeoff X -> commit jump/teleport/climb
              -> settle/verify landing -> replan on miss

窄平台与绳索稳定规则（逐条落实）：

* micro-tap 对齐仅用于 narrow->narrow 转换；narrow->wide 跳跃/下落
  直接跳过微对齐（落点余量充足）。
* 窄平台用 atomic tap + ~80ms settle rest，避免可变 sleep；
  EXEC_JUMP 退出时释放方向键；保留 cliff safety margin (8.5–11.5px)。
* lag 补偿 ``_eff_wx = wx + vx * obs_lag_sec`` 用于绳索抓取时机；
  ~150ms post-jump lockout 防止低绳索过早抓取检查。

依赖注入 CharacterActions（可 mock），tick 完全非阻塞：单次调用只推进
一小步并返回下一步动作意图，绝不 sleep 或同步 I/O。纯标准库实现。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from kvm.character_actions import CharacterActions
from map_data.map_loader import MapData

from .path_planner import PathPlanner, PathResult, PathStep
from .physics import PhysicsProfile
from .platform_graph import (
    CLIMB_META_DIRECT,
    EDGE_CLIMB,
    EDGE_JUMP_DROP,
    EDGE_JUMP_SIDE,
    EDGE_JUMP_UP,
    EDGE_PORTAL,
    EDGE_ROPE_TRANSFER,
    EDGE_TELEPORT_DOWN,
    EDGE_TELEPORT_SIDE,
    EDGE_TELEPORT_UP,
    EDGE_WALK,
    EDGE_WALK_DROP,
    GraphEdge,
    PlatformGraph,
    build_platform_graph,
)

__all__ = [
    "NavState",
    "NavCommand",
    "NavObservation",
    "NavIntent",
    "PlatformNavigator",
]


class NavState(str, Enum):
    """FSM 状态。"""

    IDLE = "idle"
    PLAN = "plan"
    ALIGN = "align"
    COMMIT = "commit"
    SETTLE = "settle"
    VERIFY = "verify"
    REPLAN = "replan"
    DONE = "done"
    BLOCKED = "blocked"


@dataclass
class NavObservation:
    """一次 tick 的角色观测（由上层定位/视觉系统注入）。"""

    wx: float                       # 角色世界 X
    feet_y: float                   # 角色脚底世界 Y
    vx: float = 0.0                 # 世界 X 速度（来自卡尔曼），供 lag 补偿
    facing: int = 0                 # -1 左 / +1 右 / 0 未知
    on_rope: bool = False           # 是否正挂在绳/梯上
    rope_x: Optional[float] = None  # 当前所在绳索 x（on_rope 时）
    dir_cmd: int = 0                # 当前持续按下的方向（-1/0/+1）
    timestamp: Optional[float] = None

    def eff_wx(self, obs_lag_sec: float) -> float:
        """延迟补偿后的有效世界 X（SKILL.md Phase 3-2 绳索抓取）。"""
        return float(self.wx) + float(self.vx) * float(obs_lag_sec)


@dataclass(frozen=True)
class NavCommand:
    """FSM 输出的一条键鼠意图（不直接执行，便于单测与 override 门控）。"""

    action: str                     # press/release/tap/combo/wait
    keys: Tuple[str, ...] = ()
    hold_s: float = 0.0
    reason: str = ""

    @property
    def is_noop(self) -> bool:
        return self.action == "noop"


@dataclass
class NavIntent:
    """tick 的返回值：状态 + 建议动作 + 诊断。"""

    state: NavState
    commands: List[NavCommand] = field(default_factory=list)
    step: Optional[PathStep] = None
    goal_reached: bool = False
    replan_count: int = 0
    note: str = ""


@dataclass
class _ActiveStep:
    """当前正在执行的一步及其时序状态。"""

    step: PathStep
    entered_at: float
    committed_at: Optional[float] = None
    micro_tap_done: bool = False
    release_sent: bool = False


class PlatformNavigator:
    """非阻塞的平台导航 FSM。

    通过注入的 :class:`CharacterActions` 下发按键；所有等待用 ``now``
    时间戳比较实现，tick 永不阻塞。``reset_transient_on_resume`` 供
    Phase 5 combat engine 在 override/human pause 结束后清理瞬态。
    """

    def __init__(
        self,
        graph: PlatformGraph,
        actions: CharacterActions,
        physics: Optional[PhysicsProfile] = None,
        *,
        replan_limit: int = 3,
        align_tolerance_px: float = 6.0,
    ) -> None:
        self.graph = graph
        self.actions = actions
        self.physics = physics or graph.physics
        self.planner = PathPlanner(graph, self.physics)
        self.replan_limit = int(replan_limit)
        self.align_tol = float(align_tolerance_px)

        self.state: NavState = NavState.IDLE
        self.path: Optional[PathResult] = None
        self._step_idx = 0
        self._active: Optional[_ActiveStep] = None
        self._goal_x: Optional[float] = None
        self._goal_y: Optional[float] = None
        self._goal_node: Optional[str] = None
        self._replan_count = 0
        self._last_tick: Optional[float] = None
        self._last_obs: Optional[NavObservation] = None
        self._note = ""
        self._last_intent: Optional[NavIntent] = None

    # -- 目标设置 ----------------------------------------------------------
    def set_goal(
        self,
        goal_x: float,
        goal_y: Optional[float] = None,
        *,
        goal_node: Optional[str] = None,
    ) -> None:
        """设置导航目标并回到 plan 态（保留当前物理瞬态）。"""
        self._goal_x = float(goal_x)
        self._goal_y = None if goal_y is None else float(goal_y)
        self._goal_node = goal_node
        self.path = None
        self._step_idx = 0
        self._active = None
        self._replan_count = 0
        self.state = NavState.PLAN

    @property
    def goal_reached(self) -> bool:
        return self.state == NavState.DONE

    # -- 瞬态清理 ----------------------------------------------------------
    def reset_transient_on_resume(self, now: Optional[float] = None) -> None:
        """override/human pause 结束后清掉残留按键、锁与速度估计。

        与 CombatEngine.reset_transient_on_resume 对称（SKILL.md Phase 5-2）。
        """
        self.actions.hid.release_all(bypass_override=True)
        self._active = None
        self._last_tick = None
        self._last_obs = None
        self._replan_count = 0
        self._note = "resumed"
        # 若已有目标则重新规划，否则回 idle
        self.state = NavState.PLAN if self._goal_x is not None else NavState.IDLE

    # -- 主 tick -----------------------------------------------------------
    def tick(
        self, observation: NavObservation, *, now: Optional[float] = None
    ) -> NavIntent:
        """推进一帧导航（非阻塞）。

        调用方应以 ~30Hz 调用；每次返回一个 :class:`NavIntent`，其中包含
        建议执行的命令序列。上层可直接把 commands 转给 actions 执行，
        或在本 FSM 内部按 ``auto_execute`` 策略下发（此处仅返回意图，
        保持可测试性与 override 门控透明）。
        """
        t = float(now if now is not None else time.perf_counter())
        self._last_tick = t
        self._last_obs = observation

        # 暂停态：不推进，释放方向键，输出空命令
        if self.actions.is_paused:
            self.actions.release("left")
            self.actions.release("right")
            intent = NavIntent(self.state, note="paused")
            self._last_intent = intent
            return intent

        if self.state in (NavState.IDLE, NavState.BLOCKED):
            intent = self._on_idle(observation, t)
        elif self.state == NavState.PLAN:
            intent = self._on_plan(observation, t)
        elif self.state == NavState.ALIGN:
            intent = self._on_align(observation, t)
        elif self.state == NavState.COMMIT:
            intent = self._on_commit(observation, t)
        elif self.state == NavState.SETTLE:
            intent = self._on_settle(observation, t)
        elif self.state == NavState.VERIFY:
            intent = self._on_verify(observation, t)
        elif self.state == NavState.REPLAN:
            intent = self._on_replan(observation, t)
        elif self.state == NavState.DONE:
            intent = NavIntent(NavState.DONE, goal_reached=True, note=self._note)
        else:  # pragma: no cover - 防御
            intent = NavIntent(NavState.IDLE, note="unknown-state")

        self._note = intent.note or self._note
        self._last_intent = intent
        return intent

    # -- 各状态处理 --------------------------------------------------------
    def _on_idle(self, obs: NavObservation, now: float) -> NavIntent:
        if self._goal_x is None:
            return NavIntent(NavState.IDLE, note="no-goal")
        self.state = NavState.PLAN
        return NavIntent(NavState.PLAN, note="kickoff-plan")

    def _on_plan(self, obs: NavObservation, now: float) -> NavIntent:
        assert self._goal_x is not None
        result = self.planner.plan(
            obs.wx,
            self._goal_x,
            start_y=obs.feet_y,
            goal_y=self._goal_y,
            goal_node_id=self._goal_node,
        )
        if not result.found:
            self.state = NavState.BLOCKED
            return NavIntent(NavState.BLOCKED, note="no-path")
        self.path = result
        self._step_idx = 0
        # 注意：此处**不得**清零 _replan_count。REPLAN→PLAN 会重新进入本函数，
        # 若在此清零则 replan_limit 永远无法累积，物理不可达的边会无限重试。
        # 计数在 set_goal / reset_transient_on_resume / 成功推进一步时清零。
        if not result.steps:
            # 已在目标平台：走到 goal_x 即完成
            self.state = NavState.ALIGN
            self._active = None
            return NavIntent(
                NavState.ALIGN, note="same-platform", goal_reached=False
            )
        self.state = NavState.ALIGN
        self._active = None
        return NavIntent(NavState.ALIGN, note=f"planned-{len(result.steps)}-steps")

    def _current_step(self) -> Optional[PathStep]:
        if self.path is None or self._step_idx >= len(self.path.steps):
            return None
        return self.path.steps[self._step_idx]

    def _on_align(self, obs: NavObservation, now: float) -> NavIntent:
        step = self._current_step()
        if step is None:
            # 无剩余边：目标同平台，直接用走位对齐 goal_x
            return self._align_to_goal(obs, now)

        if self._active is None or self._active.step is not step:
            self._active = _ActiveStep(step=step, entered_at=now)

        active = self._active
        eff_wx = obs.eff_wx(self.physics.obs_lag_sec)
        target_x = step.from_x

        # 窄平台 cliff safety margin：起跳点内缩，避免贴边
        margin = self.physics.cliff_margin_px
        from_node = self.graph.nodes.get(step.from_node)
        to_node = self.graph.nodes.get(step.to_node)
        if from_node and from_node.is_platform:
            if target_x >= from_node.center_x:
                target_x = min(target_x, from_node.hi - margin)
            else:
                target_x = max(target_x, from_node.lo + margin)

        dx = target_x - eff_wx
        note = f"align dx={dx:.1f}"

        # 窄->窄才 micro-tap；narrow->wide 跳过微对齐
        narrow_to_narrow = bool(
            from_node and to_node and from_node.is_narrow() and to_node.is_narrow()
        )

        if abs(dx) <= self.align_tol:
            # 已对齐：释放方向键，进入 commit
            self.actions.release("left")
            self.actions.release("right")
            self.state = NavState.COMMIT
            active.committed_at = None
            return NavIntent(
                NavState.COMMIT,
                commands=[
                    NavCommand("release", ("left",), reason="aligned"),
                    NavCommand("release", ("right",), reason="aligned"),
                ],
                step=step,
                note="aligned->commit",
            )

        direction = "right" if dx > 0 else "left"
        settle_ms = self.physics.settle_rest_ms / 1000.0
        elapsed = now - active.entered_at

        if narrow_to_narrow and abs(dx) <= self.align_tol * 3.0:
            # 窄->窄：atomic tap + brief settle rest，避免可变 sleep
            if not active.micro_tap_done:
                active.micro_tap_done = True
                active.entered_at = now
                return NavIntent(
                    NavState.ALIGN,
                    commands=[NavCommand("tap", (direction,), reason="micro-align")],
                    step=step,
                    note="micro-tap",
                )
            if elapsed < settle_ms:
                return NavIntent(NavState.ALIGN, step=step, note="micro-settle")
            active.micro_tap_done = False
            active.entered_at = now

        # 常规走位：持续按方向键
        return NavIntent(
            NavState.ALIGN,
            commands=[NavCommand("press", (direction,), reason="approach")],
            step=step,
            note=note,
        )

    def _align_to_goal(self, obs: NavObservation, now: float) -> NavIntent:
        """同平台内走到 goal_x。"""
        assert self._goal_x is not None
        eff_wx = obs.eff_wx(self.physics.obs_lag_sec)
        dx = self._goal_x - eff_wx
        if abs(dx) <= self.align_tol:
            self.actions.release("left")
            self.actions.release("right")
            self.state = NavState.DONE
            return NavIntent(
                NavState.DONE,
                commands=[
                    NavCommand("release", ("left",), reason="goal"),
                    NavCommand("release", ("right",), reason="goal"),
                ],
                goal_reached=True,
                note="goal-reached",
            )
        direction = "right" if dx > 0 else "left"
        return NavIntent(
            NavState.ALIGN,
            commands=[NavCommand("press", (direction,), reason="goal-walk")],
            note=f"goal-walk dx={dx:.1f}",
        )

    def _on_commit(self, obs: NavObservation, now: float) -> NavIntent:
        step = self._current_step()
        if step is None:
            self.state = NavState.DONE
            return NavIntent(NavState.DONE, goal_reached=True, note="no-step-commit")
        active = self._active
        if active is None:
            active = _ActiveStep(step=step, entered_at=now)
            self._active = active
        if active.committed_at is not None:
            # 已提交：下一帧进入 settle，避免停留死循环
            self.state = NavState.SETTLE
            return NavIntent(NavState.SETTLE, step=step, note="commit->settle")

        active.committed_at = now
        cmds = self._command_for_edge(step, obs)
        return NavIntent(
            NavState.COMMIT,
            commands=cmds,
            step=step,
            note=f"commit-{step.kind}",
        )

    def _command_for_edge(self, step: PathStep, obs: NavObservation) -> List[NavCommand]:
        """把一条边转换为具体按键意图；EXEC_JUMP 后释放方向键。"""
        edge = step.edge
        dx = step.to_x - step.from_x
        direction = "right" if dx >= 0 else "left"
        cmds: List[NavCommand] = []

        if edge.kind in (EDGE_WALK,):
            cmds.append(NavCommand("press", (direction,), reason="walk"))
            return cmds

        if edge.kind in (EDGE_TELEPORT_UP, EDGE_TELEPORT_SIDE, EDGE_TELEPORT_DOWN):
            cmds.append(NavCommand("tap", ("teleport",), reason="teleport"))
            # EXEC_TELEPORT 退出也释放方向键
            cmds.append(NavCommand("release", (direction,), reason="post-teleport"))
            return cmds

        if edge.kind == EDGE_CLIMB:
            if edge.meta == CLIMB_META_JUMP:
                # jump-climb：先跳抓绳，再上
                cmds.append(NavCommand("combo", ("jump", "up"), reason="jump-climb"))
            else:
                cmds.append(NavCommand("press", ("up",), reason="direct-climb"))
            return cmds

        if edge.kind == EDGE_ROPE_TRANSFER:
            cmds.append(NavCommand("combo", ("jump", direction), reason="rope-transfer"))
            return cmds

        if edge.kind == EDGE_PORTAL:
            cmds.append(NavCommand("press", (direction,), reason="portal-approach"))
            return cmds

        # JUMP_UP / JUMP_SIDE / JUMP_DROP / WALK_DROP
        if edge.kind == EDGE_WALK_DROP:
            cmds.append(NavCommand("press", (direction,), reason="walk-off"))
            return cmds
        # 跳跃：方向 + jump 原子组合
        cmds.append(NavCommand("combo", (direction, "jump"), reason="jump"))
        # EXEC_JUMP 退出时释放方向键（保持终极安全）
        cmds.append(NavCommand("release", (direction,), reason="post-jump-release"))
        return cmds

    def _on_settle(self, obs: NavObservation, now: float) -> NavIntent:
        step = self._current_step()
        if step is None:
            self.state = NavState.VERIFY
            return NavIntent(NavState.VERIFY, note="settle-skip")
        active = self._active
        if active is None or active.committed_at is None:
            self.state = NavState.VERIFY
            return NavIntent(NavState.VERIFY, step=step, note="settle-no-commit")

        wait = self._settle_duration(step.edge)
        if now - active.committed_at < wait:
            return NavIntent(NavState.SETTLE, step=step, note="settling")

        # settle 结束：确保释放方向键
        cmds: List[NavCommand] = []
        if not active.release_sent:
            active.release_sent = True
            cmds = [
                NavCommand("release", ("left",), reason="settle-done"),
                NavCommand("release", ("right",), reason="settle-done"),
            ]
        self.state = NavState.VERIFY
        return NavIntent(NavState.VERIFY, commands=cmds, step=step, note="settle-done")

    def _settle_duration(self, edge: GraphEdge) -> float:
        """根据边类型估算落定等待时长（秒）。"""
        p = self.physics
        if edge.is_teleport:
            return 0.39  # Phase 5-2 post-teleport settle barrier ~0.39s
        if edge.kind == EDGE_CLIMB:
            return max(0.12, abs(edge.dy) / 120.0)
        if edge.kind in (EDGE_JUMP_UP, EDGE_JUMP_SIDE, EDGE_JUMP_DROP):
            return p.jump_apex_time() * 2.0 + 0.08
        if edge.kind in (EDGE_WALK_DROP,):
            return p.fall_time(max(0.0, -edge.dy)) + 0.06
        return 0.10

    def _on_verify(self, obs: NavObservation, now: float) -> NavIntent:
        step = self._current_step()
        if step is None:
            return self._complete_or_replan(True, obs, now)

        active = self._active
        committed_at = active.committed_at if active else (now - 1.0)
        lockout = self.physics.post_jump_lockout_ms / 1000.0
        eff_wx = obs.eff_wx(self.physics.obs_lag_sec)

        # post-jump lockout：低绳索过早抓取检查一律跳过
        if now - committed_at < lockout:
            return NavIntent(
                NavState.VERIFY, step=step, note="post-jump-lockout"
            )

        tol = max(self.align_tol, self.physics.cliff_margin_px)
        landed = abs(eff_wx - step.to_x) <= tol

        # 绳索锚定验证：若目标节点为绳索，用 eff_wx 检查是否贴近 rope.x
        to_node = self.graph.nodes.get(step.to_node)
        if to_node and to_node.is_rope:
            rope_x = to_node.lo
            landed = landed or abs(eff_wx - rope_x) <= tol
            # jump_grab_rope：挂上绳索也算成功
            if obs.on_rope and obs.rope_x is not None and abs(obs.rope_x - rope_x) <= tol:
                landed = True

        return self._complete_or_replan(landed, obs, now)

    def _complete_or_replan(
        self, success: bool, obs: NavObservation, now: float
    ) -> NavIntent:
        if success:
            self._step_idx += 1
            self._active = None
            # 推进一步成功：清空重规划计数，使预算按「同一步连续失败」计算。
            self._replan_count = 0
            if self.path and self._step_idx < len(self.path.steps):
                self.state = NavState.ALIGN
                return NavIntent(
                    NavState.ALIGN, note=f"step-{self._step_idx}-ok"
                )
            self.state = NavState.DONE
            return NavIntent(
                NavState.DONE,
                goal_reached=True,
                step=self.path.steps[-1] if self.path and self.path.steps else None,
                note="goal-reached",
            )

        # miss -> replan（有上限）
        if self._replan_count < self.replan_limit:
            self._replan_count += 1
            self.state = NavState.REPLAN
            return NavIntent(
                NavState.REPLAN,
                note=f"landing-miss-replan-{self._replan_count}",
                replan_count=self._replan_count,
            )
        self.state = NavState.BLOCKED
        return NavIntent(
            NavState.BLOCKED,
            note="replan-limit-exceeded",
            replan_count=self._replan_count,
        )

    def _on_replan(self, obs: NavObservation, now: float) -> NavIntent:
        # REPLAN 一帧后转 PLAN 重新规划（非阻塞，分帧完成）
        self.state = NavState.PLAN
        self.path = None
        self._step_idx = 0
        self._active = None
        return NavIntent(NavState.PLAN, note="replan->plan")

    # -- 命令执行辅助（供上层或测试调用） ---------------------------------
    def execute(self, intent: NavIntent) -> None:
        """把 intent 中的命令实际下发给 CharacterActions。

        上层可选择调用此方法；override/human 门控由 HidClient 守卫保证。
        """
        for cmd in intent.commands:
            if cmd.action == "press":
                for key in cmd.keys:
                    self.actions.press(key)
            elif cmd.action == "release":
                for key in cmd.keys:
                    self.actions.release(key)
            elif cmd.action == "tap":
                for key in cmd.keys:
                    self.actions.tap(key)
            elif cmd.action == "combo":
                self.actions.combo(list(cmd.keys))
            elif cmd.action == "wait":
                self.actions.wait(cmd.hold_s)
            # noop 不执行

    def tick_and_execute(
        self, observation: NavObservation, *, now: Optional[float] = None
    ) -> NavIntent:
        """tick + execute 的便捷组合。"""
        intent = self.tick(observation, now=now)
        self.execute(intent)
        return intent


def build_navigator(
    map_data: MapData,
    actions: CharacterActions,
    physics: Optional[PhysicsProfile] = None,
    **kwargs: object,
) -> PlatformNavigator:
    """从 MapData 一步构建 PlatformNavigator（便于集成）。"""
    graph = build_platform_graph(map_data, physics)
    return PlatformNavigator(graph, actions, physics, **kwargs)  # type: ignore[arg-type]
