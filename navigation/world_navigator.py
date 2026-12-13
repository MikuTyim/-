"""navigation/world_navigator.py
===================================================================
非阻塞跨图 waypoint FSM（Phase 3 / WorldNavigator）。

按 SKILL.md Phase 3-3 实现：

* 配合 PlatformNavigator 逐段执行 WorldGraph 规划出的跨图路线。
* portal 到达后触发"快速地图切换 OCR 校验"（通过注入回调
  ``map_change_checker`` 实现；返回目标 map_id 即校验通过）。
* 支持多 waypoint 巡游与 looped patrols；每个 waypoint 内部先由
  PlatformNavigator 走到本图 portal，再等待地图切换确认，然后推进下一段。
* tick 完全非阻塞（分帧推进），提供 reset_transient_on_resume(now)。

依赖注入 WorldGraph + PlatformNavigator + 可选 OCR 校验回调，
纯标准库实现，可完全 mock 单测。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .platform_graph import PlatformGraph
from .navigator import NavIntent, NavObservation, PlatformNavigator
from .world_graph import WorldEdge, WorldGraph, WorldRoute

__all__ = [
    "WorldNavState",
    "WorldNavIntent",
    "WorldNavigator",
    "build_world_navigator",
]

MapChangeChecker = Callable[[int], bool]
"""地图切换校验回调：入参期望 map_id，返回是否已到达该图。"""


class WorldNavState(str, Enum):
    IDLE = "idle"
    PLANNING = "planning"
    TO_PORTAL = "to_portal"       # 本图内走向 portal（委托 PlatformNavigator）
    AWAIT_MAP_CHANGE = "await_map_change"  # 等待 OCR 确认地图切换
    ADVANCE = "advance"          # 推进到下一段 / waypoint
    DONE = "done"
    BLOCKED = "blocked"


@dataclass
class WorldNavIntent:
    """跨图 tick 返回值。"""

    state: WorldNavState
    segment_index: int = 0
    waypoint_index: int = 0
    current_map: int = 0
    target_map: int = 0
    inner: Optional[NavIntent] = None
    map_change_checked: bool = False
    tour_done: bool = False
    note: str = ""


@dataclass
class _Segment:
    """一段跨图行程。"""

    route: WorldRoute
    src_map: int
    dst_map: int
    portal: WorldEdge


class WorldNavigator:
    """跨图 waypoint FSM（非阻塞）。"""

    def __init__(
        self,
        world_graph: WorldGraph,
        platform_navigator: PlatformNavigator,
        *,
        map_change_checker: Optional[MapChangeChecker] = None,
        map_change_timeout_s: float = 4.0,
        arrival_tolerance_px: float = 24.0,
    ) -> None:
        self.world = world_graph
        self.inner = platform_navigator
        self.map_change_checker = map_change_checker
        self.map_change_timeout = float(map_change_timeout_s)
        self.arrival_tol = float(arrival_tolerance_px)

        self.state = WorldNavState.IDLE
        self._waypoints: List[int] = []
        self._loop = False
        self._wp_index = 0
        self._segments: List[_Segment] = []
        self._seg_index = 0
        self._current_map = 0
        self._await_since: Optional[float] = None
        self._checked_at: Optional[float] = None
        self._note = ""
        self._tour_done = False

    # -- 目标设置 ----------------------------------------------------------
    def set_tour(
        self,
        waypoints: Sequence[int],
        *,
        loop: bool = False,
        current_map: int,
    ) -> None:
        """设置跨图巡游路线（map_id 序列）。"""
        self._waypoints = [int(m) for m in waypoints]
        self._loop = bool(loop)
        self._current_map = int(current_map)
        self._wp_index = 0
        self._segments = []
        self._seg_index = 0
        self._await_since = None
        self._checked_at = None
        self._tour_done = False
        self.state = WorldNavState.PLANNING
        self._note = "tour-set"

    @property
    def tour_done(self) -> bool:
        return self._tour_done or self.state == WorldNavState.DONE

    @property
    def current_map(self) -> int:
        return self._current_map

    # -- 瞬态清理 ----------------------------------------------------------
    def reset_transient_on_resume(self, now: Optional[float] = None) -> None:
        """override/human pause 结束后清理瞬态（与 PlatformNavigator 对称）。"""
        self.inner.reset_transient_on_resume(now)
        self._await_since = None
        self._checked_at = None
        self._note = "resumed"
        self.state = WorldNavState.PLANNING if self._waypoints else WorldNavState.IDLE

    # -- 主 tick -----------------------------------------------------------
    def tick(
        self,
        observation: NavObservation,
        *,
        now: Optional[float] = None,
        detected_map_id: Optional[int] = None,
    ) -> WorldNavIntent:
        """推进一帧跨图导航（非阻塞）。

        ``detected_map_id`` 为上层 OCR 已经识别到的当前地图 ID；若提供，
        优先用它做地图切换校验；否则调用 ``map_change_checker`` 回调。
        """
        t = float(now if now is not None else time.perf_counter())
        if self.inner.actions.is_paused:
            return WorldNavIntent(
                self.state,
                current_map=self._current_map,
                note="paused",
            )

        if self.state == WorldNavState.IDLE:
            intent = self._on_idle()
        elif self.state == WorldNavState.PLANNING:
            intent = self._on_planning()
        elif self.state == WorldNavState.TO_PORTAL:
            intent = self._on_to_portal(observation, t)
        elif self.state == WorldNavState.AWAIT_MAP_CHANGE:
            intent = self._on_await_map_change(t, detected_map_id)
        elif self.state == WorldNavState.ADVANCE:
            intent = self._on_advance()
        elif self.state == WorldNavState.DONE:
            intent = WorldNavIntent(
                WorldNavState.DONE,
                current_map=self._current_map,
                tour_done=True,
                note="tour-done",
            )
        elif self.state == WorldNavState.BLOCKED:
            intent = WorldNavIntent(
                WorldNavState.BLOCKED,
                current_map=self._current_map,
                note=self._note or "blocked",
            )
        else:  # pragma: no cover
            intent = WorldNavIntent(WorldNavState.IDLE)

        self._note = intent.note or self._note
        return intent

    # -- 状态处理 ----------------------------------------------------------
    def _on_idle(self) -> WorldNavIntent:
        if not self._waypoints:
            return WorldNavIntent(WorldNavState.IDLE, note="no-tour")
        self.state = WorldNavState.PLANNING
        return WorldNavIntent(WorldNavState.PLANNING, note="kickoff")

    def _on_planning(self) -> WorldNavIntent:
        """为当前 waypoint 规划跨图段序列。"""
        if self._wp_index >= len(self._waypoints):
            self._tour_done = True
            self.state = WorldNavState.DONE
            return WorldNavIntent(
                WorldNavState.DONE, current_map=self._current_map, tour_done=True,
                note="all-waypoints-done",
            )

        target = self._waypoints[self._wp_index]
        if target == self._current_map:
            # 已在目标图：直接推进 waypoint
            self._wp_index += 1
            self.state = WorldNavState.ADVANCE
            return WorldNavIntent(
                WorldNavState.ADVANCE, current_map=self._current_map,
                waypoint_index=self._wp_index, note="already-at-waypoint",
            )

        route = self.world.route(self._current_map, target)
        if not route.found or not route.edges:
            self.state = WorldNavState.BLOCKED
            return WorldNavIntent(
                WorldNavState.BLOCKED, current_map=self._current_map,
                target_map=target, note="no-world-path",
            )

        self._segments = [
            _Segment(route=route, src_map=edge.src_map, dst_map=edge.dst_map, portal=edge)
            for edge in route.edges
        ]
        self._seg_index = 0
        self.state = WorldNavState.TO_PORTAL
        return WorldNavIntent(
            WorldNavState.TO_PORTAL, current_map=self._current_map,
            target_map=target, segment_index=0, note=f"planned-{len(self._segments)}-hops",
        )

    def _on_to_portal(
        self, observation: NavObservation, now: float
    ) -> WorldNavIntent:
        seg = self._segments[self._seg_index] if self._seg_index < len(self._segments) else None
        if seg is None:
            self.state = WorldNavState.ADVANCE
            return WorldNavIntent(WorldNavState.ADVANCE, note="no-segment")

        # 委托 PlatformNavigator 走向 portal 的源坐标
        portal_x = seg.portal.src_x
        if not self.inner.goal_reached:
            # 只有当 inner 目标不是当前 portal 时才重设，避免每帧重规划
            inner_goal = getattr(self.inner, "_goal_x", None)
            if inner_goal is None or abs(float(inner_goal) - portal_x) > self.arrival_tol:
                self.inner.set_goal(portal_x, seg.portal.src_y)
            inner_intent = self.inner.tick(observation, now=now)
            self.inner.execute(inner_intent)
            return WorldNavIntent(
                WorldNavState.TO_PORTAL,
                segment_index=self._seg_index,
                current_map=self._current_map,
                target_map=seg.dst_map,
                inner=inner_intent,
                note=inner_intent.note or "to-portal",
            )

        # 到达 portal：进入地图切换校验
        self.state = WorldNavState.AWAIT_MAP_CHANGE
        self._await_since = now
        self._checked_at = None
        return WorldNavIntent(
            WorldNavState.AWAIT_MAP_CHANGE,
            segment_index=self._seg_index,
            current_map=self._current_map,
            target_map=seg.dst_map,
            note="portal-reached-await-ocr",
        )

    def _on_await_map_change(
        self, now: float, detected_map_id: Optional[int]
    ) -> WorldNavIntent:
        seg = self._segments[self._seg_index]
        target = seg.dst_map

        # 快速 OCR 校验：一旦确认到达目标图立即推进（漏检时限时兜底）
        confirmed = False
        if detected_map_id is not None:
            confirmed = int(detected_map_id) == int(target)
        elif self.map_change_checker is not None:
            confirmed = bool(self.map_change_checker(target))

        checked = detected_map_id is not None or self.map_change_checker is not None
        if confirmed:
            self._current_map = target
            self._seg_index += 1
            self.inner.reset_transient_on_resume(now)
            if self._seg_index < len(self._segments):
                self.state = WorldNavState.TO_PORTAL
                note = "map-changed-next-hop"
            else:
                self._wp_index += 1
                self.state = WorldNavState.ADVANCE
                note = "map-changed-segment-done"
            return WorldNavIntent(
                self.state,
                segment_index=self._seg_index,
                waypoint_index=self._wp_index,
                current_map=self._current_map,
                target_map=target,
                map_change_checked=True,
                note=note,
            )

        # 超时：无校验回调时按到达即确认；有回调但超时则阻塞告警
        elapsed = now - (self._await_since or now)
        if self.map_change_checker is None and detected_map_id is None:
            # 未注入校验：portal 到达即视为切换成功（兼容纯逻辑场景）
            self._current_map = target
            self._seg_index += 1
            self.inner.reset_transient_on_resume(now)
            if self._seg_index < len(self._segments):
                self.state = WorldNavState.TO_PORTAL
            else:
                self._wp_index += 1
                self.state = WorldNavState.ADVANCE
            return WorldNavIntent(
                self.state, current_map=self._current_map, target_map=target,
                note="map-change-assumed",
            )

        if elapsed > self.map_change_timeout:
            self.state = WorldNavState.BLOCKED
            return WorldNavIntent(
                WorldNavState.BLOCKED, current_map=self._current_map,
                target_map=target, map_change_checked=checked,
                note="map-change-timeout",
            )

        return WorldNavIntent(
            WorldNavState.AWAIT_MAP_CHANGE,
            segment_index=self._seg_index,
            current_map=self._current_map,
            target_map=target,
            map_change_checked=checked,
            note="awaiting-ocr",
        )

    def _on_advance(self) -> WorldNavIntent:
        """推进 waypoint 指针或结束巡游（含 loop 回绕）。"""
        if self._wp_index >= len(self._waypoints):
            if self._loop:
                self._wp_index = 0
                self.state = WorldNavState.PLANNING
                return WorldNavIntent(
                    WorldNavState.PLANNING, current_map=self._current_map,
                    note="loop-restart",
                )
            self.state = WorldNavState.DONE
            self._tour_done = True
            return WorldNavIntent(
                WorldNavState.DONE, current_map=self._current_map,
                tour_done=True, note="tour-done",
            )
        self.state = WorldNavState.PLANNING
        return WorldNavIntent(
            WorldNavState.PLANNING, current_map=self._current_map,
            waypoint_index=self._wp_index, note="next-waypoint",
        )


def build_world_navigator(
    world_graph: WorldGraph,
    platform_navigator: PlatformNavigator,
    **kwargs: object,
) -> WorldNavigator:
    """函数式入口。"""
    return WorldNavigator(world_graph, platform_navigator, **kwargs)  # type: ignore[arg-type]
