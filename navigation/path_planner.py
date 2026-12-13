"""navigation/path_planner.py
===================================================================
位置感知 Dijkstra 寻路（Phase 3 / PathPlanner）。

按 SKILL.md Phase 3-2 实现：

* 在 PlatformGraph 上做 Dijkstra，代价为边 cost + 起点/终点平台内的
  水平行走代价（位置感知：同一目标从不同 x 出发得到不同起跳点）。
* 起点按当前世界 (x, y) 动态确定落在哪个平台；目标可为平台 ID、
  世界 x（自动选最近平台），或多段 waypoint。
* 跳跃/传送/爬绳类边带小幅风险惩罚，使同等代价下优先平稳路径。

纯标准库实现，无第三方依赖，可完整单测。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .physics import PhysicsProfile, horizontal_hold_time
from .platform_graph import (
    EDGE_CLIMB,
    EDGE_JUMP_DROP,
    EDGE_JUMP_SIDE,
    EDGE_JUMP_UP,
    EDGE_TELEPORT_DOWN,
    EDGE_TELEPORT_SIDE,
    EDGE_TELEPORT_UP,
    EDGE_WALK_DROP,
    GraphEdge,
    GraphNode,
    PlatformGraph,
    node_id,
)

__all__ = [
    "PathStep",
    "PathResult",
    "PathPlanner",
    "plan_path",
]

# 边类型的风险惩罚（叠加在 cost 上，偏好平稳路径）
_RISK_PENALTY: Dict[str, float] = {
    EDGE_WALK_DROP: 0.04,
    EDGE_JUMP_SIDE: 0.05,
    EDGE_JUMP_UP: 0.08,
    EDGE_JUMP_DROP: 0.10,
    EDGE_CLIMB: 0.06,
    EDGE_TELEPORT_SIDE: 0.12,
    EDGE_TELEPORT_UP: 0.14,
    EDGE_TELEPORT_DOWN: 0.14,
}


@dataclass(frozen=True)
class PathStep:
    """路径中的一步：沿 edge 从 from_x 走到/跳到 to_x。"""

    edge: GraphEdge
    from_node: str
    to_node: str
    from_x: float
    to_x: float

    @property
    def kind(self) -> str:
        return self.edge.kind

    @property
    def is_jump(self) -> bool:
        return self.edge.is_jump

    @property
    def is_teleport(self) -> bool:
        return self.edge.is_teleport

    @property
    def is_climb(self) -> bool:
        return self.edge.is_climb


@dataclass
class PathResult:
    """寻路结果。"""

    steps: List[PathStep] = field(default_factory=list)
    total_cost: float = 0.0
    start_node: str = ""
    goal_node: str = ""
    start_x: float = 0.0
    goal_x: float = 0.0
    found: bool = False

    def __bool__(self) -> bool:
        return self.found

    def __len__(self) -> int:
        return len(self.steps)

    def node_sequence(self) -> List[str]:
        """返回经过的节点 ID 序列（含起点）。"""
        if not self.steps:
            return [self.start_node] if self.start_node else []
        seq = [self.steps[0].from_node]
        seq.extend(step.to_node for step in self.steps)
        return seq


class PathPlanner:
    """在 PlatformGraph 上执行位置感知的 Dijkstra。"""

    def __init__(self, graph: PlatformGraph, physics: Optional[PhysicsProfile] = None):
        self.graph = graph
        self.physics = physics or (graph.physics if graph else PhysicsProfile())

    # -- 辅助 --------------------------------------------------------------
    def _edge_cost(self, edge: GraphEdge) -> float:
        return max(0.0, float(edge.cost)) + _RISK_PENALTY.get(edge.kind, 0.0)

    def _intra_platform_cost(self, node: GraphNode, from_x: float, to_x: float) -> float:
        """同一平台内的水平行走代价。"""
        if not node.is_platform:
            return 0.0
        a = max(node.lo, min(node.hi, from_x))
        b = max(node.lo, min(node.hi, to_x))
        return horizontal_hold_time(abs(b - a), self.physics.effective_walk_speed)

    def resolve_start(
        self, x: float, y: Optional[float] = None
    ) -> Optional[GraphNode]:
        """按当前世界坐标解析起始平台。"""
        return self.graph.platform_at(x, y)

    def resolve_goal(
        self, x: float, y: Optional[float] = None
    ) -> Optional[GraphNode]:
        """按目标世界坐标解析目标平台。"""
        return self.graph.platform_at(x, y)

    # -- 主算法 ------------------------------------------------------------
    def plan(
        self,
        start_x: float,
        goal_x: float,
        *,
        start_y: Optional[float] = None,
        goal_y: Optional[float] = None,
        start_node: Optional[str] = None,
        goal_node_id: Optional[str] = None,
        max_cost: float = 1e9,
    ) -> PathResult:
        """从 start_x 到 goal_x 的位置感知 Dijkstra。

        ``start_node``/``goal_node_id`` 可显式指定（用于跨图导航锚点）；
        否则按 x（与可选 y）自动解析。
        """
        origin = (
            self.graph.nodes.get(start_node) if start_node else self.resolve_start(start_x, start_y)
        )
        target = (
            self.graph.nodes.get(goal_node_id)
            if goal_node_id
            else self.resolve_goal(goal_x, goal_y)
        )
        result = PathResult(
            start_node=origin.id if origin else "",
            goal_node=target.id if target else "",
            start_x=float(start_x),
            goal_x=float(goal_x),
        )
        if origin is None or target is None:
            return result
        if origin.id == target.id:
            # 同平台：一步 "心理" 行走（无边），found=True，steps 为空
            result.found = True
            result.total_cost = self._intra_platform_cost(origin, start_x, goal_x)
            return result

        # Dijkstra: dist[node] = (累计代价, 到达该节点时使用的边, 该边的 to_x)
        dist: Dict[str, float] = {origin.id: 0.0}
        prev: Dict[str, Tuple[str, GraphEdge, float, float]] = {}
        heap: List[Tuple[float, str]] = [(0.0, origin.id)]
        visited: set[str] = set()

        while heap:
            cost, nid = heapq.heappop(heap)
            if nid in visited:
                continue
            visited.add(nid)
            if cost > max_cost:
                continue
            if nid == target.id:
                break
            node = self.graph.nodes[nid]
            # 到达当前节点时的落点 x：起点用 start_x，其余用 prev 记录的 to_x
            arrival_x = float(start_x) if nid == origin.id else prev[nid][3]
            for edge in self.graph.neighbors(nid):
                # 在当前平台内从落点走到边的起跳点
                intra = self._intra_platform_cost(node, arrival_x, edge.from_x)
                nc = cost + intra + self._edge_cost(edge)
                if nc >= dist.get(edge.dst, math.inf):
                    continue
                dist[edge.dst] = nc
                prev[edge.dst] = (nid, edge, edge.from_x, edge.to_x)
                heapq.heappush(heap, (nc, edge.dst))

        if target.id not in dist:
            return result

        # 回溯：从目标反向到起点
        steps_rev: List[PathStep] = []
        cur = target.id
        while cur != origin.id:
            info = prev.get(cur)
            if info is None:
                return result
            parent_nid, edge, from_x, to_x = info
            steps_rev.append(PathStep(edge, parent_nid, cur, from_x, to_x))
            cur = parent_nid
        steps = list(reversed(steps_rev))

        # 终点平台内走到 goal_x 的代价
        goal_intra = self._intra_platform_cost(target, steps[-1].to_x if steps else start_x, goal_x)

        result.steps = steps
        result.found = True
        result.total_cost = dist[target.id] + goal_intra
        return result

    def plan_via(self, x_positions: Sequence[float], *, loop: bool = False) -> List[PathResult]:
        """顺序经过多个 x waypoint，返回逐段路径。loop=True 时最后回到起点。"""
        xs = [float(x) for x in x_positions]
        if loop and xs:
            xs = xs + [xs[0]]
        results: List[PathResult] = []
        for a, b in zip(xs, xs[1:]):
            results.append(self.plan(a, b))
        return results


def plan_path(
    graph: PlatformGraph,
    start_x: float,
    goal_x: float,
    **kwargs: object,
) -> PathResult:
    """函数式入口。"""
    return PathPlanner(graph).plan(start_x, goal_x, **kwargs)  # type: ignore[arg-type]
