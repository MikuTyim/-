"""navigation/world_graph.py
===================================================================
全局跨图传送门图（Phase 3 / WorldGraph）。

按 SKILL.md Phase 3-3 实现：

* 构建 ``map_id -> portals`` 的全局有向图，边为跨图传送门（Portal）。
* 支持多 waypoint 巡游路线（含 looped patrols）。
* world transit 期间可按需启用 intra-map portal 边（同一地图内
  portal->portal 的传送），在跨图图中体现为"入口->出口"短接。
* 按 map_id 索引 portal 到目标图；提供 A*/Dijkstra 风格的跨图路由。

纯标准库实现，无第三方依赖，可完整单测。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from map_data.map_loader import MapData, Portal

__all__ = [
    "WorldEdge",
    "WorldNode",
    "WorldGraph",
    "WorldRoute",
    "build_world_graph",
]


@dataclass(frozen=True)
class WorldEdge:
    """一条跨图传送边。"""

    src_map: int
    dst_map: int
    portal_id: int
    portal_name: str = ""
    src_x: float = 0.0
    src_y: float = 0.0
    dst_x: float = 0.0
    dst_y: float = 0.0
    cost: float = 1.0
    intra_map: bool = False  # True = 同图内 portal 短接（transit 时启用）

    @property
    def key(self) -> Tuple[int, int, int]:
        return (self.src_map, self.dst_map, self.portal_id)


@dataclass
class WorldNode:
    """一张地图在全局图中的节点。"""

    map_id: int
    name: str = ""
    portals: List[Portal] = field(default_factory=list)

    @property
    def outbound_maps(self) -> Set[int]:
        return {p.to_map for p in self.portals if not p.is_spawn and p.to_map != 0}


@dataclass
class WorldRoute:
    """跨图路线结果。"""

    map_ids: List[int] = field(default_factory=list)
    edges: List[WorldEdge] = field(default_factory=list)
    found: bool = False
    total_cost: float = 0.0

    def __bool__(self) -> bool:
        return self.found

    def __len__(self) -> int:
        return len(self.map_ids)

    def waypoints(self) -> List[Tuple[int, float, float]]:
        """返回 (map_id, arrival_x, arrival_y) 序列。"""
        out: List[Tuple[int, float, float]] = []
        if not self.map_ids:
            return out
        out.append((self.map_ids[0], 0.0, 0.0))
        for edge in self.edges:
            # portal 坐标是源图内的进入点，作为到达目标图后的落点提示；
            # intra_map 边才携带明确的 dst 坐标。
            if edge.intra_map:
                out.append((edge.dst_map, edge.dst_x, edge.dst_y))
            else:
                out.append((edge.dst_map, edge.src_x, edge.src_y))
        return out


class WorldGraph:
    """全局地图传送图。"""

    def __init__(self) -> None:
        self.nodes: Dict[int, WorldNode] = {}
        self._adj: Dict[int, List[WorldEdge]] = {}
        # 同图内 portal 短接边（transit 时按需启用）
        self._intra_edges: Dict[int, List[WorldEdge]] = {}

    # -- 构建 --------------------------------------------------------------
    def add_map(self, map_data: MapData, *, name: Optional[str] = None) -> WorldNode:
        """注册一张地图本体（含其 portals）。"""
        node = WorldNode(
            map_id=int(map_data.map_id),
            name=name or map_data.name,
            portals=list(map_data.portals),
        )
        self.nodes[node.map_id] = node
        self._rebuild()
        return node

    def add_map_portals(self, map_id: int, portals: Iterable[Portal], name: str = "") -> None:
        """仅注册某图的 portals（当未加载完整 MapData 时）。"""
        mid = int(map_id)
        node = self.nodes.setdefault(mid, WorldNode(map_id=mid, name=name))
        node.portals = list(portals)
        if name:
            node.name = name
        self._rebuild()

    def _rebuild(self) -> None:
        """重建跨图边与同图短接边。"""
        self._adj.clear()
        self._intra_edges.clear()
        for mid, node in self.nodes.items():
            for portal in node.portals:
                if portal.is_spawn:
                    continue
                to = int(portal.to_map)
                if to <= 0:
                    continue
                edge = WorldEdge(
                    src_map=mid,
                    dst_map=to,
                    portal_id=portal.id,
                    portal_name=portal.portal_name or portal.to_name,
                    src_x=float(portal.x),
                    src_y=float(portal.y),
                    cost=1.0,
                )
                self._adj.setdefault(mid, []).append(edge)
                # 同图短接：目标图也注册时，反查其回到本图的 portal 组
                # 作为 transit 可用的 intra-map 捷径（从入口到出口）
                if to in self.nodes:
                    self._intra_edges.setdefault(to, []).append(
                        WorldEdge(
                            src_map=to,
                            dst_map=mid,
                            portal_id=portal.id,
                            portal_name=portal.portal_name,
                            dst_x=float(portal.x),
                            dst_y=float(portal.y),
                            cost=0.4,
                            intra_map=True,
                        )
                    )

    # -- 查询 --------------------------------------------------------------
    def edges_from(self, map_id: int, *, include_intra: bool = False) -> List[WorldEdge]:
        out = list(self._adj.get(int(map_id), ()))
        if include_intra:
            out += self._intra_edges.get(int(map_id), ())
        return out

    def portals_to(self, dest_map: int) -> List[Tuple[int, Portal]]:
        """返回所有指向 dest_map 的 (src_map, portal)。"""
        out: List[Tuple[int, Portal]] = []
        for mid, node in self.nodes.items():
            for p in node.portals:
                if not p.is_spawn and int(p.to_map) == int(dest_map):
                    out.append((mid, p))
        return out

    # -- 路由 --------------------------------------------------------------
    def route(
        self,
        start_map: int,
        goal_map: int,
        *,
        include_intra: bool = False,
        max_hops: int = 64,
    ) -> WorldRoute:
        """跨图 Dijkstra（边权 cost），返回从 start_map 到 goal_map 的路线。

        默认走真实跨图 portal 链；``include_intra=True`` 时才启用同图
        portal 短接边（可能抄近路穿过中间图，仅在明确允许时使用）。
        """
        src, dst = int(start_map), int(goal_map)
        result = WorldRoute(map_ids=[src])
        # 起点必须有出边定义（已注册）；目标图允许未显式注册——只要其
        # 作为 portal.to_map 出现在某条边上即可被 Dijkstra 发现。
        if src not in self.nodes and src not in self._adj:
            return result
        if src == dst:
            result.found = True
            return result

        dist: Dict[int, float] = {src: 0.0}
        prev: Dict[int, Tuple[int, WorldEdge]] = {}
        heap: List[Tuple[float, int]] = [(0.0, src)]
        visited: Set[int] = set()
        hops: Dict[int, int] = {src: 0}

        while heap:
            cost, mid = heapq.heappop(heap)
            if mid in visited:
                continue
            visited.add(mid)
            if mid == dst:
                break
            if hops[mid] >= max_hops:
                continue
            for edge in self.edges_from(mid, include_intra=include_intra):
                nc = cost + edge.cost
                if nc >= dist.get(edge.dst_map, math.inf):
                    continue
                dist[edge.dst_map] = nc
                prev[edge.dst_map] = (mid, edge)
                hops[edge.dst_map] = hops[mid] + 1
                heapq.heappush(heap, (nc, edge.dst_map))

        if dst not in dist:
            return result

        # 回溯
        chain: List[WorldEdge] = []
        cur = dst
        while cur != src:
            info = prev.get(cur)
            if info is None:
                return result
            _parent, edge = info
            chain.append(edge)
            cur = _parent
        chain.reverse()

        result.map_ids = [src] + [e.dst_map for e in chain]
        result.edges = chain
        result.found = True
        result.total_cost = dist[dst]
        return result

    def plan_tour(
        self,
        waypoints: Sequence[int],
        *,
        loop: bool = False,
        include_intra: bool = False,
    ) -> List[WorldRoute]:
        """多 waypoint 巡游：依次规划相邻地图段。loop=True 时最后回到起点。

        若某段不可达，对应 WorldRoute.found=False，调用方可据此跳过或告警。
        """
        maps = [int(m) for m in waypoints]
        if loop and maps:
            maps = maps + [maps[0]]
        routes: List[WorldRoute] = []
        for a, b in zip(maps, maps[1:]):
            if a == b:
                routes.append(WorldRoute(map_ids=[a], found=True))
            else:
                routes.append(
                    self.route(a, b, include_intra=include_intra)
                )
        return routes


def build_world_graph(maps: Iterable[MapData]) -> WorldGraph:
    """函数式入口：从 MapData 序列构建 WorldGraph。"""
    g = WorldGraph()
    for m in maps:
        g.add_map(m)
    return g
