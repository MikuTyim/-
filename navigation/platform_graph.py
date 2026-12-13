"""navigation/platform_graph.py
===================================================================
平台/绳索/传送门有向图构建（Phase 3 / PlatformGraph）。

按 SKILL.md Phase 3-2 实现：

* 合并相邻共线 foothold 为可站立平台（保留斜坡 y_at），平台完全无关
  ——所有边由几何 + PhysicsProfile 可达性推导，绝不硬编码平台 ID。
* 有向边类型：WALK / JUMP_UP / JUMP_SIDE / JUMP_DROP / WALK_DROP /
  CLIMB（jump-climb 与 direct-climb）/ ROPE_TRANSFER / TELEPORT_* /
  PORTAL。
* 输出带 cost 的邻接表供 path_planner 的 Dijkstra 消费。

纯标准库实现，不依赖 numpy/cv2，可在无实机环境完整单测。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from map_data.map_loader import Foothold, LadderRope, MapData, Portal

from .physics import (
    PhysicsProfile,
    climb_time,
    horizontal_hold_time,
)

__all__ = [
    "NODE_PLATFORM",
    "NODE_ROPE",
    "NODE_PORTAL",
    "EDGE_WALK",
    "EDGE_JUMP_UP",
    "EDGE_JUMP_SIDE",
    "EDGE_JUMP_DROP",
    "EDGE_WALK_DROP",
    "EDGE_CLIMB",
    "EDGE_ROPE_TRANSFER",
    "EDGE_TELEPORT_UP",
    "EDGE_TELEPORT_SIDE",
    "EDGE_TELEPORT_DOWN",
    "EDGE_PORTAL",
    "CLIMB_META_JUMP",
    "CLIMB_META_DIRECT",
    "GraphNode",
    "GraphEdge",
    "PlatformGraph",
    "build_platform_graph",
    "node_id",
    "merge_collinear_footholds",
]

# 节点种类
NODE_PLATFORM = "platform"
NODE_ROPE = "rope"
NODE_PORTAL = "portal"

# 边类型（与 SKILL.md Phase 3-2 一一对应）
EDGE_WALK = "WALK"
EDGE_JUMP_UP = "JUMP_UP"
EDGE_JUMP_SIDE = "JUMP_SIDE"
EDGE_JUMP_DROP = "JUMP_DROP"
EDGE_WALK_DROP = "WALK_DROP"
EDGE_CLIMB = "CLIMB"
EDGE_ROPE_TRANSFER = "ROPE_TRANSFER"
EDGE_TELEPORT_UP = "TELEPORT_UP"
EDGE_TELEPORT_SIDE = "TELEPORT_SIDE"
EDGE_TELEPORT_DOWN = "TELEPORT_DOWN"
EDGE_PORTAL = "PORTAL"

# CLIMB 边的两种子模式
CLIMB_META_JUMP = "jump_climb"
CLIMB_META_DIRECT = "direct_climb"

_JUMP_EDGES = frozenset(
    {
        EDGE_JUMP_UP,
        EDGE_JUMP_SIDE,
        EDGE_JUMP_DROP,
        EDGE_WALK_DROP,
        EDGE_CLIMB,
    }
)
_TELEPORT_EDGES = frozenset(
    {EDGE_TELEPORT_UP, EDGE_TELEPORT_SIDE, EDGE_TELEPORT_DOWN}
)

# 几何容差
_MERGE_Y_TOL = 2.0
_MERGE_SLOPE_TOL = 0.03
_MERGE_GAP_TOL = 2.0
_NARROW_WIDTH = 90.0          # 平台宽度小于该值视为窄平台（narrow ledge）
_STEP_HEIGHT_TOL = 12.0       # 可直接走上的高度差
_LAND_TOL = 2.0               # 落点判定的高度容差（同层平台不算拦截）
_BIN_PX = 32                  # 落点查询的 x 分箱宽度


def node_id(kind: str, ref_id: int) -> str:
    """生成图内唯一节点 ID（纯函数，无副作用）。"""
    prefix = {NODE_PLATFORM: "P", NODE_ROPE: "R", NODE_PORTAL: "T"}.get(kind, "X")
    return f"{prefix}:{int(ref_id)}"


@dataclass
class GraphNode:
    """图节点：平台 / 绳索 / 传送门。

    ``id`` 为图内唯一字符串，``ref_id`` 为原始 foothold/rope/portal id。
    """

    id: str
    kind: str
    ref_id: int
    lo: float
    hi: float
    top_y: float
    bottom_y: float
    footholds: Tuple[Foothold, ...] = ()
    rope: Optional[LadderRope] = None
    portal: Optional[Portal] = None

    @property
    def is_platform(self) -> bool:
        return self.kind == NODE_PLATFORM

    @property
    def is_rope(self) -> bool:
        return self.kind == NODE_ROPE

    @property
    def is_portal(self) -> bool:
        return self.kind == NODE_PORTAL

    @property
    def center_x(self) -> float:
        return (self.lo + self.hi) / 2.0

    def is_narrow(self, threshold: float = _NARROW_WIDTH) -> bool:
        return self.is_platform and (self.hi - self.lo) <= threshold

    def y_at(self, x: float) -> float:
        """平台在 x 处的站立 y；非平台返回自身 top_y。"""
        if not self.is_platform:
            return self.top_y
        cx = max(self.lo, min(self.hi, float(x)))
        for fh in self.footholds:
            if fh.contains_x(cx):
                return fh.y_at(cx)
        # 兜底：按端点插值（合并段理论上必覆盖）
        if self.hi <= self.lo:
            return self.top_y
        t = (cx - self.lo) / (self.hi - self.lo)
        return self.top_y + t * (self.bottom_y - self.top_y)

    def nearest_point_to(self, other: "GraphNode") -> Tuple[float, float]:
        """返回本节点与 other 水平最近的一对点 (self_x, other_x)。"""
        if self.hi < other.lo:
            return self.hi, other.lo
        if other.hi < self.lo:
            return self.lo, other.hi
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        x = (lo + hi) / 2.0
        return x, x


@dataclass(frozen=True)
class GraphEdge:
    """一条有向边。``from_x``/``to_x`` 为建议起跳/落点世界坐标。"""

    src: str
    dst: str
    kind: str
    cost: float
    from_x: float
    to_x: float
    dy: float = 0.0          # 目标相对源的高度差（>0 目标更高）
    gap_x: float = 0.0
    meta: str = ""           # 如 CLIMB 的 jump_climb/direct_climb、PORTAL 名称
    via: Optional[str] = None  # 中间节点（绳索/传送门）ID

    @property
    def is_jump(self) -> bool:
        return self.kind in _JUMP_EDGES

    @property
    def is_climb(self) -> bool:
        return self.kind == EDGE_CLIMB

    @property
    def is_teleport(self) -> bool:
        return self.kind in _TELEPORT_EDGES

    @property
    def is_portal(self) -> bool:
        return self.kind == EDGE_PORTAL


# ---------------------------------------------------------------------------
# 共线平台合并
# ---------------------------------------------------------------------------
def _norm_segment(fh: Foothold) -> Tuple[float, float, float, float]:
    """返回规范化的 (lo, hi, y_at_lo, y_at_hi)。"""
    lo, hi = fh.x_bounds()
    return lo, hi, fh.y_at(lo), fh.y_at(hi)


def _slope(seg: Tuple[float, float, float, float]) -> float:
    lo, hi, ylo, yhi = seg
    if hi - lo <= 1e-9:
        return 0.0
    return (yhi - ylo) / (hi - lo)


def merge_collinear_footholds(
    footholds: Sequence[Foothold],
    *,
    y_tol: float = _MERGE_Y_TOL,
    slope_tol: float = _MERGE_SLOPE_TOL,
    gap_tol: float = _MERGE_GAP_TOL,
) -> List[Tuple[Foothold, ...]]:
    """把端点相接且共线的 foothold 合并为一组（保持插入顺序稳定）。

    垂直墙（is_wall）被忽略——它们是不可站立的上表面。
    """
    segs: List[Tuple[Tuple[float, float, float, float], Foothold]] = []
    for fh in footholds:
        if fh.is_wall:
            continue
        segs.append((_norm_segment(fh), fh))
    segs.sort(key=lambda pair: (pair[0][0], pair[0][1]))

    groups: List[List[Tuple[Tuple[float, float, float, float], Foothold]]] = []
    for seg, fh in segs:
        if not groups:
            groups.append([(seg, fh)])
            continue
        prev_seg = groups[-1][-1][0]
        adjacent = abs(seg[0] - prev_seg[1]) <= gap_tol
        joined = abs(seg[2] - prev_seg[3]) <= y_tol
        collinear = abs(_slope(seg) - _slope(prev_seg)) <= slope_tol
        if adjacent and joined and collinear:
            groups[-1].append((seg, fh))
        else:
            groups.append([(seg, fh)])

    return [tuple(fh for _seg, fh in g) for g in groups]


# ---------------------------------------------------------------------------
# 平台图
# ---------------------------------------------------------------------------
class PlatformGraph:
    """地图内的可站立平台 + 绳索 + 传送门有向图。"""

    def __init__(
        self,
        nodes: Dict[str, GraphNode],
        edges: Dict[str, List[GraphEdge]],
        *,
        physics: Optional[PhysicsProfile] = None,
        narrow_width: float = _NARROW_WIDTH,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self.physics = physics or PhysicsProfile()
        self.narrow_width = float(narrow_width)
        self._platform_ids = [n.id for n in nodes.values() if n.is_platform]
        self._rope_ids = [n.id for n in nodes.values() if n.is_rope]
        self._portal_ids = [n.id for n in nodes.values() if n.is_portal]
        self._platform_at_x = sorted(
            (n for n in nodes.values() if n.is_platform), key=lambda n: (n.lo, n.hi)
        )

    # -- 便捷查询 ----------------------------------------------------------
    @property
    def platform_ids(self) -> List[str]:
        return list(self._platform_ids)

    @property
    def rope_ids(self) -> List[str]:
        return list(self._rope_ids)

    @property
    def portal_ids(self) -> List[str]:
        return list(self._portal_ids)

    def node(self, node_id_: str) -> GraphNode:
        return self.nodes[node_id_]

    def neighbors(self, node_id_: str) -> List[GraphEdge]:
        return list(self.edges.get(node_id_, ()))

    def platforms_near_x(self, x: float, tol: float = 8.5) -> List[GraphNode]:
        """返回 x 附近（含容差）的平台节点，按 lo 排序。"""
        x = float(x)
        return [n for n in self._platform_at_x if n.lo - tol <= x <= n.hi + tol]

    def platform_at(self, x: float, y: Optional[float] = None) -> Optional[GraphNode]:
        """定位角色所在平台：先按 x 筛选，若给定 y 则取站立 y 最接近者。"""
        candidates = self.platforms_near_x(x, tol=self.physics.cliff_margin_px)
        if not candidates:
            return None
        if y is None:
            return candidates[0]
        fy = float(y)
        # 站立 y 应接近角色脚底 y（feet 已在观测坐标里扣除）
        return min(candidates, key=lambda n: abs(n.y_at(x) - fy))

    def reachable_platform_ids(self, start_id: Optional[str]) -> List[str]:
        """从 ``start_id`` 出发、经任意节点类型可达的全部平台 ID。

        真实地图里存在物理上不可达的装饰性平台（或只能靠跨图门往来的区域），
        巡逻序列必须过滤掉它们，否则 ``PathPlanner`` 会永远 BLOCKED。
        """
        if not start_id or start_id not in self.nodes:
            return []
        seen = {start_id}
        stack = [start_id]
        out: List[str] = []
        while stack:
            cur = stack.pop()
            node = self.nodes.get(cur)
            if node is not None and node.is_platform:
                out.append(cur)
            for edge in self.edges.get(cur, ()):
                if edge.dst in seen:
                    continue
                seen.add(edge.dst)
                stack.append(edge.dst)
        out.sort(key=lambda n: (self.nodes[n].lo, self.nodes[n].hi))
        return out

    def rope_at_x(self, x: float, tol: float = 8.5) -> Optional[GraphNode]:
        best: Optional[GraphNode] = None
        best_d = float("inf")
        for nid in self._rope_ids:
            n = self.nodes[nid]
            d = abs(n.lo - float(x))
            if d <= tol and d < best_d:
                best, best_d = n, d
        return best

    # -- 构建 --------------------------------------------------------------
    @classmethod
    def build(
        cls,
        map_data: MapData,
        physics: Optional[PhysicsProfile] = None,
        *,
        enable_teleport_edges: bool = True,
        enable_portal_edges: bool = True,
    ) -> "PlatformGraph":
        """从 MapData 构建完整有向图。"""
        phys = physics or PhysicsProfile()
        nodes: Dict[str, GraphNode] = {}

        # 1) 平台（合并共线段）
        merged = merge_collinear_footholds(map_data.footholds)
        for group in merged:
            lo = min(fh.x_bounds()[0] for fh in group)
            hi = max(fh.x_bounds()[1] for fh in group)
            ys = [fh.y_at(x) for fh in group for x in fh.x_bounds()]
            ref_id = min(fh.id for fh in group)
            nid = node_id(NODE_PLATFORM, ref_id)
            nodes[nid] = GraphNode(
                id=nid,
                kind=NODE_PLATFORM,
                ref_id=ref_id,
                lo=float(lo),
                hi=float(hi),
                top_y=float(min(ys)) if ys else 0.0,
                bottom_y=float(max(ys)) if ys else 0.0,
                footholds=group,
            )

        # 2) 绳索
        for rope in map_data.ladder_ropes:
            nid = node_id(NODE_ROPE, rope.id)
            nodes[nid] = GraphNode(
                id=nid,
                kind=NODE_ROPE,
                ref_id=rope.id,
                lo=float(rope.x),
                hi=float(rope.x),
                top_y=float(rope.top),
                bottom_y=float(rope.bottom),
                rope=rope,
            )

        # 3) 传送门
        for portal in map_data.portals:
            nid = node_id(NODE_PORTAL, portal.id)
            nodes[nid] = GraphNode(
                id=nid,
                kind=NODE_PORTAL,
                ref_id=portal.id,
                lo=float(portal.x),
                hi=float(portal.x),
                top_y=float(portal.y),
                bottom_y=float(portal.y),
                portal=portal,
            )

        graph = cls(nodes, {}, physics=phys)
        graph.map_id = int(map_data.map_id)
        graph._build_edges(
            enable_teleport_edges=enable_teleport_edges,
            enable_portal_edges=enable_portal_edges,
        )
        return graph

    def _add_edge(self, edge: GraphEdge) -> None:
        self.edges.setdefault(edge.src, []).append(edge)

    def _build_edges(
        self, *, enable_teleport_edges: bool, enable_portal_edges: bool
    ) -> None:
        phys = self.physics
        platforms = [self.nodes[nid] for nid in self._platform_ids]
        ropes = [self.nodes[nid] for nid in self._rope_ids]

        # 派生量在建图期间恒定，提为局部量避免在 O(n) 配对循环内重复求值
        # （实测 1200+ 平台时这两项被调用 15 万次，占建图耗时约 12%）。
        walk_speed = phys.effective_walk_speed
        max_jump_h = phys.max_jump_height()
        cliff_margin = phys.cliff_margin_px

        jump_reach_flat = phys.jump_reach_x(0.0)
        tp_x = phys.teleport_dist_x
        tp_y = phys.teleport_dist_y

        # --- 平台 <-> 平台 ---
        # 按 x 区间左端排序后滑窗：两平台的 x 区间距离已超过最大水平可达
        # （tp_x）时，最近点间距只会更大，必不存在任何边。真实地图 1200+ 平台
        # 下，全量 O(n^2) 配对约 76 万次、耗时约 2s；滑窗后降至约 3 万次。
        max_reach = max(jump_reach_flat, tp_x, cliff_margin, _MERGE_GAP_TOL)
        ordered = sorted(platforms, key=lambda n: n.lo)
        total = len(ordered)

        # x 方向分箱索引：落点查询只需看覆盖该 x 的少量平台，
        # 否则每对平台都全表扫描会让 1200+ 平台的建图退化到 2s 级。
        _x_bins: Dict[int, List[GraphNode]] = {}
        for p in ordered:
            lo_bin = int(math.floor(p.lo / _BIN_PX))
            hi_bin = int(math.floor(p.hi / _BIN_PX))
            for bkt in range(lo_bin, hi_bin + 1):
                _x_bins.setdefault(bkt, []).append(p)

        def _first_platform_below(
            x: float, y_top: float, y_bottom: float, exclude: Tuple[str, ...]
        ) -> Optional[GraphNode]:
            """返回 x 正下方、位于两端点之间最高的平台（自动归一化 y 方向）。

            坠落只会落在**正下方最近**的平台上，穿过中间的平台是不可能的。
            旧实现不判落点，导致「走落」可以从 -1402 直接落到 1058（跨 2460px），
            使图严重过宽松：连通性虚高、导航会按不存在的落点起跳。
            """
            y_start = min(float(y_top), float(y_bottom)) + _LAND_TOL
            y_end = max(float(y_top), float(y_bottom)) - _LAND_TOL
            if y_end <= y_start:
                return None
            best: Optional[GraphNode] = None
            best_y = float("-inf")
            for p in _x_bins.get(int(x) // _BIN_PX, ()):
                # 先用整体 y 范围做廉价排除，避免对每个候选调用 y_at（斜坡求值较贵）
                if p.bottom_y < y_start or p.top_y > y_end:
                    continue
                if p.hi < x or p.lo > x or p.id in exclude:
                    continue
                py = p.y_at(x)
                if not (y_start < py < y_end):
                    continue
                if py > best_y:
                    best, best_y = p, py
            return best

        for i, a in enumerate(ordered):
            limit = a.hi + max_reach
            for j in range(i + 1, total):
                b = ordered[j]
                if b.lo > limit:
                    break
                xa, xb = a.nearest_point_to(b)
                ya = a.y_at(xa)
                yb = b.y_at(xb)
                height_up = ya - yb         # >0 表示 b 更高
                gap = abs(xb - xa)

                if gap <= _MERGE_GAP_TOL and abs(height_up) <= _STEP_HEIGHT_TOL:
                    # 端点相接：WALK（双向）
                    cost = horizontal_hold_time(max(gap, 1.0), walk_speed)
                    self._add_edge(GraphEdge(a.id, b.id, EDGE_WALK, cost, xa, xb, height_up, gap))
                    self._add_edge(GraphEdge(b.id, a.id, EDGE_WALK, cost, xb, xa, -height_up, gap))
                    continue

                if height_up > 0:
                    # 上升：JUMP_UP（若可达）
                    if (
                        height_up <= max_jump_h
                        and gap <= phys.jump_reach_x(height_up)
                    ):
                        cost = 0.18 + height_up / 300.0 + gap / max(1.0, walk_speed)
                        self._add_edge(
                            GraphEdge(a.id, b.id, EDGE_JUMP_UP, cost, xa, xb, height_up, gap)
                        )
                    # 反向下降：JUMP_DROP 或 WALK_DROP（从 b 落向 a，b 更高）
                    drop = height_up
                    if gap <= jump_reach_flat or gap <= cliff_margin:
                        kind = EDGE_WALK_DROP if gap <= cliff_margin else EDGE_JUMP_DROP
                        # 走落：从 b 的边缘踏空；跳落：落在 a 的边缘
                        drop_x = xb if gap <= cliff_margin else xa
                        if _first_platform_below(drop_x, yb, ya, (a.id, b.id)) is None:
                            cost = 0.10 + phys.fall_time(drop) * 0.5
                            self._add_edge(
                                GraphEdge(b.id, a.id, kind, cost, xb, xa, -drop, gap)
                            )
                elif height_up < 0:
                    # b 更低：a->b 为下降（a 更高）
                    drop = -height_up
                    if gap <= jump_reach_flat or gap <= cliff_margin:
                        kind = EDGE_WALK_DROP if gap <= cliff_margin else EDGE_JUMP_DROP
                        drop_x = xa if gap <= cliff_margin else xb
                        if _first_platform_below(drop_x, ya, yb, (a.id, b.id)) is None:
                            cost = 0.10 + phys.fall_time(drop) * 0.5
                            self._add_edge(
                                GraphEdge(a.id, b.id, kind, cost, xa, xb, height_up, gap)
                            )
                    # b->a 为上升
                    up = -height_up
                    if up <= max_jump_h and gap <= phys.jump_reach_x(up):
                        cost = 0.18 + up / 300.0 + gap / max(1.0, walk_speed)
                        self._add_edge(
                            GraphEdge(b.id, a.id, EDGE_JUMP_UP, cost, xb, xa, up, gap)
                        )
                else:
                    # 同高但水平有间隔：JUMP_SIDE（双向）
                    if 0 < gap <= jump_reach_flat:
                        cost = 0.16 + gap / max(1.0, walk_speed)
                        self._add_edge(
                            GraphEdge(a.id, b.id, EDGE_JUMP_SIDE, cost, xa, xb, 0.0, gap)
                        )
                        self._add_edge(
                            GraphEdge(b.id, a.id, EDGE_JUMP_SIDE, cost, xb, xa, 0.0, gap)
                        )

                # --- 传送边（跳跃够不到但传送够得到） ---
                # 必须同时受水平与**纵向**上限约束：传送是「瞬移一段固定距离」，
                # 不是任意高度穿越。此前只判 gap（水平）导致出现 dy=2460px 的
                # 竖直「传送」（垂直上限仅 120px），既违反物理也让 Dijkstra
                # 选择根本不成立的边，实测会让导航在 REPLAN 中死循环。
                if (
                    enable_teleport_edges
                    and gap > jump_reach_flat
                    and gap <= tp_x
                    and abs(height_up) <= tp_y
                ):
                    if height_up > 0:
                        kind = EDGE_TELEPORT_UP
                    elif height_up < 0:
                        kind = EDGE_TELEPORT_DOWN
                    else:
                        kind = EDGE_TELEPORT_SIDE
                    cost = 0.30 + gap / max(1.0, walk_speed) * 0.25
                    self._add_edge(GraphEdge(a.id, b.id, kind, cost, xa, xb, height_up, gap))
                    rev_kind = (
                        EDGE_TELEPORT_DOWN
                        if height_up > 0
                        else EDGE_TELEPORT_UP
                        if height_up < 0
                        else EDGE_TELEPORT_SIDE
                    )
                    self._add_edge(
                        GraphEdge(b.id, a.id, rev_kind, cost, xb, xa, -height_up, gap)
                    )

        # --- 平台 <-> 绳索（CLIMB：direct 与 jump-climb） ---
        for plat in platforms:
            for rope in ropes:
                rx = rope.lo
                reach = cliff_margin + 3.0
                if not (plat.lo - reach <= rx <= plat.hi + reach):
                    continue
                py = plat.y_at(rx)
                rope_top, rope_bottom = rope.top_y, rope.bottom_y
                # direct climb：绳索纵向范围覆盖平台高度，走进即可爬
                if rope_top - 2.0 <= py <= rope_bottom + 2.0:
                    up_time = climb_time(max(0.0, py - rope_top))
                    down_time = climb_time(max(0.0, rope_bottom - py))
                    self._add_edge(
                        GraphEdge(
                            plat.id, rope.id, EDGE_CLIMB, up_time + 0.05, rx, rx,
                            py - rope_top, 0.0, CLIMB_META_DIRECT,
                        )
                    )
                    self._add_edge(
                        GraphEdge(
                            rope.id, plat.id, EDGE_CLIMB, down_time + 0.05, rx, rx,
                            rope_bottom - py, 0.0, CLIMB_META_DIRECT,
                        )
                    )
                # jump-climb：绳顶高于平台且在跳跃可达范围内
                elif rope_top < py and (py - rope_top) <= max_jump_h:
                    cost = 0.22 + climb_time(py - rope_top)
                    self._add_edge(
                        GraphEdge(
                            plat.id, rope.id, EDGE_CLIMB, cost, rx, rx,
                            py - rope_top, 0.0, CLIMB_META_JUMP,
                        )
                    )

        # --- 绳索 <-> 绳索（ROPE_TRANSFER，绳顶间横向接近） ---
        for i, r1 in enumerate(ropes):
            for r2 in ropes[i + 1 :]:
                gap = abs(r2.lo - r1.lo)
                top_diff = abs(r2.top_y - r1.top_y)
                if gap <= jump_reach_flat and top_diff <= max_jump_h:
                    cost = 0.20 + gap / max(1.0, walk_speed)
                    self._add_edge(
                        GraphEdge(r1.id, r2.id, EDGE_ROPE_TRANSFER, cost, r1.lo, r2.lo, -top_diff, gap)
                    )
                    self._add_edge(
                        GraphEdge(r2.id, r1.id, EDGE_ROPE_TRANSFER, cost, r2.lo, r1.lo, top_diff, gap)
                    )

        # --- 平台 <-> 传送门（PORTAL，作为图上锚点） ---
        if enable_portal_edges:
            # 1) 平台 -> 传送门（走到门口）
            for nid in self._portal_ids:
                pnode = self.nodes[nid]
                px = pnode.lo
                py = pnode.top_y
                best: Optional[GraphNode] = None
                best_d = float("inf")
                for plat in platforms:
                    if plat.lo - cliff_margin <= px <= plat.hi + cliff_margin:
                        d = abs(plat.y_at(px) - py)
                        if d < best_d:
                            best, best_d = plat, d
                if best is not None and best_d <= 40.0:
                    cost = horizontal_hold_time(
                        max(1.0, abs(best.center_x - px)), walk_speed
                    )
                    meta = pnode.portal.portal_name if pnode.portal else ""
                    self._add_edge(
                        GraphEdge(best.id, pnode.id, EDGE_PORTAL, cost, px, px, 0.0, 0.0, meta)
                    )
                    # 门 -> 平台：门本身站位就在平台上，必须能走出去。
                    # 只建单向「平台→门」会让门变成死胡同，同图传送门也就
                    # 无法把上下两层真正接通。
                    self._add_edge(
                        GraphEdge(pnode.id, best.id, EDGE_PORTAL, 0.05, px, px, 0.0, 0.0, meta)
                    )

            # 2) 门 -> 门（同图内互连）
            # 真实地图里楼上楼下常**只靠同图传送门**相连（如 up00 → up01 直接
            # 跨越 1000px 高度）。旧实现只建「平台→门」，门是死胡同，导致整层
            # 区域从图上断开，巡逻永远走不过去。这里按 ``toMap==本图 && toName``
            # 补上门→门的定向边。
            by_name = {
                str(self.nodes[n].portal.portal_name): self.nodes[n]
                for n in self._portal_ids
                if self.nodes[n].portal is not None
            }
            for nid in self._portal_ids:
                src = self.nodes[nid]
                portal = src.portal
                if portal is None or not portal.to_name:
                    continue
                if int(portal.to_map) != int(getattr(self, "map_id", 0)):
                    continue          # 跨图门由 world_graph 负责
                dst = by_name.get(str(portal.to_name))
                if dst is None or dst.id == src.id:
                    continue
                self._add_edge(
                    GraphEdge(
                        src.id,
                        dst.id,
                        EDGE_PORTAL,
                        0.40,
                        src.lo,
                        dst.lo,
                        src.top_y - dst.top_y,
                        0.0,
                        f"{portal.portal_name}->{portal.to_name}",
                    )
                )


def build_platform_graph(
    map_data: MapData,
    physics: Optional[PhysicsProfile] = None,
    **kwargs: bool,
) -> PlatformGraph:
    """函数式入口：从 MapData 构建 PlatformGraph。"""
    return PlatformGraph.build(map_data, physics, **kwargs)
