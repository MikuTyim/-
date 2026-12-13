"""navigation.platform_graph 单元测试（纯标准库，无实机）。"""
import unittest

from map_data.map_loader import Foothold, LadderRope, MapData, Portal, parse_map_dict
from navigation.physics import PhysicsProfile
from navigation.platform_graph import (
    CLIMB_META_DIRECT,
    CLIMB_META_JUMP,
    EDGE_CLIMB,
    EDGE_JUMP_SIDE,
    EDGE_JUMP_UP,
    EDGE_PORTAL,
    EDGE_ROPE_TRANSFER,
    EDGE_TELEPORT_UP,
    EDGE_WALK,
    GraphNode,
    PlatformGraph,
    build_platform_graph,
    merge_collinear_footholds,
    node_id,
)


def flat_map():
    """标准测试地图：两段共线 + 一段高处 + 一绳 + 一 portal。"""
    return parse_map_dict({
        "id": 1, "name": "T", "streetName": "S",
        "footholds": {"0": {"0": {
            "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
            "1": {"x1": 100, "y1": 100, "x2": 200, "y2": 100},
            "2": {"x1": 220, "y1": 70, "x2": 300, "y2": 70},
        }}},
        "ladderRopes": {"5": {"x": 150, "y1": 0, "y2": 100, "l": 1}},
        "portals": {"0": {"x": 260, "y": 70, "pt": 2, "tm": 2, "pn": "to2"}},
        "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400, "centerY": 300,
                    "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    })


class TestHelpers(unittest.TestCase):
    def test_node_id_unique_by_kind(self):
        self.assertNotEqual(node_id("platform", 1), node_id("rope", 1))
        self.assertEqual(node_id("platform", 1), "P:1")

    def test_merge_collinear(self):
        m = flat_map()
        groups = merge_collinear_footholds(m.footholds)
        self.assertEqual(len(groups), 2)  # 段0+段1 合并，段2 独立
        self.assertEqual(len(groups[0]), 2)

    def test_merge_respects_slope_change(self):
        fh = [
            Foothold(id=1, x1=0, y1=100, x2=50, y2=100),
            Foothold(id=2, x1=50, y1=100, x2=100, y2=80),  # 斜率突变
        ]
        groups = merge_collinear_footholds(fh)
        self.assertEqual(len(groups), 2)

    def test_merge_ignores_walls(self):
        fh = [
            Foothold(id=1, x1=0, y1=100, x2=50, y2=100),
            Foothold(id=2, x1=50, y1=0, x2=50, y2=100),  # 墙
            Foothold(id=3, x1=50, y1=100, x2=100, y2=100),
        ]
        groups = merge_collinear_footholds(fh)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)

    def test_graph_node_y_at_and_narrow(self):
        n = GraphNode("P:1", "platform", 1, 0, 30, 100, 100,
                      footholds=(Foothold(id=1, x1=0, y1=100, x2=30, y2=100),))
        self.assertAlmostEqual(n.y_at(15), 100.0)
        self.assertTrue(n.is_narrow())  # 宽30 <= 90
        self.assertFalse(n.is_narrow(threshold=10))


class TestPlatformGraph(unittest.TestCase):
    def setUp(self):
        self.graph = build_platform_graph(flat_map(), PhysicsProfile())

    def test_node_counts(self):
        self.assertEqual(len(self.graph.platform_ids), 2)
        self.assertEqual(len(self.graph.rope_ids), 1)
        self.assertEqual(len(self.graph.portal_ids), 1)

    def test_platform_at_and_rope_at(self):
        # parse_map_dict 把扁平 foothold id 分配为 1/2/3（从 1 起）
        self.assertEqual(self.graph.platform_at(10).ref_id, 1)
        self.assertEqual(self.graph.platform_at(260).ref_id, 3)
        self.assertEqual(self.graph.rope_at_x(150).ref_id, 5)
        self.assertIsNone(self.graph.rope_at_x(999))

    def test_edges_are_platform_agnostic(self):
        # 所有边的 src/dst 必须是图内存在的节点，无硬编码 ID
        all_ids = set(self.graph.nodes)
        for edges in self.graph.edges.values():
            for e in edges:
                self.assertIn(e.src, all_ids)
                self.assertIn(e.dst, all_ids)

    def test_climb_edges_generated(self):
        climbs = [e for es in self.graph.edges.values() for e in es if e.kind == EDGE_CLIMB]
        self.assertGreater(len(climbs), 0)
        self.assertTrue(any(e.meta in (CLIMB_META_DIRECT, CLIMB_META_JUMP) for e in climbs))

    def test_portal_edge_generated(self):
        portals = [e for es in self.graph.edges.values() for e in es if e.kind == EDGE_PORTAL]
        self.assertGreater(len(portals), 0)
        self.assertTrue(any(e.meta == "to2" for e in portals))

    def test_walk_edge_on_adjacent_platforms(self):
        # 端点相接但有小台阶高度差（12px）：不会被合并，生成 WALK
        md = parse_map_dict({
            "id": 2, "footholds": {"0": {"0": {
                "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
                "1": {"x1": 100, "y1": 88, "x2": 200, "y2": 88},
            }}}, "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
        })
        g = build_platform_graph(md, PhysicsProfile())
        kinds = [e.kind for es in g.edges.values() for e in es]
        self.assertIn(EDGE_WALK, kinds)

    def test_jump_side_between_gapped_same_height(self):
        # 两段同高、间距在跳跃可达内 -> JUMP_SIDE（间距20px）
        md = parse_map_dict({
            "id": 3, "footholds": {"0": {"0": {
                "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
                "1": {"x1": 120, "y1": 100, "x2": 220, "y2": 100},
            }}}, "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
        })
        g = build_platform_graph(md, PhysicsProfile())
        kinds = [e.kind for es in g.edges.values() for e in es]
        self.assertIn(EDGE_JUMP_SIDE, kinds)

    def test_teleport_edges_can_be_disabled(self):
        # 间隙 150px > 跳跃可达 62px 且 < 传送 140px*... 用 140 的欧氏距离
        # 取 gap=120px（>62 跳跃不可达，<=140 传送可达）
        md = parse_map_dict({
            "id": 9, "footholds": {"0": {"0": {
                "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
                "1": {"x1": 220, "y1": 100, "x2": 320, "y2": 100},
            }}}, "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
        })
        g_on = build_platform_graph(md, PhysicsProfile(), enable_teleport_edges=True)
        g_off = build_platform_graph(md, PhysicsProfile(), enable_teleport_edges=False)
        tp_on = [e for es in g_on.edges.values() for e in es if e.is_teleport]
        tp_off = [e for es in g_off.edges.values() for e in es if e.is_teleport]
        self.assertGreater(len(tp_on), 0)
        self.assertEqual(len(tp_off), 0)

    def test_neighbors_returns_copy(self):
        nid = self.graph.platform_ids[0]
        first = self.graph.neighbors(nid)
        first.clear()
        self.assertGreater(len(self.graph.neighbors(nid)), 0)


if __name__ == "__main__":
    unittest.main()
