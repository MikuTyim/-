"""navigation.world_graph 单元测试（纯标准库，无实机）。"""
import unittest

from map_data.map_loader import MapData, Portal
from navigation.world_graph import WorldGraph, WorldRoute, build_world_graph


def mkmap(mid, tos, name=""):
    return MapData(
        map_id=mid,
        name=name or f"M{mid}",
        portals=[
            Portal(id=i, x=10 + i, y=20, portal_type=2, to_map=t, portal_name=f"p{i}")
            for i, t in enumerate(tos, 1)
        ],
    )


class TestWorldGraph(unittest.TestCase):
    def setUp(self):
        self.g = build_world_graph([
            mkmap(100, [200, 300]),
            mkmap(200, [100, 400]),
            mkmap(300, [100]),
            mkmap(400, [200]),
            mkmap(999, []),
        ])

    def test_node_registration(self):
        self.assertEqual(set(self.g.nodes), {100, 200, 300, 400, 999})

    def test_edges_from(self):
        edges = self.g.edges_from(100)
        self.assertEqual({(e.dst_map, e.portal_id) for e in edges}, {(200, 1), (300, 2)})

    def test_portals_to(self):
        result = self.g.portals_to(100)
        self.assertEqual({mid for mid, _p in result}, {200, 300})

    def test_route_direct(self):
        r = self.g.route(100, 200)
        self.assertTrue(r.found)
        self.assertEqual(r.map_ids, [100, 200])

    def test_route_multi_hop(self):
        r = self.g.route(100, 400)
        self.assertTrue(r.found)
        self.assertEqual(r.map_ids, [100, 200, 400])
        self.assertEqual(len(r.edges), 2)

    def test_route_same_map(self):
        r = self.g.route(100, 100)
        self.assertTrue(r.found)
        self.assertEqual(r.map_ids, [100])

    def test_route_unreachable(self):
        r = self.g.route(100, 999)
        self.assertFalse(r.found)

    def test_route_unknown_map(self):
        self.assertFalse(self.g.route(1, 2).found)

    def test_route_waypoints(self):
        r = self.g.route(100, 400)
        wps = r.waypoints()
        self.assertEqual([w[0] for w in wps], [100, 200, 400])
        self.assertAlmostEqual(wps[1][1], 11.0)  # portal 1 x=11

    def test_intra_edges_available_when_enabled(self):
        intra = [e for e in self.g.edges_from(200, include_intra=True) if e.intra_map]
        self.assertGreater(len(intra), 0)
        self.assertTrue(all(e.intra_map for e in intra))
        # 默认 edges_from 不含 intra
        self.assertFalse(any(e.intra_map for e in self.g.edges_from(200)))

    def test_plan_tour(self):
        routes = self.g.plan_tour([100, 200, 400])
        self.assertEqual(len(routes), 2)
        self.assertTrue(all(r.found for r in routes))

    def test_plan_tour_with_unreachable(self):
        routes = self.g.plan_tour([100, 999])
        self.assertFalse(routes[0].found)

    def test_plan_tour_loop(self):
        routes = self.g.plan_tour([100, 200], loop=True)
        self.assertEqual(len(routes), 2)
        self.assertEqual(routes[-1].map_ids[-1], 100)

    def test_plan_tour_same_map_segment(self):
        routes = self.g.plan_tour([100, 100])
        self.assertTrue(routes[0].found)
        self.assertEqual(routes[0].map_ids, [100])

    def test_add_map_portals_only(self):
        g = WorldGraph()
        g.add_map_portals(1, [Portal(id=1, x=0, y=0, portal_type=2, to_map=2)], "First")
        self.assertEqual(g.nodes[1].name, "First")
        self.assertEqual(g.route(1, 2).map_ids, [1, 2])

    def test_spawn_portals_excluded(self):
        md = MapData(map_id=1, portals=[Portal(id=1, x=0, y=0, portal_type=0, to_map=2)])
        g = WorldGraph()
        g.add_map(md)
        self.assertEqual(len(g.edges_from(1)), 0)

    def test_world_route_bool_and_len(self):
        r = self.g.route(100, 400)
        self.assertTrue(bool(r))
        self.assertEqual(len(r), 3)
        self.assertFalse(bool(WorldRoute()))


if __name__ == "__main__":
    unittest.main()
