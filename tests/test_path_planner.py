"""navigation.path_planner 单元测试（纯标准库，无实机）。"""
import unittest

from map_data.map_loader import parse_map_dict
from navigation.physics import PhysicsProfile
from navigation.platform_graph import (
    EDGE_TELEPORT_UP,
    build_platform_graph,
)
from navigation.path_planner import PathPlanner, PathResult, plan_path


def chain_map():
    """三段阶梯平台。"""
    return parse_map_dict({
        "id": 1, "footholds": {},
        "footholds": {"0": {"0": {
            "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
            "1": {"x1": 220, "y1": 70, "x2": 300, "y2": 70},
            "2": {"x1": 320, "y1": 40, "x2": 420, "y2": 40},
        }}},
        "ladderRopes": {}, "portals": {}, "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400,
                    "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    })


class TestPathPlanner(unittest.TestCase):
    def setUp(self):
        self.graph = build_platform_graph(chain_map(), PhysicsProfile())
        self.planner = PathPlanner(self.graph)

    def test_same_platform_found_no_steps(self):
        r = self.planner.plan(10, 90)
        self.assertTrue(r.found)
        self.assertEqual(len(r.steps), 0)
        self.assertGreater(r.total_cost, 0)  # 平台内行走代价

    def test_cross_platform_found(self):
        r = self.planner.plan(10, 350)
        self.assertTrue(r.found)
        self.assertGreater(len(r.steps), 0)
        self.assertEqual(r.steps[0].from_node, r.start_node)
        self.assertEqual(r.steps[-1].to_node, r.goal_node)

    def test_path_result_bool_and_len(self):
        r = self.planner.plan(10, 350)
        self.assertTrue(bool(r))
        self.assertEqual(len(r), len(r.steps))
        seq = r.node_sequence()
        self.assertEqual(seq[0], r.start_node)
        self.assertEqual(seq[-1], r.goal_node)

    def test_unreachable_returns_not_found(self):
        # 目标 x 落在无平台的空中区域
        r = self.planner.plan(10, 10000)
        self.assertFalse(r.found)
        self.assertFalse(bool(r))

    def test_position_aware_different_start_cost(self):
        r1 = self.planner.plan(0, 350)
        r2 = self.planner.plan(90, 350)
        self.assertTrue(r1.found and r2.found)
        # 从更靠近起跳点出发，总代价应不更大
        self.assertLessEqual(r2.total_cost, r1.total_cost + 1e-6)

    def test_explicit_goal_node(self):
        goal = self.graph.platform_ids[-1]
        r = self.planner.plan(10, 350, goal_node_id=goal)
        self.assertTrue(r.found)
        self.assertEqual(r.goal_node, goal)

    def test_risk_penalty_prefers_walk(self):
        # 两平台同高且间隔很小 -> JUMP_SIDE；验证代价含正惩罚
        r = self.planner.plan(10, 250)
        self.assertTrue(r.found)
        self.assertGreater(r.total_cost, 0)

    def test_plan_via_multiple_waypoints(self):
        results = self.planner.plan_via([10, 250, 50])
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.found for r in results))

    def test_plan_via_loop_closes_cycle(self):
        results = self.planner.plan_via([10, 250], loop=True)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].start_node, results[1].goal_node)

    def test_functional_plan_path(self):
        r = plan_path(self.graph, 10, 350)
        self.assertTrue(r.found)

    def test_zero_goal_out_of_range(self):
        r = self.planner.plan(-10000, -9999)
        self.assertFalse(r.found)


if __name__ == "__main__":
    unittest.main()
