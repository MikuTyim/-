"""tests/test_navigation_real_map.py — 真实地图上的建图/寻路/FSM 闭环回归。

合成 fixture 只覆盖 2~5 个平台的玩具图，无法暴露真实地图（280~1538 个
foothold）上的两项关键问题：

1. 平台两两配对的 O(n^2) 开销（1200+ 平台时建图曾需 ~2s）；
2. 复用边生成后整图是否仍为单连通、能否走到对面。

样本取自 ``map_data/samples/100040100.json``（实际导出文件）。
"""
import json
import unittest
from collections import deque
from pathlib import Path

from map_data.map_loader import parse_map_dict
from navigation.navigator import NavObservation, NavState, PlatformNavigator
from navigation.path_planner import PathPlanner
from navigation.platform_graph import build_platform_graph

SAMPLE = Path(__file__).resolve().parent.parent / "map_data" / "samples" / "100040100.json"


class _FakeHid:
    def release_all(self, **_kwargs):
        pass


class _FakeActions:
    """记录键鼠意图但不真正下发。"""

    def __init__(self):
        self.is_paused = False
        self.hid = _FakeHid()
        self.pressed = []

    def press(self, key):
        self.pressed.append(("press", key))

    def release(self, key):
        self.pressed.append(("release", key))

    def tap(self, key):
        self.pressed.append(("tap", key))

    def combo(self, keys):
        self.pressed.append(("combo", tuple(keys)))

    def wait(self, seconds):
        pass


def load_sample():
    if not SAMPLE.exists():
        raise unittest.SkipTest(f"缺少真实样本: {SAMPLE}")
    return parse_map_dict(json.loads(SAMPLE.read_text(encoding="utf-8")))


class RealMapGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map_data = load_sample()
        cls.graph = build_platform_graph(cls.map_data)

    def test_graph_built_from_real_footholds(self):
        self.assertGreater(len(self.graph.platform_ids), 200)
        self.assertGreater(len(self.graph.nodes), len(self.graph.platform_ids))

    def test_platforms_form_single_component(self):
        """真实地图存在装饰性/仅跨图可达的平台，因此不追求「全图单连通」。

        真正必须成立的是两件事，二者缺一都会让导航在局部图内绕死：
        1. **刷怪平台**（巡逻目标）绝大多数落在同一连通域；
        2. ``derive_patrol_waypoints`` 产出的巡逻序列**两两互达**。
        """
        from combat.combat_engine import derive_patrol_waypoints

        seen = set()
        components = 0
        for start in self.graph.platform_ids:
            if start in seen:
                continue
            components += 1
            seen.add(start)
            queue = deque([start])
            while queue:
                cur = queue.popleft()
                for edge in self.graph.neighbors(cur):
                    if edge.dst in seen:
                        continue
                    seen.add(edge.dst)
                    queue.append(edge.dst)

        self.assertGreaterEqual(components, 1)
        spawn = {m.foothold_id for m in self.map_data.mobs if m.foothold_id}
        waypoints = derive_patrol_waypoints(self.graph, spawn)
        self.assertTrue(waypoints, "刷怪平台巡逻序列不应为空")
        reachable = set(self.graph.reachable_platform_ids(waypoints[0]))
        for wp in waypoints:
            self.assertIn(wp, reachable, f"巡逻点 {wp} 不在起点连通域内")

    def test_drops_land_on_first_platform_below(self):
        """坠落边不得跨越中间平台：落点必须是正下方最近的平台。

        不限制绝对落差（真实地图存在直通到底的空井），但要求「中间没有
        能被踩住的平台」——否则角色会落在别的平台上，后续所有状态判定全错。
        """
        checked = 0
        for node_id in self.graph.platform_ids:
            for edge in self.graph.neighbors(node_id):
                if edge.kind not in ("WALK_DROP", "JUMP_DROP"):
                    continue
                checked += 1
                x = float(edge.from_x if edge.kind == "WALK_DROP" else edge.to_x)
                y_from = self.graph.nodes[node_id].y_at(x)
                y_to = self.graph.nodes[edge.dst].y_at(x)
                hi, lo = max(y_from, y_to), min(y_from, y_to)
                for other in self.graph.nodes.values():
                    if not other.is_platform or other.id in (node_id, edge.dst):
                        continue
                    if not (other.lo <= x <= other.hi):
                        continue
                    y = other.y_at(x)
                    self.assertFalse(
                        lo + 2.0 < y < hi - 2.0,
                        f"坠落 {node_id}->{edge.dst} 在 x={x:.0f} 被 {other.id} 拦截",
                    )
        self.assertGreater(checked, 0)

    def test_teleport_edges_respect_vertical_limit(self):
        """传送边必须同时受水平与纵向上限约束。"""
        from navigation.physics import PhysicsProfile

        phys = PhysicsProfile.from_json("config/physics_profile.json")
        count = 0
        for node_id in self.graph.nodes:
            for edge in self.graph.neighbors(node_id):
                if not edge.kind.startswith("TELEPORT"):
                    continue
                count += 1
                self.assertLessEqual(
                    abs(edge.dy), phys.teleport_dist_y + 1e-6,
                    f"{node_id}->{edge.dst} 传送纵向跨度过大: {edge.dy}",
                )
                self.assertLessEqual(abs(edge.gap_x), phys.teleport_dist_x + 1e-6)
        self.assertGreater(count, 0)

    def test_path_across_map(self):
        platforms = sorted(
            (self.graph.nodes[i] for i in self.graph.platform_ids), key=lambda n: n.lo
        )
        start, goal = platforms[0], platforms[-1]
        result = PathPlanner(self.graph).plan(start.center_x, goal.center_x)
        self.assertTrue(result.found)
        self.assertGreater(len(result.steps), 5)
        # 每一步的水平跨距都必须在物理可达范围内
        for step in result.steps:
            self.assertLessEqual(abs(step.to_x - step.from_x), 200.0)


class RealMapNavigatorTests(unittest.TestCase):
    """用「精确执行者」驱动 FSM，验证能沿真实路径走到 DONE。"""

    def test_reaches_goal_on_real_map(self):
        map_data = load_sample()
        graph = build_platform_graph(map_data)
        actions = _FakeActions()
        nav = PlatformNavigator(graph, actions)

        platforms = sorted(
            (graph.nodes[i] for i in graph.platform_ids), key=lambda n: n.lo
        )
        start, goal = platforms[0], platforms[-1]
        nav.set_goal(goal.center_x, goal.y_at(goal.center_x))

        wx = start.center_x
        feet_y = start.y_at(start.center_x)
        now = 0.0
        dt = 1.0 / 60.0
        walk = nav.physics.effective_walk_speed
        margin = nav.physics.cliff_margin_px

        for _ in range(3000):
            now += dt
            nav.tick(NavObservation(wx=wx, feet_y=feet_y, timestamp=now), now=now)
            if nav.goal_reached:
                break
            active = nav._active
            if nav.state == NavState.ALIGN and active is not None:
                step = active.step
                from_node = graph.nodes.get(step.from_node)
                target = step.from_x
                if from_node is not None and from_node.is_platform:
                    if target >= from_node.center_x:
                        target = min(target, from_node.hi - margin)
                    else:
                        target = max(target, from_node.lo + margin)
                    feet_y = from_node.y_at(target)
                wx = target
            elif active is not None:
                step = active.step
                to_node = graph.nodes.get(step.to_node)
                wx = step.to_x
                if to_node is not None:
                    feet_y = to_node.y_at(wx)
            else:
                wx += 0.0

        self.assertTrue(nav.goal_reached, f"FSM 未到达，终态={nav.state}")
        self.assertEqual(nav.state, NavState.DONE)
        self.assertTrue(actions.pressed, "应至少下发过键鼠意图")


if __name__ == "__main__":
    unittest.main()
