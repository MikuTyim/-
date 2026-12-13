"""navigation.world_navigator 单元测试（纯标准库 + mock，无实机）。"""
import unittest

from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from map_data.map_loader import MapData, Portal, parse_map_dict
from navigation.navigator import NavObservation, PlatformNavigator
from navigation.physics import PhysicsProfile
from navigation.platform_graph import build_platform_graph
from navigation.world_graph import WorldGraph
from navigation.world_navigator import WorldNavIntent, WorldNavState, WorldNavigator


def make_actions():
    hid = HidClient(backend="local", sender_fn=lambda evs: True)
    return CharacterActions(hid), hid


def mkmap(mid, tos):
    return MapData(
        map_id=mid,
        portals=[
            Portal(id=i, x=20 * i, y=50, portal_type=2, to_map=t)
            for i, t in enumerate(tos, 1)
        ],
    )


def make_inner():
    actions, hid = make_actions()
    d = parse_map_dict({
        "id": 1, "footholds": {"0": {"0": {
            "0": {"x1": 0, "y1": 100, "x2": 200, "y2": 100},
        }}}, "ladderRopes": {}, "portals": {}, "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400,
                    "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    })
    return PlatformNavigator(build_platform_graph(d, PhysicsProfile()), actions), hid


class TestWorldNavigator(unittest.TestCase):
    def setUp(self):
        self.world = WorldGraph()
        for md in [mkmap(100, [200]), mkmap(200, [300]), mkmap(300, [100])]:
            self.world.add_map(md)
        self.inner, self.hid = make_inner()

    def test_initial_idle(self):
        wn = WorldNavigator(self.world, self.inner)
        self.assertEqual(wn.state, WorldNavState.IDLE)
        intent = wn.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertEqual(intent.state, WorldNavState.IDLE)

    def test_set_tour_moves_to_planning(self):
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([200, 300], current_map=100)
        self.assertEqual(wn.state, WorldNavState.PLANNING)
        self.assertEqual(wn.current_map, 100)

    def test_no_world_path_blocks(self):
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([9999], current_map=100)
        # PLANNING 首帧即判定不可达并 BLOCKED
        intent = wn.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertEqual(intent.state, WorldNavState.BLOCKED)

    def test_already_at_waypoint(self):
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([100, 400], current_map=100)
        # PLANNING 首帧识别已在第一个 waypoint，直接推进
        intent = wn.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertIn("already", intent.note)

    def test_map_change_confirmed_by_detected_id(self):
        wn = WorldNavigator(self.world, self.inner, map_change_timeout_s=2.0)
        wn.set_tour([200], current_map=100)
        # 推进到 await_map_change（用动态 wx 让 inner 到达 portal）
        wx = 10.0
        reached_await = False
        for i in range(80):
            intent = wn.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if intent.state == WorldNavState.AWAIT_MAP_CHANGE:
                reached_await = True
                break
            if intent.inner:
                for c in intent.inner.commands:
                    if c.action == "press" and "right" in c.keys:
                        wx = min(18.0, wx + 6.0)
                    if c.action == "press" and "left" in c.keys:
                        wx = max(2.0, wx - 6.0)
        self.assertTrue(reached_await)
        # 提供 OCR 检测到的目标图 ID
        nxt = wn.tick(NavObservation(wx=18, feet_y=100), now=8.0, detected_map_id=200)
        self.assertTrue(nxt.map_change_checked)
        self.assertEqual(wn.current_map, 200)

    def test_map_change_checker_callback(self):
        calls = []

        def checker(target):
            calls.append(target)
            return True

        wn = WorldNavigator(self.world, self.inner, map_change_checker=checker,
                            map_change_timeout_s=2.0)
        wn.set_tour([200], current_map=100)
        wx = 10.0
        for i in range(80):
            intent = wn.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if intent.state == WorldNavState.AWAIT_MAP_CHANGE:
                break
            if intent.inner:
                for c in intent.inner.commands:
                    if c.action == "press" and "right" in c.keys:
                        wx = min(18.0, wx + 6.0)
        nxt = wn.tick(NavObservation(wx=18, feet_y=100), now=8.0)
        self.assertEqual(wn.current_map, 200)
        self.assertIn(200, calls)

    def test_no_checker_assumes_map_change(self):
        wn = WorldNavigator(self.world, self.inner, map_change_timeout_s=2.0)
        wn.set_tour([200], current_map=100)
        wx = 10.0
        for i in range(80):
            intent = wn.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if intent.state == WorldNavState.AWAIT_MAP_CHANGE:
                nxt = wn.tick(NavObservation(wx=18, feet_y=100), now=i * 0.1 + 0.01)
                self.assertIn("assumed", nxt.note)
                self.assertEqual(wn.current_map, 200)
                break
            if intent.inner:
                for c in intent.inner.commands:
                    if c.action == "press" and "right" in c.keys:
                        wx = min(18.0, wx + 6.0)

    def test_map_change_timeout_blocks(self):
        checked = [False]

        def checker(_t):
            checked[0] = True
            return False

        wn = WorldNavigator(self.world, self.inner, map_change_checker=checker,
                            map_change_timeout_s=1.0)
        wn.set_tour([200], current_map=100)
        wx = 10.0
        await_t = None
        for i in range(80):
            intent = wn.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if intent.state == WorldNavState.AWAIT_MAP_CHANGE:
                await_t = i * 0.1
                break
            if intent.inner:
                for c in intent.inner.commands:
                    if c.action == "press" and "right" in c.keys:
                        wx = min(18.0, wx + 6.0)
        self.assertIsNotNone(await_t)
        late = wn.tick(NavObservation(wx=18, feet_y=100), now=await_t + 2.0)
        self.assertEqual(late.state, WorldNavState.BLOCKED)
        self.assertIn("timeout", late.note)

    def test_paused_state(self):
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([200], current_map=100)
        self.hid.set_override(True)
        intent = wn.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertEqual(intent.note, "paused")

    def test_reset_transient_on_resume(self):
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([200], current_map=100)
        wn.reset_transient_on_resume(now=1.0)
        self.assertEqual(wn.state, WorldNavState.PLANNING)
        self.assertEqual(wn._await_since, None)

    def test_loop_tour_wraps_indefinitely(self):
        # loop 巡游按定义无限循环，不会 tour_done；验证其持续推进且不 BLOCKED
        wn = WorldNavigator(self.world, self.inner)
        wn.set_tour([200, 300], loop=True, current_map=100)
        wx = 10.0
        maps_seen = set()
        wrapped = False
        last_wp = 0
        for i in range(200):
            intent = wn.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            maps_seen.add(intent.current_map)
            self.assertNotEqual(intent.state, WorldNavState.BLOCKED)
            if intent.waypoint_index < last_wp:  # waypoint 回绕
                wrapped = True
            last_wp = intent.waypoint_index
            if intent.inner:
                for c in intent.inner.commands:
                    if c.action == "press" and "right" in c.keys:
                        wx = min(18.0, wx + 6.0)
                    if c.action == "press" and "left" in c.keys:
                        wx = max(2.0, wx - 6.0)
            if intent.state == WorldNavState.AWAIT_MAP_CHANGE:
                wx = 10.0
        self.assertFalse(wn.tour_done, "loop 巡游不应终止")
        self.assertGreater(len(maps_seen), 1, "应跨越多张地图")


if __name__ == "__main__":
    unittest.main()
