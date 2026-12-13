"""navigation.navigator 单元测试（纯标准库 + 注入 mock HID，无实机）。"""
import unittest

from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from map_data.map_loader import parse_map_dict
from navigation.navigator import (
    NavObservation,
    NavState,
    PlatformNavigator,
)
from navigation.physics import PhysicsProfile
from navigation.platform_graph import build_platform_graph


class FakeSender:
    """记录所有下发事件的假 HID 后端。"""

    def __init__(self):
        self.batches = []

    def send(self, events):
        self.batches.append([(e.key, e.action) for e in events])
        return True


def make_actions():
    sender = FakeSender()
    hid = HidClient(backend="local", sender_fn=sender.send)
    return CharacterActions(hid), hid, sender


def two_platform_map():
    return parse_map_dict({
        "id": 1, "footholds": {"0": {"0": {
            "0": {"x1": 0, "y1": 100, "x2": 100, "y2": 100},
            "1": {"x1": 220, "y1": 70, "x2": 300, "y2": 70},
        }}},
        "ladderRopes": {}, "portals": {}, "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400,
                    "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    })


def rope_map():
    """平台 + 绳索（用于绳索锚定/lockout 测试）。"""
    return parse_map_dict({
        "id": 2, "footholds": {"0": {"0": {
            "0": {"x1": 0, "y1": 100, "x2": 200, "y2": 100},
        }}},
        "ladderRopes": {"7": {"x": 100, "y1": 0, "y2": 100, "l": 1}},
        "portals": {}, "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400,
                    "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    })


class TestNavObservation(unittest.TestCase):
    def test_eff_wx_lag_compensation(self):
        obs = NavObservation(wx=100, feet_y=0, vx=200)
        self.assertAlmostEqual(obs.eff_wx(0.1), 120.0)
        self.assertAlmostEqual(obs.eff_wx(0.0), 100.0)


class TestPlatformNavigator(unittest.TestCase):
    def setUp(self):
        self.actions, self.hid, self.sender = make_actions()
        self.graph = build_platform_graph(two_platform_map(), PhysicsProfile())
        self.nav = PlatformNavigator(self.graph, self.actions)

    def test_initial_state_idle(self):
        self.assertEqual(self.nav.state, NavState.IDLE)
        intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertEqual(intent.state, NavState.IDLE)

    def test_no_goal_stays_idle(self):
        intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertIn("no-goal", intent.note)

    def test_set_goal_moves_to_plan(self):
        self.nav.set_goal(250, goal_y=70)
        self.assertEqual(self.nav.state, NavState.PLAN)

    def test_full_state_progression_to_done(self):
        self.nav.set_goal(250, goal_y=70)
        wx = 10.0
        seen = set()
        for i in range(60):
            t = i * 0.1
            intent = self.nav.tick(
                NavObservation(wx=wx, feet_y=100 if wx < 110 else 70), now=t
            )
            seen.add(intent.state)
            # 动态推进：对齐阶段按 press 前进；提交后模拟落点
            if intent.state in (NavState.COMMIT, NavState.SETTLE) and wx < 200:
                wx = 250.0
            elif intent.state == NavState.ALIGN and any(
                c.action == "press" and "right" in c.keys for c in intent.commands
            ):
                wx = min(88.0, wx + 16.0)
            if intent.goal_reached:
                break
        self.assertIn(NavState.PLAN, seen)
        self.assertIn(NavState.ALIGN, seen)
        self.assertIn(NavState.COMMIT, seen)
        self.assertIn(NavState.SETTLE, seen)
        self.assertIn(NavState.VERIFY, seen)
        self.assertTrue(self.nav.goal_reached)

    def test_goal_reached_same_platform(self):
        self.nav.set_goal(90)
        wx = 10.0
        for i in range(30):
            intent = self.nav.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if any(c.action == "press" and "right" in c.keys for c in intent.commands):
                wx = min(90.0, wx + 20.0)
            if intent.goal_reached:
                break
        self.assertTrue(intent.goal_reached)

    def test_paused_state_emits_release_and_no_progress(self):
        self.nav.set_goal(250, goal_y=70)
        self.hid.set_override(True)
        intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=0.0)
        self.assertEqual(intent.note, "paused")
        self.assertEqual(intent.commands, [])
        self.assertEqual(self.nav.state, NavState.PLAN)

    def test_reset_transient_on_resume_clears_and_replans(self):
        self.nav.set_goal(250, goal_y=70)
        self.nav.tick(NavObservation(wx=88, feet_y=100), now=0.0)
        self.nav.reset_transient_on_resume(now=1.0)
        self.assertEqual(self.nav.state, NavState.PLAN)
        self.assertIsNone(self.nav._active)
        self.assertEqual(self.nav._replan_count, 0)
        self.assertEqual(self.nav._last_tick, None)

    def test_replan_on_landing_miss(self):
        self.nav.set_goal(250, goal_y=70)
        wx = 10.0
        # 对齐到起跳点
        for i in range(20):
            intent = self.nav.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if intent.state == NavState.COMMIT:
                break
            if any(c.action == "press" and "right" in c.keys for c in intent.commands):
                wx = min(88.0, wx + 16.0)
        # 提交但不移动（落点 miss）
        missed = False
        for i in range(20, 60):
            intent = self.nav.tick(NavObservation(wx=88, feet_y=100), now=i * 0.1)
            if intent.state == NavState.REPLAN:
                missed = True
                break
        self.assertTrue(missed)
        self.assertGreaterEqual(self.nav._replan_count, 1)

    def test_blocked_when_no_path(self):
        self.nav.set_goal(10000)
        for i in range(10):
            intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=i * 0.1)
            if intent.state == NavState.BLOCKED:
                break
        self.assertEqual(self.nav.state, NavState.BLOCKED)

    def test_execute_dispatches_commands(self):
        self.nav.set_goal(250, goal_y=70)
        for i in range(10):
            intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=i * 0.1)
            if any(c.action == "press" for c in intent.commands):
                self.nav.execute(intent)
                break
        # sender 收到过 press 相关事件
        self.assertGreater(len(self.sender.batches), 0)


class TestRopeStabilityRules(unittest.TestCase):
    def setUp(self):
        self.actions, self.hid, self.sender = make_actions()
        self.graph = build_platform_graph(rope_map(), PhysicsProfile())
        self.nav = PlatformNavigator(self.graph, self.actions)

    def test_post_jump_lockout_suppresses_early_verify(self):
        # 直接构造一个处于 VERIFY 的 active step，验证 lockout 逻辑
        from navigation.navigator import _ActiveStep
        from navigation.path_planner import PathStep

        self.nav.set_goal(100)
        # 走 plan -> 同平台 align -> done；这里直接注入状态验证 lockout
        # 用一段真实边构造 verify 场景
        r = self.nav.planner.plan(10, 100, goal_y=100)
        # 手工放置 active
        self.nav.state = NavState.VERIFY
        self.nav.path = r
        self.nav._step_idx = 0
        if r.steps:
            self.nav._active = _ActiveStep(step=r.steps[0], entered_at=0.0, committed_at=1.0)
            intent = self.nav.tick(NavObservation(wx=10, feet_y=100), now=1.05)
            self.assertIn("lockout", intent.note)

    def test_eff_wx_used_for_rope_x_check(self):
        # 观测速度向右，eff_wx 应把位置前推参与落点判定
        obs = NavObservation(wx=90, feet_y=100, vx=100)
        self.assertAlmostEqual(obs.eff_wx(0.115), 101.5)

    def test_goal_walk_uses_direction(self):
        self.nav.set_goal(180)
        wx = 10.0
        intent = None
        for i in range(10):
            intent = self.nav.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.1)
            if any(c.action == "press" and "right" in c.keys for c in intent.commands):
                break
        self.assertTrue(any(c.action == "press" for c in intent.commands))


class TestNarrowLedgeRules(unittest.TestCase):
    def test_narrow_to_narrow_micro_tap_emitted(self):
        # 两个窄平台（宽 <= 90），间隔在跳跃可达内 -> narrow->narrow
        md = parse_map_dict({
            "id": 3, "footholds": {"0": {"0": {
                "0": {"x1": 0, "y1": 100, "x2": 40, "y2": 100},
                "1": {"x1": 60, "y1": 100, "x2": 100, "y2": 100},
            }}}, "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
        })
        actions, hid, sender = make_actions()
        graph = build_platform_graph(md, PhysicsProfile())
        nav = PlatformNavigator(graph, actions)
        nav.set_goal(80)
        saw_tap = False
        wx = 10.0
        for i in range(30):
            intent = nav.tick(NavObservation(wx=wx, feet_y=100), now=i * 0.05)
            if any(c.action == "tap" for c in intent.commands):
                saw_tap = True
            if any(c.action == "press" and "right" in c.keys for c in intent.commands):
                wx = min(35.0, wx + 8.0)
            if intent.state == NavState.COMMIT:
                break
        self.assertTrue(saw_tap, "narrow->narrow 应产生 micro-tap")


if __name__ == "__main__":
    unittest.main()
