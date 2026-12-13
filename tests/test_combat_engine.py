"""combat.combat_engine 单元测试（纯标准库 + 注入 mock HID）。

覆盖 Phase 5-2 的硬约束：
* AoE 优先、CAST_LOCK 期间禁发移动键、TP 落地屏障、喝药安全优先；
* 追击预算与冷却抑制振荡；
* override / 人工暂停后清理瞬态；
* 巡逻扫点推进与 sweeps=0 无限循环；
* 导航 BLOCKED 的兜底跳过（否则单个不可达巡点会冻结整轮巡逻）。
"""
import unittest

from combat.attack_skills import CombatTarget, SkillBook, SkillModel
from combat.combat_engine import (
    CombatConfig,
    CombatEngine,
    CombatObservation,
    CombatState,
    derive_patrol_waypoints,
)
from kvm.character_actions import CharacterActions
from kvm.hid_client import HidClient
from map_data.map_loader import parse_map_dict
from navigation.navigator import NavState
from navigation.physics import PhysicsProfile
from navigation.platform_graph import build_platform_graph


class FakeSender:
    def __init__(self):
        self.batches = []

    def send(self, events):
        self.batches.append([(e.key, e.action) for e in events])
        return True

    def flat(self):
        return [pair for batch in self.batches for pair in batch]


def make_actions():
    sender = FakeSender()
    hid = HidClient(backend="local", sender_fn=sender.send)
    return CharacterActions(hid), hid, sender


def make_map(with_mobs=True):
    """三层平台 + 若干刷怪点。"""
    data = {
        "id": 100,
        "footholds": {"0": {"0": {
            "0": {"x1": -200, "y1": 0, "x2": 200, "y2": 0},
            "1": {"x1": -200, "y1": 300, "x2": 200, "y2": 300},
            "2": {"x1": -200, "y1": 600, "x2": 200, "y2": 600},
        }}},
        "ladderRopes": {},
        "portals": {},
        "mobs": {},
        "miniMap": {"width": 800, "height": 600, "centerX": 400, "centerY": 300,
                    "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
    }
    if with_mobs:
        data["mobs"] = {
            "0": {"0": {
                "0": {"id": 1, "x": 60, "y": 0, "fh": 0, "mobId": 100},
                "1": {"id": 2, "x": 90, "y": 0, "fh": 0, "mobId": 100},
            }},
        }
    return parse_map_dict(data)


def build_engine(*, waypoints=None, config=None, with_mobs=True, aoe=True):
    actions, hid, sender = make_actions()
    md = make_map(with_mobs=with_mobs)
    graph = build_platform_graph(md, PhysicsProfile.from_mapping({}))
    skills = SkillBook(
        single=SkillModel(name="basic", key="attack", reach_x=120.0, cast_lock_ms=300),
        aoe=(
            SkillModel(name="aoe", key="aoe", reach_x=180.0, behind_x=40.0,
                       reach_y_up=120.0, reach_y_down=120.0, cast_lock_ms=400,
                       aoe=True, max_targets=6)
            if aoe else None
        ),
    )
    if waypoints is None:
        waypoints = derive_patrol_waypoints(graph, None)
    engine = CombatEngine(actions, graph, skills, config=config, waypoints=waypoints)
    return engine, actions, hid, sender, graph


def obs_at(x=0.0, y=0.0, mobs=(), *, facing=1, hp=1.0, mp=1.0):
    return CombatObservation(
        wx=x, feet_y=y, vx=0.0, facing=facing, hp_ratio=hp, mp_ratio=mp,
        mobs=tuple(mobs),
    )


def mobs(*xs, y=0.0):
    return [CombatTarget(x=x, y=y, track_id=i, score=0.9) for i, x in enumerate(xs)]


def nav_keys(intent):
    """取出意图里的移动方向键（排除技能键）。"""
    out = []
    for cmd in intent.commands:
        for k in cmd.keys:
            if k in ("left", "right", "up", "down", "jump"):
                out.append((cmd.action, k))
    return out


class TestCombatConfig(unittest.TestCase):
    def test_defaults(self):
        c = CombatConfig()
        self.assertTrue(c.auto_combat)
        self.assertEqual(c.sweeps, 0)
        self.assertAlmostEqual(c.nav_blocked_skip_sec, 2.5)

    def test_from_dict_ignores_unknown(self):
        c = CombatConfig.from_dict({"sweeps": 3, "nope": 1, "mode": "aoe_only"})
        self.assertEqual(c.sweeps, 3)
        self.assertEqual(c.mode, "aoe_only")

    def test_from_dict_none(self):
        self.assertTrue(CombatConfig.from_dict(None).auto_combat)

    def test_patrol_ids_coerced_to_str(self):
        c = CombatConfig.from_dict({"patrol_platform_ids": [1, "P:2"]})
        self.assertEqual(c.patrol_platform_ids, ("1", "P:2"))

    def test_nav_blocked_skip_from_dict(self):
        c = CombatConfig.from_dict({"nav_blocked_skip_sec": 0.8})
        self.assertAlmostEqual(c.nav_blocked_skip_sec, 0.8)


class TestDerivePatrolWaypoints(unittest.TestCase):
    def test_waypoints_are_platforms_and_unique(self):
        _, _, _, _, graph = build_engine(with_mobs=False)
        wps = derive_patrol_waypoints(graph, None)
        self.assertTrue(wps)
        self.assertEqual(len(wps), len(set(wps)))
        for w in wps:
            self.assertTrue(graph.nodes[w].is_platform)

    def test_waypoints_reachable_from_start(self):
        """所有巡点必须从首个巡点可达，否则会产出走不到的死巡点。

        注意不能断言「两两互达」：纯纵向堆叠的平台只能向下坠落，
        反向不可达，这是地图物理事实而非缺陷。
        """
        _, _, _, _, graph = build_engine(with_mobs=False)
        wps = derive_patrol_waypoints(graph, None)
        self.assertTrue(wps)
        reach = set(graph.reachable_platform_ids(wps[0]))
        missing = [w for w in wps[1:] if w not in reach]
        self.assertEqual(missing, [], f"从 {wps[0]} 不可达 {missing}")

    def test_empty_when_no_platforms(self):
        md = parse_map_dict({
            "id": 101, "footholds": {}, "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2, "canvasWidth": 200, "canvasHeight": 150},
        })
        graph = build_platform_graph(md, PhysicsProfile.from_mapping({}))
        self.assertEqual(derive_patrol_waypoints(graph, None), [])


class TestCombatDecisions(unittest.TestCase):
    def test_aoe_preferred_over_single(self):
        engine, *_ = build_engine()
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(intent.state, CombatState.CAST)
        self.assertEqual(intent.skill, "aoe")
        self.assertGreaterEqual(intent.target_count, 2)

    def test_single_when_only_one_mob(self):
        engine, *_ = build_engine()
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40)), now=1.0)
        self.assertEqual(intent.skill, "attack")

    def test_no_mobs_goes_patrol(self):
        engine, *_ = build_engine()
        intent = engine.tick(obs_at(0.0, 0.0, []), now=1.0)
        self.assertEqual(intent.state, CombatState.PATROL)

    def test_empty_grace_holds_command(self):
        """hold-attack-while-valid：目标短暂消失的宽限期内不立刻转巡逻。"""
        engine, *_ = build_engine(config=CombatConfig(empty_grace_ms=200))
        engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        intent = engine.tick(obs_at(0.0, 0.0, []), now=1.1)
        self.assertNotEqual(intent.state, CombatState.PATROL)

    def test_auto_combat_off_is_pure_patrol(self):
        engine, *_ = build_engine(config=CombatConfig(auto_combat=False))
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(intent.state, CombatState.PATROL)
        self.assertIsNone(intent.skill)

    def test_cast_lock_blocks_movement_keys(self):
        """CAST_LOCK 期间不得下发任何移动键（SKILL.md Phase 5-2 硬约束）。"""
        engine, *_ = build_engine(
            config=CombatConfig(cast_lock_ms=400, empty_grace_ms=0)
        )
        first = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(first.state, CombatState.CAST)
        for dt in (0.05, 0.15, 0.30):
            locked = engine.tick(obs_at(120.0, 0.0, mobs(40, 80)), now=1.0 + dt)
            self.assertEqual(locked.state, CombatState.CAST)
            self.assertEqual(locked.note, "cast-lock")
            self.assertEqual(nav_keys(locked), [])

    def test_cast_lock_expires_then_acts(self):
        engine, *_ = build_engine(config=CombatConfig(cast_lock_ms=300))
        engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        after = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.4)
        self.assertNotEqual(after.note, "cast-lock")

    def test_turn_instead_of_chase_when_facing_wrong(self):
        """目标在射程外且朝向相反：先转身（一次短 tap），而不是直接追击。"""
        engine, *_ = build_engine(aoe=False)
        engine.tick(obs_at(0.0, 0.0, mobs(500)), now=1.0)  # 先建立朝向基准
        intent = engine.tick(obs_at(0.0, 0.0, mobs(-500), facing=1), now=1.5)
        self.assertEqual(intent.note, "turn-to-target")
        self.assertIn(("tap", "left"), nav_keys(intent))


class TestPotions(unittest.TestCase):
    def test_low_hp_triggers_pot(self):
        engine, *_ = build_engine(config=CombatConfig(pot_hp_below=0.35))
        intent = engine.tick(obs_at(0.0, 0.0, [], hp=0.2), now=1.0)
        self.assertTrue(any("hp_pot" in c.keys for c in intent.commands))

    def test_pot_cooldown_suppresses_spam(self):
        engine, *_ = build_engine(
            config=CombatConfig(pot_hp_below=0.35, pot_cooldown_s=1.2)
        )
        engine.tick(obs_at(0.0, 0.0, [], hp=0.2), now=1.0)
        again = engine.tick(obs_at(0.0, 0.0, [], hp=0.2), now=1.1)
        self.assertFalse(any("hp_pot" in c.keys for c in again.commands))
        later = engine.tick(obs_at(0.0, 0.0, [], hp=0.2), now=2.5)
        self.assertTrue(any("hp_pot" in c.keys for c in later.commands))

    def test_healthy_does_not_pot(self):
        engine, *_ = build_engine()
        intent = engine.tick(obs_at(0.0, 0.0, [], hp=1.0, mp=1.0), now=1.0)
        self.assertFalse(any("pot" in c.keys for c in intent.commands))


class TestOverrideAndPause(unittest.TestCase):
    def test_paused_freezes_and_marks_state(self):
        engine, actions, hid, *_ = build_engine()
        hid.set_override(True)
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(intent.state, CombatState.PAUSED)
        self.assertEqual(intent.commands, [])

    def test_resume_clears_transient_and_releases_keys(self):
        engine, actions, hid, sender, _ = build_engine()
        hid.set_override(True)
        engine.tick(obs_at(0.0, 0.0, []), now=1.0)
        hid.set_override(False)
        intent = engine.tick(obs_at(0.0, 0.0, []), now=1.1)
        self.assertIn(intent.state, (CombatState.PATROL, CombatState.IDLE))
        engine.reset_transient_state_on_resume(2.0)
        self.assertEqual(engine._cast_lock_until, 0.0)
        self.assertEqual(engine._tp_settle_until, 0.0)
        self.assertIsNone(engine._chase_dir)
        self.assertEqual(engine._note, "resumed")


class TestPatrolProgression(unittest.TestCase):
    def test_sweeps_increment_after_full_lap(self):
        engine, *_ = build_engine(
            waypoints=["P:1", "P:2"],
            config=CombatConfig(sweeps=0, auto_combat=False),
        )
        self.assertEqual(engine.sweep_index, 0)
        engine._advance_waypoint()
        self.assertEqual((engine.sweep_index, engine.sweeps_done), (1, 0))
        engine._advance_waypoint()
        self.assertEqual((engine.sweep_index, engine.sweeps_done), (0, 1))

    def test_sweeps_limit_reaches_done(self):
        engine, *_ = build_engine(
            waypoints=["P:1"],
            config=CombatConfig(sweeps=1, auto_combat=False),
        )
        engine._advance_waypoint()
        self.assertEqual(engine.sweeps_done, 1)
        intent = engine.tick(obs_at(0.0, 0.0, []), now=1.0)
        self.assertEqual(intent.state, CombatState.DONE)

    def test_no_waypoints_is_blocked(self):
        engine, *_ = build_engine(waypoints=[])
        intent = engine.tick(obs_at(0.0, 0.0, []), now=1.0)
        self.assertEqual(intent.state, CombatState.BLOCKED)
        self.assertEqual(intent.note, "no-waypoints")

    def test_blocked_navigation_skips_waypoint_after_timeout(self):
        """导航 BLOCKED 超过 nav_blocked_skip_sec 必须跳过当前巡点。

        回归：修复前该场景会永久冻结整轮巡逻。
        """
        engine, *_ = build_engine(
            waypoints=["P:1", "P:2", "P:3"],
            config=CombatConfig(auto_combat=False, nav_blocked_skip_sec=0.5),
        )
        engine.navigator.state = NavState.BLOCKED

        import navigation.navigator as navmod
        orig = navmod.PlatformNavigator.tick
        navmod.PlatformNavigator.tick = lambda self, obs, now=None: navmod.NavIntent(
            NavState.BLOCKED, note="no-path"
        )
        try:
            first = engine.tick(obs_at(0.0, 0.0, []), now=10.0)
            self.assertEqual(first.state, CombatState.PATROL)
            self.assertEqual(engine.sweep_index, 0)
            skipped = engine.tick(obs_at(0.0, 0.0, []), now=10.6)
            self.assertIn("skip-blocked-waypoint", skipped.note)
            self.assertEqual(engine.sweep_index, 1)
        finally:
            navmod.PlatformNavigator.tick = orig

    def test_nav_heartbeat_resets_blocked_timer(self):
        engine, *_ = build_engine(
            waypoints=["P:1", "P:2"],
            config=CombatConfig(auto_combat=False, nav_blocked_skip_sec=0.5),
        )
        engine.tick(obs_at(0.0, 0.0, []), now=1.0)
        self.assertIsNone(engine._nav_blocked_since)


class TestNavigatorReplanBudget(unittest.TestCase):
    def test_replan_limit_is_reachable(self):
        """回归：``_on_plan`` 曾把 _replan_count 清零，使 replan_limit 永不生效。

        物理不可达的边会因此无限重试，永远进不了 BLOCKED。
        """
        _, _, _, _, graph = build_engine(with_mobs=False)
        actions, hid, sender = make_actions()
        from navigation.navigator import PlatformNavigator

        nav = PlatformNavigator(graph, actions, replan_limit=3)
        nav._goal_x = 0.0
        nav.state = NavState.PLAN

        class Res:
            found = True
            steps = []
            start_node = "P:1"
            goal_node = "P:1"
            start_x = 0.0
            goal_x = 0.0
            total_cost = 0.0

        nav.planner.plan = lambda *a, **kw: Res()  # type: ignore[assignment]
        obs = navmod_obs(0.0, 0.0)

        # 连续 3 次落点失败后必须 BLOCKED，而不是永远 replan
        for i in range(3):
            intent = nav._complete_or_replan(False, obs, 1.0 + i)
            self.assertEqual(nav.state, NavState.REPLAN)
            self.assertIn("landing-miss-replan", intent.note)
            nav._on_replan(obs, 1.0 + i)
            nav._on_plan(obs, 1.0 + i)   # 模拟 REPLAN -> PLAN
        final = nav._complete_or_replan(False, obs, 5.0)
        self.assertEqual(nav.state, NavState.BLOCKED)
        self.assertEqual(final.note, "replan-limit-exceeded")
        self.assertFalse(final.goal_reached)

    def test_success_resets_replan_budget(self):
        _, _, _, _, graph = build_engine(with_mobs=False)
        actions, hid, sender = make_actions()
        from navigation.navigator import PlatformNavigator

        nav = PlatformNavigator(graph, actions, replan_limit=2)
        nav._replan_count = 2
        nav.state = NavState.VERIFY
        nav.path = None
        nav._complete_or_replan(True, navmod_obs(0.0, 0.0), 1.0)
        self.assertEqual(nav._replan_count, 0)


def navmod_obs(wx, wy):
    from navigation.navigator import NavObservation
    return NavObservation(wx=wx, feet_y=wy, vx=0.0, facing=1)


class TestTargetCountCapping(unittest.TestCase):
    def test_aoe_respects_max_targets(self):
        """技能 max_targets 是硬上限，怪堆不能被高报命中数。"""
        engine, *_ = build_engine()
        engine.skills.aoe = SkillModel(
            name="aoe2", key="aoe", reach_x=400.0, behind_x=400.0,
            reach_y_up=200.0, reach_y_down=200.0, aoe=True, max_targets=2,
            cast_lock_ms=300,
        )
        intent = engine.tick(
            obs_at(0.0, 0.0, mobs(0, 20, 40, 60, 80, 100)), now=1.0
        )
        self.assertLessEqual(intent.target_count, 2)


class TestFacingBeforeCast(unittest.TestCase):
    """背身出手必空——先转身再打，且转身 tap 不得逐帧抖动。"""

    def test_in_range_but_facing_wrong_turns_first(self):
        engine, *_ = build_engine(aoe=False)
        intent = engine.tick(obs_at(0.0, 0.0, mobs(100), facing=-1), now=1.0)
        self.assertIsNone(intent.skill, "背身时不得直接出手")
        self.assertEqual(intent.note, "turn-to-target")
        self.assertIn(("tap", "right"), nav_keys(intent))

    def test_turn_tap_is_not_spammed_while_facing_lags(self):
        """视觉朝向有 1~2 帧延迟：TTL 内只发一次 tap，其余帧空转等朝向落定。"""
        engine, *_ = build_engine(aoe=False)
        engine.tick(obs_at(0.0, 0.0, mobs(100), facing=-1), now=1.0)
        again = engine.tick(obs_at(0.0, 0.0, mobs(100), facing=-1), now=1.05)
        self.assertEqual(again.note, "turn-pending")
        self.assertEqual(nav_keys(again), [])
        # 朝向追上后正常出手
        cast = engine.tick(obs_at(0.0, 0.0, mobs(100), facing=1), now=1.2)
        self.assertEqual(cast.skill, "attack")

    def test_aoe_cluster_on_left_turns_then_casts_in_place(self):
        """整窝怪在左侧：原地朝左，不为凑站位走到怪堆另一侧。"""
        engine, *_ = build_engine()
        turn = engine.tick(obs_at(0.0, 0.0, mobs(-100, -60)), now=1.0)
        self.assertEqual(turn.note, "turn-to-aoe")
        self.assertIn(("tap", "left"), nav_keys(turn))

        cast = engine.tick(obs_at(0.0, 0.0, mobs(-100, -60), facing=-1), now=1.3)
        self.assertEqual(cast.skill, "aoe")
        self.assertEqual(nav_keys(cast), [], "已可命中时不得再产生位移")

    def test_unknown_facing_defaults_to_right_convention(self):
        """朝向未知时按「朝右」处理：右侧目标直接打，左侧目标补一次左转。"""
        engine, *_ = build_engine(aoe=False)
        right = engine.tick(obs_at(0.0, 0.0, mobs(80), facing=0), now=1.0)
        self.assertEqual(right.skill, "attack")
        self.assertEqual(nav_keys(right), [])

        left = engine.tick(obs_at(0.0, 0.0, mobs(-80), facing=0), now=2.0)
        self.assertEqual(left.note, "turn-to-target")
        self.assertIn(("tap", "left"), nav_keys(left))

    def test_stale_facing_signal_does_not_wedge_the_bot(self):
        """朝向估计长期滞后时，转身上限后必须退回直接判定，不能站桩。"""
        engine, *_ = build_engine(aoe=False)
        intent_by_t: list = []
        for i in range(8):
            intent_by_t.append(engine.tick(
                obs_at(0.0, 0.0, mobs(100), facing=-1), now=1.0 + i * 0.15
            ))
        self.assertEqual(intent_by_t[0].note, "turn-to-target")
        self.assertTrue(
            any(it.skill == "attack" for it in intent_by_t),
            "朝向信号坏掉后仍必须出手，而不是无限转身",
        )


class TestTargetReachability(unittest.TestCase):
    def test_mobs_on_lower_floor_do_not_trigger_chase(self):
        """下层平台的怪不可达，不能把整段 chase 预算耗在墙上。"""
        engine, *_ = build_engine(aoe=False)
        far_floor = [CombatTarget(x=40.0, y=500.0, track_id=9, score=0.99)]
        intent = engine.tick(obs_at(0.0, 0.0, far_floor), now=1.0)
        self.assertIsNone(intent.skill)
        self.assertEqual(intent.state, CombatState.PATROL)

    def test_on_rope_defers_to_navigation(self):
        """挂在绳子上无法出招，控制权交回巡逻 FSM。"""
        engine, *_ = build_engine()
        obs = CombatObservation(
            wx=0.0, feet_y=0.0, facing=1, mobs=tuple(mobs(40, 80)),
            on_rope=True, rope_x=0.0,
        )
        intent = engine.tick(obs, now=1.0)
        self.assertIsNone(intent.skill)
        self.assertEqual(intent.state, CombatState.PATROL)

    def test_grace_never_targets_dying_only(self):
        """宽限期内只剩 dying 目标：宁可等，也不对着尸体空放。"""
        engine, *_ = build_engine(config=CombatConfig(empty_grace_ms=0))
        engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        dying = [CombatTarget(x=40.0, y=0.0, label="dying", track_id=3)]
        obs = CombatObservation(wx=0.0, feet_y=0.0, facing=1, mobs=tuple(dying))
        intent = engine.tick(obs, now=1.6)  # 已过 cast lock
        self.assertIsNone(intent.skill)
        self.assertEqual(intent.state, CombatState.PATROL)


class TestSkillCooldown(unittest.TestCase):
    def test_aoe_cooldown_falls_back_to_single(self):
        engine, *_ = build_engine()
        engine.skills.aoe = SkillModel(
            name="aoe", key="aoe", reach_x=200.0, behind_x=40.0,
            reach_y_up=120.0, reach_y_down=120.0, aoe=True, max_targets=6,
            cast_lock_ms=300, cooldown_s=2.0,
        )
        first = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(first.skill, "aoe")
        mid = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.5)
        self.assertEqual(mid.skill, "attack", "AoE 冷却中应降级为普攻")
        ready = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=3.1)
        self.assertEqual(ready.skill, "aoe")

    def test_aoe_only_waits_instead_of_downgrading(self):
        engine, *_ = build_engine(config=CombatConfig(mode="aoe_only"))
        engine.skills.aoe = SkillModel(
            name="aoe", key="aoe", reach_x=200.0, behind_x=40.0,
            reach_y_up=120.0, reach_y_down=120.0, aoe=True, max_targets=6,
            cast_lock_ms=300, cooldown_s=2.0,
        )
        engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        mid = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.5)
        self.assertEqual(mid.note, "aoe-cooldown")
        self.assertIsNone(mid.skill)


class TestModeValidation(unittest.TestCase):
    def test_invalid_config_mode_falls_back_to_coexist(self):
        """非法 mode 会让 allows_single/allows_aoe 同时为假，必须退回 coexist。"""
        engine, *_ = build_engine(config=CombatConfig(mode="typo"))
        self.assertEqual(engine.skills.mode, "coexist")
        self.assertTrue(engine.skills.allows_single())
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40, 80)), now=1.0)
        self.assertEqual(intent.skill, "aoe")
        self.assertIn("mode-invalid", engine.as_dict()["mode_note"])

    def test_set_mode_invalid_keeps_combat_alive(self):
        engine, *_ = build_engine()
        engine.set_mode("nonsense")
        self.assertEqual(engine.config.mode, "coexist")
        self.assertEqual(engine.skills.mode, "coexist")
        engine.set_mode("aoe_only")
        self.assertEqual(engine.skills.mode, "aoe_only")
        self.assertTrue(engine.skills.allows_aoe())

    def test_aoe_only_casts_on_single_target(self):
        """aoe_only 没有普攻兜底，门槛必须放宽到 1，否则单怪时站着挨打。"""
        engine, *_ = build_engine(config=CombatConfig(mode="aoe_only"))
        intent = engine.tick(obs_at(0.0, 0.0, mobs(40)), now=1.0)
        self.assertEqual(intent.skill, "aoe")
        self.assertEqual(intent.target_count, 1)


class TestCombatExecuteAndKeySafety(unittest.TestCase):
    """命令下发与键安全：press 必须最终被释放，不得残留方向键。"""

    def test_execute_press_registers_and_releases_after_due(self):
        engine, actions, hid, sender, _ = build_engine()
        intent = engine.tick(obs_at(0.0, 0.0, mobs(0.0)), now=0.0)
        # 直接构造一个带 hold_s 的 press 意图，验证 execute 的记账与到期释放
        from navigation.navigator import NavCommand
        from combat.combat_engine import CombatIntent

        engine.execute(
            CombatIntent(
                CombatState.CAST,
                commands=[NavCommand(action="press", keys=("attack",), hold_s=0.05)],
            ),
            now=1.0,
        )
        self.assertEqual([p for p in sender.flat() if p[0] == "attack" and p[1] == "down"], [("attack", "down")])
        self.assertEqual(engine.release_held(now=1.02), 0, "未到期不得释放")
        self.assertEqual(engine.release_held(now=1.06), 1, "到期应释放一次")
        self.assertIn(("attack", "up"), sender.flat())
        # 幂等：再次调用不再产生 UP
        before = len(sender.flat())
        self.assertEqual(engine.release_held(now=9.0), 0)
        self.assertEqual(len(sender.flat()), before)

    def test_release_held_force_clears_all(self):
        engine, actions, hid, sender, _ = build_engine()
        from navigation.navigator import NavCommand
        from combat.combat_engine import CombatIntent

        engine.execute(
            CombatIntent(
                CombatState.CHASE,
                commands=[
                    NavCommand(action="press", keys=("right",), hold_s=5.0),
                    NavCommand(action="press", keys=("jump",), hold_s=5.0),
                ],
            ),
            now=0.0,
        )
        self.assertEqual(engine.release_held(now=0.1), 0)
        self.assertEqual(engine.release_held(now=0.1, force=True), 2)
        flat = sender.flat()
        self.assertIn(("right", "up"), flat)
        self.assertIn(("jump", "up"), flat)

    def test_execute_release_action_removes_bookkeeping(self):
        engine, actions, hid, sender, _ = build_engine()
        from navigation.navigator import NavCommand
        from combat.combat_engine import CombatIntent

        engine.execute(
            CombatIntent(CombatState.CHASE, commands=[NavCommand(action="press", keys=("left",), hold_s=9.0)]),
            now=0.0,
        )
        engine.execute(
            CombatIntent(CombatState.CHASE, commands=[NavCommand(action="release", keys=("left",))]),
            now=0.1,
        )
        # 已被显式 release 的键不应再出现在到期表里
        self.assertEqual(engine.release_held(now=100.0), 0)
        self.assertEqual(sender.flat().count(("left", "up")), 1)

    def test_tick_and_execute_force_releases_on_pause(self):
        engine, actions, hid, sender, _ = build_engine()
        from navigation.navigator import NavCommand
        from combat.combat_engine import CombatIntent

        engine.execute(
            CombatIntent(CombatState.CHASE, commands=[NavCommand(action="press", keys=("right",), hold_s=9.0)]),
            now=0.0,
        )
        hid.human_paused = True
        intent = engine.tick_and_execute(obs_at(0.0, 0.0, mobs(0.0)), now=0.2)
        self.assertEqual(intent.state, CombatState.PAUSED)
        self.assertIn(("right", "up"), sender.flat(), "暂停必须强制释放残留方向键")
        self.assertEqual(engine.release_held(now=100.0), 0)

    def test_tick_and_execute_keeps_cast_key_until_due(self):
        engine, actions, hid, sender, _ = build_engine()
        # 第一次 tick 应进入 CAST 并下发攻击键
        intent = engine.tick_and_execute(obs_at(0.0, 0.0, mobs(20.0)), now=0.0)
        self.assertTrue(intent.is_cast, intent.note)
        self.assertIn((intent.skill, "down"), sender.flat())
        # 紧接着的同一时刻不应立即松开（hold-attack 语义）
        self.assertNotIn((intent.skill, "up"), sender.flat())
        # 到期后自动补发 UP
        engine.release_held(now=1.0)
        self.assertIn((intent.skill, "up"), sender.flat())


class TestAoeOnlyFallbackNote(unittest.TestCase):
    def test_aoe_only_without_aoe_skill_is_traced(self):
        engine, actions, hid, sender, _ = build_engine(aoe=False)
        engine.set_mode("aoe_only")
        self.assertEqual(engine.skills.mode, "aoe_only")
        self.assertFalse(engine.skills.allows_aoe())
        # 纯 AoE 但无 AoE 技能：必须可观测地降级，而不是静默不出手
        engine2, *_ = build_engine(aoe=False, config=CombatConfig(mode="aoe_only"))
        payload = engine2.as_dict()
        self.assertIn("fallback-single", str(payload.get("mode_note", "")))
        # 降级后仍应能出手（走单体兜底）
        intent = engine2.tick(obs_at(0.0, 0.0, mobs(20.0)), now=0.0)
        self.assertTrue(intent.is_cast, intent.note)
        self.assertEqual(intent.skill, "attack")


class TestBotConfigWiring(unittest.TestCase):
    def test_config_combat_section_builds_usable_engine(self):
        """config/bot_config.json 必须提供 combat/skills 段，否则生产环境永远没 AoE。"""
        import json
        import pathlib

        path = pathlib.Path(__file__).resolve().parent.parent / "config" / "bot_config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("combat", data)
        cfg = CombatConfig.from_dict(data["combat"])
        self.assertIn(cfg.mode, ("coexist", "single_only", "aoe_only"))
        book = SkillBook.from_dict(data["combat"]["skills"])
        self.assertIsNotNone(book.aoe, "配置必须带 AoE 技能，否则 coexist 退化为纯普攻")
        assert book.aoe is not None
        self.assertGreater(book.aoe.reach_x, book.single.reach_x)


if __name__ == "__main__":
    unittest.main()
