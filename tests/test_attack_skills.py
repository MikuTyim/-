"""combat.attack_skills 单元测试（纯标准库，无 cv2/numpy 依赖）。

覆盖 Phase 5-1 的核心不变量：
* ``stand_interval_for`` 必须与 ``horizontal_span`` 严格互逆；
* ``find_best_aoe_stand_x`` 的扫描线在**端点相接**时必须算作重叠；
* 不同高度（垂直覆盖外）的目标不得被同一 AoE 计入；
* 返回的站位必须真的能打到它声称的目标数（禁止几何自洽性漏洞）。
"""
import unittest

from combat.attack_skills import (
    MODE_AOE_ONLY,
    MODE_COEXIST,
    MODE_SINGLE_ONLY,
    AoEPlan,
    CombatTarget,
    SkillBook,
    SkillModel,
    covered_targets,
    choose_aoe_plan,
    find_best_aoe_stand_x,
    hitbox_rect,
)


def aoe_skill(**kw) -> SkillModel:
    base = dict(
        name="aoe_test", key="aoe", reach_x=100.0, behind_x=20.0,
        reach_y_up=60.0, reach_y_down=40.0, cast_lock_ms=400,
        aoe=True, max_targets=6, cooldown_s=0.0,
    )
    base.update(kw)
    return SkillModel(**base)


class TestSkillModel(unittest.TestCase):
    def test_horizontal_span_facing_right(self):
        s = SkillModel(name="s", reach_x=120.0, behind_x=20.0)
        self.assertEqual(s.horizontal_span(100.0, 1), (80.0, 220.0))

    def test_horizontal_span_facing_left_is_mirrored(self):
        s = SkillModel(name="s", reach_x=120.0, behind_x=20.0)
        self.assertEqual(s.horizontal_span(100.0, -1), (-20.0, 120.0))

    def test_facing_zero_treated_as_right(self):
        s = SkillModel(name="s", reach_x=120.0, behind_x=20.0)
        self.assertEqual(s.horizontal_span(100.0, 0), s.horizontal_span(100.0, 1))

    def test_vertical_span_y_is_down_positive(self):
        s = SkillModel(name="s", reach_y_up=60.0, reach_y_down=40.0)
        y_lo, y_hi = s.vertical_span(500.0)
        self.assertAlmostEqual(y_lo, 440.0)
        self.assertAlmostEqual(y_hi, 540.0)

    def test_stand_interval_inverts_horizontal_span(self):
        """核心不变量：区间反解与展开必须互逆（两端都要精确命中）。"""
        for reach, behind in ((120.0, 20.0), (60.0, 45.0), (0.0, 30.0), (200.0, 0.0)):
            s = SkillModel(name="s", reach_x=reach, behind_x=behind)
            for facing in (1, -1):
                for tx in (-333.0, 0.0, 77.5, 1280.0):
                    lo, hi = s.stand_interval_for(tx, facing)
                    # 区间两端点必须刚好覆盖 / 刚好在边界上
                    self.assertTrue(
                        s.covers_point(lo, 0.0, facing, tx, 0.0),
                        f"lo 未覆盖 reach={reach} behind={behind} facing={facing} tx={tx}",
                    )
                    self.assertTrue(
                        s.covers_point(hi, 0.0, facing, tx, 0.0),
                        f"hi 未覆盖 reach={reach} behind={behind} facing={facing} tx={tx}",
                    )

    def test_negative_reach_rejected(self):
        with self.assertRaises(ValueError):
            SkillModel(name="bad", reach_x=-1.0)
        with self.assertRaises(ValueError):
            SkillModel(name="bad", reach_y_up=-1.0)
        with self.assertRaises(ValueError):
            SkillModel(name="bad", cast_lock_ms=-1)

    def test_cast_lock_s(self):
        self.assertAlmostEqual(SkillModel(name="s", cast_lock_ms=320).cast_lock_s, 0.32)
        self.assertAlmostEqual(SkillModel(name="s", cast_lock_ms=0).cast_lock_s, 0.0)

    def test_hitbox_rect_matches_spans(self):
        s = aoe_skill()
        x1, y1, x2, y2 = hitbox_rect(s, 100.0, 500.0, 1)
        self.assertEqual((x1, x2), (80.0, 200.0))
        self.assertEqual((y1, y2), (440.0, 540.0))

    def test_covered_targets_keeps_input_order(self):
        s = SkillModel(name="s", reach_x=100.0, behind_x=100.0,
                       reach_y_up=100.0, reach_y_down=100.0)
        ts = [CombatTarget(x=50, y=0, track_id=1),
              CombatTarget(x=0, y=0, track_id=2),
              CombatTarget(x=-50, y=0, track_id=3),
              CombatTarget(x=9999, y=0, track_id=4)]
        got = covered_targets(s, 0.0, 0.0, 1, ts)
        self.assertEqual([t.track_id for t in got], [1, 2, 3])


class TestFindBestAoeStandX(unittest.TestCase):
    def test_returns_none_outside_vertical_band(self):
        s = aoe_skill()
        far = [CombatTarget(x=0, y=999.0)]
        self.assertIsNone(
            find_best_aoe_stand_x(s, 0.0, far, facing=1, x_lo=-500, x_hi=500)
        )

    def test_returns_none_below_min_targets(self):
        s = aoe_skill()
        ts = [CombatTarget(x=0, y=0), CombatTarget(x=5000, y=0)]
        self.assertIsNone(
            find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-500, x_hi=500, min_targets=2)
        )

    def test_plan_count_matches_recomputed_coverage(self):
        """返回的 target_count 必须等于用 stand_x 复算的覆盖数（防几何漂移）。"""
        s = aoe_skill()
        ts = [CombatTarget(x=x, y=0, track_id=i) for i, x in enumerate((-40, 0, 40, 900))]
        plan = find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-300, x_hi=300)
        self.assertIsNotNone(plan)
        assert plan is not None
        recomputed = covered_targets(s, plan.stand_x, 0.0, 1, ts)
        self.assertEqual(plan.target_count, len(recomputed))
        self.assertEqual(len(recomputed), 3)

    def test_endpoints_touching_count_as_overlap(self):
        """两个目标的可打区间仅在端点相接时，扫描线必须算作重叠。

        面朝右、reach=100、behind=0：target x=0 → 站位 [-100,0]；
        target x=100 → 站位 [0,100]。二者只在 0 相接。
        """
        s = aoe_skill(reach_x=100.0, behind_x=0.0,
                      reach_y_up=100.0, reach_y_down=100.0, max_targets=6)
        ts = [CombatTarget(x=0.0, y=0.0, track_id=1),
              CombatTarget(x=100.0, y=0.0, track_id=2)]
        plan = find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-200, x_hi=200,
                                     min_targets=2)
        self.assertIsNotNone(plan, "端点相接被误判为不重叠")
        assert plan is not None
        self.assertAlmostEqual(plan.stand_x, 0.0, places=6)
        self.assertEqual(plan.target_count, 2)

    def test_prefer_x_chosen_when_it_already_covers(self):
        s = aoe_skill(reach_x=200.0, behind_x=200.0,
                      reach_y_up=100.0, reach_y_down=100.0)
        ts = [CombatTarget(x=0.0, y=0.0), CombatTarget(x=50.0, y=0.0)]
        plan = find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-1000, x_hi=1000,
                                     prefer_x=25.0)
        assert plan is not None
        self.assertAlmostEqual(plan.stand_x, 25.0)

    def test_stand_x_clamped_into_bounds(self):
        s = aoe_skill(reach_x=50.0, behind_x=0.0,
                      reach_y_up=100.0, reach_y_down=100.0)
        ts = [CombatTarget(x=0.0, y=0.0)]
        plan = find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-30.0, x_hi=40.0,
                                     prefer_x=-500.0)
        assert plan is not None
        self.assertGreaterEqual(plan.stand_x, -30.0)
        self.assertLessEqual(plan.stand_x, 40.0)
        # 夹紧后仍要能打到目标，否则应返回 None 而不是给不可行站位
        self.assertIn(0.0, [t.x for t in covered_targets(s, plan.stand_x, 0.0, 1, ts)])

    def test_max_targets_is_respected(self):
        s = aoe_skill(reach_x=300.0, behind_x=300.0,
                      reach_y_up=100.0, reach_y_down=100.0, max_targets=2)
        ts = [CombatTarget(x=x, y=0.0, track_id=i)
              for i, x in enumerate((0, 10, 20, 30, 40))]
        plan = find_best_aoe_stand_x(s, 0.0, ts, facing=1, x_lo=-500, x_hi=500)
        assert plan is not None
        self.assertLessEqual(plan.target_count, 2)
        self.assertLessEqual(len(plan.target_ids), 2)

    def test_empty_targets_returns_none(self):
        self.assertIsNone(
            find_best_aoe_stand_x(aoe_skill(), 0.0, [], facing=1, x_lo=-100, x_hi=100)
        )


class TestSkillBook(unittest.TestCase):
    def test_modes_gate_availability(self):
        single = SkillModel(name="basic")
        aoe = aoe_skill()

        book = SkillBook(single=single, aoe=aoe, mode=MODE_COEXIST)
        self.assertTrue(book.allows_single())
        self.assertTrue(book.allows_aoe())

        book = SkillBook(single=single, aoe=aoe, mode=MODE_SINGLE_ONLY)
        self.assertTrue(book.allows_single())
        self.assertFalse(book.allows_aoe())

        book = SkillBook(single=single, aoe=aoe, mode=MODE_AOE_ONLY)
        self.assertFalse(book.allows_single())
        self.assertTrue(book.allows_aoe())

    def test_aoe_only_without_aoe_falls_back(self):
        book = SkillBook(single=SkillModel(name="basic"), aoe=None, mode=MODE_AOE_ONLY)
        self.assertFalse(book.allows_aoe())
        self.assertEqual(book.primary().name, "basic")

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            SkillBook(mode="nonsense")

    def test_roundtrip_dict(self):
        book = SkillBook(
            single=SkillModel(name="basic", reach_x=130.0, cast_lock_ms=280),
            aoe=aoe_skill(name="aoe_x", max_targets=8),
            mode=MODE_COEXIST,
        )
        again = SkillBook.from_dict(book.as_dict())
        self.assertEqual(again.mode, book.mode)
        self.assertEqual(again.single.name, "basic")
        self.assertAlmostEqual(again.single.reach_x, 130.0)
        assert again.aoe is not None
        self.assertEqual(again.aoe.name, "aoe_x")
        self.assertEqual(again.aoe.max_targets, 8)
        self.assertTrue(again.aoe.aoe)

    def test_from_dict_tolerates_missing_nested(self):
        book = SkillBook.from_dict({})
        self.assertEqual(book.mode, MODE_COEXIST)
        self.assertIsNone(book.aoe)
        self.assertTrue(book.single.name)
        self.assertEqual(book.single.key, "attack")

    def test_aoe_plan_width_property(self):
        plan = AoEPlan(stand_x=0.0, target_count=2, x_lo=-10.0, x_hi=15.0)
        self.assertAlmostEqual(plan.width, 25.0)
        self.assertAlmostEqual(AoEPlan(stand_x=0, target_count=1, x_lo=5, x_hi=5).width, 0.0)

    def test_plan_facing_defaults_to_right(self):
        """向后兼容：老代码按位置参数构造 AoEPlan 时朝向缺省为 +1。"""
        self.assertEqual(AoEPlan(stand_x=0.0, target_count=1).facing, 1)

    def test_from_dict_invalid_mode_degrades(self):
        """JSON 里 mode 拼错不能让装配直接抛错（引擎会静默停摆）。"""
        book = SkillBook.from_dict({"mode": "coexistt", "single": {"name": "b"}})
        self.assertEqual(book.mode, MODE_COEXIST)


class TestChooseAoePlan(unittest.TestCase):
    def test_left_cluster_faces_left_without_extra_walking(self):
        """整窝怪在左侧时，应原地朝左打，而不是绕到左边再朝右打。"""
        s = aoe_skill(reach_x=180.0, behind_x=40.0,
                      reach_y_up=120.0, reach_y_down=120.0)
        ts = [CombatTarget(x=-100, y=0, track_id=1),
              CombatTarget(x=-60, y=0, track_id=2)]
        plan = choose_aoe_plan(s, 0.0, ts, current_x=0.0, facing_now=1,
                               x_lo=-320, x_hi=320, min_targets=2)
        assert plan is not None
        self.assertEqual(plan.facing, -1)
        self.assertAlmostEqual(plan.stand_x, 0.0, places=6)
        self.assertEqual(plan.target_count, 2)

    def test_tie_prefers_current_facing(self):
        """命中数与走位相同时，优先维持当前朝向（省一次转身）。"""
        s = aoe_skill(reach_x=200.0, behind_x=200.0,
                      reach_y_up=100.0, reach_y_down=100.0)
        ts = [CombatTarget(x=0.0, y=0.0)]
        right = choose_aoe_plan(s, 0.0, ts, current_x=0.0, facing_now=1,
                                x_lo=-300, x_hi=300)
        left = choose_aoe_plan(s, 0.0, ts, current_x=0.0, facing_now=-1,
                               x_lo=-300, x_hi=300)
        assert right is not None and left is not None
        self.assertEqual(right.facing, 1)
        self.assertEqual(left.facing, -1)

    def test_returns_none_when_both_facings_fail(self):
        s = aoe_skill(reach_x=50.0, behind_x=10.0,
                      reach_y_up=20.0, reach_y_down=20.0)
        ts = [CombatTarget(x=0, y=0), CombatTarget(x=0, y=999)]
        self.assertIsNone(
            choose_aoe_plan(s, 0.0, ts, current_x=0.0, x_lo=-40, x_hi=40, min_targets=2)
        )

    def test_min_targets_respected_across_facings(self):
        s = aoe_skill(reach_x=120.0, behind_x=0.0,
                      reach_y_up=100.0, reach_y_down=100.0)
        ts = [CombatTarget(x=-400, y=0)]
        self.assertIsNone(
            choose_aoe_plan(s, 0.0, ts, current_x=0.0, x_lo=-600, x_hi=600, min_targets=2)
        )


if __name__ == "__main__":
    unittest.main()
