"""tests/test_facing_detector.py
=====================================================================
Phase 4-2 朝向估计单元测试：多信号融合、矛盾降权、迟滞防抖、
失效退化与状态复位。零实机依赖。
"""

from __future__ import annotations

import unittest

from vision.facing_detector import (
    Facing,
    FacingConfig,
    FacingDetector,
    fuse_signals,
    pose_to_facing,
)


class TestPoseMapping(unittest.TestCase):
    def test_pose_l_r(self):
        self.assertEqual(pose_to_facing("player_L"), (Facing.LEFT, 1.0))
        self.assertEqual(pose_to_facing("player_R"), (Facing.RIGHT, 1.0))

    def test_pose_center_and_none_are_neutral(self):
        self.assertEqual(pose_to_facing("player_C"), (Facing.UNKNOWN, 0.0))
        self.assertEqual(pose_to_facing(None), (Facing.UNKNOWN, 0.0))
        self.assertEqual(pose_to_facing("mob"), (Facing.UNKNOWN, 0.0))

    def test_sign(self):
        self.assertEqual(Facing.LEFT.sign, -1)
        self.assertEqual(Facing.RIGHT.sign, 1)
        self.assertEqual(Facing.UNKNOWN.sign, 0)


class TestFuseSignals(unittest.TestCase):
    def test_pose_only_full_confidence(self):
        facing, conf, source = fuse_signals("player_L", None, None, 0.0)
        self.assertIs(facing, Facing.LEFT)
        self.assertAlmostEqual(conf, 1.0)
        self.assertEqual(source, "pose")

    def test_template_margin_decides(self):
        facing, conf, source = fuse_signals(None, 0.80, 0.40, 0.0)
        self.assertIs(facing, Facing.LEFT)
        self.assertAlmostEqual(conf, 1.0)
        self.assertEqual(source, "template")

    def test_template_margin_too_small_no_vote(self):
        facing, conf, source = fuse_signals(None, 0.51, 0.45, 0.0)
        self.assertIs(facing, Facing.UNKNOWN)
        self.assertEqual(conf, 0.0)
        self.assertEqual(source, "none")

    def test_motion_deadband(self):
        facing, _conf, _src = fuse_signals(None, None, None, 3.0)
        self.assertIs(facing, Facing.UNKNOWN)
        facing2, conf2, source2 = fuse_signals(None, None, None, -80.0)
        self.assertIs(facing2, Facing.LEFT)
        self.assertAlmostEqual(conf2, 1.0)
        self.assertEqual(source2, "motion")

    def test_conflict_reduces_confidence(self):
        facing, conf, source = fuse_signals("player_L", 0.20, 0.90, 0.0)
        self.assertIs(facing, Facing.LEFT)  # 姿态权重 0.55 > 模板 0.35
        self.assertLess(conf, 0.5)
        self.assertEqual(source, "pose+template")

    def test_exact_tie_returns_unknown(self):
        cfg = FacingConfig(pose_weight=0.5, template_weight=0.5)
        facing, conf, source = fuse_signals("player_L", 0.10, 0.90, 0.0, cfg)
        self.assertIs(facing, Facing.UNKNOWN)
        self.assertEqual(conf, 0.0)
        self.assertIn("tie", source)

    def test_no_signals(self):
        self.assertEqual(fuse_signals(None, None, None, 0.0), (Facing.UNKNOWN, 0.0, "none"))


class TestFacingDetector(unittest.TestCase):
    def test_initial_acquisition_from_unknown(self):
        detector = FacingDetector()
        estimate = detector.update(0.0, pose_class="player_L")
        self.assertIs(estimate.facing, Facing.LEFT)
        self.assertTrue(estimate.switched)
        self.assertIs(detector.facing, Facing.LEFT)

    def test_low_confidence_does_not_switch(self):
        detector = FacingDetector(FacingConfig(min_switch_confidence=0.9), initial=Facing.RIGHT)
        estimate = detector.update(0.0, template_left=0.6, template_right=0.45)
        self.assertIs(estimate.facing, Facing.RIGHT)
        self.assertFalse(estimate.switched)
        self.assertEqual(detector.switches, 0)

    def test_switch_requires_dwell(self):
        detector = FacingDetector(FacingConfig(switch_dwell_s=0.2), initial=Facing.RIGHT)
        first = detector.update(0.0, pose_class="player_L")
        self.assertIs(first.facing, Facing.RIGHT)
        early = detector.update(0.1, pose_class="player_L")
        self.assertIs(early.facing, Facing.RIGHT)
        late = detector.update(0.21, pose_class="player_L")
        self.assertIs(late.facing, Facing.LEFT)
        self.assertTrue(late.switched)
        self.assertEqual(detector.switches, 1)

    def test_candidate_reset_when_signal_flips_back(self):
        detector = FacingDetector(FacingConfig(switch_dwell_s=0.2), initial=Facing.RIGHT)
        detector.update(0.0, pose_class="player_L")   # 候选 LEFT
        detector.update(0.1, pose_class="player_R")   # 回到当前朝向，候选清空
        result = detector.update(0.25, pose_class="player_L")
        self.assertIs(result.facing, Facing.RIGHT)
        self.assertFalse(result.switched)

    def test_unknown_after_timeout(self):
        detector = FacingDetector(FacingConfig(unknown_timeout_s=0.5), initial=Facing.LEFT)
        detector.update(0.0)  # 建立先验基线
        estimate = detector.update(0.6)
        self.assertIs(estimate.facing, Facing.UNKNOWN)
        self.assertEqual(estimate.source, "timeout")
        self.assertTrue(estimate.switched)

    def test_no_timeout_before_deadline(self):
        detector = FacingDetector(FacingConfig(unknown_timeout_s=0.5), initial=Facing.LEFT)
        detector.update(0.0)
        estimate = detector.update(0.3)
        self.assertIs(estimate.facing, Facing.LEFT)

    def test_no_evidence_keeps_prior_then_expires(self):
        detector = FacingDetector(FacingConfig(unknown_timeout_s=0.5))
        detector.update(0.0, pose_class="player_L")
        # 无姿态/模板/速度证据：沿用当前朝向
        kept = detector.update(0.1)
        self.assertIs(kept.facing, Facing.LEFT)
        self.assertEqual(kept.confidence, 0.0)
        # 超过失效窗口后退化
        expired = detector.update(0.8)
        self.assertIs(expired.facing, Facing.UNKNOWN)

    def test_observe_pose_helper(self):
        detector = FacingDetector()
        estimate = detector.observe_pose(0.0, "player_R", vx=-1.0)
        self.assertIs(estimate.facing, Facing.RIGHT)

    def test_reset_clears_state(self):
        detector = FacingDetector()
        detector.update(0.0, pose_class="player_L")
        detector.reset()
        self.assertIs(detector.facing, Facing.UNKNOWN)
        self.assertEqual(detector.confidence, 0.0)

    def test_as_dict_payload(self):
        detector = FacingDetector()
        detector.update(0.123456, pose_class="player_R")
        payload = detector.as_dict()
        self.assertEqual(payload["facing"], "right")
        # 首次获取（UNKNOWN -> RIGHT）不计为“翻转”
        self.assertEqual(payload["switches"], 0)
        self.assertIsInstance(payload["confidence"], float)

    def test_estimate_as_dict(self):
        detector = FacingDetector()
        payload = detector.update(0.0, pose_class="player_L").as_dict()
        self.assertEqual(payload["facing"], "left")
        self.assertTrue(payload["switched"])


if __name__ == "__main__":
    unittest.main()
