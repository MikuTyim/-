"""navigation.physics 单元测试（纯标准库，无实机）。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

from navigation.physics import (
    PhysicsProfile,
    clamp,
    climb_time,
    effective_walk_speed,
    fall_time,
    horizontal_hold_time,
    jump_apex_time,
    jump_flight_time,
    jump_reach_x,
    max_jump_height,
    teleport_distance,
)


class TestPureMath(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(-1, 0, 10), 0)
        self.assertEqual(clamp(99, 0, 10), 10)

    def test_effective_walk_speed_scaling_and_clamp(self):
        self.assertAlmostEqual(effective_walk_speed(125, 100), 125.0)
        self.assertAlmostEqual(effective_walk_speed(125, 200), 250.0)
        self.assertAlmostEqual(effective_walk_speed(125, 50), 62.5)
        # 越界钳制
        self.assertAlmostEqual(effective_walk_speed(125, 250), 250.0)
        self.assertAlmostEqual(effective_walk_speed(125, 10), 62.5)

    def test_max_jump_height(self):
        # v0=555, g=2000 -> 77.00625
        self.assertAlmostEqual(max_jump_height(555, 2000), 555 ** 2 / 4000, places=5)

    def test_jump_apex_time(self):
        self.assertAlmostEqual(jump_apex_time(555, 2000), 0.2775, places=5)

    def test_jump_flight_time_same_height(self):
        # 落回起跳点：2*v0/g
        self.assertAlmostEqual(jump_flight_time(555, 2000, 0), 0.555, places=5)

    def test_jump_flight_time_unreachable_is_inf(self):
        self.assertTrue(math.isinf(jump_flight_time(555, 2000, 1000)))

    def test_jump_flight_time_higher_target_shorter_than_flat(self):
        t_flat = jump_flight_time(555, 2000, 0)
        t_up = jump_flight_time(555, 2000, 30)
        self.assertLess(t_up, t_flat)  # 落到更高处，滞空更短

    def test_jump_reach_x(self):
        reach = jump_reach_x(555, 2000, 0, 125, safety=1.0)
        self.assertAlmostEqual(reach, 125 * 0.555, places=4)
        self.assertEqual(jump_reach_x(555, 2000, 1000, 125), 0.0)

    def test_fall_time_under_speed_limit(self):
        # 小距离：匀加速 sqrt(2d/g)
        self.assertAlmostEqual(fall_time(100, 2000, 670), math.sqrt(200 / 2000), places=5)
        # 大距离受终端速度限制，时间大于无限加速模型
        t_limited = fall_time(10000, 2000, 670)
        self.assertGreater(t_limited, math.sqrt(2 * 10000 / 2000))

    def test_climb_time(self):
        self.assertAlmostEqual(climb_time(120), 1.0)
        self.assertAlmostEqual(climb_time(60, 120), 0.5)

    def test_teleport_distance_euclidean_clamped(self):
        self.assertAlmostEqual(teleport_distance(140, 120), math.hypot(140, 120), places=5)
        # 越界钳制到 40..500
        self.assertAlmostEqual(teleport_distance(9999, 1), math.hypot(500, 40), places=5)

    def test_horizontal_hold_time(self):
        self.assertAlmostEqual(horizontal_hold_time(125, 125), 1.0)
        self.assertAlmostEqual(horizontal_hold_time(0, 125), 0.0)


class TestPhysicsProfile(unittest.TestCase):
    def test_defaults(self):
        p = PhysicsProfile()
        self.assertAlmostEqual(p.gravity, 2000.0)
        self.assertAlmostEqual(p.jump_vy0, -555.0)
        self.assertAlmostEqual(p.max_fall_speed, 670.0)
        self.assertAlmostEqual(p.walk_speed, 125.0)
        self.assertAlmostEqual(p.feet_offset, 56.0)
        self.assertAlmostEqual(p.obs_lag_sec, 0.115)

    def test_clamps_speed_pct_and_teleport(self):
        p = PhysicsProfile(character_speed_pct=250, teleport_dist_x=9999, teleport_dist_y=1)
        self.assertEqual(p.character_speed_pct, 200.0)
        self.assertEqual(p.teleport_dist_x, 500.0)
        self.assertEqual(p.teleport_dist_y, 40.0)

    def test_effective_walk_speed_property(self):
        p = PhysicsProfile(walk_speed=100, character_speed_pct=150)
        self.assertAlmostEqual(p.effective_walk_speed, 150.0)

    def test_eff_wx_lag_compensation(self):
        p = PhysicsProfile(obs_lag_sec=0.1)
        self.assertAlmostEqual(p.eff_wx(100, 200), 120.0)
        self.assertAlmostEqual(p.eff_wx(100, -200), 80.0)

    def test_teleport_distance_method(self):
        p = PhysicsProfile(teleport_dist_x=140, teleport_dist_y=120)
        self.assertAlmostEqual(p.teleport_distance(), math.hypot(140, 120), places=5)

    def test_from_mapping_ignores_unknown(self):
        p = PhysicsProfile.from_mapping({"gravity": 3000, "unknown_key": 123})
        self.assertEqual(p.gravity, 3000)
        self.assertFalse(hasattr(p, "unknown_key"))

    def test_from_json_roundtrip(self):
        p = PhysicsProfile(gravity=2100, walk_speed=130)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "phys.json"
            path.write_text(json.dumps(p.to_dict()), encoding="utf-8")
            loaded = PhysicsProfile.from_json(path)
        self.assertEqual(loaded.gravity, 2100)
        self.assertEqual(loaded.walk_speed, 130)

    def test_from_json_rejects_non_object(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.json"
            path.write_text("[1,2,3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                PhysicsProfile.from_json(path)

    def test_nonphysical_guard(self):
        p = PhysicsProfile(gravity=0, max_fall_speed=0)
        self.assertGreater(p.gravity, 0)
        self.assertGreater(p.max_fall_speed, 0)


if __name__ == "__main__":
    unittest.main()
