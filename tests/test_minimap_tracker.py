"""tests/test_minimap_tracker.py — 60Hz 定位追踪单元测试（纯 Python，无 numpy/cv2）。"""
import unittest

from map_data.minimap_tracker import (
    DotEvidence,
    Kalman1D,
    MinimapObservation,
    MinimapTracker,
    RopeAnchor,
    ScrollConsensus,
    alpha_mask_penalty,
    half_up_scale,
    native_to_world,
    reject_false_yellow_dot,
    scaled_canvas_size,
    world_inversion,
)


class HalfUpScaleTests(unittest.TestCase):
    def test_half_up_boundaries(self):
        self.assertEqual(half_up_scale(4.5), 5)
        self.assertEqual(half_up_scale(3.5), 4)
        self.assertEqual(half_up_scale(0.5), 1)
        self.assertEqual(half_up_scale(2.49), 2)

    def test_differs_from_bankers_rounding(self):
        # 内建 round 是银行家舍入，会把 4.5 归到 4；半进位必须给 5。
        self.assertEqual(round(4.5), 4)
        self.assertEqual(half_up_scale(4.5), 5)

    def test_dpi_15x_n_mod4_eq3(self):
        # 蓝图重点：n % 4 == 3 画布在 1.5x DPI 下的 1px 偏移。
        # 203 = 4*50+3；203*1.5 = 304.5 -> 305（round 会给 304）。
        self.assertEqual(half_up_scale(203 * 1.5), 305)
        self.assertEqual(half_up_scale(51 * 1.5), 77)   # 51*1.5=76.5 -> 77
        self.assertEqual(half_up_scale(103 * 1.5), 155)  # 154.5 -> 155

    def test_scaled_canvas_size(self):
        self.assertEqual(scaled_canvas_size(203, 151, 1.5), (305, 227))
        self.assertEqual(scaled_canvas_size(100, 100, 1.0), (100, 100))


class WorldInversionTests(unittest.TestCase):
    def test_mag_zero(self):
        wx, wy = native_to_world(10, 20, 0, 0, 0)
        self.assertEqual(wx, 10.5)  # +0.5 native centering
        self.assertEqual(wy, 20.0)

    def test_mag_two(self):
        wx, wy = native_to_world(10, 20, 400, 300, 2)
        self.assertEqual(wx, (10 + 0.5) * 4 - 400)
        self.assertEqual(wy, 20 * 4 - 300)

    def test_feet_offset_y_only(self):
        wx1, wy1 = native_to_world(10, 20, 0, 0, 2)
        wx2, wy2 = native_to_world(10, 20, 0, 0, 2, feet_offset=56)
        self.assertEqual(wx1, wx2)  # X 不受 feet_offset 影响
        self.assertEqual(wy2 - wy1, 56)

    def test_world_inversion_with_canvas_scale(self):
        wx, wy = world_inversion((30, 40), 400, 300, 2, canvas_scale=1.5)
        dx, dy = 30 / 1.5, 40 / 1.5
        self.assertAlmostEqual(wx, (dx + 0.5) * 4 - 400)
        self.assertAlmostEqual(wy, dy * 4 - 300)

    def test_invalid_canvas_scale(self):
        with self.assertRaises(ValueError):
            world_inversion((1, 1), 0, 0, 1, canvas_scale=0)


class DotFilterTests(unittest.TestCase):
    def test_accept_compact_player_dot(self):
        dot = DotEvidence(area=12, bbox_width=4, bbox_height=4,
                          color_delta=45, fill_ratio=0.75, center=(50, 60))
        self.assertFalse(reject_false_yellow_dot(dot))

    def test_reject_large_sandstone_tile(self):
        tile = DotEvidence(area=400, bbox_width=40, bbox_height=10,
                           color_delta=12, fill_ratio=0.9)
        self.assertTrue(reject_false_yellow_dot(tile))

    def test_reject_npc_bulb_low_color_delta(self):
        bulb = DotEvidence(area=100, bbox_width=10, bbox_height=10,
                           color_delta=10, fill_ratio=0.9)
        self.assertTrue(reject_false_yellow_dot(bulb))

    def test_reject_extreme_aspect(self):
        line = DotEvidence(area=30, bbox_width=30, bbox_height=2,
                           color_delta=50, fill_ratio=0.5)
        self.assertTrue(reject_false_yellow_dot(line))

    def test_reject_tiny_noise(self):
        noise = DotEvidence(area=1, bbox_width=1, bbox_height=1,
                            color_delta=60, fill_ratio=1.0)
        self.assertTrue(reject_false_yellow_dot(noise))


class AlphaMaskTests(unittest.TestCase):
    def test_border_penalty(self):
        mask = [[1] * 5 for _ in range(5)]
        keep = alpha_mask_penalty(mask, border_width=1)
        self.assertFalse(keep[0][2])  # 上边框
        self.assertFalse(keep[2][0])  # 左边框
        self.assertTrue(keep[2][2])   # 核心保留

    def test_empty_mask(self):
        self.assertEqual(alpha_mask_penalty([]), [])


class ScrollConsensusTests(unittest.TestCase):
    def test_three_frame_consensus(self):
        sc = ScrollConsensus(window=3)
        self.assertIsNone(sc.update((5, 5)))
        self.assertIsNone(sc.update((5, 5)))
        self.assertEqual(sc.update((5, 5)), (5.0, 5.0))

    def test_tolerance(self):
        sc = ScrollConsensus(window=3, tol_px=2)
        sc.update((5, 5))
        sc.update((6, 5))
        self.assertEqual(sc.update((5, 6)), (5.0, 5.0))

    def test_jump_resets(self):
        sc = ScrollConsensus(window=3)
        sc.update((5, 5))
        sc.update((5, 5))
        self.assertIsNone(sc.update((50, 50)))  # 跳变清空
        self.assertIsNone(sc.update((50, 50)))  # 需重新累积

    def test_none_resets(self):
        sc = ScrollConsensus(window=3)
        sc.update((5, 5))
        sc.update(None)
        self.assertIsNone(sc.update((5, 5)))


class Kalman1DTests(unittest.TestCase):
    def test_init_and_first_measurement(self):
        k = Kalman1D(measurement_step=15)
        x = k.correct(100.0, timestamp=0.0)
        self.assertEqual(x, 100.0)
        self.assertEqual(k.x, 100.0)

    def test_same_quantized_cell_no_pull(self):
        k = Kalman1D(measurement_step=15)
        k.set_direction(0, timestamp=0.0)
        k.correct(100.0, timestamp=0.0)
        x = k.correct(100.0, timestamp=0.01)
        self.assertAlmostEqual(x, 100.0, places=6)

    def test_large_jump_reanchors(self):
        k = Kalman1D(measurement_step=15)
        k.correct(100.0, timestamp=0.0)
        x = k.correct(500.0, timestamp=0.01)
        self.assertEqual(x, 500.0)
        self.assertEqual(k.vx, 0.0)

    def test_direction_accelerates(self):
        k = Kalman1D(base_speed_px_s=125, speed_percent=100, measurement_step=15)
        k.correct(0.0, timestamp=0.0)
        k.set_direction(1, timestamp=0.0)
        # 多个预测步后应有正向速度
        for i in range(1, 11):
            k.predict(timestamp=i * 0.01)
        self.assertGreater(k.vx, 0)

    def test_apply_tap_impulse(self):
        k = Kalman1D(base_speed_px_s=125, speed_percent=100)
        k.correct(0.0, timestamp=0.0)
        before = k.vx
        k.apply_tap_impulse(1.0)
        self.assertGreater(k.vx, before)

    def test_vmax_clamp(self):
        k = Kalman1D(base_speed_px_s=125, speed_percent=100)
        for _ in range(100):
            k.apply_tap_impulse(1.0)
        self.assertLessEqual(k.vx, k.v_max)

    def test_reset(self):
        k = Kalman1D()
        k.correct(100.0, timestamp=0.0)
        k.reset()
        self.assertIsNone(k.x)
        self.assertEqual(k.vx, 0.0)


class RopeAnchorTests(unittest.TestCase):
    def test_stable_ladder_id_anchors(self):
        r = RopeAnchor(ladder_id=7, rope_x=123.0, raw_wx=140.0)
        self.assertTrue(r.should_anchor())
        self.assertEqual(r.anchored_x(), 123.0)

    def test_climb_no_dir_near_rope(self):
        r = RopeAnchor(exec_climb=True, dir_cmd=0, rope_x=100.0, raw_wx=108.0, step_x=15.0)
        self.assertTrue(r.should_anchor())

    def test_climb_with_dir_no_anchor(self):
        r = RopeAnchor(exec_climb=True, dir_cmd=1, rope_x=100.0, raw_wx=108.0, step_x=15.0)
        self.assertFalse(r.should_anchor())

    def test_ground_walk_far_no_anchor(self):
        r = RopeAnchor(exec_climb=False, dir_cmd=1, rope_x=100.0, raw_wx=300.0, step_x=15.0)
        self.assertFalse(r.should_anchor())

    def test_no_rope(self):
        r = RopeAnchor(ladder_id=7, rope_x=None, raw_wx=100.0)
        self.assertFalse(r.should_anchor())
        self.assertIsNone(r.anchored_x())


class MinimapTrackerTests(unittest.TestCase):
    def _good_dot(self, frame, bg):
        return DotEvidence(area=10, bbox_width=3, bbox_height=3,
                           color_delta=50, fill_ratio=1.0, center=(30, 40))

    def _match(self, canvas, crop, mask):
        return (0.95, (0.0, 0.0))

    def test_end_to_end(self):
        t = MinimapTracker(center_x=400, center_y=300, magnification=2,
                           feet_offset=56, match_fn=self._match,
                           dot_filter_fn=self._good_dot,
                           canvas=object(), background=object())
        obs = t.update(object(), dir_cmd=0, timestamp=0.0)
        self.assertTrue(obs.detected)
        self.assertEqual(obs.world_x, (30 + 0.5) * 4 - 400)
        self.assertEqual(obs.world_y, 40 * 4 - 300 + 56)
        self.assertIsNotNone(obs.filtered_x)

    def test_rejected_keeps_last(self):
        t = MinimapTracker(center_x=400, center_y=300, magnification=2,
                           match_fn=self._match, dot_filter_fn=self._good_dot,
                           canvas=object(), background=object())
        t.update(object(), dir_cmd=0, timestamp=0.0)
        # 换成误检候选
        t.dot_filter_fn = lambda f, b: DotEvidence(
            area=500, bbox_width=50, bbox_height=10, color_delta=5, fill_ratio=0.9
        )
        obs = t.update(object(), dir_cmd=0, timestamp=0.1)
        self.assertTrue(obs.rejected)
        self.assertFalse(obs.detected)

    def test_no_dot_returns_last(self):
        t = MinimapTracker(dot_filter_fn=lambda f, b: None, background=object())
        obs = t.update(object())
        self.assertFalse(obs.detected)

    def test_rope_anchor_applied(self):
        t = MinimapTracker(center_x=0, center_y=0, magnification=2,
                           match_fn=self._match, dot_filter_fn=self._good_dot,
                           canvas=object(), background=object())
        obs = t.update(object(), dir_cmd=0, ladder_id=5, rope_x=123.0, timestamp=0.0)
        self.assertTrue(obs.anchored)
        self.assertEqual(obs.filtered_x, 123.0)

    def test_reset(self):
        t = MinimapTracker(match_fn=self._match, dot_filter_fn=self._good_dot,
                           canvas=object(), background=object())
        t.update(object(), timestamp=0.0)
        t.reset()
        self.assertFalse(t.last.detected)
        self.assertIsNone(t.kalman.x)

    def test_world_scale_property(self):
        t = MinimapTracker(magnification=3)
        self.assertEqual(t.world_scale, 8.0)


if __name__ == "__main__":
    unittest.main()
