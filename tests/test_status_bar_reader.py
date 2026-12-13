"""tests/test_status_bar_reader.py
=====================================================================
Phase 4-3 状态条单元测试：HSV 色域测量、ROI 校验、10 Hz 节流、
OCR 标定/异常值拒绝与 EXP 速率统计。零实机 / 零 cv2 依赖。
"""

from __future__ import annotations

import unittest

from vision.status_bar_reader import (
    DEFAULT_RANGES,
    ExpRateTracker,
    OcrCalibration,
    StatusBarConfig,
    StatusBarReader,
    StatusRoi,
    band_rect,
    bar_fill_ratio,
    hsv_in_ranges,
    parse_int_lenient,
    parse_pair,
)


class _FakeFrame:
    __slots__ = ("shape",)

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.shape = (int(height), int(width), 3)


RED = (5.0, 200.0, 200.0)
BLUE = (115.0, 180.0, 180.0)
GOLD = (30.0, 200.0, 220.0)
BLACK = (0.0, 0.0, 0.0)


class TestParsing(unittest.TestCase):
    def test_parse_int_lenient_variants(self):
        self.assertEqual(parse_int_lenient("1,234,567"), 1234567)
        self.assertEqual(parse_int_lenient("１２３"), 123)
        self.assertEqual(parse_int_lenient(" 42 "), 42)
        self.assertEqual(parse_int_lenient("0"), 0)

    def test_parse_int_lenient_rejects(self):
        self.assertIsNone(parse_int_lenient("12a"))
        self.assertIsNone(parse_int_lenient("-5"))
        self.assertIsNone(parse_int_lenient(""))
        self.assertIsNone(parse_int_lenient(None))
        self.assertIsNone(parse_int_lenient("1234567890"))

    def test_parse_pair(self):
        self.assertEqual(parse_pair("1234/5678"), (1234, 5678))
        self.assertEqual(parse_pair("1,200/3,000"), (1200, 3000))
        self.assertEqual(parse_pair("123"), (123, None))
        self.assertEqual(parse_pair(None), (None, None))
        self.assertEqual(parse_pair("bad/5678"), (None, 5678))


class TestHsvMeasurement(unittest.TestCase):
    def test_hp_red_two_ranges(self):
        self.assertTrue(hsv_in_ranges((5, 200, 200), DEFAULT_RANGES.hp))
        self.assertTrue(hsv_in_ranges((172, 200, 200), DEFAULT_RANGES.hp))
        self.assertFalse(hsv_in_ranges((115, 200, 200), DEFAULT_RANGES.hp))

    def test_mp_and_exp(self):
        self.assertTrue(hsv_in_ranges((115, 180, 180), DEFAULT_RANGES.mp))
        self.assertFalse(hsv_in_ranges((5, 180, 180), DEFAULT_RANGES.mp))
        self.assertTrue(hsv_in_ranges((30, 200, 220), DEFAULT_RANGES.exp))

    def test_dark_pixels_excluded_by_v(self):
        self.assertFalse(hsv_in_ranges((5, 200, 20), DEFAULT_RANGES.hp))

    def test_bar_fill_ratio(self):
        row = [RED] * 10 + [BLACK] * 10
        self.assertAlmostEqual(bar_fill_ratio(row, DEFAULT_RANGES.hp), 0.5)

    def test_bar_fill_ratio_empty_and_invalid(self):
        self.assertEqual(bar_fill_ratio([], DEFAULT_RANGES.hp), 0.0)
        self.assertEqual(bar_fill_ratio([(0,), (1, 2)], DEFAULT_RANGES.hp), 0.0)

    def test_ranges_for_unknown_bar(self):
        with self.assertRaises(ValueError):
            DEFAULT_RANGES.ranges_for("stamina")


class TestStatusRoi(unittest.TestCase):
    def test_valid_rect(self):
        rect = StatusRoi(0.1, 0.8, 0.3, 0.1).pixel_rect(1920, 1080)
        self.assertEqual(rect, (192, 864, 576, 108))

    def test_overflow_rejected(self):
        self.assertIsNone(StatusRoi(0.9, 0.9, 0.5, 0.5).pixel_rect(1920, 1080))

    def test_non_finite_rejected(self):
        self.assertIsNone(StatusRoi(float("nan"), 0.8, 0.3, 0.1).pixel_rect(1920, 1080))
        self.assertIsNone(StatusRoi(0.1, float("inf"), 0.3, 0.1).pixel_rect(1920, 1080))

    def test_too_small_rejected(self):
        self.assertIsNone(StatusRoi(0.1, 0.8, 0.0001, 0.0001).pixel_rect(1920, 1080))

    def test_zero_frame_rejected(self):
        self.assertIsNone(StatusRoi(0.1, 0.8, 0.3, 0.1).pixel_rect(0, 0))

    def test_from_dict_and_clamp(self):
        roi = StatusRoi.from_dict({"nx": 0.2, "ny": 0.7, "nw": 0.4, "nh": 0.2})
        self.assertEqual((roi.nx, roi.ny, roi.nw, roi.nh), (0.2, 0.7, 0.4, 0.2))
        clamped = StatusRoi(0.9, 0.9, 0.9, 0.9).clamped()
        self.assertLessEqual(clamped.nx + clamped.nw, 1.0 + 1e-9)

    def test_band_rect(self):
        hp_band = band_rect((100, 800, 300, 100), (0.0, 0.34))
        self.assertEqual(hp_band, (100, 800, 300, 34))
        mp_band = band_rect((100, 800, 300, 100), (0.34, 0.67))
        self.assertEqual(mp_band, (100, 834, 300, 33))

    def test_band_rect_inverted_clamped(self):
        band = band_rect((0, 0, 100, 100), (0.5, 0.2))
        self.assertGreater(band[3], 0)


class TestStatusBarConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = StatusBarConfig()
        self.assertEqual(cfg.read_hz, 10.0)
        self.assertEqual(cfg.hp_band, (0.0, 0.34))
        self.assertEqual(cfg.samples_per_bar, 24)

    def test_from_dict(self):
        cfg = StatusBarConfig.from_dict(
            {
                "roi": {"nx": 0.05, "ny": 0.9, "nw": 0.2, "nh": 0.08},
                "read_hz": 12.0,
                "samples_per_bar": 16,
                "hp_band": [0.0, 0.4],
                "ranges": {"hp": [[[0, 100, 100], [10, 255, 255]]]},
            }
        )
        self.assertAlmostEqual(cfg.roi.ny, 0.9)
        self.assertEqual(cfg.read_hz, 12.0)
        self.assertEqual(cfg.samples_per_bar, 16)
        self.assertEqual(cfg.hp_band, (0.0, 0.4))
        self.assertEqual(len(cfg.ranges.hp), 1)
        self.assertTrue(hsv_in_ranges((5, 150, 150), cfg.ranges.hp))

    def test_from_dict_empty(self):
        self.assertEqual(StatusBarConfig.from_dict(None).read_hz, 10.0)

    def test_workspace_config_section(self):
        import json
        import pathlib

        path = pathlib.Path(__file__).resolve().parent.parent / "config" / "bot_config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = StatusBarConfig.from_dict(data["status_bar"])
        self.assertAlmostEqual(cfg.read_hz, 10.0)
        self.assertAlmostEqual(cfg.roi.ny, 0.83)
        self.assertEqual(cfg.samples_per_bar, 24)
        self.assertAlmostEqual(cfg.exp_window_s, 600.0)


ROI = StatusRoi(0.1, 0.8, 0.3, 0.1)
ROI_RECT = ROI.pixel_rect(1920, 1080)
HP_RECT = band_rect(ROI_RECT, (0.0, 0.34))
MP_RECT = band_rect(ROI_RECT, (0.34, 0.67))
EXP_RECT = band_rect(ROI_RECT, (0.67, 1.0))


def band_reader(frame, rect):
    """按条带矩形返回对应颜色行：HP 半红、MP 全蓝、EXP 四分之一金。"""
    if rect == HP_RECT:
        return [RED] * 12 + [BLACK] * 12
    if rect == MP_RECT:
        return [BLUE] * 24
    if rect == EXP_RECT:
        return [GOLD] * 6 + [BLACK] * 18
    return []


def raising_reader(_frame, _rect):
    raise RuntimeError("row reader boom")


class TestStatusBarReader(unittest.TestCase):
    def _config(self, **kwargs):
        base = dict(roi=StatusRoi(0.1, 0.8, 0.3, 0.1), read_hz=10.0)
        base.update(kwargs)
        return StatusBarConfig(**base)

    def test_poll_reads_three_bars(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reading = reader.poll(_FakeFrame(), now=0.0)
        self.assertAlmostEqual(reading.hp_pct, 50.0)
        self.assertAlmostEqual(reading.mp_pct, 100.0)
        self.assertAlmostEqual(reading.exp_pct, 25.0)
        self.assertEqual(reading.source, "hp+mp+exp")
        self.assertGreater(reading.confidence, 0.0)

    def test_poll_throttled_below_10hz(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        first = reader.poll(_FakeFrame(), now=0.0)
        again = reader.poll(_FakeFrame(), now=0.05)
        self.assertIs(first, again)
        self.assertEqual(reader.metrics["polls"], 1)
        refreshed = reader.poll(_FakeFrame(), now=0.15)
        self.assertIsNot(first, refreshed)
        self.assertEqual(reader.metrics["polls"], 2)

    def test_invalid_roi_returns_previous_reading(self):
        cfg = self._config(roi=StatusRoi(0.9, 0.9, 0.5, 0.5))
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reading = reader.poll(_FakeFrame(), now=0.0)
        self.assertEqual(reading.hp_pct, 0.0)
        self.assertEqual(reading.source, "none")

    def test_empty_rows_keep_previous_percentages(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reader.poll(_FakeFrame(), now=0.0)
        reader._row_reader = lambda frame, rect: []
        reading = reader.poll(_FakeFrame(), now=0.2)
        self.assertAlmostEqual(reading.hp_pct, 50.0)
        self.assertGreaterEqual(reader.metrics["empty_rows"], 1)

    def test_row_reader_exception_degrades(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=raising_reader)
        reading = reader.poll(_FakeFrame(), now=0.0)
        self.assertEqual(reading.source, "none")

    def test_apply_ocr_populates_absolute_values(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reader.poll(_FakeFrame(), now=0.0)
        calib = reader.apply_ocr(0.1, hp_text="600/600", mp_text="1,200/1,200", exp_text="1,000")
        self.assertEqual(calib.hp_max, 600)
        self.assertEqual(calib.mp_max, 1200)
        self.assertEqual(calib.exp, 1000)
        reading = reader.poll(_FakeFrame(), now=0.2)
        self.assertEqual(reading.hp, 300)
        self.assertEqual(reading.mp, 1200)
        self.assertEqual(reading.exp, 1000)

    def test_needs_ocr_scheduling(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        self.assertTrue(reader.needs_ocr(0.0))
        reader.mark_ocr_dispatched(0.0)
        self.assertFalse(reader.needs_ocr(0.5))
        self.assertTrue(reader.needs_ocr(1.1))
        self.assertEqual(reader.metrics["ocr_requests"], 1)

    def test_needs_ocr_ramps_during_calibration(self):
        cfg = self._config(ocr_interval_s=5.0, calibration_window_s=10.0)
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reader.mark_ocr_dispatched(0.0)
        # 未完成标定时按 min(5.0, 10/10)=1.0s 加密
        self.assertFalse(reader.needs_ocr(0.5))
        self.assertTrue(reader.needs_ocr(1.05))

    def test_reset_clears_state(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        reader.poll(_FakeFrame(), now=0.0)
        reader.apply_ocr(0.1, hp_text="600/600", exp_text="1000")
        reader.reset()
        self.assertEqual(reader.calibration.hp_max, 0)
        self.assertEqual(reader.poll(_FakeFrame(), now=0.0).hp_max, 0)

    def test_shape_from_list_frame(self):
        cfg = self._config()
        reader = StatusBarReader(cfg, row_reader=band_reader)
        frame = [[[0, 0, 0]] * 1920 for _ in range(1080)]
        reading = reader.poll(frame, now=0.0)
        self.assertAlmostEqual(reading.hp_pct, 50.0)


class TestOcrCalibration(unittest.TestCase):
    def test_hp_max_from_pair(self):
        calib = OcrCalibration()
        snap = calib.observe(0.0, hp_text="500/800")
        self.assertEqual(snap.hp_max, 800)
        self.assertAlmostEqual(snap.confidence, 0.5)

    def test_hp_max_from_window_samples(self):
        calib = OcrCalibration(StatusBarConfig(calibration_window_s=10.0))
        calib.observe(0.0, hp_text="500")
        calib.observe(1.0, hp_text="620")
        snap = calib.observe(2.0, hp_text="580")
        self.assertEqual(snap.hp_max, 620)

    def test_exp_jump_rejected(self):
        calib = OcrCalibration()
        calib.observe(0.0, exp_text="1,000")
        calib.observe(1.0, exp_text="123456")
        self.assertEqual(calib.exp, 1000)
        self.assertGreaterEqual(calib.rejected, 1)
        self.assertIn("jump", calib.note)

    def test_exp_outlier_rejected_by_median(self):
        calib = OcrCalibration()
        for i, value in enumerate([1000, 1200, 1400]):
            calib.observe(float(i), exp_text=str(value))
        calib.observe(3.0, exp_text="3000")  # 2.14x，未超跳变比但远超中位数
        self.assertEqual(calib.exp, 1400)
        self.assertIn("outlier", calib.note)

    def test_exp_reset_accepts_decrease(self):
        calib = OcrCalibration()
        calib.observe(0.0, exp_text="5000")
        snap = calib.observe(1.0, exp_text="10")
        self.assertEqual(snap.exp, 10)
        self.assertIn("reset", snap.note)

    def test_confidence_with_hp_and_exp(self):
        calib = OcrCalibration()
        snap = calib.observe(0.0, hp_text="600/600", exp_text="1000")
        self.assertAlmostEqual(snap.confidence, 1.0)
        self.assertTrue(snap.ready)

    def test_reset_clears(self):
        calib = OcrCalibration()
        calib.observe(0.0, hp_text="600/600", exp_text="1000")
        calib.reset()
        snap = calib.snapshot()
        self.assertEqual((snap.hp_max, snap.exp, snap.samples), (0, -1, 0))


class TestExpRateTracker(unittest.TestCase):
    def test_rate_per_hour_and_min(self):
        tracker = ExpRateTracker(window_s=600)
        tracker.add(0.0, 0)
        tracker.add(60.0, 6000)
        self.assertAlmostEqual(tracker.rate_per_hour(60.0), 360000.0)
        self.assertAlmostEqual(tracker.rate_per_min(60.0), 6000.0)

    def test_single_sample_returns_zero(self):
        tracker = ExpRateTracker()
        tracker.add(0.0, 1000)
        self.assertEqual(tracker.rate_per_hour(0.0), 0.0)

    def test_short_span_returns_zero(self):
        tracker = ExpRateTracker(min_span_s=5.0)
        tracker.add(0.0, 0)
        tracker.add(1.0, 100)
        self.assertEqual(tracker.rate_per_hour(1.0), 0.0)

    def test_window_trimming(self):
        tracker = ExpRateTracker(window_s=600)
        tracker.add(0.0, 0)
        tracker.add(700.0, 7000)
        # 0s 样本被 600s 窗口裁掉，仅剩单样本
        self.assertEqual(tracker.rate_per_hour(700.0), 0.0)
        self.assertEqual(len(tracker._samples), 1)

    def test_reset_on_exp_decrease(self):
        tracker = ExpRateTracker()
        tracker.add(0.0, 0)
        tracker.add(60.0, 6000)
        tracker.add(120.0, 300)
        self.assertEqual(tracker.resets, 1)
        self.assertAlmostEqual(tracker.session_seconds(120.0), 0.0)

    def test_session_and_as_dict(self):
        tracker = ExpRateTracker()
        tracker.add(100.0, 0)
        tracker.add(160.0, 600)
        payload = tracker.as_dict(160.0)
        self.assertAlmostEqual(payload["session_s"], 60.0)
        self.assertGreater(payload["exp_per_hour"], 0.0)
        self.assertEqual(payload["samples"], 2)

    def test_negative_samples_ignored(self):
        tracker = ExpRateTracker()
        tracker.add(0.0, -1)
        self.assertEqual(len(tracker._samples), 0)


if __name__ == "__main__":
    unittest.main()
