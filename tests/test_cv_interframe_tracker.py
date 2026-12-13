"""tests/test_cv_interframe_tracker.py
=====================================================================
Phase 4-1 帧间桥接单元测试：相机位移符号、紧 ROI 模板匹配、
关键帧重锚与过期淘汰。零实机 / 零 cv2 依赖（全部经注入）。
"""

from __future__ import annotations

import unittest

from vision.cv_interframe_tracker import (
    CameraShift,
    InterframeTracker,
    TrackerConfig,
    clamp_box,
    estimate_camera_delta,
    greedy_match,
    shift_box,
)
from vision.yolo_detector import Detection


class _FakeFrame:
    __slots__ = ("shape",)

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.shape = (int(height), int(width), 3)


def mob(x1: float, y1: float, x2: float, y2: float, score: float = 0.9) -> Detection:
    return Detection(0, "mob", score, x1, y1, x2, y2)


class TestGeometry(unittest.TestCase):
    def test_clamp_box_normal(self):
        self.assertEqual(clamp_box(10, 20, 100, 200, 640, 360), (10.0, 20.0, 100.0, 200.0))

    def test_clamp_box_overflow(self):
        self.assertEqual(clamp_box(-10, -20, 900, 500, 640, 360), (0.0, 0.0, 639.0, 359.0))

    def test_clamp_box_reversed(self):
        x1, y1, x2, y2 = clamp_box(100, 200, 10, 20, 640, 360)
        self.assertLessEqual(x1, x2)
        self.assertLessEqual(y1, y2)

    def test_shift_box(self):
        self.assertEqual(shift_box((10, 10, 50, 50), 5, -5, 640, 360), (15.0, 5.0, 55.0, 45.0))


class TestCameraShift(unittest.TestCase):
    def test_align_is_negative(self):
        shift = CameraShift(12.0, -4.0, 0.9)
        self.assertEqual(shift.align_dx, -12.0)
        self.assertEqual(shift.align_dy, 4.0)

    def test_is_trusted(self):
        self.assertTrue(CameraShift(1, 1, 0.5).is_trusted(0.25))
        self.assertFalse(CameraShift(1, 1, 0.1).is_trusted(0.25))

    def test_magnitude(self):
        self.assertAlmostEqual(CameraShift(3, 4).magnitude, 5.0)

    def test_as_dict(self):
        payload = CameraShift(1.234, -2.345, 0.9876).as_dict()
        self.assertEqual(payload["dx"], 1.23)
        self.assertEqual(payload["score"], 0.988)


class TestEstimateCameraDelta(unittest.TestCase):
    def test_injected_shift_fn(self):
        shift = estimate_camera_delta(_FakeFrame(), _FakeFrame(), shift_fn=lambda p, c: (8.0, -3.0, 0.7))
        self.assertEqual((shift.dx, shift.dy), (8.0, -3.0))
        self.assertAlmostEqual(shift.score, 0.7)

    def test_oversized_shift_rejected(self):
        shift = estimate_camera_delta(
            _FakeFrame(), _FakeFrame(), shift_fn=lambda p, c: (500.0, 0.0, 0.9), max_shift_px=90
        )
        self.assertEqual((shift.dx, shift.dy, shift.score), (0.0, 0.0, 0.0))

    def test_nan_shift_rejected(self):
        shift = estimate_camera_delta(
            _FakeFrame(), _FakeFrame(), shift_fn=lambda p, c: (float("nan"), 0.0, 0.9)
        )
        self.assertEqual(shift.score, 0.0)

    def test_score_clamped(self):
        shift = estimate_camera_delta(_FakeFrame(), _FakeFrame(), shift_fn=lambda p, c: (1.0, 1.0, 5.0))
        self.assertEqual(shift.score, 1.0)

    def test_none_frames_without_shift_fn(self):
        shift = estimate_camera_delta(None, None)
        self.assertEqual((shift.dx, shift.dy, shift.score), (0.0, 0.0, 0.0))


class TestGreedyMatch(unittest.TestCase):
    def test_matches_by_iou(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        tracker.update(0.0, frame=_FakeFrame(), detections=[mob(100, 100, 140, 140)])
        tracks = tracker.tracks
        pairs, unmatched_t, unmatched_d = greedy_match(tracks, [mob(102, 102, 142, 142)], 0.2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(unmatched_t, [])
        self.assertEqual(unmatched_d, [])

    def test_no_overlap(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        tracker.update(0.0, frame=_FakeFrame(), detections=[mob(10, 10, 50, 50)])
        pairs, unmatched_t, unmatched_d = greedy_match(tracker.tracks, [mob(400, 200, 440, 240)], 0.2)
        self.assertEqual(pairs, [])
        self.assertEqual(unmatched_t, [0])
        self.assertEqual(unmatched_d, [0])


class TestTrackerKeyframe(unittest.TestCase):
    def setUp(self):
        self.frame = _FakeFrame()
        self.tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)

    def test_new_tracks_get_ids(self):
        tracks = self.tracker.update(
            0.0, frame=self.frame, detections=[mob(100, 100, 140, 140), mob(300, 100, 340, 140)]
        )
        self.assertEqual([t.track_id for t in tracks], [1, 2])
        self.assertEqual([t.source for t in tracks], ["keyframe", "keyframe"])

    def test_reanchor_preserves_id_and_velocity(self):
        self.tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        tracks = self.tracker.update(0.1, frame=self.frame, detections=[mob(120, 100, 160, 140)])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 1)
        # 20px / 0.1s = 200 px/s，速度平滑 alpha=0.5 后首帧为 100
        self.assertAlmostEqual(tracks[0].vx, 100.0, places=3)

    def test_keyframe_resets_misses(self):
        self.tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        self.tracker.update(0.033, frame=self.frame)  # 帧间，累计 miss
        self.assertGreaterEqual(self.tracker.tracks[0].misses, 0)
        tracks = self.tracker.update(0.066, frame=self.frame, detections=[mob(101, 100, 141, 140)])
        self.assertEqual(tracks[0].misses, 0)

    def test_empty_keyframe_eventually_drops(self):
        cfg = TrackerConfig(max_miss_frames=1)
        tracker = InterframeTracker(cfg, match_fn=lambda p, c, b, pad: None)
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        tracker.update(0.1, frame=self.frame, detections=[])
        self.assertEqual(len(tracker.tracks), 1)
        tracker.update(0.2, frame=self.frame, detections=[])
        self.assertEqual(len(tracker.tracks), 0)
        self.assertGreaterEqual(tracker.metrics["dropped"], 1)

    def test_max_tracks_cap(self):
        cfg = TrackerConfig(max_tracks=2)
        tracker = InterframeTracker(cfg, match_fn=lambda p, c, b, pad: None)
        dets = [mob(10 + i * 60, 10, 50 + i * 60, 50, score=0.9 - i * 0.05) for i in range(5)]
        tracks = tracker.update(0.0, frame=self.frame, detections=dets)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([t.score for t in tracks], [0.9, 0.85])


class TestTrackerInterframe(unittest.TestCase):
    def setUp(self):
        self.frame = _FakeFrame()

    def test_shift_applied_to_box(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        tracks = tracker.update(0.033, frame=self.frame, shift=CameraShift(10.0, -2.0, 0.9))
        self.assertAlmostEqual(tracks[0].x1, 110.0)
        self.assertAlmostEqual(tracks[0].y1, 98.0)
        self.assertEqual(tracks[0].source, "interframe")

    def test_untrusted_shift_ignored(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: (5.0, 5.0, 0.9))
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        # 低分位移不采信，只应用模板修正 (5,5)
        tracks = tracker.update(0.033, frame=self.frame, shift=CameraShift(50.0, 0.0, 0.05))
        self.assertAlmostEqual(tracks[0].x1, 105.0)

    def test_template_refine_offsets_add(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: (3.0, -1.0, 0.8))
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        tracks = tracker.update(0.033, frame=self.frame, shift=CameraShift(4.0, 0.0, 0.9))
        self.assertAlmostEqual(tracks[0].x1, 107.0)
        self.assertAlmostEqual(tracks[0].y1, 99.0)
        self.assertEqual(tracks[0].misses, 0)

    def test_misses_prune_when_unconfirmed(self):
        cfg = TrackerConfig(max_miss_frames=2)
        tracker = InterframeTracker(cfg, match_fn=lambda p, c, b, pad: None)
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        for i in range(3):
            tracker.update(0.033 * (i + 1), frame=self.frame)
        self.assertEqual(tracker.tracks, [])
        self.assertEqual(tracker.metrics["dropped"], 1)

    def test_no_visual_backend_keeps_tracks(self):
        # 显式模拟"无视觉后端"：本机是否安装 cv2 不应改变本测试语义。
        # 有后端时匹配失败应视为目标丢失并累计 miss（真机上即目标消失），
        # 无后端时无法确认，因此不得凭 miss 淘汰轨迹。
        tracker = InterframeTracker(TrackerConfig(max_miss_frames=1))
        tracker._cv2_ready = False
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140)])
        for i in range(10):
            tracker.update(0.033 * (i + 1), frame=self.frame)
        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(tracker.tracks[0].misses, 0)

    def test_low_score_track_pruned(self):
        cfg = TrackerConfig(min_score=0.5)
        tracker = InterframeTracker(cfg, match_fn=lambda p, c, b, pad: None)
        # 关键帧 0.51 保留；帧间按 0.98 衰减到 0.4998 < min_score 后淘汰
        tracker.update(0.0, frame=self.frame, detections=[mob(100, 100, 140, 140, score=0.51)])
        self.assertEqual(len(tracker.tracks), 1)
        tracker.update(0.033, frame=self.frame)
        self.assertEqual(tracker.tracks, [])


class TestTrackerLifecycle(unittest.TestCase):
    def test_reset_clears_state(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        frame = _FakeFrame()
        tracker.update(0.0, frame=frame, detections=[mob(100, 100, 140, 140)])
        tracker.reset()
        self.assertEqual(tracker.tracks, [])
        self.assertEqual(tracker.metrics["keyframe_updates"], 0)

    def test_metrics_counters(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        frame = _FakeFrame()
        tracker.update(0.0, frame=frame, detections=[mob(100, 100, 140, 140)])
        tracker.update(0.033, frame=frame)
        self.assertEqual(tracker.metrics["keyframe_updates"], 1)
        self.assertEqual(tracker.metrics["interframe_updates"], 1)

    def test_as_dict_payload(self):
        tracker = InterframeTracker(match_fn=lambda p, c, b, pad: None)
        tracks = tracker.update(0.0, frame=_FakeFrame(), detections=[mob(100, 100, 140, 140)])
        payload = tracks[0].as_dict()
        self.assertEqual(payload["track_id"], 1)
        self.assertEqual(payload["label"], "mob")
        self.assertEqual(payload["source"], "keyframe")


if __name__ == "__main__":
    unittest.main()
