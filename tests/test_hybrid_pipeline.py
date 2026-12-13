"""tests/test_hybrid_pipeline.py
=====================================================================
Phase 4-1 混合管线单元测试：异步关键帧、帧率节流、在线配置、
错误隔离与调试叠加。使用同步假执行器完全掌控时序。
"""

from __future__ import annotations

import unittest

from vision.cv_interframe_tracker import InterframeTracker
from vision.hybrid_pipeline import (
    FrameResult,
    HybridPipeline,
    PipelineConfig,
    draw_debug_overlay,
)
from vision.yolo_detector import DetectorConfig, YoloDetector


class _FakeFrame:
    __slots__ = ("shape",)

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.shape = (int(height), int(width), 3)


class FakeFuture:
    """可手动触发的 Future，用于精确控制关键帧完成时机。"""

    def __init__(self, fn, args):
        self._fn = fn
        self._args = args
        self._done = False
        self._result = None
        self._error: BaseException | None = None

    def run(self) -> "FakeFuture":
        try:
            self._result = self._fn(*self._args)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
        self._done = True
        return self

    def done(self) -> bool:
        return self._done

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result


class FakeExecutor:
    def __init__(self, auto_run: bool = False) -> None:
        self.futures: list = []
        self.auto = auto_run

    def submit(self, fn, *args):
        future = FakeFuture(fn, args)
        self.futures.append(future)
        if self.auto:
            future.run()
        return future

    def pending(self) -> FakeFuture:
        return self.futures[-1]

    def shutdown(self, wait: bool = False) -> None:  # pragma: no cover - 兼容接口
        return None


def make_pipeline(auto_run: bool, infer=None, **cfg_kwargs):
    infer = infer or (lambda frame: [])
    detector = YoloDetector(DetectorConfig(conf_thr=0.3), infer_fn=infer)
    executor = FakeExecutor(auto_run=auto_run)
    pipeline = HybridPipeline(
        detector,
        InterframeTracker(match_fn=lambda p, c, b, pad: None),
        PipelineConfig(**cfg_kwargs),
        shift_fn=lambda prev, cur: (0.0, 0.0, 0.0),
        executor=executor,
    )
    return pipeline, executor


def mob(x1=100.0, y1=100.0, x2=140.0, y2=140.0, score=0.9):
    from vision.yolo_detector import Detection

    return Detection(0, "mob", score, x1, y1, x2, y2)


class TestPipelineKeyframes(unittest.TestCase):
    def test_first_step_applies_keyframe(self):
        pipeline, executor = make_pipeline(True, lambda f: [mob()])
        frame = _FakeFrame()
        result = pipeline.step(frame, now=0.0)
        self.assertTrue(result.used_keyframe)
        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(len(executor.futures), 1)
        pipeline.close()

    def test_pending_keyframe_not_blocking(self):
        pipeline, executor = make_pipeline(False, lambda f: [mob()])
        frame = _FakeFrame()
        result = pipeline.step(frame, now=0.0)
        self.assertFalse(result.used_keyframe)
        self.assertTrue(result.pending_keyframe)
        self.assertEqual(result.tracks, [])
        pipeline.close()

    def test_keyframe_applied_on_next_step(self):
        pipeline, executor = make_pipeline(False, lambda f: [mob()])
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        executor.pending().run()
        result = pipeline.step(frame, now=0.04)
        self.assertTrue(result.used_keyframe)
        self.assertEqual(len(result.tracks), 1)
        pipeline.close()

    def test_keyframe_interval_respected(self):
        pipeline, executor = make_pipeline(True, lambda f: [mob()], keyframe_interval_s=0.2)
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        pipeline.step(frame, now=0.05)
        pipeline.step(frame, now=0.10)
        self.assertEqual(len(executor.futures), 1)
        pipeline.step(frame, now=0.25)
        self.assertEqual(len(executor.futures), 2)
        pipeline.close()

    def test_detector_error_keeps_tracks_and_reports(self):
        pipeline, executor = make_pipeline(True, lambda f: [mob()])
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        self.assertEqual(len(pipeline.tracker.tracks), 1)

        def boom(_frame):
            raise RuntimeError("onnx exploded")

        pipeline.detector._infer_fn = boom
        executor.futures.clear()
        result = pipeline.step(frame, now=0.30)
        self.assertIn("onnx exploded", result.error)
        self.assertEqual(len(pipeline.tracker.tracks), 1)
        self.assertGreaterEqual(pipeline.metrics["errors"], 1)
        pipeline.close()


class TestPipelineThrottle(unittest.TestCase):
    def test_skip_within_frame_budget(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()], target_fps=30.0)
        frame = _FakeFrame()
        first = pipeline.step(frame, now=0.0)
        self.assertFalse(first.skipped)
        second = pipeline.step(frame, now=0.005)
        self.assertTrue(second.skipped)
        self.assertEqual(pipeline.metrics["skips"], 1)
        pipeline.close()

    def test_cap_disabled_no_skip(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()], cap_fps_30=False)
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        second = pipeline.step(frame, now=0.005)
        self.assertFalse(second.skipped)
        pipeline.close()

    def test_target_fps_lowered_increases_skip_window(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()], target_fps=10.0)
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        self.assertTrue(pipeline.step(frame, now=0.05).skipped)
        self.assertFalse(pipeline.step(frame, now=0.11).skipped)
        pipeline.close()


class TestPipelineConfigLive(unittest.TestCase):
    def test_set_config_updates_flags(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        cfg = pipeline.set_config(target_fps=60.0, cap_fps_30=False, show_box_labels=False)
        self.assertEqual(cfg.target_fps, 60.0)
        self.assertFalse(cfg.cap_fps_30)
        self.assertFalse(cfg.show_box_labels)
        pipeline.close()

    def test_set_config_rejects_unknown(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        with self.assertRaises(ValueError):
            pipeline.set_config(bogus=1)
        pipeline.close()

    def test_set_config_clamps_values(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        cfg = pipeline.set_config(target_fps=-5.0, keyframe_interval_s=99.0)
        self.assertGreaterEqual(cfg.target_fps, 1.0)
        self.assertLessEqual(cfg.keyframe_interval_s, 5.0)
        pipeline.close()

    def test_fps_ema(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()], target_fps=30.0)
        frame = _FakeFrame()
        first = pipeline.step(frame, now=0.0)
        self.assertAlmostEqual(first.fps, 30.0, places=3)
        second = pipeline.step(frame, now=0.04)
        self.assertGreater(second.fps, 0.0)
        pipeline.close()


class TestPipelineLifecycle(unittest.TestCase):
    def test_close_is_idempotent(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        pipeline.close()
        pipeline.close()

    def test_step_after_close_raises(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        pipeline.close()
        with self.assertRaises(RuntimeError):
            pipeline.step(_FakeFrame(), now=0.0)

    def test_context_manager(self):
        with make_pipeline(True, lambda f: [mob()])[0] as pipeline:
            self.assertIsNotNone(pipeline.step(_FakeFrame(), now=0.0))

    def test_submit_failure_reported(self):
        pipeline, executor = make_pipeline(True, lambda f: [mob()])

        def failing_submit(fn, *args):
            raise RuntimeError("pool closed")

        executor.submit = failing_submit
        result = pipeline.step(_FakeFrame(), now=0.0)
        self.assertFalse(result.used_keyframe)
        pipeline.close()


class TestFrameResult(unittest.TestCase):
    def test_mobs_and_player_views(self):
        from vision.cv_interframe_tracker import TrackedBox

        mobs = TrackedBox(1, 0, "mob", 0.9, 0, 0, 10, 10)
        player = TrackedBox(2, 3, "player_L", 0.8, 0, 0, 10, 10)
        drop = TrackedBox(3, 2, "drop", 0.7, 0, 0, 10, 10)
        result = FrameResult(tracks=[mobs, player, drop])
        self.assertEqual([t.track_id for t in result.mobs], [1])
        self.assertEqual(result.player.track_id, 2)

    def test_as_dict_rounds(self):
        payload = FrameResult(fps=29.876, detector_ms=12.345, latency_ms=0.678).as_dict()
        self.assertEqual(payload["fps"], 29.88)
        self.assertEqual(payload["detector_ms"], 12.35)


class TestOverlay(unittest.TestCase):
    def test_injected_drawing(self):
        from vision.cv_interframe_tracker import TrackedBox

        calls = []
        track = TrackedBox(7, 0, "mob", 0.876, 100.4, 99.6, 140.2, 139.8)
        frame = object()
        out = draw_debug_overlay(
            frame,
            [track],
            show_labels=True,
            show_track_ids=True,
            draw_rect_fn=lambda f, box, color, t: calls.append(("rect", box, color)),
            put_text_fn=lambda f, text, origin, color, scale: calls.append(("text", text)),
        )
        self.assertIs(out, frame)
        self.assertEqual(calls[0], ("rect", (100, 100, 140, 140), (40, 40, 230)))
        self.assertEqual(calls[1][1], "#7 mob 0.88")

    def test_labels_can_be_disabled(self):
        from vision.cv_interframe_tracker import TrackedBox

        calls = []
        track = TrackedBox(1, 0, "mob", 0.9, 0, 0, 10, 10)
        draw_debug_overlay(
            object(),
            [track],
            show_labels=False,
            draw_rect_fn=lambda f, box, color, t: calls.append("rect"),
            put_text_fn=lambda f, text, origin, color, scale: calls.append("text"),
        )
        self.assertEqual(calls, ["rect"])

    def test_empty_tracks_returns_frame(self):
        frame = object()
        self.assertIs(draw_debug_overlay(frame, []), frame)

    def test_no_cv2_returns_frame(self):
        from vision.cv_interframe_tracker import TrackedBox

        # 本机无 cv2 时惰性绘制返回 None，应安全地原样返回
        frame = object()
        self.assertIs(draw_debug_overlay(frame, [TrackedBox(1, 0, "mob", 0.9, 0, 0, 5, 5)]), frame)

    def test_pipeline_overlay_uses_last_tracks(self):
        pipeline, _ = make_pipeline(True, lambda f: [mob()])
        frame = _FakeFrame()
        pipeline.step(frame, now=0.0)
        drawn = []
        # 管线方法不接受注入绘制函数；用模块级函数验证“按当前轨迹绘制”
        out = draw_debug_overlay(
            frame,
            pipeline.tracker.tracks,
            draw_rect_fn=lambda f, box, color, t: drawn.append(box),
            put_text_fn=lambda f, text, origin, color, scale: None,
        )
        self.assertIs(out, frame)
        self.assertEqual(len(drawn), 1)
        pipeline.close()


if __name__ == "__main__":
    unittest.main()
