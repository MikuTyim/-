"""tests/test_yolo_detector.py
=====================================================================
Phase 4-1 检测封装单元测试：letterbox 可逆、NMS、预测解码、
排除区、后端选择与注入式推理。零实机 / 零 numpy / 零 cv2 依赖。
"""

from __future__ import annotations

import unittest

from vision.yolo_detector import (
    CLASS_DROP,
    CLASS_DYING,
    CLASS_MOB,
    CLASS_PLAYER_L,
    CLASS_PLAYER_R,
    Detection,
    DetectorConfig,
    ExclusionRect,
    YoloDetector,
    decode_predictions,
    half_up,
    iou,
    is_excluded,
    letterbox_meta,
    nms,
    probe_backends,
    select_backend,
    unletterbox_box,
)


class _FakeFrame:
    """轻量伪帧：仅提供 ``shape``，避免在单测里分配百万级像素列表。"""

    __slots__ = ("shape",)

    def __init__(self, width: int, height: int) -> None:
        self.shape = (int(height), int(width), 3)


def make_frame(width: int = 1920, height: int = 1080) -> _FakeFrame:
    return _FakeFrame(width, height)


class TestGeometry(unittest.TestCase):
    def test_letterbox_meta_1080p_to_640(self):
        meta = letterbox_meta(1920, 1080, 640)
        self.assertAlmostEqual(meta.scale, 640 / 1920, places=6)
        self.assertEqual(meta.new_w, 640)
        self.assertEqual(meta.new_h, 360)
        self.assertEqual(meta.pad_x, 0)
        self.assertEqual(meta.pad_y, 140)
        self.assertEqual(meta.imgsz, 640)

    def test_letterbox_meta_portrait(self):
        meta = letterbox_meta(1080, 1920, 640)
        self.assertEqual(meta.new_w, 360)
        self.assertEqual(meta.new_h, 640)
        self.assertEqual(meta.pad_x, 140)
        self.assertEqual(meta.pad_y, 0)

    def test_half_up_rounding_semantics(self):
        # 明确禁止银行家舍入：4.5 -> 5（round 会得到 4）
        self.assertEqual(half_up(4.5), 5)
        self.assertEqual(half_up(3.5), 4)
        self.assertEqual(half_up(636.8), 637)
        self.assertEqual(half_up(636.2), 636)

    def test_letterbox_meta_rejects_invalid(self):
        with self.assertRaises(ValueError):
            letterbox_meta(0, 100, 640)
        with self.assertRaises(ValueError):
            letterbox_meta(100, 100, 0)

    def test_unletterbox_roundtrip(self):
        meta = letterbox_meta(1920, 1080, 640)
        # 居中点反向应回到画面中心
        x, y = meta.reverse(320, 320)
        self.assertAlmostEqual(x, 960.0, places=3)
        self.assertAlmostEqual(y, (320 - 140) * 3.0, places=3)

    def test_unletterbox_clamps_to_frame(self):
        meta = letterbox_meta(1920, 1080, 640)
        x1, y1, x2, y2 = unletterbox_box((0, 0, 640, 640), meta, 1920, 1080)
        self.assertGreaterEqual(x1, 0.0)
        self.assertGreaterEqual(y1, 0.0)
        self.assertLessEqual(x2, 1919.0)
        self.assertLessEqual(y2, 1079.0)

    def test_unletterbox_rejects_bad_box(self):
        meta = letterbox_meta(1920, 1080, 640)
        with self.assertRaises(ValueError):
            unletterbox_box((1, 2, 3), meta, 1920, 1080)

    def test_iou_values(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0, places=6)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        # 交 5x5=25，并集 100+100-25=175
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 5, 15, 15)), 25.0 / 175.0, places=6)


class TestNms(unittest.TestCase):
    def test_suppress_overlapping_same_class(self):
        dets = [
            Detection(0, CLASS_MOB, 0.9, 0, 0, 10, 10),
            Detection(0, CLASS_MOB, 0.8, 2, 2, 12, 12),
            Detection(0, CLASS_MOB, 0.7, 50, 50, 60, 60),
        ]
        kept = nms(dets, 0.45)
        self.assertEqual([d.score for d in kept], [0.9, 0.7])

    def test_class_aware_keeps_other_classes(self):
        dets = [
            Detection(0, CLASS_MOB, 0.9, 0, 0, 10, 10),
            Detection(1, CLASS_DYING, 0.8, 0, 0, 10, 10),
        ]
        self.assertEqual(len(nms(dets, 0.45, class_aware=True)), 2)
        self.assertEqual(len(nms(dets, 0.45, class_aware=False)), 1)

    def test_max_det_cap(self):
        dets = [Detection(0, CLASS_MOB, 0.9 - i * 0.01, i * 100, 0, i * 100 + 10, 10) for i in range(10)]
        self.assertEqual(len(nms(dets, 0.45, max_det=3)), 3)

    def test_empty(self):
        self.assertEqual(nms([]), [])


class TestDecodePredictions(unittest.TestCase):
    def test_decode_v8_row(self):
        # 4 + 6 类 = 10 列，v8（无 objectness）
        row = [320, 320, 100, 80, 0.05, 0.9, 0.02, 0.01, 0.0, 0.0]
        dets = decode_predictions([row], 6, 0.3)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 1)
        self.assertAlmostEqual(dets[0].score, 0.9, places=6)
        self.assertEqual(dets[0].w, 100.0)

    def test_decode_v5_row_applies_objectness(self):
        # 5 + 6 类 = 11 列，v5（含 objectness=0.8）
        row = [320, 320, 100, 80, 0.8, 0.1, 0.85, 0.0, 0.0, 0.0, 0.0]
        dets = decode_predictions([row], 6, 0.3)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 1)
        self.assertAlmostEqual(dets[0].score, 0.8 * 0.85, places=6)

    def test_conf_threshold_filters(self):
        row = [320, 320, 100, 80, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]
        self.assertEqual(decode_predictions([row], 6, 0.3), [])

    def test_malformed_rows_ignored(self):
        self.assertEqual(decode_predictions([[1, 2], []], 6, 0.3), [])

    def test_invalid_num_classes(self):
        with self.assertRaises(ValueError):
            decode_predictions([[0, 0, 1, 1]], 0, 0.3)

    def test_explicit_layout_validation(self):
        with self.assertRaises(ValueError):
            decode_predictions([[0, 0, 1, 1, 0.9, 0.1]], 6, 0.3, layout="v9")


class TestExclusion(unittest.TestCase):
    def test_clamp_and_pixel_rect(self):
        rect = ExclusionRect(0.9, 0.9, 0.5, 0.5, "hud").clamp()
        self.assertAlmostEqual(rect.nw, 0.1, places=6)
        self.assertAlmostEqual(rect.nh, 0.1, places=6)
        x1, y1, x2, y2 = rect.pixel_rect(1000, 1000)
        self.assertAlmostEqual(x1, 900.0)
        self.assertAlmostEqual(y2, 1000.0)

    def test_contains_point(self):
        rect = ExclusionRect(0.0, 0.0, 0.25, 0.25, "minimap")
        self.assertTrue(rect.contains_point(10, 10, 1000, 1000))
        self.assertFalse(rect.contains_point(300, 300, 1000, 1000))

    def test_overlap_ratio(self):
        rect = ExclusionRect(0.0, 0.0, 0.5, 1.0, "left")
        ratio = rect.overlap_ratio((0, 0, 100, 100), 1000, 1000)
        self.assertAlmostEqual(ratio, 1.0, places=6)
        self.assertEqual(rect.overlap_ratio((600, 0, 700, 100), 1000, 1000), 0.0)

    def test_is_excluded_center_and_overlap(self):
        rects = [ExclusionRect(0.0, 0.0, 0.3, 0.3, "minimap")]
        center_hit = Detection(0, CLASS_MOB, 0.9, 100, 100, 150, 150)
        self.assertTrue(is_excluded(center_hit, rects, 1000, 1000))
        outside = Detection(0, CLASS_MOB, 0.9, 700, 700, 750, 750)
        self.assertFalse(is_excluded(outside, rects, 1000, 1000))
        mostly_inside = Detection(0, CLASS_MOB, 0.9, 250, 0, 400, 50)
        # 覆盖比 = 50*50 / (150*50) = 1/3
        self.assertFalse(is_excluded(mostly_inside, rects, 1000, 1000, center_hit=False))
        self.assertTrue(is_excluded(mostly_inside, rects, 1000, 1000, min_overlap=0.3))


class TestDetectorConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = DetectorConfig()
        self.assertEqual(cfg.imgsz, 640)
        self.assertEqual(cfg.class_names[0], CLASS_MOB)
        self.assertEqual(len(cfg.excluded), 2)
        self.assertEqual(cfg.excluded[0].tag, "minimap")

    def test_from_dict_overrides(self):
        cfg = DetectorConfig.from_dict(
            {
                "imgsz": 512,
                "conf_thr": 0.5,
                "half": False,
                "class_names": {"0": "mob", "3": "player_L"},
                "excluded": [{"nx": 0.0, "ny": 0.0, "nw": 0.2, "nh": 0.2, "tag": "mm"}],
            }
        )
        self.assertEqual(cfg.imgsz, 512)
        self.assertEqual(cfg.conf_thr, 0.5)
        self.assertFalse(cfg.half)
        self.assertEqual(cfg.class_names[3], CLASS_PLAYER_L)
        self.assertEqual(cfg.excluded[0].tag, "mm")

    def test_from_dict_empty(self):
        self.assertEqual(DetectorConfig.from_dict(None).imgsz, 640)


class TestBackendSelection(unittest.TestCase):
    def test_select_auto_prefers_cuda(self):
        avail = {"cuda_fp16": True, "onnx_dml": True, "onnx_cpu": True, "torch": True}
        self.assertEqual(select_backend("auto", avail), "cuda_fp16")

    def test_select_auto_falls_back_to_dml(self):
        avail = {"cuda_fp16": False, "onnx_dml": True, "onnx_cpu": True, "torch": False}
        self.assertEqual(select_backend("auto", avail), "onnx_dml")

    def test_explicit_backend_not_available_raises(self):
        avail = {"cuda_fp16": False, "onnx_dml": False, "onnx_cpu": False, "torch": False}
        with self.assertRaises(RuntimeError):
            select_backend("cuda_fp16", avail)

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            select_backend("tensorrt", {"onnx_cpu": True})

    def test_probe_backends_with_hook(self):
        class FakeOrt:
            @staticmethod
            def get_available_providers():
                return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def hook(name):
            if name == "onnxruntime":
                return FakeOrt
            raise ImportError(name)

        avail = probe_backends(import_hook=hook)
        self.assertTrue(avail["onnx_cpu"])
        self.assertTrue(avail["onnx_dml"])
        self.assertFalse(avail["cuda_fp16"])
        self.assertFalse(avail["torch"])


class TestInjectedDetection(unittest.TestCase):
    def _detector(self, infer, **cfg_kwargs):
        cfg = DetectorConfig(**cfg_kwargs)
        return YoloDetector(cfg, infer_fn=infer, available={"onnx_cpu": True})

    def test_backend_marked_injected(self):
        det = self._detector(lambda f: [])
        self.assertEqual(det.backend, "injected")
        self.assertTrue(det.backend_is_injected)

    def test_filters_by_confidence_and_exclusion(self):
        frame = make_frame()
        raw = [
            (0, 0.90, 500, 400, 560, 460),   # 有效活怪
            (0, 0.20, 500, 400, 560, 460),   # 低于 conf
            (0, 0.95, 10, 10, 60, 60),       # 小地图排除区
            (1, 0.80, 900, 500, 950, 560),   # dying 默认保留
        ]
        det = self._detector(lambda f: raw, conf_thr=0.35)
        result = det.detect(frame)
        labels = sorted(d.label for d in result)
        self.assertEqual(labels, [CLASS_DYING, CLASS_MOB])
        self.assertTrue(all(500 <= d.x1 for d in result if d.label == CLASS_MOB))

    def test_drop_dying_when_disabled(self):
        frame = make_frame()
        raw = [(1, 0.8, 900, 500, 950, 560)]
        det = self._detector(lambda f: raw, conf_thr=0.3, keep_dying=False)
        self.assertEqual(det.detect(frame), [])

    def test_nms_applied_in_postprocess(self):
        frame = make_frame()
        raw = [
            (0, 0.9, 500, 400, 560, 460),
            (0, 0.8, 505, 405, 565, 465),
        ]
        det = self._detector(lambda f: raw, conf_thr=0.3, iou_thr=0.45)
        result = det.detect(frame)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].score, 0.9)

    def test_dict_form_and_label_override(self):
        frame = make_frame()
        raw = [
            {"class_id": 3, "label": "player_L", "score": 0.7, "x1": 600, "y1": 300, "x2": 650, "y2": 380},
            {"cls": 2, "conf": 0.6, "cx": 800, "cy": 400, "w": 40, "h": 40},
        ]
        det = self._detector(lambda f: raw, conf_thr=0.3)
        result = det.detect(frame)
        labels = [d.label for d in result]
        self.assertIn(CLASS_PLAYER_L, labels)
        self.assertIn(CLASS_DROP, labels)
        drop = [d for d in result if d.label == CLASS_DROP][0]
        self.assertAlmostEqual(drop.cx, 800.0)
        self.assertAlmostEqual(drop.width, 40.0)

    def test_normalized_dict_form(self):
        frame = make_frame(1000, 500)
        raw = [{"nx1": 0.5, "ny1": 0.5, "nx2": 0.6, "ny2": 0.6, "score": 0.9, "class_id": 0}]
        det = self._detector(lambda f: raw, conf_thr=0.3)
        result = det.detect(frame)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].x1, 500.0)

    def test_short_tuple_ignored(self):
        frame = make_frame()
        det = self._detector(lambda f: [(0, 0.9, 500, 400, 560)], conf_thr=0.3)
        self.assertEqual(det.detect(frame), [])

    def test_clamped_to_frame_bounds(self):
        frame = make_frame(800, 600)
        # y 上限 460 < 480（避开底部 HUD 排除区），仅验证 x/frame 溢出裁剪
        det = self._detector(lambda f: [(0, 0.9, 700, 400, 900, 460)], conf_thr=0.3)
        result = det.detect(frame)
        self.assertEqual(len(result), 1)
        self.assertLessEqual(result[0].x2, 799.0)
        self.assertLessEqual(result[0].y2, 599.0)

    def test_degenerate_box_dropped(self):
        frame = make_frame()
        det = self._detector(lambda f: [(0, 0.9, 500, 400, 500, 400)], conf_thr=0.3)
        self.assertEqual(det.detect(frame), [])

    def test_detect_by_label_and_live_mobs(self):
        frame = make_frame()
        raw = [
            (0, 0.9, 500, 400, 560, 460),
            (1, 0.8, 900, 500, 950, 560),
            (0, 0.7, 1200, 400, 1260, 460),
        ]
        det = self._detector(lambda f: raw, conf_thr=0.3)
        self.assertEqual(len(det.detect_by_label(frame, CLASS_MOB)), 2)
        self.assertEqual(len(det.live_mobs(frame)), 2)
        self.assertEqual(len(det.detect_by_label(frame, CLASS_DYING)), 1)

    def test_warmup_counts_and_returns_ms(self):
        calls = {"n": 0}

        def infer(frame):
            calls["n"] += 1
            return []

        det = self._detector(infer)
        elapsed = det.warmup(320, 320, runs=3)
        self.assertEqual(calls["n"], 3)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_inference_metrics(self):
        det = self._detector(lambda f: [])
        det.detect(make_frame())
        det.detect(make_frame())
        self.assertEqual(det.inference_count, 2)
        self.assertGreaterEqual(det.last_infer_ms, 0.0)

    def test_fallback_note_when_preferred_missing(self):
        cfg = DetectorConfig(backend="cuda_fp16")
        det = YoloDetector(
            cfg,
            available={"cuda_fp16": False, "onnx_dml": False, "onnx_cpu": True, "torch": False},
        )
        self.assertEqual(det.backend, "onnx_cpu")
        self.assertTrue(any("cuda_fp16" in note for note in det.fallback_notes))

    def test_frame_shape_required(self):
        det = self._detector(lambda f: [])
        with self.assertRaises(ValueError):
            det.detect(object())


class TestWorkspaceConfig(unittest.TestCase):
    def test_vision_section_loads(self):
        import json
        import pathlib

        path = pathlib.Path(__file__).resolve().parent.parent / "config" / "bot_config.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = DetectorConfig.from_dict(data["vision"])
        self.assertEqual(cfg.imgsz, 640)
        self.assertEqual(cfg.backend, "auto")
        self.assertEqual(cfg.class_names[5], CLASS_PLAYER_R)
        self.assertTrue(cfg.keep_dying)
        tags = [rect.tag for rect in cfg.excluded]
        self.assertIn("minimap", tags)
        self.assertIn("hud", tags)


class TestDetectionDataclass(unittest.TestCase):
    def test_properties(self):
        det = Detection(0, CLASS_MOB, 0.5, 10, 20, 30, 60)
        self.assertEqual(det.cx, 20.0)
        self.assertEqual(det.cy, 40.0)
        self.assertEqual(det.width, 20.0)
        self.assertEqual(det.height, 40.0)
        self.assertEqual(det.area, 800.0)
        self.assertFalse(det.is_player)

    def test_player_flag(self):
        self.assertTrue(Detection(3, CLASS_PLAYER_L, 0.5, 0, 0, 10, 10).is_player)

    def test_as_dict_rounds(self):
        payload = Detection(0, CLASS_MOB, 0.123456, 1.234, 2.345, 3.456, 4.567).as_dict()
        self.assertEqual(payload["score"], 0.1235)
        self.assertEqual(payload["x1"], 1.2)


if __name__ == "__main__":
    unittest.main()
