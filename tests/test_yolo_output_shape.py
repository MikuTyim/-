"""tests/test_yolo_output_shape.py — 后端输出形状归一化回归。

YOLOv8 的 ONNX 默认导出形状是 ``(1, 4+nc, N)``（**未转置**），torch 路径
经 ``output[0]`` 取出后是 ``(4+nc, N)``。解码器按行读取，要求 ``(N, 4+nc)``。

漏转置时行长度不等于 ``4+nc``/``5+nc``，``decode_predictions`` 会静默返回
空列表——表现为「画面上没有怪」，是最难排查的静默失效。本文件用真实
numpy 张量锁定四种常见形状，防止回归。

无 numpy 时自动跳过，保持项目「零重度依赖亦可跑测试」的约束。
"""
import unittest

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None

NUM_CLASSES = 6
ANCHORS = 8400

# 一条固定真值检测：中心 (320,320)、尺寸 100x80、类别 0、得分 0.9
TRUTH = ([320.0, 320.0, 100.0, 80.0], 0.9)


def _build(shape):
    """按目标形状放置同一条检测，其余置零。"""
    arr = np.zeros(shape, dtype=np.float32)
    box, score = TRUTH
    n_cls = NUM_CLASSES
    if len(shape) == 3 and shape[2] == 4 + n_cls:      # (1, N, 4+nc)
        arr[0, 0, :4] = box
        arr[0, 0, 4] = score
    elif len(shape) == 3:                                # (1, 4+nc, N)
        arr[0, :4, 0] = box
        arr[0, 4, 0] = score
    elif len(shape) == 2 and shape[1] == 4 + n_cls:      # (N, 4+nc)
        arr[0, :4] = box
        arr[0, 4] = score
    else:                                                # (4+nc, N)
        arr[:4, 0] = box
        arr[4, 0] = score
    return arr


@unittest.skipUnless(np is not None, "需要 numpy 构造真实张量")
class OutputShapeTests(unittest.TestCase):
    def _decode(self, shape):
        from vision.yolo_detector import decode_predictions, normalize_output_rows

        rows = normalize_output_rows(_build(shape), NUM_CLASSES)
        return rows, decode_predictions(rows, NUM_CLASSES, 0.35)

    def test_all_layouts_yield_row_major(self):
        shapes = [
            (1, ANCHORS, 4 + NUM_CLASSES),   # ONNX transpose=True 导出
            (1, 4 + NUM_CLASSES, ANCHORS),   # ONNX 默认导出（未转置）
            (ANCHORS, 4 + NUM_CLASSES),       # 2D 已转置
            (4 + NUM_CLASSES, ANCHORS),       # torch 路径 output[0]
        ]
        for shape in shapes:
            with self.subTest(shape=shape):
                rows, dets = self._decode(shape)
                self.assertEqual(len(rows), ANCHORS)
                self.assertEqual(len(rows[0]), 4 + NUM_CLASSES)
                self.assertEqual(len(dets), 1, f"{shape} 应解出 1 个检测")
                self.assertAlmostEqual(dets[0].w, 100.0, places=3)
                self.assertAlmostEqual(dets[0].score, 0.9, places=3)

    def test_untransposed_would_be_empty_without_normalization(self):
        """反证：不做归一化时未转置张量会解出 0 个（静默失效）。"""
        from vision.yolo_detector import decode_predictions

        arr = _build((1, 4 + NUM_CLASSES, ANCHORS))
        naive = arr.tolist()[0]  # 仅剥外层，不转置
        self.assertEqual(decode_predictions(naive, NUM_CLASSES, 0.35), [])

    def test_v5_layout_with_objectness(self):
        from vision.yolo_detector import decode_predictions, normalize_output_rows

        arr = np.zeros((1, 5 + NUM_CLASSES, ANCHORS), dtype=np.float32)
        arr[0, :4, 0] = [320.0, 320.0, 100.0, 80.0]
        arr[0, 4, 0] = 0.95          # objectness
        arr[0, 5, 0] = 0.9           # class 0
        rows = normalize_output_rows(arr, NUM_CLASSES)
        dets = decode_predictions(rows, NUM_CLASSES, 0.35)
        self.assertEqual(len(dets), 1)

    def test_invalid_num_classes_rejected(self):
        from vision.yolo_detector import normalize_output_rows

        with self.assertRaises(ValueError):
            normalize_output_rows(_build((1, ANCHORS, 4 + NUM_CLASSES)), 0)


if __name__ == "__main__":
    unittest.main()
