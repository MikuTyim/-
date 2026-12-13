"""tests/test_vision_integration.py — Phase 4 五模块跨模块集成验证。

现有五个模块各有独立单测（共 166 项），但**跨模块串联从未被验证**：
检测器 → 异步管线 → 帧间跟踪 → 朝向融合 → 状态栏读取 之间的数据契约
（字段名、坐标语义、降级行为）只靠约定维持。

本文件的对象全部为纯 Python 伪帧与注入式后端，因此无需 cv2 / numpy /
onnxruntime 即可运行——这也正是「零重型依赖也能验证主链路」的设计目标。
"""
import unittest

from vision.facing_detector import Facing, FacingConfig, FacingDetector
from vision.hybrid_pipeline import HybridPipeline, PipelineConfig
from vision.status_bar_reader import StatusBarConfig, StatusBarReader, StatusRoi
from vision.yolo_detector import Detection, probe_backends, select_backend


class _Frame:
    """只带 shape 的轻量伪帧，避免构造百万级像素列表。"""

    __slots__ = ("shape", "index")

    def __init__(self, width: int, height: int, index: int = 0):
        self.shape = (height, width, 3)
        self.index = index


class _Future:
    def __init__(self, value=None, error=None):
        self._value = value
        self._error = error

    def done(self) -> bool:
        return True

    def result(self):
        if self._error is not None:
            raise self._error
        return self._value


class _SyncExecutor:
    """同步执行器：submit 立即执行，模拟工作线程已完成的关键帧任务。"""

    def submit(self, fn, *args, **kwargs):
        try:
            return _Future(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - 需原样转交管线
            return _Future(error=exc)


class _MovingMobDetector:
    """每调用一次就把怪物框右移 step px 的伪检测器。"""

    def __init__(self, step: float = 20.0):
        self.step = float(step)
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        left = 100.0 + self.step * self.calls
        return [
            Detection(0, "mob", 0.9, left, 200.0, left + 60.0, 260.0),
            Detection(4, "player_C", 0.85, 400.0, 300.0, 440.0, 380.0),
        ]


class _Clock:
    def __init__(self, dt: float = 1.0 / 60.0):
        self.t = 0.0
        self.dt = dt

    def __call__(self) -> float:
        self.t += self.dt
        return self.t


class DetectorToTrackerTests(unittest.TestCase):
    """检测器 → 异步管线 → 轨迹 的端到端数据契约。"""

    def _build(self, step: float = 20.0):
        pipe = HybridPipeline(
            _MovingMobDetector(step),
            config=PipelineConfig(target_fps=60.0, cap_fps_30=False),
            executor=_SyncExecutor(),
            clock=_Clock(),
        )
        self.addCleanup(pipe.close)
        return pipe

    def test_mob_and_player_separated(self):
        pipe = self._build()
        result = pipe.step(_Frame(1280, 720))
        self.assertEqual(len(result.mobs), 1)
        self.assertIsNotNone(result.player)
        self.assertEqual(result.player.label, "player_C")
        self.assertFalse(result.error)

    def test_track_id_stable_across_frames(self):
        pipe = self._build()
        ids = []
        for i in range(9):
            result = pipe.step(_Frame(1280, 720, i))
            if result.mobs:
                ids.append(result.mobs[0].track_id)
        self.assertGreaterEqual(len(ids), 6)
        self.assertEqual(len(set(ids)), 1, f"track_id 应稳定，实得 {ids}")

    def test_position_follows_keyframe_reanchor(self):
        """关键帧到来时必须用新检测重锚；中间帧无视觉后端则保持。"""
        pipe = self._build()
        cxs = []
        for i in range(9):
            result = pipe.step(_Frame(1280, 720, i))
            cxs.append(result.mobs[0].cx if result.mobs else None)
        valid = [c for c in cxs if c is not None]
        self.assertTrue(valid)
        # 至少发生过一次重锚：末帧位置必须明显大于首帧
        self.assertGreater(valid[-1], valid[0] + 10.0)

    def test_metrics_account_for_every_step(self):
        pipe = self._build()
        for i in range(5):
            pipe.step(_Frame(1280, 720, i))
        self.assertEqual(pipe.metrics["steps"], 5)
        self.assertEqual(pipe.metrics["errors"], 0)
        self.assertGreaterEqual(pipe.metrics["keyframes"], 1)

    def test_detector_exception_is_reported_not_raised(self):
        """推理异常必须被捕获并记入 error/metrics，而不是向上抛断整条链路。"""

        class Boom:
            def detect(self, frame):
                raise RuntimeError("模拟推理失败")

        pipe = HybridPipeline(
            Boom(), config=PipelineConfig(target_fps=60.0, cap_fps_30=False),
            executor=_SyncExecutor(), clock=_Clock(),
        )
        self.addCleanup(pipe.close)
        result = pipe.step(_Frame(1280, 720))
        self.assertEqual(result.tracks, [])
        self.assertIn("模拟推理失败", result.error)
        self.assertEqual(pipe.metrics["errors"], 1)


class FacingIntegrationTests(unittest.TestCase):
    def test_pose_signal_sets_facing(self):
        det = FacingDetector(FacingConfig())
        est = det.update(0.0, pose_class="player_L", vx=-40.0)
        self.assertEqual(est.facing, Facing.LEFT)
        self.assertTrue(est.is_known)

    def test_conflicting_signals_reduce_confidence(self):
        config = FacingConfig()
        agree = FacingDetector(config)
        mixed = FacingDetector(config)
        e_agree = agree.update(0.0, pose_class="player_L", template_left=1.0, vx=-40.0)
        e_mixed = mixed.update(0.0, pose_class="player_L", template_right=1.0, vx=40.0)
        self.assertGreater(e_agree.confidence, e_mixed.confidence)

    def test_no_evidence_degrades_to_unknown(self):
        det = FacingDetector(FacingConfig(unknown_timeout_s=0.5))
        det.update(0.0, pose_class="player_R")
        self.assertEqual(det.facing, Facing.RIGHT)
        det.update(5.0)  # 远超超时且无新证据
        self.assertEqual(det.facing, Facing.UNKNOWN)


def _reader(fill: float) -> StatusBarReader:
    def row_reader(frame, rect):
        n = 100
        return [
            (0.0, 255.0, 255.0) if i < n * fill else (0.0, 0.0, 0.0) for i in range(n)
        ]

    return StatusBarReader(
        StatusBarConfig(roi=StatusRoi(nx=0.0, ny=0.0, nw=1.0, nh=1.0)),
        row_reader=row_reader,
    )


class StatusBarIntegrationTests(unittest.TestCase):
    def test_fill_ratio_matches_injected_row(self):
        for fill in (0.0, 0.25, 0.6, 1.0):
            reading = _reader(fill).poll(_Frame(1280, 720), now=1.0)
            self.assertAlmostEqual(reading.hp_ratio, fill, places=3)

    def test_empty_row_degrades_without_crash(self):
        reader = StatusBarReader(StatusBarConfig(), row_reader=lambda f, r: [])
        a = reader.poll(_Frame(1280, 720), now=1.0)
        b = reader.poll(_Frame(1280, 720), now=1.3)
        self.assertEqual(a.hp_ratio, b.hp_ratio)
        self.assertGreaterEqual(reader.metrics["empty_rows"], 2)


class BackendContractTests(unittest.TestCase):
    def test_probe_reports_all_backends(self):
        avail = probe_backends()
        for key in ("cuda_fp16", "onnx_dml", "onnx_cpu", "torch"):
            self.assertIn(key, avail)
            self.assertIsInstance(avail[key], bool)

    def test_no_backend_raises_explicitly(self):
        """无可用后端必须显式报错，而非静默返回空检测结果。"""
        none_available = {"cuda_fp16": False, "onnx_dml": False, "onnx_cpu": False, "torch": False}
        with self.assertRaises(RuntimeError):
            select_backend("auto", none_available)


if __name__ == "__main__":
    unittest.main()
