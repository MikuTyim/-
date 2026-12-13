"""web.runtime_engine 单元测试。

只验证编排层自身的契约，不触碰真实 SHM / HID 网关 / 摄像头：

* ``RuntimeConfig`` 的容错解析与 CLI 覆盖语义；
* 合成小地图画布（739 张导出地图均无 canvas 字段，这是唯一可用来源）；
* 预览租约（无人观看时零编码、过期即失效）；
* override 接管进入/退出的对称性（暂停抓帧、释放按键、清理瞬态）；
* 命令白名单（非法动作必须被拒绝且不污染执行队列）；
* 生命周期：start/stop 幂等、无残留线程、uptime 不被停机清零。
"""
import json
import socket
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from kvm.hid_client import ACTION_DOWN, HidClient, InputEvent
from map_data.map_loader import parse_map_dict
from web.runtime_engine import (
    LocalizationStatus,
    PositionEstimate,
    RuntimeConfig,
    RuntimeEngine,
    synthesize_minimap_canvas,
)
from vision.status_bar_reader import StatusBarConfig, StatusBarReader


class FakeSender:
    def __init__(self):
        self.events = []
        self.lock = threading.Lock()

    def send(self, events):
        with self.lock:
            self.events.extend([(e.key, e.action) for e in events])
        return True

    def keys(self):
        with self.lock:
            return list(self.events)


class FakeFrameSource:
    """确定性帧源；count 次后返回 None 模拟抓帧中断。"""

    def __init__(self, *, stop_after=None):
        self.closed = False
        self.seq = 0
        self.stop_after = stop_after
        self.reads = 0

    def read_frame(self, cancel_event=None):
        from kvm.shm_capture import FMT_BGR, CapturedFrame

        self.reads += 1
        if self.stop_after is not None and self.reads > self.stop_after:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        self.seq += 1
        w, h = 64, 48
        return CapturedFrame(
            seq=self.seq, timestamp_ns=time.time_ns(), width=w, height=h,
            fmt_code=FMT_BGR, payload=bytes([20] * (w * h * 3)), source="fake",
        )

    def close(self):
        self.closed = True


class FakeLocalization:
    available = True

    def __init__(self):
        self.resets = 0
        self.calls = 0

        class _S:
            available = True
            source = "fake"
            reason = ""
            canvas_size = (100, 80)

        self.status = _S()

    def update(self, frame=None, **kw):
        self.calls += 1
        return PositionEstimate(
            wx=float(self.calls), wy=0.0, vx=0.0, detected=True,
            source="fake", at=time.monotonic(),
        )

    def reset(self):
        self.resets += 1


def make_engine(**kw):
    sender = FakeSender()
    hid = HidClient(backend="local", sender_fn=sender.send)
    cfg = kw.pop("config", None) or RuntimeConfig(
        map_id="", vision_enabled=False, ocr_enabled=False,
        facing_enabled=False, autostart_combat=False, main_hz=60.0, capture_hz=60.0,
    )
    engine = RuntimeEngine(
        cfg,
        frame_source=kw.pop("frame_source", FakeFrameSource()),
        hid_client=hid,
        localization=FakeLocalization(),
        pipeline=None,
        log_sink=None,
    )
    return engine, hid, sender


class TestRuntimeConfig(unittest.TestCase):
    def test_defaults_are_safe(self):
        cfg = RuntimeConfig()
        self.assertIsInstance(cfg.vision_enabled, bool)
        # 自动战斗默认关闭：必须人工确认巡逻点后再开，避免上线即乱打
        self.assertFalse(cfg.autostart_combat)
        # 双机架构：生产默认必须走 TCP HID 网关，禁止本地合成输入
        self.assertEqual(cfg.hid_backend, "tcp")
        self.assertGreater(cfg.capture_hz, 0)
        self.assertGreater(cfg.main_hz, 0)
        self.assertGreater(cfg.work_width, 0)

    def test_from_json_missing_file_falls_back(self):
        cfg = RuntimeConfig.from_json("does/not/exist.json")
        self.assertIsInstance(cfg, RuntimeConfig)

    def test_from_json_reads_nested_sections(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "bot.json"
            p.write_text(json.dumps({
                "capture": {"shm_name": "MapleStory", "work_width": 1920,
                            "work_height": 1080, "capture_hz": 120},
                "hid": {"backend": "tcp", "host": "10.0.0.2", "port": 24900},
                "navigation": {"map_id": "100040100", "map_root": "map_data/samples",
                               "screen_world_scale": 2.5, "minimap_roi": [0, 0, 200, 150]},
                "web": {"main_hz": 30},
                "navigation_scale": 2.5,
            }), encoding="utf-8")
            cfg = RuntimeConfig.from_json(str(p))
        self.assertEqual(cfg.shm_name, "MapleStory")
        self.assertEqual((cfg.work_width, cfg.work_height), (1920, 1080))
        self.assertEqual(cfg.capture_hz, 120.0)
        self.assertEqual(cfg.hid_backend, "tcp")
        self.assertEqual(cfg.hid_port, 24900)
        self.assertEqual(cfg.map_id, "100040100")
        self.assertAlmostEqual(cfg.main_hz, 30.0)
        self.assertAlmostEqual(cfg.screen_world_scale, 2.5)
        self.assertEqual(tuple(cfg.minimap_roi), (0.0, 0.0, 200.0, 150.0))

    def test_real_config_declares_capture_and_hid(self):
        """配置必须显式声明 capture/hid（含后端选择），不能靠内置默认值兜着。"""
        root = Path(__file__).resolve().parent.parent
        cfg = RuntimeConfig.from_json(root / "config" / "bot_config.json")
        self.assertIn(cfg.capture_backend, ("shm", "window"))
        self.assertEqual(cfg.shm_name, "LocalKVM_Frame_v1")
        self.assertEqual((cfg.work_width, cfg.work_height), (1280, 720))
        self.assertIn(cfg.hid_backend, ("tcp", "local"))
        self.assertEqual((cfg.hid_host, cfg.hid_port), ("127.0.0.1", 24900))
        self.assertIsNone(cfg.hid_token)
        # window 后端必须给出关键词/目标尺寸；local 后端必须给出驱动选择
        if cfg.capture_is_window:
            self.assertGreaterEqual(len(cfg.window_title_keywords), 1)
            whole_w, whole_h = cfg.window_size()
            self.assertGreater(whole_w, 0)
            self.assertGreater(whole_h, 0)
        if cfg.hid_backend == "local":
            self.assertIn(cfg.hid_local_driver, ("auto", "interception", "postmessage", "sendinput"))
        # 地图标题识别与索引配置
        self.assertTrue(cfg.map_title_enabled)
        self.assertTrue(cfg.allow_missing_weights)
        self.assertEqual(len(cfg.map_title_roi), 4)
        self.assertGreater(cfg.map_title_hz, 0)

    def test_from_json_reads_map_title_section(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "bot.json"
            p.write_text(json.dumps({
                "vision": {"allow_missing_weights": False,
                           "weights_path": "weights/best.onnx"},
                "navigation": {
                    "map_title_enabled": False, "map_autodetect": True,
                    "map_title_hz": 0.25, "map_title_threshold": 0.7,
                    "map_title_roi": [0.01, 0.02, 0.3, 0.06],
                    "map_title_index": "map_data/x.json",
                },
            }), encoding="utf-8")
            cfg = RuntimeConfig.from_json(str(p))
        self.assertFalse(cfg.map_title_enabled)
        self.assertTrue(cfg.map_autodetect)
        self.assertAlmostEqual(cfg.map_title_hz, 0.25)
        self.assertAlmostEqual(cfg.map_title_threshold, 0.7)
        self.assertEqual(tuple(cfg.map_title_roi), (0.01, 0.02, 0.3, 0.06))
        self.assertEqual(cfg.map_title_index, "map_data/x.json")
        self.assertFalse(cfg.allow_missing_weights)
        self.assertEqual(cfg.weights_path, "weights/best.onnx")

    def test_from_json_bad_json_is_tolerated(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            cfg = RuntimeConfig.from_json(str(p))
        self.assertIsInstance(cfg, RuntimeConfig)


class TestMapTitleWiring(unittest.TestCase):
    """MapTitleReader 装配：索引 -> ROI 裁剪 -> 隔离 OCR -> state 字段。"""

    class _Worker:
        available = True

        def __init__(self, text):
            self.text = text
            self._id = 0
            self.submitted = []

        def submit(self, image, **kw):
            self._id += 1
            self.submitted.append(image)
            return self._id

        def poll(self):
            if not self._id:
                return None
            return SimpleNamespace(
                ok=True,
                request_id=self._id,
                lines=[SimpleNamespace(text=self.text)],
            )

    def _engine(self, tmpdir, text, index):
        cfg = RuntimeConfig(
            map_id=100040101, vision_enabled=False, ocr_enabled=True,
            map_title_enabled=True, map_title_index=str(Path(tmpdir) / "idx.json"),
            facing_enabled=False, autostart_combat=False,
        )
        Path(cfg.map_title_index).write_text(
            json.dumps({"titles": index}, ensure_ascii=False), encoding="utf-8"
        )
        worker = self._Worker(text)
        engine = RuntimeEngine(
            cfg,
            frame_source=FakeFrameSource(),
            hid_client=HidClient(backend="local", sender_fn=lambda ev: True),
            localization=FakeLocalization(),
            ocr_worker=worker,
            log_sink=None,
        )
        return engine, worker

    def test_title_match_is_exposed_in_state(self):
        import numpy as np

        with TemporaryDirectory() as td:
            engine, worker = self._engine(td, "湖畔", {"100040101": ["湖畔"]})
            engine._setup_map_title()
            self.assertIsNotNone(engine._title_reader)
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            match = engine._title_reader.identify(frame, (1280, 720))
            engine._record_title(match)
            st = engine.state()["map_title"]
        self.assertEqual(st["matched_id"], 100040101)
        self.assertEqual(st["matched_name"], "湖畔")
        self.assertEqual(st["index_size"], 1)
        self.assertTrue(st["available"])
        self.assertEqual(len(worker.submitted), 1)      # 确实走了 OCR 适配器
        self.assertEqual(engine._title_reader.last_signature, "湖畔")

    def test_unmatched_title_keeps_raw_and_reason(self):
        import numpy as np

        with TemporaryDirectory() as td:
            engine, _ = self._engine(td, "陌生地图", {"100040101": ["湖畔"]})
            engine._setup_map_title()
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            match = engine._title_reader.identify(frame, (1280, 720))
            engine._record_title(match)
            st = engine.state()["map_title"]
        self.assertEqual(st["matched_id"], 0)
        self.assertIn("陌生地图", st["raw_title"])
        self.assertTrue(st["reason"])

    def test_no_reader_without_ocr(self):
        cfg = RuntimeConfig(map_title_enabled=True, ocr_enabled=False)
        engine = RuntimeEngine(
            cfg, frame_source=FakeFrameSource(),
            hid_client=HidClient(backend="local", sender_fn=lambda ev: True),
            localization=FakeLocalization(),
        )
        engine._setup_map_title()
        self.assertIsNone(engine._title_reader)
        st = engine.state()["map_title"]
        self.assertFalse(st["available"])
        self.assertTrue(st["enabled"])


class TestSynthesizeCanvas(unittest.TestCase):
    def _map(self):
        return parse_map_dict({
            "id": 7,
            "footholds": {"0": {"0": {
                "0": {"x1": -400, "y1": 0, "x2": 400, "y2": 0},
                "1": {"x1": -200, "y1": 300, "x2": 200, "y2": 300},
            }}},
            "ladderRopes": {}, "portals": {}, "mobs": {},
            "miniMap": {"width": 800, "height": 600, "centerX": 400,
                        "centerY": 300, "mag": 2,
                        "canvasWidth": 200, "canvasHeight": 150},
        })

    def test_canvas_shape_and_type(self):
        md = self._map()
        canvas = synthesize_minimap_canvas(md, md.minimap)
        self.assertIsNotNone(canvas)
        h, w = canvas.shape[:2]
        self.assertEqual((w, h), (200, 150))

    def test_canvas_has_non_background_pixels(self):
        """光栅化必须真的画出平台，否则定位模板匹配无从下手。"""
        md = self._map()
        canvas = synthesize_minimap_canvas(md, md.minimap)
        try:
            import numpy as np
            arr = np.asarray(canvas)
            self.assertGreater(int((arr > 0).sum()), 50)
        except ImportError:  # 无 numpy 时跳过像素级校验
            self.skipTest("numpy 不可用")

    def test_none_meta_falls_back_to_map_minimap(self):
        """meta 缺省时用 map_data.minimap，这是 739 张导出地图的唯一路径。"""
        md = self._map()
        canvas = synthesize_minimap_canvas(md, None)
        self.assertIsNotNone(canvas)


class TestEngineLifecycle(unittest.TestCase):
    def test_start_stop_idempotent_and_no_thread_leak(self):
        engine, *_ = make_engine()
        self.assertTrue(engine.start())
        self.assertTrue(engine.start())          # 重复 start 不重复起线程
        time.sleep(0.25)
        engine.stop()
        engine.stop()
        alive = [t.name for t in threading.enumerate()
                 if t.name.startswith("runtime-") and t.is_alive()]
        self.assertEqual(alive, [])

    def test_uptime_survives_stop(self):
        """回归：停机后 uptime_s 曾被清零。"""
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.15)
        engine.stop()
        st = engine.state()
        self.assertGreater(st["uptime_s"], 0.0)
        self.assertEqual(st["threads"], {})
        self.assertEqual(st["errors"], [])

    def test_state_snapshot_shape(self):
        engine, *_ = make_engine()
        st = engine.state()
        for key in ("running", "uptime_s", "override", "capture", "position",
                    "localization", "combat", "counters", "threads",
                    "diagnostics", "errors", "map"):
            self.assertIn(key, st)
        self.assertFalse(st["running"])

    def test_capture_and_main_loops_run(self):
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.4)
        st = engine.state()
        engine.stop()
        self.assertGreater(st["counters"]["capture_ticks"], 0)
        self.assertGreater(st["counters"]["main_ticks"], 0)

    def test_loc_degradation_is_reported_not_fatal(self):
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.15)
        st = engine.state()
        engine.stop()
        self.assertIsNotNone(st["localization"])
        self.assertEqual(st["localization"].get("source"), "fake")


class TestPreviewLease(unittest.TestCase):
    def test_lease_expires(self):
        engine, *_ = make_engine()
        engine.acquire_preview_lease()
        self.assertTrue(engine._lease_valid())
        engine._lease_expiry = time.monotonic() - 1.0
        self.assertFalse(engine._lease_valid())

    def test_release_clears_lease(self):
        engine, *_ = make_engine()
        engine.acquire_preview_lease()
        engine.release_preview_lease()
        self.assertFalse(engine._lease_valid())

    def test_no_lease_no_jpeg(self):
        """无人观看时必须零 JPEG 编码（零空闲浪费）。"""
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.3)
        engine.release_preview_lease()
        time.sleep(0.15)
        self.assertIsNone(engine.preview_jpeg())
        engine.stop()

    def test_lease_with_viewer_produces_frames(self):
        """持租约时应产出可解 JPEG，否则预览面板永远是黑的。"""
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.15)
        engine.acquire_preview_lease()
        got = None
        for _ in range(40):
            time.sleep(0.05)
            got = engine.preview_jpeg()
            if got:
                break
        engine.stop()
        if got is None:
            try:
                import cv2  # noqa: F401
            except ImportError:
                self.skipTest("cv2 不可用，跳过 JPEG 编码校验")
            self.fail("持租约期间未产出预览帧")
        self.assertEqual(got[:2], b"\xff\xd8")   # JPEG SOI 魔数


class TestOverrideSymmetry(unittest.TestCase):
    def test_override_enters_and_exits_cleanly(self):
        engine, hid, sender = make_engine()
        engine.start()
        time.sleep(0.15)
        engine.set_override(True, game_type="mini_game", phase="enter")
        st = engine.state()
        self.assertTrue(st["override"]["active"])
        self.assertTrue(hid.override_active)
        engine.set_override(False)
        st = engine.state()
        self.assertFalse(st["override"]["active"])
        self.assertFalse(hid.override_active)
        engine.stop()

    def test_override_releases_pressed_keys(self):
        """接管瞬间必须释放所有已按下按键，否则人会接管到一个「卡住」的角色。"""
        engine, hid, sender = make_engine()
        engine.start()
        time.sleep(0.1)
        hid.send_input([InputEvent(key="right", action=ACTION_DOWN)],
                       bypass_override=True)
        self.assertIn("right", hid._held_keys)
        engine.set_override(True)
        self.assertNotIn("right", hid._held_keys)
        self.assertIn(("right", "up"), sender.keys())
        engine.set_override(False)
        engine.stop()

    def test_override_clears_preview_lease(self):
        engine, *_ = make_engine()
        engine.acquire_preview_lease()
        engine.set_override(True)
        self.assertFalse(engine._lease_valid())
        engine.set_override(False)

    def test_override_is_idempotent(self):
        engine, *_ = make_engine()
        engine.set_override(True)
        engine.set_override(True)
        self.assertTrue(engine.state()["override"]["active"])
        engine.set_override(False)
        engine.set_override(False)
        self.assertFalse(engine.state()["override"]["active"])


class TestCommandWhitelist(unittest.TestCase):
    def test_unknown_action_rejected(self):
        engine, *_ = make_engine()
        res = engine.apply_command("system.exec", {"cmd": "rm -rf /"})
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("error"))

    def test_known_action_accepted(self):
        engine, *_ = make_engine()
        self.assertTrue(engine.apply_command("engine.pause", {})["ok"])
        self.assertTrue(engine.apply_command("engine.resume", {})["ok"])

    def test_pause_and_resume_toggle_running_work(self):
        engine, *_ = make_engine()
        engine.start()
        time.sleep(0.15)
        engine.apply_command("engine.pause", {})
        paused = engine.state()
        before = paused["counters"]["main_ticks"]
        time.sleep(0.25)
        after = engine.state()["counters"]["main_ticks"]
        engine.apply_command("engine.resume", {})
        engine.stop()
        self.assertLessEqual(after - before, 3)

    def test_release_all_is_accepted(self):
        engine, hid, sender = make_engine()
        engine.start()
        time.sleep(0.1)
        self.assertTrue(engine.apply_command("keys.release_all", {})["ok"])
        engine.stop()

    def test_nav_goal_without_graph_is_rejected(self):
        engine, *_ = make_engine()
        res = engine.apply_command("nav.goal", {"x": 100})
        self.assertFalse(res["ok"])
        self.assertTrue(res.get("error"))


class TestMinimapStatusFallback(unittest.TestCase):
    def test_status_reports_unavailable_reason(self):
        st = LocalizationStatus(available=False, source="none", reason="no canvas")
        self.assertFalse(st.available)
        self.assertIn("canvas", st.reason)

    def test_status_defaults(self):
        st = LocalizationStatus()
        self.assertFalse(st.available)
        self.assertEqual(st.source, "none")


class FakeOcrWorker:
    """注入式 OCR worker：记录提交、按队列返回预置结果。"""

    available = True

    def __init__(self):
        self.submitted = []
        self.queue = []
        self.closed = False

    def submit(self, image, **kwargs):
        self.submitted.append(image)
        return len(self.submitted)

    def poll(self):
        return self.queue.pop(0) if self.queue else None

    def close(self):
        self.closed = True


def make_override_engine(*, ocr_worker=None, mouse_sink=None, **cfg_kw):
    sender = FakeSender()
    hid = HidClient(backend="local", sender_fn=sender.send)
    cfg = RuntimeConfig(
        map_id="", vision_enabled=False, ocr_enabled=False,
        facing_enabled=False, autostart_combat=False,
        main_hz=120.0, capture_hz=120.0, override_port=0,
    )
    for key, value in cfg_kw.items():
        setattr(cfg, key, value)
    engine = RuntimeEngine(
        cfg,
        frame_source=FakeFrameSource(),
        hid_client=hid,
        localization=FakeLocalization(),
        ocr_worker=ocr_worker,
        override_mouse_sink=mouse_sink,
    )
    return engine, hid, sender


class TestOverrideServerWiring(unittest.TestCase):
    """Phase 6-2：接管 TCP 服务接到运行时编排器（此前完全断开）。"""

    def test_disabled_server_is_absent(self):
        engine, hid, _ = make_override_engine(override_enabled=False)
        engine.start()
        status = engine.override_status()
        self.assertFalse(status["enabled"])
        self.assertEqual(status["port"], 0)
        self.assertFalse(hid.override_active)
        engine.stop()

    def test_server_binds_ephemeral_port_and_shuts_down(self):
        engine, *_ = make_override_engine()
        engine.start()
        status = engine.override_status()
        self.assertTrue(status["enabled"])
        self.assertGreater(status["port"], 0)
        self.assertFalse(status["active"])
        port = status["port"]
        engine.stop()
        self.assertFalse(engine.override_status()["enabled"])
        # 端口必须已释放，否则下次启动会静默失效
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", port))
        finally:
            probe.close()

    def test_tcp_start_pauses_engine_and_end_resumes(self):
        engine, hid, _ = make_override_engine()
        engine.start()
        port = engine.override_status()["port"]
        conn = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        rw = conn.makefile("rwb")

        def send(obj):
            conn.sendall(json.dumps(obj).encode("utf-8") + b"\n")

        def recv():
            return json.loads(rw.readline())

        try:
            send({"op": "start", "ttl_ms": 5000, "game_type": "ox",
                  "phase": "intro", "id": 1})
            self.assertTrue(recv()["ok"])

            status = engine.state()["override"]
            self.assertTrue(status["active"])
            self.assertEqual(status["game_type"], "ox")
            self.assertEqual(status["phase"], "intro")
            self.assertEqual(status["session_seq"], 1)
            self.assertTrue(hid.override_active)
            self.assertFalse(engine._resume_event.is_set())   # 线程已挂起
            self.assertTrue(engine._grabber.is_paused)        # 抓帧已暂停
            self.assertFalse(engine._lease_valid())           # 预览租约已取消
            self.assertTrue(engine.frame_status()["override"])

            send({"op": "end", "id": 2})
            self.assertTrue(recv()["ok"])
            status = engine.state()["override"]
            self.assertFalse(status["active"])
            self.assertFalse(hid.override_active)
            self.assertTrue(engine._resume_event.is_set())
            self.assertFalse(engine._grabber.is_paused)
            self.assertFalse(engine.frame_status()["override"])
        finally:
            try:
                rw.close()
            except Exception:
                pass
            conn.close()
            engine.stop()

    def test_override_config_section_is_parsed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bot_config.json"
            path.write_text(
                json.dumps({"override_server": {"enabled": False, "host": "127.0.0.1",
                                                "port": 0, "watchdog_ms": 40}}),
                encoding="utf-8",
            )
            cfg = RuntimeConfig.from_json(path)
        self.assertFalse(cfg.override_enabled)
        self.assertEqual(cfg.override_port, 0)
        self.assertEqual(cfg.override_watchdog_ms, 40.0)

    def test_override_status_keys(self):
        engine, *_ = make_override_engine()
        status = engine.override_status()
        for key in ("active", "game_type", "phase", "started_at", "enabled",
                    "host", "port", "session_seq", "timeouts", "held_buttons"):
            self.assertIn(key, status)
        self.assertEqual(status["host"], "127.0.0.1")

    def test_injected_mouse_sink_is_used(self):
        """干跑注入 NullMouseSink：接管期间不得真的移动本机光标。"""
        from kvm.override_server import NullMouseSink

        sink = NullMouseSink()
        engine, *_ = make_override_engine(mouse_sink=sink)
        engine.start()
        try:
            self.assertIs(engine._override_server.mouse_sink, sink)
        finally:
            engine.stop()

    def test_override_survives_stop_without_thread_leak(self):
        engine, *_ = make_override_engine()
        engine.start()
        engine.set_override(True, game_type="ox", phase="play")
        engine.stop()
        self.assertFalse(engine.state()["override"]["active"])
        names = [t.name for t in threading.enumerate()]
        self.assertNotIn("kvm-override-watchdog", names)
        self.assertNotIn("kvm-override-mover", names)


class TestOcrDispatch(unittest.TestCase):
    """OCR 提交/回灌与接管期间的丢弃语义。"""

    def test_submits_when_needed_and_drops_stale_after_override(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy 不可用")
        ocr = FakeOcrWorker()
        engine, _, _ = make_override_engine(ocr_worker=ocr)
        # 不启动线程：直接注入状态栏读取器并固定帧尺寸，避免与主循环争抢提交
        engine._status_bar = StatusBarReader(StatusBarConfig())
        engine._frame_w, engine._frame_h = 64, 48
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        now = time.monotonic() + 5.0

        engine._tick_ocr(frame, now)
        self.assertEqual(len(ocr.submitted), 1)
        first_id = engine._ocr_last_request_id
        self.assertGreater(first_id, 0)

        # 接管：此前发出的结果必须作废
        engine.set_override(True, game_type="ox", phase="play")
        self.assertEqual(engine._ocr_block_before, first_id)
        ocr.queue.append(
            SimpleNamespace(request_id=first_id, ok=True,
                            lines=(SimpleNamespace(text="HP 1234 / 1234"),))
        )
        engine._tick_ocr(frame, now + 5.0)
        self.assertEqual(engine._ocr_dropped, 1)
        # 接管期间不得再提交
        self.assertEqual(len(ocr.submitted), 1)

        engine.set_override(False)
        # 恢复后新请求正常回灌
        engine._tick_ocr(frame, now + 20.0)
        self.assertEqual(len(ocr.submitted), 2)
        new_id = engine._ocr_last_request_id
        ocr.queue.append(
            SimpleNamespace(request_id=new_id, ok=True,
                            lines=(SimpleNamespace(text="HP 900 / 1000"),))
        )
        engine._tick_ocr(frame, now + 21.0)
        self.assertEqual(engine._ocr_dropped, 1)   # 只丢弃了那一条陈旧结果
        self.assertGreater(engine._status_bar.calibration.hp_max, 0)

    def test_roi_image_returns_none_without_frame_dims(self):
        engine, *_ = make_override_engine()
        engine._frame_w, engine._frame_h = 0, 0
        self.assertIsNone(engine._status_roi_image(object()))


if __name__ == "__main__":
    unittest.main()
