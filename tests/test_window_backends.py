"""tests/test_window_backends.py
单机窗口直采（kvm/window_capture.py）与本地键鼠（kvm/local_input.py）测试。

不依赖真实窗口、不注入任何按键：
* 窗口枚举/匹配用纯数据快照；
* 帧源用注入的 ``grab_fn``/``finder``；
* 键鼠后端用注入的 ``driver_impl`` 与 ``foreground_fn``；
* 预检用打桩的 ``probe_window`` / ``probe_local_input``，只验证分支走向。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np

from kvm.hid_client import InputEvent
from kvm.local_input import DRIVER_CHOICES, LocalInputBackend, VK_DEFAULT, resolve_driver
from kvm.window_capture import (
    GRABBERS,
    SCALE_MODES,
    WindowFrameSource,
    WindowInfo,
    match_window,
    scale_bgr,
)
from web.runtime_engine import RuntimeConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _win(hwnd, title, w=800, h=600, *, fg=False, minimized=False):
    return WindowInfo(
        hwnd=hwnd, title=title, client_w=w, client_h=h,
        window_rect=(0, 0, w, h), foreground=fg, minimized=minimized,
    )


class TestWindowMatching(unittest.TestCase):
    def test_keyword_is_case_insensitive(self):
        ws = [_win(1, "Moonlight - 192.168.1.8"), _win(2, "记事本")]
        self.assertEqual(match_window(ws, ["moonlight"]).hwnd, 1)
        self.assertEqual(match_window(ws, ["MOONLIGHT"]).hwnd, 1)

    def test_keyword_priority_follows_config_order(self):
        """先写的关键词先匹配：把游戏窗口名写在前面才不会被其它窗口抢走。"""
        ws = [_win(1, "Moonlight"), _win(2, "冒险岛怀旧服")]
        self.assertEqual(match_window(ws, ["冒险岛", "Moonlight"]).hwnd, 2)
        self.assertEqual(match_window(ws, ["Moonlight", "冒险岛"]).hwnd, 1)

    def test_foreground_wins_inside_same_keyword(self):
        ws = [_win(1, "Moonlight A", 1920, 1080), _win(2, "Moonlight B", 800, 600, fg=True)]
        self.assertEqual(match_window(ws, ["moonlight"]).hwnd, 2)

    def test_largest_window_wins_without_foreground(self):
        ws = [_win(1, "Moonlight A", 640, 480), _win(2, "Moonlight B", 1920, 1080)]
        self.assertEqual(match_window(ws, ["moonlight"]).hwnd, 2)

    def test_explicit_hwnd_overrides_keywords(self):
        ws = [_win(1, "Moonlight"), _win(2, "别的窗口")]
        self.assertEqual(match_window(ws, ["moonlight"], hwnd=2).hwnd, 2)
        self.assertIsNone(match_window(ws, ["moonlight"], hwnd=99))

    def test_zero_size_window_is_never_matched(self):
        ws = [_win(1, "Moonlight", 0, 0)]
        self.assertIsNone(match_window(ws, ["moonlight"]))

    def test_require_usable_false_keeps_minimized_window(self):
        """诊断路径要能报出“窗口在但已最小化”，而不是“找不到窗口”。"""
        ws = [_win(1, "Moonlight", 0, 0, minimized=True)]
        self.assertIsNone(match_window(ws, ["moonlight"]))
        hit = match_window(ws, ["moonlight"], require_usable=False)
        self.assertIsNotNone(hit)
        self.assertTrue(hit.minimized)

    def test_no_match_returns_none(self):
        self.assertIsNone(match_window([_win(1, "记事本")], ["moonlight"]))
        self.assertIsNone(match_window([], ["moonlight"]))


class TestScaleBgr(unittest.TestCase):
    def setUp(self):
        # 4x2 图像：左半红、右半绿（BGR）
        row = bytes([0, 0, 255]) * 2 + bytes([0, 255, 0]) * 2
        self.src = row * 2

    def test_stretch_hits_exact_target(self):
        out = scale_bgr(self.src, 4, 2, 8, 4, "stretch")
        self.assertEqual(len(out), 8 * 4 * 3)
        self.assertEqual(out, scale_bgr(self.src, 4, 2, 8, 4, "stretch"))

    def test_same_size_is_identity(self):
        self.assertIs(scale_bgr(self.src, 4, 2, 4, 2, "stretch"), self.src)

    def test_unknown_mode_falls_back_to_stretch(self):
        self.assertEqual(
            scale_bgr(self.src, 4, 2, 6, 3, "nonsense"),
            scale_bgr(self.src, 4, 2, 6, 3, "stretch"),
        )

    def test_fit_leaves_black_bars(self):
        # 4x2 -> 4x4：等比缩到 4x2，上下各一条黑边
        out = scale_bgr(self.src, 4, 2, 4, 4, "fit")
        arr = np.frombuffer(out, dtype=np.uint8).reshape(4, 4, 3)
        self.assertEqual(arr[0].tolist(), [[0, 0, 0]] * 4)
        self.assertEqual(arr[-1].tolist(), [[0, 0, 0]] * 4)
        self.assertNotEqual(arr[2].tolist()[0], [0, 0, 0])

    def test_crop_keeps_center_and_full_height(self):
        # 4x2 -> 2x2：按覆盖原则裁掉左右，保留一半宽度
        out = scale_bgr(self.src, 4, 2, 2, 2, "crop")
        arr = np.frombuffer(out, dtype=np.uint8).reshape(2, 2, 3)
        self.assertEqual(arr.shape, (2, 2, 3))

    def test_modes_are_declared(self):
        self.assertEqual(set(SCALE_MODES), {"stretch", "fit", "crop"})
        self.assertIn("auto", GRABBERS)


class _FakeFinder:
    def __init__(self, info=None):
        self.info = info
        self.calls = 0

    def __call__(self, keywords, hwnd=None):
        self.calls += 1
        return self.info


class TestWindowFrameSource(unittest.TestCase):
    def _source(self, *, grab_fn=None, size=(8, 6), target=(4, 3), **kw):
        info = _win(0x1234, "Moonlight", size[0], size[1], fg=True)
        finder = _FakeFinder(info)
        src = WindowFrameSource(
            width=target[0], height=target[1],
            grab_fn=grab_fn or (lambda i: bytes(size[0] * size[1] * 3)),
            finder=finder, **kw,
        )
        return src, finder

    def test_frame_is_scaled_to_target_grid(self):
        src, _ = self._source()
        frame = src.read_frame()
        self.assertIsNotNone(frame)
        self.assertEqual((frame.width, frame.height), (4, 3))
        self.assertEqual(len(frame.payload), 4 * 3 * 3)
        self.assertEqual(frame.source, "window")
        self.assertEqual(frame.seq, 1)
        self.assertEqual(src.read_frame().seq, 2)
        src.close()
        self.assertIsNone(src.read_frame())

    def test_cancel_event_stops_capture(self):
        import threading

        src, _ = self._source()
        ev = threading.Event()
        ev.set()
        self.assertIsNone(src.read_frame(ev))
        src.close()

    def test_tuple_payload_reports_real_source_size(self):
        def grab(_info):
            return (16, 8, bytes(16 * 8 * 3))

        src, _ = self._source(grab_fn=grab, target=(8, 4))
        frame = src.read_frame()
        self.assertEqual((frame.width, frame.height), (8, 4))
        self.assertEqual(len(frame.payload), 8 * 4 * 3)
        src.close()

    def test_bad_payload_is_rejected_not_raised(self):
        src, _ = self._source(grab_fn=lambda i: bytes(10))
        self.assertIsNone(src.read_frame())
        self.assertIn("expected", src.last_error or "")
        self.assertEqual(src.stats()["failures"], 1)
        src.close()

    def test_repeated_failure_drops_window_binding_for_rescan(self):
        src, finder = self._source(grab_fn=lambda i: None)
        for _ in range(3):
            self.assertIsNone(src.read_frame())
        self.assertIsNone(src.window_info)
        src.read_frame()  # 触发限速重扫
        self.assertGreaterEqual(finder.calls, 2)
        src.close()

    def test_stats_expose_binding(self):
        src, _ = self._source()
        src.read_frame()
        st = src.stats()
        self.assertEqual(st["backend"], "window")
        self.assertEqual(st["hwnd"], 0x1234)
        self.assertEqual(st["title"], "Moonlight")
        self.assertEqual(st["frames"], 1)
        self.assertEqual(st["target"], [4, 3])
        src.close()

    def test_missing_window_fails_fast_without_injection(self):
        from kvm.window_capture import WindowNotFoundError

        with self.assertRaises(WindowNotFoundError):
            WindowFrameSource(width=4, height=3, title_keywords=["没有这个窗口"])

    def test_injected_finder_returning_none_is_tolerated(self):
        src = WindowFrameSource(
            width=4, height=3,
            grab_fn=lambda i: bytes(4 * 3 * 3),
            finder=_FakeFinder(None),
        )
        self.assertIsNone(src.window_info)
        self.assertIsNone(src.read_frame())
        src.close()


class _FakeDriver:
    name = "fake"
    requires_foreground = True

    def __init__(self, ok=True, fail_keys=()):
        self.ok = ok
        self.fail_keys = set(fail_keys)
        self.calls = []

    def available(self):
        return True

    def key(self, vk, action, hold_ms=0):
        self.calls.append((vk, action, hold_ms))
        return self.ok and vk not in self.fail_keys

    def move(self, dx, dy):
        return True

    def click(self, button="left"):
        return True


class TestLocalInputBackend(unittest.TestCase):
    def _backend(self, *, fg=True, ok=True, fail_keys=(), require_foreground=True):
        drv = _FakeDriver(ok=ok, fail_keys=fail_keys)
        be = LocalInputBackend(
            driver_impl=drv,
            target_hwnd=0x1234,
            require_foreground=require_foreground,
            key_map={"attack": 0x11},
            foreground_fn=lambda hwnd: fg,
        )
        return be, drv

    def test_events_are_mapped_to_vk(self):
        be, drv = self._backend()
        events = [
            InputEvent(key="attack", action="down"),
            InputEvent(key="left", action="tap", hold_ms=60),
            InputEvent(key="attack", action="up"),
        ]
        self.assertTrue(be.send(events))
        self.assertEqual(
            [(vk, action) for vk, action, _ in drv.calls],
            [(0x11, "down"), (VK_DEFAULT["left"], "tap"), (0x11, "up")],
        )
        self.assertEqual(drv.calls[1][2], 60)
        self.assertEqual(len(be.sent), 3)

    def test_foreground_guard_drops_whole_batch(self):
        be, drv = self._backend(fg=False)
        self.assertFalse(be.send([InputEvent(key="attack", action="down")]))
        self.assertEqual(drv.calls, [])
        self.assertEqual(be.dropped_not_foreground, 1)
        self.assertIn("前台", be.last_error)

    def test_foreground_guard_can_be_disabled(self):
        be, drv = self._backend(fg=False, require_foreground=False)
        self.assertFalse(be.require_foreground)
        self.assertTrue(be.send([InputEvent(key="attack", action="tap")]))
        self.assertEqual(len(drv.calls), 1)

    def test_unknown_key_is_counted_not_raised(self):
        be, drv = self._backend()
        self.assertFalse(be.send([InputEvent(key="no_such_key", action="down")]))
        self.assertEqual(drv.calls, [])
        self.assertEqual(be.dropped_errors, 1)

    def test_driver_rejection_marks_failure(self):
        be, _ = self._backend(ok=False)
        self.assertFalse(be.send([InputEvent(key="attack", action="down")]))
        self.assertEqual(be.dropped_errors, 1)

    def test_resolve_vk_supports_numeric_and_char(self):
        be, _ = self._backend()
        self.assertEqual(be.resolve_vk("vk112"), 112)   # vk<十进制>
        self.assertEqual(be.resolve_vk("z"), ord("Z"))
        with self.assertRaises(ValueError):
            be.resolve_vk("")

    def test_stats_and_describe(self):
        be, _ = self._backend()
        st = be.stats()
        self.assertEqual(st["backend"], "local")
        self.assertEqual(st["driver"], "fake")
        self.assertEqual(st["target_hwnd"], 0x1234)
        self.assertTrue(st["available"])
        self.assertIn("driver=fake", be.describe())

    def test_mouse_helpers_delegate_to_driver(self):
        be, _ = self._backend()
        self.assertTrue(be.move(3, -2))
        self.assertTrue(be.click("right"))

    def test_driver_choices_and_auto_resolution(self):
        self.assertEqual(set(DRIVER_CHOICES), {"auto", "interception", "postmessage", "sendinput"})
        self.assertIn(resolve_driver("auto"), DRIVER_CHOICES)
        self.assertEqual(resolve_driver("postmessage", target_hwnd=1), "postmessage")
        self.assertEqual(resolve_driver("bogus"), resolve_driver("auto"))


class TestWindowConfig(unittest.TestCase):
    def _write(self, root: Path, payload: dict) -> Path:
        p = root / "bot_config.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_window_and_local_sections_are_parsed(self):
        with TemporaryDirectory() as td:
            p = self._write(Path(td), {
                "capture": {
                    "backend": "window",
                    "shm_name": "X",
                    "window": {
                        "title_keywords": ["Moonlight", "冒险岛"],
                        "hwnd": "0x10",
                        "width": 1366,
                        "height": 786,
                        "scale_mode": "fit",
                        "grabber": "dxcam",
                        "client_only": False,
                        "focus_on_start": True,
                        "dpi_aware": False,
                    },
                },
                "hid": {
                    "backend": "local",
                    "local": {
                        "driver": "interception",
                        "target_window": False,
                        "require_foreground": False,
                        "key_map": {"attack": "17", "bogus": "x"},
                    },
                },
            })
            cfg = RuntimeConfig.from_json(p)
        self.assertTrue(cfg.capture_is_window)
        self.assertEqual(cfg.window_size(), (1366, 786))
        self.assertEqual(cfg.window_title_keywords, ("Moonlight", "冒险岛"))
        self.assertEqual(cfg.window_hwnd, 0x10)
        self.assertEqual(cfg.window_scale_mode, "fit")
        self.assertEqual(cfg.window_grabber, "dxcam")
        self.assertFalse(cfg.window_client_only)
        self.assertTrue(cfg.window_focus_on_start)
        self.assertFalse(cfg.window_dpi_aware)
        self.assertEqual(cfg.hid_backend, "local")
        self.assertEqual(cfg.hid_local_driver, "interception")
        self.assertFalse(cfg.hid_local_target_window)
        self.assertFalse(cfg.hid_local_require_foreground)
        self.assertEqual(cfg.hid_key_map, {"attack": 17})

    def test_window_size_falls_back_to_work_grid(self):
        cfg = RuntimeConfig()
        cfg.capture_backend = "window"
        cfg.work_width, cfg.work_height = 1280, 720
        self.assertEqual(cfg.window_size(), (1280, 720))
        cfg.window_width, cfg.window_height = 1366, 786
        self.assertEqual(cfg.window_size(), (1366, 786))

    def test_shm_backend_is_not_window(self):
        cfg = RuntimeConfig()
        cfg.capture_backend = "shm"
        self.assertFalse(cfg.capture_is_window)

    def test_keywords_accept_comma_string(self):
        with TemporaryDirectory() as td:
            p = self._write(Path(td), {
                "capture": {"backend": "window", "window": {"title_keywords": "A, B ,"}}
            })
            cfg = RuntimeConfig.from_json(p)
        self.assertEqual(cfg.window_title_keywords, ("A", "B"))


class TestEngineWindowWiring(unittest.TestCase):
    """回归：窗口分支曾直接 return，导致帧源绑定成功但 _grabber 仍为 None。"""

    class _FakeSource:
        def __init__(self, **kw):
            self.width = int(kw["width"])
            self.height = int(kw["height"])
            self.source = "window"
            self.grabber_name = "fake"
            self.window_info = _win(0xABC, "Moonlight", 800, 600, fg=True)

        def read_frame(self, cancel_event=None):
            from kvm.shm_capture import FMT_BGR, CapturedFrame

            return CapturedFrame(
                seq=1, timestamp_ns=0, width=self.width, height=self.height,
                fmt_code=FMT_BGR, payload=bytes(self.width * self.height * 3),
            )

        def stats(self):
            return {"hwnd": 0xABC, "title": "Moonlight", "frames": 1}

        def close(self):
            pass

    def _cfg(self):
        cfg = RuntimeConfig()
        cfg.capture_backend = "window"
        cfg.window_width, cfg.window_height = 8, 6
        cfg.hid_backend = "local"
        cfg.map_id = 0
        cfg.override_enabled = False
        cfg.ocr_enabled = False
        cfg.vision_enabled = False
        return cfg

    def test_window_backend_also_builds_grabber(self):
        from web.runtime_engine import RuntimeEngine

        with mock.patch("kvm.window_capture.WindowFrameSource", self._FakeSource):
            engine = RuntimeEngine(self._cfg())
            self.assertTrue(engine._setup_capture())
        self.assertIsNotNone(engine._grabber, "窗口后端必须继续构造抓帧器")
        self.assertEqual((engine.config.work_width, engine.config.work_height), (8, 6))
        raw = engine._grabber.read_raw()
        self.assertIsNotNone(raw)
        self.assertEqual(len(raw), 8 * 6 * 3)
        self.assertEqual(engine._capture_status()["backend"], "window")

    def test_window_creation_failure_is_reported(self):
        from kvm.window_capture import WindowNotFoundError
        from web.runtime_engine import RuntimeEngine

        def boom(**kw):
            raise WindowNotFoundError("没有窗口")

        with mock.patch("kvm.window_capture.WindowFrameSource", side_effect=boom):
            engine = RuntimeEngine(self._cfg())
            self.assertFalse(engine._setup_capture())
        self.assertIsNone(engine._grabber)
        msgs = [d.get("message", "") for d in engine.state()["diagnostics"]]
        self.assertTrue(any("窗口直采失败" in m for m in msgs), msgs)


class TestPreflightWindowLocal(unittest.TestCase):
    """window+local 时预检不得再要求 SHM 与 24900 端口。"""

    def _cfg(self) -> RuntimeConfig:
        cfg = RuntimeConfig()
        cfg.map_id = 100040101
        cfg.map_root = str(PROJECT_ROOT / "map_data" / "maps_json")
        cfg.physics_path = str(PROJECT_ROOT / "config" / "physics_profile.json")
        cfg.vision_enabled = False
        cfg.override_enabled = False
        cfg.capture_backend = "window"
        cfg.window_title_keywords = ("Moonlight",)
        cfg.hid_backend = "local"
        return cfg

    def test_window_found_skips_shm_and_tcp(self):
        import run_bot

        fake_win = {"ok": True, "detail": "hwnd=0x1 'Moonlight'，客户区 1366x786", "hwnd": 1}
        fake_hid = {"ok": True, "detail": "driver=sendinput · 需前台", "require_foreground": True,
                    "foreground": True}
        with mock.patch("kvm.window_capture.probe_window", return_value=fake_win), \
                mock.patch("kvm.local_input.probe_local_input", return_value=fake_hid):
            ok, lines, fatal = run_bot.preflight(self._cfg(), dry_run=False)
        text = "\n".join(lines)
        self.assertTrue(ok, text)
        self.assertEqual(fatal, [])
        self.assertIn("目标窗口", text)
        self.assertIn("键鼠注入", text)
        self.assertNotIn("SHM 写入端", text)
        self.assertNotIn("HID 网关", text)

    def test_window_missing_is_fatal(self):
        import run_bot

        fake_win = {"ok": False, "detail": "未找到标题含 ['Moonlight'] 的窗口", "hwnd": 0}
        with mock.patch("kvm.window_capture.probe_window", return_value=fake_win):
            ok, lines, fatal = run_bot.preflight(self._cfg(), dry_run=False)
        self.assertFalse(ok)
        self.assertIn("目标窗口", fatal)
        self.assertNotIn("SHM 写入端", "\n".join(lines))

    def test_local_driver_unavailable_is_fatal(self):
        import run_bot

        fake_win = {"ok": True, "detail": "ok", "hwnd": 1}
        fake_hid = {"ok": False, "detail": "interception 驱动不可用", "require_foreground": True,
                    "foreground": True}
        with mock.patch("kvm.window_capture.probe_window", return_value=fake_win), \
                mock.patch("kvm.local_input.probe_local_input", return_value=fake_hid):
            ok, _, fatal = run_bot.preflight(self._cfg(), dry_run=False)
        self.assertFalse(ok)
        self.assertIn("键鼠注入", fatal)

    def test_background_window_warns_only(self):
        import run_bot

        fake_win = {"ok": True, "detail": "ok", "hwnd": 1}
        fake_hid = {"ok": True, "detail": "driver=sendinput", "require_foreground": True,
                    "foreground": False}
        with mock.patch("kvm.window_capture.probe_window", return_value=fake_win), \
                mock.patch("kvm.local_input.probe_local_input", return_value=fake_hid):
            ok, lines, fatal = run_bot.preflight(self._cfg(), dry_run=False)
        text = "\n".join(lines)
        self.assertTrue(ok, text)
        self.assertEqual(fatal, [])
        self.assertIn("键鼠前台", text)

    def test_shm_backend_still_checks_shm(self):
        import run_bot

        cfg = self._cfg()
        cfg.capture_backend = "shm"
        cfg.shm_name = "definitely_not_created_shm"
        ok, lines, fatal = run_bot.preflight(cfg, dry_run=False)
        self.assertFalse(ok)
        self.assertIn("SHM 写入端", fatal)


if __name__ == "__main__":
    unittest.main()
