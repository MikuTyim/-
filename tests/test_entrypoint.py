"""run_bot.py（Phase 8-1 优雅入口）单元测试。

覆盖四层，全部零实机：

1. **CLI 与覆盖语义**：默认值、非法枚举拒绝、``apply_overrides`` 的逐项映射，
   以及「未指定即不改配置」的边界；
2. **预检**：真实配置 + 样例地图应整体通过；缺物理档位/地图不可解析/缺地图
   ID 必须致命；端口被占用必须报「不可用」而不是「可绑定」（Windows 上
   ``SO_REUSEADDR`` 会让后者假通过，本项即该缺陷的回归锁）；
3. **信号与停机**：处理器安装/首次置 ``stop``、二次置 ``force``；``graceful_stop``
   在 Web 关闭抛异常、引擎 stop 抛异常、终态读取抛异常三种情况下都必须
   继续走到释放与终态，且顺序始终是「先 Web 后引擎」；
4. **端到端**：``--selfcheck`` 退出码、干跑 ``--duration`` 后 ``EXIT_OK`` 且无
   线程残留、预检失败返回 ``EXIT_PREFLIGHT``。
"""

import contextlib
import io
import json
import signal
import socket
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import run_bot
from run_bot import (
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_SELFCHECK,
    apply_overrides,
    build_parser,
    format_status,
    graceful_stop,
    install_signal_handlers,
    preflight,
    probe_loopback_port,
)
from web.runtime_engine import RuntimeConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = PROJECT_ROOT / "map_data" / "samples"
REAL_CONFIG = PROJECT_ROOT / "config" / "bot_config.json"
MAP_ID = 100040100


def parse(*argv):
    return build_parser().parse_args(list(argv))


def base_config() -> RuntimeConfig:
    """真实配置 + 样例地图，用于预检与干跑。"""
    cfg = RuntimeConfig.from_json(str(REAL_CONFIG))
    cfg.map_id = MAP_ID
    cfg.map_root = str(SAMPLES)
    cfg.physics_path = str(PROJECT_ROOT / "config" / "physics_profile.json")
    cfg.vision_enabled = False
    cfg.localization_enabled = False
    cfg.override_enabled = False
    return cfg


class TestCli(unittest.TestCase):
    def test_defaults(self):
        args = parse()
        self.assertIsNone(args.map_id)
        self.assertEqual(args.duration, 0.0)
        self.assertIsNone(args.web_port)
        self.assertFalse(args.no_web)
        self.assertFalse(args.no_override)
        self.assertFalse(args.selfcheck)
        self.assertEqual(args.config, str(PROJECT_ROOT / "config" / "bot_config.json"))

    def test_choices_reject_unknown_backend(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse("--hid-backend", "usb")
            with self.assertRaises(SystemExit):
                parse("--canvas-source", "remote")

    def test_uses_metavar_defaults_without_side_effects(self):
        args = parse("--dry-run", "--duration", "1.5", "--status-interval", "0")
        self.assertTrue(args.dry_run)
        self.assertEqual(args.duration, 1.5)
        self.assertEqual(args.status_interval, 0.0)


class TestApplyOverrides(unittest.TestCase):
    def test_maps_every_field(self):
        cfg = base_config()
        cfg.override_enabled = True
        args = parse(
            "--map-id", "200000000",
            "--map-root", "/tmp/maps",
            "--physics", "/tmp/physics.json",
            "--shm-name", "shm_test",
            "--work-width", "1920",
            "--work-height", "1080",
            "--hid-backend", "tcp",
            "--hid-host", "10.0.0.2",
            "--hid-port", "9000",
            "--hid-token", "secret",
            "--canvas-source", "synthesized",
            "--no-vision",
            "--no-localization",
            "--auto-combat",
            "--ocr",
            "--override-port", "25099",
            "--no-override",
        )
        out = apply_overrides(cfg, args)
        self.assertEqual(out.map_id, 200000000)
        self.assertEqual(out.map_root, "/tmp/maps")
        self.assertEqual(out.physics_path, "/tmp/physics.json")
        self.assertEqual(out.shm_name, "shm_test")
        self.assertEqual(out.work_width, 1920)
        self.assertEqual(out.work_height, 1080)
        self.assertEqual(out.hid_backend, "tcp")
        self.assertEqual(out.hid_host, "10.0.0.2")
        self.assertEqual(out.hid_port, 9000)
        self.assertEqual(out.hid_token, "secret")
        self.assertEqual(out.canvas_source, "synthesized")
        self.assertFalse(out.vision_enabled)
        self.assertFalse(out.localization_enabled)
        self.assertTrue(out.autostart_combat)
        self.assertTrue(out.ocr_enabled)
        self.assertEqual(out.override_port, 25099)
        self.assertFalse(out.override_enabled)

    def test_absent_flags_leave_config_untouched(self):
        cfg = base_config()
        before = (cfg.map_id, cfg.map_root, cfg.hid_backend, cfg.override_port,
                  cfg.autostart_combat, cfg.ocr_enabled, cfg.override_enabled)
        out = apply_overrides(cfg, parse())
        after = (out.map_id, out.map_root, out.hid_backend, out.override_port,
                 out.autostart_combat, out.ocr_enabled, out.override_enabled)
        self.assertEqual(before, after)

    def test_web_config_disabled_and_port_override(self):
        self.assertIsNone(run_bot.build_web_config(parse("--no-web")))
        wcfg = run_bot.build_web_config(parse("--web-port", "0"))
        self.assertEqual(wcfg.port, 0)
        self.assertTrue(Path(wcfg.static_root).is_absolute())


class TestFormatStatus(unittest.TestCase):
    def test_renders_all_sections(self):
        st = {
            "capture": {"fps": 58.4},
            "localization": {"source": "minimap"},
            "position": {"wx": 1234.5, "wy": -87.25},
            "combat": {"state": "patrol", "sweep_index": 2, "waypoint_total": 9},
            "status": {"hp_pct": 91.3},
            "vision": {"mobs": 3},
            "counters": {"main_ticks": 42, "cmds_executed": 7},
        }
        line = format_status(st)
        self.assertIn("cap= 58.4Hz", line)
        self.assertIn("main=  42", line)
        self.assertIn("pos=(", line)
        self.assertIn("1234.5", line)
        self.assertIn("-87.2", line)
        self.assertIn("combat=patrol", line)
        self.assertIn("wp=2/9", line)
        self.assertIn("cmd=   7", line)

    def test_missing_sections_never_raise(self):
        for st in ({}, {"capture": None}, {"combat": {}, "status": {}}):
            line = format_status(st)
            self.assertIn("cap=", line)
            self.assertIn("combat=", line)


class TestPortProbe(unittest.TestCase):
    def test_free_port_is_available(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        finally:
            sock.close()
        ok, detail = probe_loopback_port(port, "127.0.0.1")
        self.assertTrue(ok, detail)

    def test_occupied_port_is_reported_unavailable(self):
        """Windows 上 SO_REUSEADDR 会让「占用」假通过，本项锁定无该选项。"""
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            ok, detail = probe_loopback_port(port, "127.0.0.1")
            self.assertFalse(ok, f"占用端口被误报为可用: {detail}")
            self.assertIn("不可用", detail)
        finally:
            listener.close()

    def test_zero_means_random(self):
        ok, detail = probe_loopback_port(0)
        self.assertTrue(ok)
        self.assertIn("随机端口", detail)

    def test_invalid_port_is_unavailable_not_raise(self):
        ok, detail = probe_loopback_port(-1)
        self.assertFalse(ok)
        self.assertIn("不可用", detail)


class TestPreflight(unittest.TestCase):
    def test_dry_run_with_real_map_passes(self):
        ok, lines, fatal = preflight(base_config(), dry_run=True)
        text = "\n".join(lines)
        self.assertTrue(ok, text)
        self.assertEqual(fatal, [])
        self.assertIn("地图解析", text)
        self.assertIn("干跑跳过", text)
        self.assertIn("已禁用", text)          # 接管服务（cfg 已关闭）

    def test_missing_map_id_is_fatal_without_autodetect(self):
        """没有 --map-id 且关闭自动识别时必须拦下：否则会静默跑一个无地图 bot。"""
        cfg = base_config()
        cfg.map_id = ""
        cfg.map_autodetect = False
        ok, lines, fatal = preflight(cfg, dry_run=True)
        self.assertFalse(ok)
        self.assertIn("目标地图 ID", fatal)

    def test_missing_map_id_with_autodetect_warns_only(self):
        """开启标题自动识别后，无 map-id 不阻断启动（--map-id 仍可兜底）。"""
        cfg = base_config()
        cfg.map_id = ""
        cfg.map_autodetect = True
        cfg.map_title_enabled = True
        ok, lines, fatal = preflight(cfg, dry_run=True)
        text = "\n".join(lines)
        self.assertTrue(ok, text)
        self.assertEqual(fatal, [])
        self.assertIn("自动识别", text)

    def test_readonly_skips_weights_check(self):
        """只读体检关闭视觉推理，权重缺失不应出现在预检里。"""
        cfg = base_config()
        cfg.readonly_mode = True
        cfg.vision_enabled = False
        # dry_run=False：SHM/HID 会各自报错（本机无写入端），这里只关心视觉分支。
        _, lines, _ = preflight(cfg, dry_run=False)
        text = "\n".join(lines)
        self.assertIn("只读体检", text)
        self.assertNotIn("YOLO 权重", text)

    def test_unloadable_map_is_fatal(self):
        cfg = base_config()
        cfg.map_id = 999999
        ok, _, fatal = preflight(cfg, dry_run=True)
        self.assertFalse(ok)
        self.assertIn("地图解析", fatal)

    def test_missing_physics_profile_is_fatal(self):
        cfg = base_config()
        cfg.physics_path = str(PROJECT_ROOT / "config" / "no_such_physics.json")
        ok, _, fatal = preflight(cfg, dry_run=True)
        self.assertFalse(ok)
        self.assertIn("物理档位文件", fatal)

    def test_web_port_random_and_busy(self):
        ok, lines, _ = preflight(base_config(), dry_run=True, web_port=0)
        self.assertTrue(ok)
        self.assertIn("随机端口", "\n".join(lines))

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            busy = listener.getsockname()[1]
            ok2, lines2, fatal2 = preflight(base_config(), dry_run=True, web_port=busy)
            text = "\n".join(lines2)
            self.assertTrue(ok2, "端口占用不应阻断启动")
            self.assertEqual(fatal2, [])
            self.assertIn("Web 端口", text)
            self.assertIn("不可用", text)
            self.assertNotIn(f"127.0.0.1:{busy} 可绑定", text)
        finally:
            listener.close()

    def test_missing_static_root_warns_only(self):
        ok, lines, _ = preflight(
            base_config(), dry_run=True, web_port=0,
            web_static=str(PROJECT_ROOT / "web" / "no_such_static"),
        )
        self.assertTrue(ok)
        self.assertIn("缺失", "\n".join(lines))


class TestSignalHandlers(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is not None:
                self._saved[sig] = signal.getsignal(sig)

    def tearDown(self):
        for sig, handler in self._saved.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, RuntimeError):
                pass

    def test_first_signal_stops_second_forces(self):
        stop, force = threading.Event(), threading.Event()
        with contextlib.redirect_stdout(io.StringIO()):
            installed = install_signal_handlers(stop, force)
        self.assertTrue(installed, "至少应安装 SIGINT/SIGTERM 之一")
        handler = signal.getsignal(getattr(signal, "SIGINT", signal.SIGTERM))
        self.assertTrue(callable(handler))

        with contextlib.redirect_stdout(io.StringIO()):
            handler(2, None)
        self.assertTrue(stop.is_set())
        self.assertFalse(force.is_set())

        with contextlib.redirect_stdout(io.StringIO()):
            handler(2, None)
        self.assertTrue(force.is_set(), "二次信号必须升级为快速停机")

    def test_works_without_force_flag(self):
        stop = threading.Event()
        with contextlib.redirect_stdout(io.StringIO()):
            install_signal_handlers(stop)
            handler = signal.getsignal(getattr(signal, "SIGINT", signal.SIGTERM))
            handler(15, None)
            handler(15, None)
        self.assertTrue(stop.is_set())

    def test_non_main_thread_is_tolerated(self):
        stop = threading.Event()
        result = {}

        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                result["installed"] = install_signal_handlers(stop)

        th = threading.Thread(target=run)
        th.start()
        th.join(5)
        self.assertEqual(result.get("installed"), [])
        self.assertFalse(stop.is_set())


class _FakeEngine:
    def __init__(self, recorder=None, *, stop_raises=False, state_raises=False):
        self.recorder = recorder
        self.stop_raises = stop_raises
        self.state_raises = state_raises
        self.stop_calls = []

    def stop(self, timeout=3.0):
        self.stop_calls.append(timeout)
        if self.recorder is not None:
            self.recorder.append(("engine.stop", timeout))
        if self.stop_raises:
            raise RuntimeError("stop boom")

    def state(self):
        if self.recorder is not None:
            self.recorder.append(("engine.state", None))
        if self.state_raises:
            raise RuntimeError("state boom")
        return {"uptime_s": 1.5, "threads": {"main": False}}


class _FakeWeb:
    def __init__(self, recorder=None, *, raises=False):
        self.recorder = recorder
        self.raises = raises
        self.calls = []

    def shutdown(self, timeout=3.0):
        self.calls.append(timeout)
        if self.recorder is not None:
            self.recorder.append(("web.shutdown", timeout))
        if self.raises:
            raise OSError("web boom")


class TestGracefulStop(unittest.TestCase):
    def test_order_is_web_then_engine(self):
        rec = []
        final = graceful_stop(_FakeWeb(rec), _FakeEngine(rec), timeout=1.25)
        self.assertEqual([c[0] for c in rec], ["web.shutdown", "engine.stop", "engine.state"])
        self.assertEqual(final["uptime_s"], 1.5)
        self.assertEqual(rec[0][1], 1.25)
        self.assertEqual(rec[1][1], 1.25)

    def test_web_failure_still_stops_engine(self):
        eng = _FakeEngine(stop_raises=False)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            final = graceful_stop(_FakeWeb(raises=True), eng)
        self.assertEqual(eng.stop_calls, [3.0])
        self.assertEqual(final["threads"], {"main": False})
        self.assertIn("Web 停机异常", buf.getvalue())

    def test_engine_failure_still_returns_state(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            final = graceful_stop(None, _FakeEngine(stop_raises=True))
        self.assertIn("引擎停机异常", buf.getvalue())
        self.assertEqual(final["uptime_s"], 1.5)

    def test_state_failure_returns_empty(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            final = graceful_stop(None, _FakeEngine(state_raises=True))
        self.assertEqual(final, {})
        self.assertIn("终态读取失败", buf.getvalue())


class TestMainEntrypoint(unittest.TestCase):
    def setUp(self):
        self._saved = {}
        for name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, name, None)
            if sig is not None:
                self._saved[sig] = signal.getsignal(sig)

    def tearDown(self):
        for sig, handler in self._saved.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, RuntimeError):
                pass

    def test_selfcheck_exit_code(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run_bot.main(["--selfcheck"])
        out = buf.getvalue()
        self.assertEqual(code, EXIT_OK, out[-800:])
        self.assertIn("结论：通过", out)
        self.assertIn("隔离扫描", out)

    def test_selfcheck_failure_exit_code(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "kvm").mkdir()
            (Path(tmp) / "kvm" / "bad.py").write_text(
                "def f(p):\n    return p.ReadProcessMemory(1, 2, 3, 4, 5)\n",
                encoding="utf-8",
            )
            with mock.patch.object(run_bot, "PROJECT_ROOT", Path(tmp)):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = run_bot.main(["--selfcheck"])
            self.assertEqual(code, EXIT_SELFCHECK, buf.getvalue()[-600:])
            self.assertIn("mem-oracle", buf.getvalue())

    def test_dry_run_duration_exits_clean(self):
        with TemporaryDirectory() as tmp:
            state_out = Path(tmp) / "final.json"
            argv = [
                "--dry-run",
                "--config", str(REAL_CONFIG),
                "--map-id", str(MAP_ID),
                "--map-root", str(SAMPLES),
                "--duration", "0.6",
                "--status-interval", "0",
                "--no-web",
                "--no-override",
                "--quiet",
                "--state-out", str(state_out),
            ]
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = run_bot.main(argv)
            out = buf.getvalue()
            self.assertEqual(code, EXIT_OK, out[-1200:])
            self.assertTrue(state_out.is_file(), out[-600:])
            final = json.loads(state_out.read_text(encoding="utf-8"))
            leftovers = [k for k, v in (final.get("threads") or {}).items() if v]
            self.assertEqual(leftovers, [], f"线程残留: {leftovers}")
            self.assertGreater(final["capture"]["frame_seq"], 0)
            self.assertIn("线程残留     : 无", out)

    def test_signal_stops_resident_run(self):
        """常驻模式下 SIGINT 必须让 main 返回，而不是挂死。

        用 ``signal.raise_signal`` 在进程内投递：它走的是真实 C 级信号路径，
        会执行我们安装的处理器；比 ``os.kill(pid, SIGINT)`` 安全（后者在
        Windows 上是 TerminateProcess，处理器根本不会被调用）。
        """
        argv = [
            "--dry-run", "--config", str(REAL_CONFIG),
            "--map-id", str(MAP_ID), "--map-root", str(SAMPLES),
            "--duration", "0",                    # 常驻
            "--status-interval", "0", "--no-web", "--no-override", "--quiet",
        ]
        timer = threading.Timer(1.5, lambda: signal.raise_signal(signal.SIGINT))
        timer.daemon = True
        started = time.monotonic()
        timer.start()
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = run_bot.main(argv)
        finally:
            timer.cancel()
        elapsed = time.monotonic() - started
        out = buf.getvalue()
        self.assertEqual(code, EXIT_OK, out[-1200:])
        self.assertIn("收到信号", out)
        self.assertLess(elapsed, 20.0, f"停机耗时 {elapsed:.1f}s，疑似挂死")
        self.assertIn("线程残留     : 无", out)

    def test_preflight_failure_short_circuits(self):
        argv = [
            "--dry-run", "--config", str(REAL_CONFIG),
            "--map-id", "999999", "--map-root", str(SAMPLES),
            "--no-web", "--no-override", "--duration", "0.1", "--quiet",
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = run_bot.main(argv)
        out = buf.getvalue()
        self.assertEqual(code, EXIT_PREFLIGHT, out[-800:])
        self.assertIn("预检失败", out)
        self.assertIn("地图解析", out)
        self.assertNotIn("装配引擎", out)


if __name__ == "__main__":
    unittest.main()
