"""tests/test_web_server.py — Phase 7-1 本地控制平面单元测试。

覆盖四类硬性契约（无需真实 SHM / HID 网关 / 浏览器）：

1. **仅回环**：非回环绑定地址必须构造期失败；``Host`` / ``Origin`` /
   ``Sec-Fetch-Site`` 三重校验各自拒绝与放行。
2. **端点语义**：``/api/frame`` 的 ``200 / 204(未变) / 204+接管头 / 503`` 四态，
   小地图同构；``/api/topology`` 静态缓存与 ``?edges=0``；``/api/topology/live``
   动态字段。
3. **命令安全**：白名单、字段封闭、``NaN``/``Infinity`` 字面量与字符串拒绝、
   体积上限、Content-Type；
4. **生命周期**：静态资源白名单/CSP/ETag、方法限制、幂等关闭无线程残留。
"""

from __future__ import annotations

import http.client
import json
import math
import threading
import unittest
from pathlib import Path

from kvm.hid_client import HidClient
from map_data.map_loader import MapLoader
from navigation.platform_graph import build_platform_graph
from web.runtime_engine import RuntimeConfig, RuntimeEngine
from web.server import (
    ALLOWED_ACTIONS,
    WebConfig,
    WebControlServer,
    _contains_non_finite,
    _sanitize,
    create_server,
    is_loopback_host,
)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_ROOT = ROOT / "map_data" / "samples"
SAMPLE_MAP_ID = 100040100
JPEG = b"\xff\xd8\xff\xe0JFIF-fake-preview"


class RecordingSender:
    def __init__(self) -> None:
        self.batches: list = []
        self.lock = threading.Lock()

    def __call__(self, events):
        with self.lock:
            self.batches.append(list(events))
        return True

    def key_names(self):
        with self.lock:
            return [e.key for batch in self.batches for e in batch]


def make_engine(*, with_map: bool = False, with_frame: bool = True):
    """构造无副作用的引擎：local HID（no-op sender）、无视觉、无定位。"""
    sender = RecordingSender()
    hid = HidClient(backend="local", sender_fn=sender)
    cfg = RuntimeConfig(
        map_id="",
        vision_enabled=False,
        facing_enabled=False,
        localization_enabled=False,
        override_enabled=False,
        preview_hz=30.0,
    )
    engine = RuntimeEngine(cfg, hid_client=hid)
    engine._setup_physics()
    engine._setup_hid()
    if with_map:
        loader = MapLoader(str(SAMPLE_ROOT), feet_offset=engine._physics.feet_offset)
        engine._map = loader.load_map(SAMPLE_MAP_ID)
        engine._graph = build_platform_graph(engine._map, engine._physics)
        engine._setup_combat()
    if with_frame:
        engine._frame_w, engine._frame_h = 96, 72
        engine._frame_bgr = bytes([36] * (96 * 72 * 3))
        engine._frame_seq = 7
        engine._frame_at = engine._clock()
    return engine, sender


class ServerCase(unittest.TestCase):
    """共享一个服务实例的基类。"""

    with_map = False
    with_frame = True

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine, cls.sender = make_engine(
            with_map=cls.with_map, with_frame=cls.with_frame
        )
        cls.server = create_server(cls.engine, port=0)
        cls.server.start()
        cls.port = cls.server.bound_port

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()

    # -- HTTP helpers --------------------------------------------------
    def request(self, method, path, *, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=8)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
        finally:
            conn.close()

    def get_json(self, path, *, headers=None):
        status, head, body = self.request("GET", path, headers=headers)
        parsed = json.loads(body) if body else None
        return status, head, parsed

    def post_command(self, action, payload=None, *, headers=None, raw=None, ctype="application/json"):
        if raw is None:
            raw = json.dumps({"action": action, "payload": payload or {}}).encode()
        hdrs = {"Content-Type": ctype}
        hdrs.update(headers or {})
        status, head, body = self.request("POST", "/api/command", body=raw, headers=hdrs)
        try:
            parsed = json.loads(body) if body else None
        except ValueError:
            parsed = body
        return status, head, parsed


# ---------------------------------------------------------------------------
# 1) 回环与请求头
# ---------------------------------------------------------------------------
class TestLoopbackOnly(unittest.TestCase):
    def test_is_loopback_host(self):
        for host in ("127.0.0.1", "localhost", "LOCALHOST", "127.0.0.5", "::1", "[::1]"):
            self.assertTrue(is_loopback_host(host), host)
        for host in ("", "0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com",
                     "127.0.0.1.evil.com", "8.8.8.8"):
            self.assertFalse(is_loopback_host(host), host)

    def test_server_refuses_non_loopback_bind(self):
        engine, _ = make_engine(with_frame=False)
        for host in ("0.0.0.0", "192.168.1.5", "example.com", "::"):
            with self.assertRaises(ValueError, msg=host):
                WebControlServer(engine, WebConfig(host=host, port=0))

    def test_engine_required(self):
        with self.assertRaises(ValueError):
            WebControlServer(None, WebConfig(port=0))


class TestHeaderGuards(ServerCase):
    def test_missing_or_foreign_host_rejected(self):
        status, _, body = self.get_json("/api/state", headers={"Host": "evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(body["error"], "bad_host")

        status, _, body = self.get_json("/api/state", headers={"Host": f"127.0.0.1:{self.port + 1}"})
        self.assertEqual(status, 403)
        self.assertEqual(body["error"], "bad_host")

    def test_loopback_host_variants_allowed(self):
        for host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"LOCALHOST:{self.port}"):
            status, _, _ = self.get_json("/api/state", headers={"Host": host})
            self.assertEqual(status, 200, host)

    def test_origin_rules(self):
        bad = ("http://evil.example", "https://127.0.0.1:%d" % self.port,
               f"http://127.0.0.1:{self.port + 1}", "null", "file://")
        for origin in bad:
            status, _, body = self.get_json("/api/state", headers={"Origin": origin})
            self.assertEqual(status, 403, origin)
            self.assertEqual(body["error"], "bad_origin")

        status, _, _ = self.get_json(
            "/api/state", headers={"Origin": f"http://127.0.0.1:{self.port}"}
        )
        self.assertEqual(status, 200)

    def test_sec_fetch_site_rules(self):
        for site in ("cross-site", "same-site", "none-but-weird"):
            status, _, body = self.get_json("/api/state", headers={"Sec-Fetch-Site": site})
            self.assertEqual(status, 403, site)
            self.assertEqual(body["error"], "bad_fetch_site")
        for site in ("same-origin", "none"):
            status, _, _ = self.get_json("/api/state", headers={"Sec-Fetch-Site": site})
            self.assertEqual(status, 200, site)

    def test_guard_applies_to_command_too(self):
        status, _, body = self.post_command(
            "engine.pause", headers={"Origin": "http://evil.example"}
        )
        self.assertEqual(status, 403)
        self.assertEqual(body["error"], "bad_origin")


# ---------------------------------------------------------------------------
# 2) 状态 / 日志 / 拓扑
# ---------------------------------------------------------------------------
class TestStateAndLogs(ServerCase):
    def test_state_shape_and_web_block(self):
        status, head, body = self.get_json("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(head["content-type"], "application/json; charset=utf-8")
        self.assertEqual(head["x-content-type-options"], "nosniff")
        for key in ("running", "override", "capture", "position", "combat", "map", "counters"):
            self.assertIn(key, body)
        self.assertEqual(body["web"]["bound_port"], self.port)
        self.assertEqual(body["web"]["url"], f"http://127.0.0.1:{self.port}/")
        self.assertGreaterEqual(body["web"]["requests"], 1)

    def test_logs_limit_is_clamped(self):
        for limit, expected in ((0, 1), (5, 5), (10_000, 400)):
            status, _, body = self.get_json(f"/api/logs?limit={limit}")
            self.assertEqual(status, 200)
            self.assertLessEqual(len(body["lines"]), 400)
            self.assertEqual(body["limit"], expected)
        status, _, body = self.get_json("/api/logs?limit=abc")
        self.assertEqual(status, 200)
        self.assertEqual(body["limit"], 200)

    def test_logs_method_not_allowed(self):
        status, head, body = self.request("POST", "/api/logs", body=b"{}",
                                         headers={"Content-Type": "application/json"})
        self.assertEqual(status, 405)
        self.assertEqual(head["allow"], "GET")


class TestTopology(ServerCase):
    with_map = True

    def test_static_layers(self):
        status, _, body = self.get_json("/api/topology")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertGreater(len(body["platforms"]), 100)
        self.assertGreater(body["edges_total"], 0)
        self.assertLessEqual(len(body["edges"]), self.engine.EDGE_CAP)
        self.assertTrue(body["ropes"] and body["portals"])
        self.assertLess(body["bounds"]["left"], body["bounds"]["right"])
        self.assertLess(body["bounds"]["top"], body["bounds"]["bottom"])
        self.assertIn("feet_offset", body["physics"])
        self.assertEqual(body["map"]["id"], SAMPLE_MAP_ID)
        self.assertTrue(body["skills"]["single"]["reach_x"] > 0)
        self.assertTrue(body["waypoints"])

    def test_static_cache_identity(self):
        first = self.get_json("/api/topology")[2]
        second = self.get_json("/api/topology")[2]
        self.assertEqual(first, second)
        # 缓存键命中后不应重建：引擎内部返回同一个 dict 对象
        self.assertIs(self.engine.topology_static(), self.engine.topology_static())

    def test_edges_can_be_omitted(self):
        status, _, body = self.get_json("/api/topology?edges=0")
        self.assertEqual(status, 200)
        self.assertEqual(body["edges"], [])
        self.assertTrue(body["edges_omitted"])
        self.assertGreater(body["edges_total"], 0)

    def test_live_payload(self):
        status, _, body = self.get_json("/api/topology/live")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        for key in ("t", "seq", "override", "you", "nav", "route", "targets", "combat",
                    "capture", "view"):
            self.assertIn(key, body)
        self.assertEqual(body["you"]["feet_offset"], 56.0)
        self.assertEqual(body["view"]["width"], engine_width(self.engine))
        self.assertGreaterEqual(len(body["route"]), 0)
        # 15Hz 轮询的轻量性：动态载荷不含静态层
        self.assertNotIn("platforms", body)
        self.assertNotIn("edges", body)


def engine_width(engine: RuntimeEngine) -> int:
    return int(engine.config.work_width)


class TestNoMap(ServerCase):
    with_map = False

    def test_topology_degrades_without_map(self):
        status, _, body = self.get_json("/api/topology")
        self.assertEqual(status, 200)
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"], "no_map")

    def test_live_degrades_without_map(self):
        status, _, body = self.get_json("/api/topology/live")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertIsNone(body["you"]["wx"])
        self.assertIsNone(body["combat"])


# ---------------------------------------------------------------------------
# 3) 帧端点四态
# ---------------------------------------------------------------------------
class TestFrameEndpoints(ServerCase):
    def setUp(self):
        with self.engine._lease_lock:
            self.engine._preview_jpeg = JPEG
            self.engine._preview_seq = 11
            self.engine._preview_at = self.engine._clock()
        self.addCleanup(self.engine.set_override, False)

    def test_jpeg_then_unchanged(self):
        status, head, body = self.request("GET", "/api/frame")
        self.assertEqual(status, 200)
        self.assertEqual(head["content-type"], "image/jpeg")
        self.assertEqual(head["x-frame-seq"], "11")
        self.assertEqual(body, JPEG)

        status, head, body = self.request("GET", "/api/frame?seq=11")
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")
        self.assertEqual(head["x-frame-seq"], "11")
        self.assertNotIn("content-type", head)

    def test_override_returns_204_with_header(self):
        self.engine.set_override(True, game_type="ox_quiz", phase="play")
        for path in ("/api/frame", "/api/minimap_frame"):
            status, head, body = self.request("GET", path)
            self.assertEqual(status, 204, path)
            self.assertEqual(body, b"", path)
            self.assertEqual(head["x-override-active"], "1", path)

        status, _, body = self.get_json("/api/state")
        self.assertTrue(body["override"]["active"])
        self.assertEqual(body["override"]["game_type"], "ox_quiz")

        self.engine.set_override(False)
        # 接管开始时引擎会取消租约并清空预览缓存，恢复后由预览线程重新编码；
        # 本测试不跑编码线程，故手动重新“上帧”以验证端点恢复 200。
        with self.engine._lease_lock:
            self.engine._preview_jpeg = JPEG
            self.engine._preview_seq = 12
            self.engine._preview_at = self.engine._clock()
        status, head, body = self.request("GET", "/api/frame")
        self.assertEqual(status, 200)
        self.assertEqual(body, JPEG)

    def test_minimap_encodes_and_caches_by_seq(self):
        try:
            import cv2  # noqa: F401
        except Exception:
            self.skipTest("cv2 不可用")
        status, head, body = self.request("GET", "/api/minimap_frame")
        self.assertEqual(status, 200)
        self.assertEqual(head["content-type"], "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8"))
        seq = head["x-frame-seq"]

        status, head2, body2 = self.request("GET", f"/api/minimap_frame?seq={seq}")
        self.assertEqual(status, 204)
        self.assertEqual(body2, b"")

        # 同一帧再编码应命中缓存（返回同一字节对象内容）
        status, head3, body3 = self.request("GET", "/api/minimap_frame")
        self.assertEqual(status, 200)
        self.assertEqual(body3, body)


class TestWaitingFrame(ServerCase):
    with_frame = False

    def test_frame_and_minimap_waiting(self):
        for path in ("/api/frame", "/api/minimap_frame"):
            status, head, body = self.request("GET", path)
            self.assertEqual(status, 503, path)
            self.assertEqual(head["retry-after"], "1")
            payload = json.loads(body)
            self.assertEqual(payload["error"], "waiting")


# ---------------------------------------------------------------------------
# 4) 命令安全
# ---------------------------------------------------------------------------
class TestCommandSecurity(ServerCase):
    def test_unknown_action_rejected(self):
        for action in ("shell.exec", "keys.press", "", "combat"):
            status, _, body = self.post_command(action)
            self.assertEqual(status, 400, action)
            self.assertEqual(body["error"], "unknown_action")

    def test_allowlist_matches_engine_actions(self):
        engine, _ = make_engine(with_frame=False)
        for action in sorted(ALLOWED_ACTIONS):
            result = engine.apply_command(action, {})
            self.assertNotEqual(
                result.get("error"), "unknown_action", f"引擎不认识白名单动作 {action}"
            )

    def test_extra_fields_rejected(self):
        raw = json.dumps({"action": "engine.pause", "payload": {}, "extra": 1}).encode()
        status, _, body = self.post_command(None, raw=raw)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "unknown_field")

    def test_non_finite_literals_and_strings_rejected(self):
        raw = b'{"action":"nav.goal","payload":{"x":NaN}}'
        status, _, body = self.post_command(None, raw=raw)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_json")

        raw = b'{"action":"nav.goal","payload":{"x":Infinity}}'
        status, _, body = self.post_command(None, raw=raw)
        self.assertEqual(status, 400)

        for token in ("nan", "NaN", "inf", "-Infinity", " 1e9999"):
            status, _, body = self.post_command("physics.update", {"speed_pct": token})
            self.assertEqual(status, 400, token)
            self.assertEqual(body["error"], "non_finite", token)

    def test_payload_must_be_object(self):
        raw = json.dumps({"action": "engine.pause", "payload": [1, 2]}).encode()
        status, _, body = self.post_command(None, raw=raw)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_payload")

    def test_content_type_required(self):
        status, _, body = self.post_command("engine.pause", ctype="text/plain")
        self.assertEqual(status, 415)
        self.assertEqual(body["error"], "bad_content_type")

    def test_body_limits(self):
        status, _, body = self.post_command(None, raw=b"")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "empty_body")

        big = b'{"action":"engine.pause","payload":{"pad":"' + b"x" * 70000 + b'"}}'
        status, _, body = self.post_command(None, raw=big)
        self.assertEqual(status, 413)
        self.assertEqual(body["error"], "body_too_large")

    def test_malformed_json(self):
        for raw in (b"{", b"\xff\xfe", b"[]", b'"str"'):
            status, _, body = self.post_command(None, raw=raw)
            self.assertEqual(status, 400, raw[:8])
            self.assertEqual(body["error"], "bad_json")


class TestCommandBehaviour(ServerCase):
    with_map = True

    def test_combat_and_engine_commands(self):
        self.engine.set_override(False)
        self.engine._combat.set_auto_combat(False)
        status, _, body = self.post_command("combat.auto", {"enabled": True})
        self.assertEqual(status, 200)
        self.assertTrue(body["auto_combat"])

        status, _, body = self.post_command("combat.sweeps", {"sweeps": 3})
        self.assertEqual(status, 200)
        self.assertEqual(body["sweeps"], 3)

        status, _, body = self.post_command("combat.mode", {"mode": "single_only"})
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "single_only")

        status, _, body = self.post_command("combat.waypoints", {"ids": []})
        self.assertEqual(status, 200)
        self.assertEqual(body["waypoints"], [])

        status, _, body = self.post_command("combat.waypoints", {"all": True})
        self.assertEqual(status, 200)
        self.assertTrue(body["all"])
        self.assertTrue(body["waypoints"])

        status, _, body = self.post_command("engine.pause", {})
        self.assertEqual(status, 200)
        self.assertFalse(body["resumed"])
        status, _, body = self.post_command("engine.resume", {})
        self.assertTrue(body["resumed"])

    def test_physics_clamped(self):
        status, _, body = self.post_command("physics.update", {"speed_pct": 999,
                                                               "teleport_dist_x": 1})
        self.assertEqual(status, 200)
        self.assertEqual(body["physics"]["speed_pct"], 200.0)
        self.assertEqual(body["physics"]["teleport_dist_x"], 40.0)
        self.assertFalse(body["graph_rebuilt"])
        status, _, body = self.post_command("physics.update", {"speed_pct": 100,
                                                               "teleport_dist_x": 140})
        self.assertEqual(body["physics"]["speed_pct"], 100.0)

    def test_skills_update(self):
        status, _, body = self.post_command(
            "skills.update", {"slot": "single", "reach_x": 150, "cast_lock_ms": 300}
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["skills"]["single"]["reach_x"], 150.0)
        self.assertEqual(self.engine._combat.skills.single.reach_x, 150.0)

        status, _, body = self.post_command("skills.update", {"slot": "nope", "reach_x": 1})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_slot")

        status, _, body = self.post_command("skills.update", {"slot": "single", "reach_x": "abc"})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_reach_x")

    def test_vision_commands_without_pipeline(self):
        status, _, body = self.post_command("vision.config", {"target_fps": 20})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "no_vision")

        status, _, body = self.post_command("vision.facing", {"enabled": False})
        self.assertEqual(status, 200)
        self.assertFalse(body["enabled"])

    def test_vision_config_with_pipeline(self):
        from types import SimpleNamespace

        class FakePipeline:
            def __init__(self):
                self.config = SimpleNamespace(
                    target_fps=30.0, cap_fps_30=True, show_box_labels=True,
                    show_track_ids=True, keyframe_interval_s=0.125,
                )

            def set_config(self, **kwargs):
                allowed = {"target_fps", "cap_fps_30", "show_box_labels",
                           "show_track_ids", "keyframe_interval_s"}
                unknown = set(kwargs) - allowed
                if unknown:
                    raise ValueError(unknown)
                if "target_fps" in kwargs:
                    float(kwargs["target_fps"])   # 非数值 -> ValueError
                for key, value in kwargs.items():
                    setattr(self.config, key, value)
                return self.config

        original = self.engine._pipeline
        self.engine._pipeline = FakePipeline()
        self.addCleanup(setattr, self.engine, "_pipeline", original)
        try:
            status, _, body = self.post_command(
                "vision.config", {"target_fps": 45, "keyframe_interval_s": 0.2,
                                  "show_box_labels": False}
            )
            self.assertEqual(status, 200, body)
            self.assertEqual(body["target_fps"], 45.0)
            self.assertEqual(body["keyframe_interval_s"], 0.2)
            self.assertFalse(body["show_box_labels"])

            status, _, body = self.post_command("vision.config", {"target_fps": "abc"})
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "update_failed")

            # 非白名单键会被引擎忽略，等价于「没有可应用字段」
            status, _, body = self.post_command("vision.config", {"nope": 1})
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "no_fields")

            status, _, body = self.post_command("vision.config", {})
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "no_fields")
        finally:
            self.engine._pipeline = original

    def test_keys_test_blocked_during_override(self):
        self.engine.set_override(True, game_type="ox", phase="play")
        try:
            status, _, body = self.post_command("keys.test", {"key": "jump", "hold_ms": 40})
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "override_active")
        finally:
            self.engine.set_override(False)

        self.sender.batches.clear()
        status, _, body = self.post_command("keys.test", {"key": "jump", "hold_ms": 40})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertIn("jump", self.sender.key_names())

        status, _, body = self.post_command("keys.test", {"key": ""})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_key")


# ---------------------------------------------------------------------------
# 5) 静态资源 / 方法 / 生命周期
# ---------------------------------------------------------------------------
class TestStaticAndMethods(ServerCase):
    def test_index_served_with_csp(self):
        status, head, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(head["content-type"].startswith("text/html"))
        self.assertIn("default-src 'self'", head["content-security-policy"])
        self.assertEqual(head["x-frame-options"], "DENY")
        self.assertIn("KVM", body.decode("utf-8"))

    def test_assets_and_allowlist(self):
        status, head, body = self.request("GET", "/static/app.js")
        self.assertEqual(status, 200)
        self.assertTrue(head["content-type"].startswith("application/javascript"))
        self.assertIn(b"api/topology", body)

        status, _, _ = self.request("GET", "/static/style.css")
        self.assertEqual(status, 200)

        for path in ("/static/nope.js", "/static/../web/server.py",
                     "/static/..%2Fserver.py", "/static/", "/nope"):
            status, _, _ = self.request("GET", path)
            self.assertEqual(status, 404, path)

    def test_etag_revalidation(self):
        status, head, _ = self.request("GET", "/static/style.css")
        etag = head["etag"]
        self.assertTrue(etag)
        status, _, body = self.request("GET", "/static/style.css",
                                       headers={"If-None-Match": etag})
        self.assertEqual(status, 304)
        self.assertEqual(body, b"")

    def test_methods(self):
        status, head, _ = self.request("PUT", "/api/state", body=b"{}")
        self.assertEqual(status, 405)
        status, head, _ = self.request("OPTIONS", "/api/state")
        self.assertEqual(status, 405)
        self.assertEqual(head["allow"], "GET, POST")
        status, _, _ = self.request("GET", "/api/command")
        self.assertEqual(status, 405)

    def test_head_index_has_no_body(self):
        full_status, full_head, full_body = self.request("GET", "/")
        status, head, body = self.request("HEAD", "/")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(head["content-length"], str(len(full_body)))

    def test_request_counter_grows(self):
        before = self.server.info()["requests"]
        self.request("GET", "/api/state")
        self.assertGreaterEqual(self.server.info()["requests"], before + 1)


class TestLifecycle(unittest.TestCase):
    def test_shutdown_is_idempotent_and_leaves_no_thread(self):
        engine, _ = make_engine(with_frame=False)
        server = create_server(engine, port=0)
        port = server.start()
        self.assertTrue(server.serving)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/api/state")
            self.assertEqual(conn.getresponse().status, 200)
        finally:
            conn.close()
        server.shutdown()
        server.shutdown()
        self.assertFalse(server.serving)
        alive = [t.name for t in threading.enumerate() if t.name == "web-control"]
        self.assertEqual(alive, [])

    def test_config_from_json_tolerant(self):
        from tempfile import TemporaryDirectory

        cfg = WebConfig.from_json(ROOT / "config" / "bot_config.json")
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertGreater(cfg.port, 0)

        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            cfg = WebConfig.from_json(bad)
            self.assertEqual(cfg.port, 8080)
            missing = Path(tmp) / "missing.json"
            self.assertEqual(WebConfig.from_json(missing).host, "127.0.0.1")

            weird = Path(tmp) / "weird.json"
            weird.write_text(json.dumps({"web": {"host": "127.0.0.1", "port": "abc"}}),
                             encoding="utf-8")
            self.assertEqual(WebConfig.from_json(weird).port, 8080)


# ---------------------------------------------------------------------------
# 6) JSON 卫生
# ---------------------------------------------------------------------------
class TestJsonHygiene(unittest.TestCase):
    def test_sanitize_replaces_non_finite(self):
        out = _sanitize({"a": math.nan, "b": [math.inf, -math.inf, 1.5, 2],
                         "c": {"d": float("nan")}})
        self.assertIsNone(out["a"])
        self.assertEqual(out["b"], [None, None, 1.5, 2])
        self.assertIsNone(out["c"]["d"])
        # 必可序列化为严格 JSON
        json.dumps(out, allow_nan=False)

    def test_sanitize_handles_numpy_scalars(self):
        try:
            import numpy as np
        except Exception:
            self.skipTest("numpy 不可用")
        out = _sanitize({"f": np.float32(1.25), "i": np.int64(3), "bad": np.float64("nan")})
        self.assertEqual(out["f"], 1.25)
        self.assertEqual(out["i"], 3)
        self.assertIsNone(out["bad"])

    def test_contains_non_finite(self):
        self.assertTrue(_contains_non_finite({"x": math.nan}))
        self.assertTrue(_contains_non_finite([1, {"y": "Infinity"}]))
        self.assertFalse(_contains_non_finite({"x": 1.0, "s": "1e3", "b": True, "n": None}))
        # 深嵌套视为异常输入
        deep = {}
        node = deep
        for _ in range(30):
            node["k"] = {}
            node = node["k"]
        self.assertTrue(_contains_non_finite(deep))


if __name__ == "__main__":
    unittest.main()
