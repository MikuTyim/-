"""kvm/override_server.py 单元测试：NullMouseSink + fake clock + 直接 handle_request。

覆盖 NDJSON 操作语义、TTL 钳制、owner/not_active/not_owner、
takeover session_seq、坐标映射、mover latest-wins、看门狗到期与断线恢复。
不监听真实端口、零实机、零第三方依赖。
"""

import json
import socket
import threading
import time
import unittest
from unittest import mock

from kvm.hid_client import ACTION_DOWN, HidClient, InputEvent
from kvm.override_server import (
    DEFAULT_OVERRIDE_PORT,
    KvmOverrideMover,
    KvmOverrideServer,
    NullMouseSink,
    TTL_DEFAULT_MS,
    TTL_MAX_MS,
    TTL_MIN_MS,
    map_coord,
)


class FakeClock:
    def __init__(self, value=1000.0):
        self.value = value
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            return self.value

    def advance(self, seconds):
        with self.lock:
            self.value += seconds


def make_server(*, clock=None):
    client = HidClient(backend="local", sender_fn=lambda evs: True)
    sink = NullMouseSink()
    clk = clock or FakeClock()
    server = KvmOverrideServer(
        client, mouse_sink=sink, clock=clk, watchdog_interval_s=0.01
    )
    return server, client, sink, clk


class TestMapCoord(unittest.TestCase):
    def test_formula_and_range(self):
        # (0+0.5)/1920*65535 -32768 = round(17.07)-32768 = -32751
        self.assertEqual(map_coord(0, 1920), -32751)
        self.assertEqual(map_coord(1919, 1920), 32750)
        self.assertGreaterEqual(map_coord(0, 1920), -32768)
        self.assertLessEqual(map_coord(1919, 1920), 32767)

    def test_clamp(self):
        self.assertEqual(map_coord(-100, 1920), map_coord(0, 1920))
        self.assertEqual(map_coord(99999, 1920), map_coord(1919, 1920))

    def test_bad_dim(self):
        with self.assertRaises(ValueError):
            map_coord(1, 0)


class TestKvmOverrideMover(unittest.TestCase):
    def test_latest_wins_and_no_duplicate_send(self):
        sent = []
        mover = KvmOverrideMover(send_fn=lambda c: sent.append(c) or True)
        mover.submit((10, 10, 100, 100))
        mover.submit((20, 20, 100, 100))  # 覆盖
        self.assertTrue(mover.has_pending())
        coord = mover.drain()
        self.assertEqual(coord, (20, 20, 100, 100))
        self.assertIsNone(mover.drain())
        self.assertEqual(sent, [])  # drain 只取不发送

    def test_clear_pending(self):
        mover = KvmOverrideMover(send_fn=lambda c: True)
        mover.submit((1, 2, 3, 4))
        mover.clear_pending()
        self.assertFalse(mover.has_pending())

    def test_60hz_burst_coalesces_to_one_send(self):
        """60 Hz 连发 60 帧（16.7 ms/帧）只允许产生 1 次 HID 发送。

        合并语义是「最新坐标胜出」：游戏侧 60 Hz 上报，USB HID 轮询只有
        125 Hz~1 kHz，逐帧发送既无意义也会把实时性拖垮。
        """
        sent = []
        mover = KvmOverrideMover(send_fn=lambda c: sent.append(c) or True)
        for i in range(60):
            mover.submit((i, i * 2, 640, 480))
        self.assertTrue(mover.has_pending())
        self.assertEqual(mover.drain(), (59, 118, 640, 480))
        self.assertIsNone(mover.drain())
        self.assertEqual(len(sent), 0)


class TestOverrideProtocol(unittest.TestCase):
    def test_ping(self):
        server, *_ = make_server()
        resp = server.handle_request({"op": "ping", "id": 7}, conn_id=1)
        self.assertEqual(resp, {"id": 7, "ok": True})

    def test_control_ops_reject_when_inactive(self):
        server, *_ = make_server()
        resp = server.handle_request({"op": "move_px", "x": 1, "y": 1, "id": 9}, conn_id=1)
        self.assertEqual(resp["code"], "not_active")
        self.assertFalse(resp["ok"])

    def test_start_clamps_ttl_and_sets_state(self):
        server, client, sink, clk = make_server()
        resp = server.handle_request(
            {"op": "start", "ttl_ms": 999999, "game_type": "mushroom",
             "phase": "SELECT", "mouse_mode": "relative", "id": 1},
            conn_id=10,
        )
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["ttl_ms"], TTL_MAX_MS)
        self.assertEqual(resp["session_seq"], 1)
        self.assertTrue(client.override_active)
        self.assertTrue(client.override_pause_event.is_set())
        self.assertEqual(server.override_game_type, "mushroom")
        self.assertEqual(server.override_phase, "SELECT")
        self.assertEqual(server.override_started_at, clk())
        self.assertEqual(sink.mode, "relative")
        self.assertEqual(sink.prior_mode, "absolute")

    def test_start_default_ttl(self):
        server, *_ = make_server()
        resp = server.handle_request({"op": "start", "id": 1}, conn_id=1)
        self.assertEqual(resp["ttl_ms"], TTL_DEFAULT_MS)
        # 低于下限被钳制
        resp2 = server.handle_request({"op": "start", "ttl_ms": 1, "id": 2}, conn_id=1)
        self.assertEqual(resp2["ttl_ms"], TTL_MIN_MS)

    def test_not_owner_rejected(self):
        server, *_ = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        resp = server.handle_request(
            {"op": "move_px", "x": 5, "y": 5, "width": 10, "height": 10, "id": 2},
            conn_id=99,
        )
        self.assertEqual(resp["code"], "not_owner")

    def test_move_px_sync_and_noreply(self):
        server, client, sink, clk = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        resp = server.handle_request(
            {"op": "move_px", "x": 0, "y": 0, "width": 1920, "height": 1080, "id": 2},
            conn_id=10,
        )
        self.assertTrue(resp["ok"])
        self.assertEqual(len(sink.moves), 1)
        self.assertEqual(sink.moves[0], (map_coord(0, 1920), map_coord(0, 1080)))

        # noreply 快路径：零回包 + 进入合并队列
        out = server.handle_request(
            {"op": "move_px", "x": 100, "y": 200, "width": 1920,
             "height": 1080, "noreply": True},
            conn_id=10,
        )
        self.assertIsNone(out)
        self.assertTrue(server._mover.has_pending())

    def test_mouse_ops_and_release_all(self):
        server, client, sink, clk = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        self.assertTrue(server.handle_request(
            {"op": "mouse_down", "button": "left", "id": 2}, conn_id=10)["ok"])
        self.assertIn("left", server.snapshot().held_buttons)
        self.assertTrue(server.handle_request(
            {"op": "click", "button": "right", "id": 3}, conn_id=10)["ok"])
        self.assertTrue(server.handle_request(
            {"op": "release_all", "id": 4}, conn_id=10)["ok"])
        self.assertEqual(server.snapshot().held_buttons, set())

    def test_end_resumes_bot(self):
        server, client, sink, clk = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        self.assertTrue(server.handle_request({"op": "end", "id": 2}, conn_id=10)["ok"])
        self.assertFalse(client.override_active)
        self.assertTrue(client.override_resume_event.is_set())
        self.assertFalse(client.override_pause_event.is_set())
        self.assertFalse(server.override_active)
        self.assertEqual(sink.restores, ["absolute"])

    def test_takeover_new_session_and_release_old(self):
        server, client, sink, clk = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        server.handle_request({"op": "mouse_down", "button": "left", "id": 2}, conn_id=10)
        resp = server.handle_request({"op": "start", "id": 3}, conn_id=20)
        self.assertEqual(resp["session_seq"], 2)
        self.assertEqual(server.snapshot().owner_id, 20)
        self.assertEqual(server.snapshot().held_buttons, set())

    def test_bot_pause_callback(self):
        calls = []
        client = HidClient(backend="local", sender_fn=lambda evs: True)
        server = KvmOverrideServer(
            client, mouse_sink=NullMouseSink(), clock=FakeClock(),
            bot_pause_callback=lambda on: calls.append(on),
        )
        server.handle_request({"op": "start", "id": 1}, conn_id=1)
        server.handle_request({"op": "end", "id": 2}, conn_id=1)
        self.assertEqual(calls, [True, False])


class TestWatchdogAndRecovery(unittest.TestCase):
    def test_ttl_expiry_auto_cleanup(self):
        clk = FakeClock()
        server, client, sink, _ = make_server(clock=clk)
        server.handle_request({"op": "start", "ttl_ms": 500, "id": 1}, conn_id=10)
        # 注册 owner socket 占位，避免断线判定干扰
        with server._clients_lock:
            server._owner_sockets[10] = mock.MagicMock()
        # 推进超过 TTL
        clk.advance(1.0)
        server._cleanup("ttl_expired")
        self.assertFalse(client.override_active)
        self.assertEqual(server.snapshot().timeouts, 1)

    def test_disconnect_cleanup(self):
        server, client, sink, clk = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        server._on_disconnect(10)
        self.assertFalse(client.override_active)
        self.assertFalse(server.override_active)

    def test_root_bind_rejected(self):
        client = HidClient(backend="local", sender_fn=lambda evs: True)
        with self.assertRaises(ValueError):
            KvmOverrideServer(client, host="0.0.0.0")


class TestProtocolHardening(unittest.TestCase):
    """收口轮补充：noreply 全量生效、畸形请求不杀线程、连锁接管模式、键盘释放。"""

    def test_noreply_applies_to_every_op(self):
        server, client, sink, _ = make_server()
        self.assertIsNone(
            server.handle_request({"op": "start", "id": 1, "noreply": True}, conn_id=10)
        )
        self.assertTrue(server.override_active)  # 确实执行了
        self.assertIsNone(
            server.handle_request(
                {"op": "mouse_down", "button": "left", "noreply": True}, conn_id=10
            )
        )
        self.assertIn("left", server.snapshot().held_buttons)
        self.assertIsNone(
            server.handle_request({"op": "end", "noreply": True}, conn_id=10)
        )
        self.assertFalse(server.override_active)

    def test_malformed_coord_rejected_but_session_survives(self):
        server, client, sink, _ = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        bad = server.handle_request(
            {"op": "move_px", "x": None, "y": 0, "width": 10, "height": 10, "id": 2},
            conn_id=10,
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["code"], "bad_request")
        nan = server.handle_request(
            {"op": "move_px", "x": float("nan"), "y": 0, "width": 10,
             "height": 10, "id": 3},
            conn_id=10,
        )
        self.assertEqual(nan["code"], "bad_request")
        zero = server.handle_request(
            {"op": "move_px", "x": 1, "y": 1, "width": 0, "height": 10, "id": 4},
            conn_id=10,
        )
        self.assertEqual(zero["code"], "bad_request")
        ok = server.handle_request(
            {"op": "move_px", "x": 5, "y": 5, "width": 10, "height": 10, "id": 5},
            conn_id=10,
        )
        self.assertTrue(ok["ok"])  # 会话仍然可用

    def test_non_dict_request_is_bad_request(self):
        server, *_ = make_server()
        self.assertEqual(server.handle_request(["ping"], conn_id=1)["code"], "bad_request")

    def test_click_releases_even_when_down_fails(self):
        class HalfSink(NullMouseSink):
            def down(self, button):
                return False

        client = HidClient(backend="local", sender_fn=lambda evs: True)
        sink = HalfSink()
        server = KvmOverrideServer(client, mouse_sink=sink, clock=FakeClock())
        server.handle_request({"op": "start", "id": 1}, conn_id=1)
        resp = server.handle_request(
            {"op": "click", "button": "left", "id": 2}, conn_id=1
        )
        self.assertFalse(resp["ok"])
        self.assertIn("left", sink.released)  # 抬起仍然下发

    def test_release_all_also_releases_keyboard(self):
        server, client, sink, _ = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        client.send_input(
            [InputEvent(key="right", action=ACTION_DOWN)], bypass_override=True
        )
        self.assertIn("right", client._held_keys)
        server.handle_request({"op": "release_all", "id": 2}, conn_id=10)
        self.assertNotIn("right", client._held_keys)

    def test_takeover_chain_keeps_original_mouse_mode(self):
        server, client, sink, _ = make_server()
        server.handle_request(
            {"op": "start", "id": 1, "mouse_mode": "relative"}, conn_id=10
        )
        self.assertEqual(server._saved_mode, "absolute")
        server.handle_request(
            {"op": "start", "id": 2, "mouse_mode": "absolute"}, conn_id=20
        )
        # 第二层接管不得把「上一层的模式」当成原始模式
        self.assertEqual(server._saved_mode, "absolute")
        server.handle_request({"op": "end", "id": 3}, conn_id=20)
        self.assertEqual(sink.restores, ["absolute"])

    def test_stale_move_dropped_after_end(self):
        server, client, sink, _ = make_server()
        server.handle_request({"op": "start", "id": 1}, conn_id=10)
        server.handle_request({"op": "end", "id": 2}, conn_id=10)
        before = len(sink.moves)
        self.assertFalse(server._send_move((1, 1, 10, 10)))
        self.assertEqual(len(sink.moves), before)

    def test_watchdog_interval_clamped_to_spec(self):
        server, *_ = make_server()  # 注入 0.01，应收敛进 20-50ms
        self.assertGreaterEqual(server.watchdog_interval_s, 0.02)
        self.assertLessEqual(server.watchdog_interval_s, 0.05)

    def test_cleanup_if_expired_spares_fresh_session(self):
        clk = FakeClock()
        server, client, sink, _ = make_server(clock=clk)
        server.handle_request({"op": "start", "ttl_ms": 500, "id": 1}, conn_id=10)
        clk.advance(0.2)
        self.assertFalse(server._cleanup_if_expired())
        self.assertTrue(server.override_active)
        clk.advance(1.0)
        self.assertTrue(server._cleanup_if_expired())
        self.assertFalse(server.override_active)


class TestSocketTransport(unittest.TestCase):
    """真实回环 socket：验证 NDJSON 分帧、noreply 零回包与超长行回收。"""

    def setUp(self):
        self.client = HidClient(backend="local", sender_fn=lambda evs: True)
        self.server = KvmOverrideServer(
            self.client, mouse_sink=NullMouseSink(), port=0, clock=FakeClock()
        )
        self.server.start()
        self.assertTrue(self.server.bound_port > 0)
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.conn = socket.create_connection(
            ("127.0.0.1", self.server.bound_port), timeout=3.0
        )
        self.rw = self.conn.makefile("rwb")

    def tearDown(self):
        try:
            self.rw.close()
        except Exception:
            pass
        try:
            self.conn.close()
        except Exception:
            pass
        self.server.shutdown()
        self._thread.join(timeout=2.0)

    def _send(self, obj):
        self.conn.sendall(json.dumps(obj).encode("utf-8") + b"\n")

    def _recv(self):
        line = self.rw.readline()
        self.assertTrue(line.endswith(b"\n"))
        return json.loads(line)

    def test_ping_roundtrip(self):
        self._send({"op": "ping", "id": 11})
        self.assertEqual(self._recv(), {"id": 11, "ok": True})

    def test_noreply_produces_zero_bytes(self):
        self._send({"op": "ping", "id": 1, "noreply": True})
        self._send({"op": "ping", "id": 2})
        # 若 noreply 回了包，这里会先读到 id=1
        self.assertEqual(self._recv(), {"id": 2, "ok": True})

    def test_oversized_line_is_discarded_and_stream_resyncs(self):
        self.conn.sendall(b"x" * 70000)      # 超过 64KB 且无换行
        self.conn.sendall(b"\n")
        self._send({"op": "ping", "id": 77})
        self.assertEqual(self._recv(), {"id": 77, "ok": True})

    def test_start_end_over_the_wire(self):
        self._send({"op": "start", "ttl_ms": 5000, "game_type": "ox", "id": 1})
        resp = self._recv()
        self.assertTrue(resp["ok"])
        self.assertTrue(self.server.override_active)
        self.assertTrue(self.client.override_active)
        self._send({"op": "end", "id": 2})
        self.assertTrue(self._recv()["ok"])
        self.assertTrue(self.client.override_resume_event.is_set())

    def test_ttl_expiry_releases_without_end(self):
        """真实看门狗线程：漏发 end 且心跳停止时必须自动恢复机器人。"""
        client = HidClient(backend="local", sender_fn=lambda evs: True)
        server = KvmOverrideServer(client, mouse_sink=NullMouseSink(), port=0)
        server.start()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = socket.create_connection(("127.0.0.1", server.bound_port), timeout=3.0)
        rw = conn.makefile("rwb")
        try:
            conn.sendall(
                json.dumps({"op": "start", "ttl_ms": 500, "id": 1}).encode() + b"\n"
            )
            self.assertTrue(json.loads(rw.readline())["ok"])
            self.assertTrue(client.override_active)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and server.override_active:
                time.sleep(0.02)
            self.assertFalse(server.override_active)      # 看门狗已清理
            self.assertFalse(client.override_active)
            self.assertTrue(client.override_resume_event.is_set())
            self.assertGreaterEqual(server.snapshot().timeouts, 1)
        finally:
            try:
                rw.close()
            except Exception:
                pass
            conn.close()
            server.shutdown()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()