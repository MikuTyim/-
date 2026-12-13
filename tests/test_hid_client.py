"""kvm/hid_client.py 单元测试：FakeSender + FakeSocket，零实机、零第三方依赖。"""

import json
import socket
import threading
import unittest
from unittest import mock

from kvm.hid_client import (
    ACTION_DOWN,
    ACTION_TAP,
    ACTION_UP,
    DEFAULT_HID_HOST,
    DEFAULT_HID_PORT,
    HidClient,
    InputEvent,
    LocalSendInputBackend,
    TcpHidGateway,
)


class TestInputEvent(unittest.TestCase):
    def test_valid_actions(self):
        for action in (ACTION_DOWN, ACTION_UP, ACTION_TAP):
            ev = InputEvent("left", action)
            self.assertEqual(ev.action, action)

    def test_rejects_bad_action_and_empty_key(self):
        with self.assertRaises(ValueError):
            InputEvent("left", "invalid")
        with self.assertRaises(ValueError):
            InputEvent("", ACTION_DOWN)


class TestLocalBackendHidClient(unittest.TestCase):
    def setUp(self):
        self.sent: list = []
        self.client = HidClient(backend="local", sender_fn=lambda evs: self._record(evs))

    def _record(self, evs):
        self.sent.append([(e.key, e.action) for e in evs])
        return True

    def test_defaults_and_shared_objects(self):
        self.assertIsInstance(self.client.hid_lock, type(threading.RLock()))
        self.assertFalse(self.client.override_active)
        self.assertFalse(self.client.human_paused)
        self.assertIsInstance(self.client.override_pause_event, threading.Event)
        self.assertIsInstance(self.client.override_resume_event, threading.Event)

    def test_send_input_atomic_combo(self):
        events = [InputEvent("right", ACTION_DOWN), InputEvent("jump", ACTION_TAP)]
        self.assertTrue(self.client.send_input(events))
        self.assertEqual(
            self.sent[-1], [("right", ACTION_DOWN), ("jump", ACTION_TAP)]
        )
        self.assertIn("right", self.client._held_keys)

    def test_release_all_clears_held(self):
        self.client.send_input([InputEvent("left", ACTION_DOWN)])
        self.assertTrue(self.client.release_all())
        self.assertEqual(self.sent[-1], [("left", ACTION_UP)])
        self.assertEqual(self.client._held_keys, set())

    def test_guard_drops_normal_actions_when_override(self):
        self.client.set_override(True)
        self.assertFalse(self.client.send_input([InputEvent("left", ACTION_DOWN)]))
        # bypass 应放行
        self.assertTrue(
            self.client.send_input(
                [InputEvent("left", ACTION_UP)], bypass_override=True
            )
        )
        self.client.set_override(False)

    def test_guard_drops_when_human_paused(self):
        self.client.apply_gateway_status({"human_active": True, "human_priority": True})
        self.assertTrue(self.client.human_paused)
        self.assertFalse(self.client.send_input([InputEvent("left", ACTION_DOWN)]))
        self.client.apply_gateway_status({"human_active": False})
        self.assertFalse(self.client.human_paused)

    def test_human_priority_releases_held_keys(self):
        self.client.send_input([InputEvent("left", ACTION_DOWN)])
        self.client.apply_gateway_status({"human_active": True, "human_priority": True})
        self.assertEqual(self.client._held_keys, set())
        self.assertIn((("left", ACTION_UP),), [tuple(x) for x in self.sent])

    def test_consume_tap_impulse(self):
        self.assertEqual(self.client.consume_tap_impulse(), 0.0)
        self.client.send_input([InputEvent("right", ACTION_TAP)])
        self.client.send_input([InputEvent("left", ACTION_TAP)])
        self.assertEqual(self.client.consume_tap_impulse(), 0.0)
        self.client.send_input([InputEvent("right", ACTION_TAP)])
        self.client.send_input([InputEvent("right", ACTION_TAP)])
        self.assertEqual(self.client.consume_tap_impulse(), 2.0)
        self.assertEqual(self.client.consume_tap_impulse(), 0.0)

    def test_send_combo_is_atomic(self):
        self.assertTrue(self.client.send_combo(["down", "jump"]))
        self.assertEqual(
            self.sent[-1],
            [("down", ACTION_DOWN), ("jump", ACTION_DOWN), ("jump", ACTION_UP), ("down", ACTION_UP)],
        )

    def test_held_context_manager_always_releases(self):
        with self.assertRaises(RuntimeError):
            with self.client.held(["attack"]):
                raise RuntimeError("boom")
        self.assertEqual(self.sent[-1], [("attack", ACTION_UP)])
        self.assertEqual(self.client._held_keys, set())

    def test_wait_interruptible_sleeps_fully_when_idle(self):
        self.assertTrue(self.client.wait_interruptible(0.01))

    def test_wait_interruptible_breaks_on_override(self):
        def trigger():
            import time

            time.sleep(0.005)
            self.client.set_override(True)

        t = threading.Thread(target=trigger)
        t.start()
        self.assertFalse(self.client.wait_interruptible(1.0))
        t.join()

    def test_close_releases_all(self):
        self.client.send_input([InputEvent("left", ACTION_DOWN)])
        self.client.close()
        self.assertEqual(self.client._held_keys, set())


class TestTcpHidGateway(unittest.TestCase):
    def test_tcp_nodelay_set_and_ndjson_sent(self):
        lines = []

        class FakeFile:
            def write(self, data):
                lines.append(data)

            def flush(self):
                pass

            def readline(self, limit):
                return b""

            def close(self):
                pass

        fake_sock = mock.MagicMock()
        fake_sock.makefile.return_value = FakeFile()

        gw = TcpHidGateway(
            DEFAULT_HID_HOST,
            DEFAULT_HID_PORT,
            socket_factory=lambda: fake_sock,
        )
        self.assertTrue(gw.connect())
        fake_sock.setsockopt.assert_called_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.assertTrue(gw.send({"op": "input", "events": [{"key": "left"}]}))
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0].decode("utf-8").strip())
        self.assertEqual(payload["op"], "input")
        gw.close()

    def test_auth_token_sent_first(self):
        lines = []

        class FakeFile:
            def write(self, data):
                lines.append(data)

            def flush(self):
                pass

            def readline(self, limit):
                return b""

            def close(self):
                pass

        fake_sock = mock.MagicMock()
        fake_sock.makefile.return_value = FakeFile()
        gw = TcpHidGateway("127.0.0.1", 24900, auth_token="tok", socket_factory=lambda: fake_sock)
        gw.connect()
        self.assertEqual(json.loads(lines[0].decode().strip())["op"], "auth")
        gw.close()


class TestLocalSendInputBackend(unittest.TestCase):
    def test_key_mapping_and_recording_without_user32(self):
        backend = LocalSendInputBackend()
        backend._user32 = None  # 强制走记录路径，跨平台
        self.assertTrue(
            backend.send(
                [InputEvent("left", ACTION_DOWN), InputEvent("jump", ACTION_TAP)]
            )
        )
        self.assertIn(("left", ACTION_DOWN), backend.sent)
        self.assertIn(("jump", ACTION_TAP), backend.sent)

    def test_custom_keymap(self):
        backend = LocalSendInputBackend(key_map={"attack": 0x41})
        self.assertEqual(backend._vk("attack"), 0x41)
        self.assertEqual(backend._vk("A"), ord("A"))


if __name__ == "__main__":
    unittest.main()
