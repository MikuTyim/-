"""kvm/character_actions.py 单元测试：注入 FakeHid，零实机、零第三方依赖。"""

import unittest
from unittest import mock

from kvm.character_actions import DEFAULT_ACTION_KEYS, CharacterActions
from kvm.hid_client import HidClient


class TestCharacterActions(unittest.TestCase):
    def setUp(self):
        self.client = HidClient(backend="local", sender_fn=lambda evs: True)
        self.actions = CharacterActions(self.client)

    def test_requires_hid_client(self):
        with self.assertRaises(TypeError):
            CharacterActions(mock.MagicMock())

    def test_shared_lock_and_gates(self):
        self.assertIs(self.actions.hid_lock, self.client.hid_lock)
        self.assertIs(self.actions.override_pause_event, self.client.override_pause_event)
        self.assertIs(self.actions.override_resume_event, self.client.override_resume_event)
        self.assertFalse(self.actions.is_paused)
        self.client.set_override(True)
        self.assertTrue(self.actions.is_paused)
        self.client.set_override(False)

    def test_default_action_keys_complete(self):
        for key in (
            "left", "right", "up", "down", "jump", "teleport",
            "attack", "skill_1", "skill_2", "pickup", "hp_pot", "mp_pot",
        ):
            self.assertIn(key, DEFAULT_ACTION_KEYS)

    def test_resolve_skill_forms_and_custom_map(self):
        self.assertEqual(self.actions._resolve("skill1"), "skill_1")
        self.assertEqual(self.actions._resolve("Skill 2"), "skill_2")
        self.assertEqual(self.actions._resolve("skill_9"), "skill_9")
        actions = CharacterActions(self.client, key_map={"attack": "vk_74"})
        self.assertEqual(actions._resolve("attack"), "vk_74")
        with self.assertRaises(ValueError):
            self.actions._resolve("")

    def test_press_release_tap_record_impulse(self):
        # press(right)=DOWN 会记录一次水平冲量（供 60Hz 卡尔曼），release 不记录
        self.assertTrue(self.actions.press("right"))
        self.assertIn("right", self.client._held_keys)
        self.assertTrue(self.actions.release("right"))
        self.assertNotIn("right", self.client._held_keys)
        self.assertEqual(self.client.consume_tap_impulse(), 1.0)
        self.assertEqual(self.client.consume_tap_impulse(), 0.0)
        # tap 同样记录冲量
        self.actions.tap("right")
        self.assertEqual(self.client.consume_tap_impulse(), 1.0)

    def test_hold_releases_in_finally(self):
        self.assertTrue(self.actions.hold("left", 0.001))
        self.assertEqual(self.client._held_keys, set())

    def test_hold_interrupted_still_releases(self):
        def trigger():
            import time
            time.sleep(0.005)
            self.client.set_override(True)

        t = __import__("threading").Thread(target=trigger)
        t.start()
        self.assertFalse(self.actions.hold("left", 1.0))
        t.join()
        self.assertEqual(self.client._held_keys, set())

    def test_combo_and_semantic_actions(self):
        self.assertTrue(self.actions.combo(["down", "jump"]))
        self.assertTrue(self.actions.jump())
        self.assertTrue(self.actions.teleport("left"))
        self.assertTrue(self.actions.attack())
        self.assertTrue(self.actions.skill(2))
        self.assertTrue(self.actions.pickup())
        self.assertTrue(self.actions.hp_pot())
        self.assertTrue(self.actions.mp_pot())
        self.assertTrue(self.actions.down_jump())
        self.assertTrue(self.actions.climb_rope("up"))
        with self.assertRaises(ValueError):
            self.actions.skill(0)

    def test_gate_drops_normal_actions(self):
        self.client.set_override(True)
        self.assertFalse(self.actions.press("left"))
        self.assertFalse(self.actions.jump())
        # bypass 允许
        self.assertTrue(self.actions.press("left", bypass_override=True))
        self.client.set_override(False)

    def test_wait_interruptible(self):
        self.assertTrue(self.actions.wait(0.001))
        self.client.set_override(True)
        self.assertFalse(self.actions.wait(1.0))

    def test_held_context_manager(self):
        with self.assertRaises(RuntimeError):
            with self.actions.held(["attack"]):
                raise RuntimeError("boom")
        self.assertEqual(self.client._held_keys, set())


if __name__ == "__main__":
    unittest.main()
