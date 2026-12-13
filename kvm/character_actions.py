"""kvm/character_actions.py
===================================================================
角色动作抽象层（Phase 1 / CharacterActions）。

按 SKILL.md Step 2 与 Phase 1-2 实现：

* Action abstraction：把逻辑键（left/right/jump/teleport/attack...）
  经可配置的 key_map 映射到 HID 键码，统一走 HidClient.send_input。
* hid_lock：暴露共享的 ``threading.RLock``（直接引用 HidClient 的锁）。
* human_priority / override gates：所有动作经 HidClient 的网关守卫；
  ``is_paused`` 汇总 override_active 与 human_paused。
* interruptible sleeps：``wait`` / ``hold`` 使用 HidClient.wait_interruptible，
  高优接管时立即中断并按 try/finally 释放按键。

本模块不实现任何按键发送细节（复用 HidClient），因此双机 TCP 路径
与单机 local 后端行为一致。纯标准库实现，可无第三方依赖单测。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from .hid_client import ACTION_DOWN, ACTION_TAP, ACTION_UP, HidClient, InputEvent

__all__ = [
    "DEFAULT_ACTION_KEYS",
    "CharacterActions",
]

# 逻辑动作名 -> HID 键码。HidClient 的键名即逻辑名，默认恒等映射；
# 该表允许实机按游戏内键位重绑定（对应 Step 0 的按键绑定参数）。
DEFAULT_ACTION_KEYS: Dict[str, str] = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "jump": "jump",
    "teleport": "teleport",
    "attack": "attack",
    "skill_1": "skill_1",
    "skill_2": "skill_2",
    "pickup": "pickup",
    "hp_pot": "hp_pot",
    "mp_pot": "mp_pot",
}


class CharacterActions:
    """角色动作抽象，线程安全地经 HidClient 下发所有输入。"""

    def __init__(
        self,
        hid_client: HidClient,
        *,
        key_map: Optional[Dict[str, str]] = None,
        default_tap_ms: int = 40,
    ):
        if not isinstance(hid_client, HidClient):
            raise TypeError("hid_client must be a HidClient instance")
        self.hid = hid_client
        self.key_map: Dict[str, str] = dict(DEFAULT_ACTION_KEYS)
        if key_map:
            self.key_map.update(key_map)
        self.default_tap_ms = default_tap_ms

        # 共享锁与门控信号直接引用 HidClient，保证全局一致
        self.hid_lock: threading.RLock = hid_client.hid_lock
        self.override_pause_event = hid_client.override_pause_event
        self.override_resume_event = hid_client.override_resume_event

    # -- 门控状态 ----------------------------------------------------------
    @property
    def override_active(self) -> bool:
        return self.hid.override_active

    @property
    def human_paused(self) -> bool:
        return self.hid.human_paused

    @property
    def is_paused(self) -> bool:
        """override 或人工优先任一激活即为暂停态。"""
        return self.hid.override_active or self.hid.human_paused

    # -- 键解析 ------------------------------------------------------------
    def _resolve(self, action: str) -> str:
        if not action:
            raise ValueError("empty action")
        # skill(1) / skill 2 形式归一化为 skill_1 / skill_2
        lowered = str(action).strip().lower()
        if lowered.startswith("skill"):
            digits = "".join(ch for ch in lowered if ch.isdigit())
            if digits:
                lowered = f"skill_{digits}"
        if lowered in self.key_map:
            return self.key_map[lowered]
        return lowered

    # -- 基础动作 ----------------------------------------------------------
    def press(self, action: str, *, bypass_override: bool = False) -> bool:
        """按下并保持某键。"""
        return self.hid.send_input(
            [InputEvent(self._resolve(action), ACTION_DOWN)],
            bypass_override=bypass_override,
        )

    def release(self, action: str, *, bypass_override: bool = True) -> bool:
        """释放某键；默认 bypass 以便紧急清理。"""
        return self.hid.send_input(
            [InputEvent(self._resolve(action), ACTION_UP)],
            bypass_override=bypass_override,
        )

    def tap(
        self, action: str, hold_ms: Optional[int] = None, *, bypass_override: bool = False
    ) -> bool:
        """短按（tap），并记录水平 tap 冲量供定位卡尔曼使用。"""
        return self.hid.send_input(
            [
                InputEvent(
                    self._resolve(action),
                    ACTION_TAP,
                    self.default_tap_ms if hold_ms is None else hold_ms,
                )
            ],
            bypass_override=bypass_override,
        )

    def hold(
        self, action: str, duration_s: float, *, bypass_override: bool = False
    ) -> bool:
        """按住 duration_s 后释放；中断时仍保证释放（try/finally）。

        返回 True 表示睡满时长，False 表示被高优接管提前打断。
        """
        if not self.press(action, bypass_override=bypass_override):
            return False
        try:
            return self.hid.wait_interruptible(duration_s)
        finally:
            self.hid.release_all(bypass_override=True)

    def combo(self, actions: List[str], *, bypass_override: bool = False) -> bool:
        """原子组合键：全部按下，再逆序释放，一次 send_input 下发。"""
        keys = [self._resolve(a) for a in actions]
        events = [InputEvent(k, ACTION_DOWN) for k in keys]
        events += [InputEvent(k, ACTION_UP) for k in reversed(keys)]
        return self.hid.send_input(events, bypass_override=bypass_override)

    # -- 语义化动作 --------------------------------------------------------
    def move(self, direction: str, duration_s: float) -> bool:
        """方向移动：按住方向键 duration_s。"""
        return self.hold(direction, duration_s)

    def jump(self, *, tap_ms: Optional[int] = None) -> bool:
        return self.tap("jump", tap_ms)

    def teleport(self, direction: Optional[str] = None) -> bool:
        """传送：可带方向，作为原子组合键下发。"""
        if direction:
            return self.combo([direction, "teleport"])
        return self.tap("teleport")

    def attack(self, *, hold_s: float = 0.0) -> bool:
        """攻击：hold_s>0 时持续攻击，否则单击。"""
        if hold_s > 0:
            return self.hold("attack", hold_s)
        return self.tap("attack")

    def skill(self, index: int) -> bool:
        if index < 1:
            raise ValueError("skill index must be >= 1")
        return self.tap(f"skill_{index}")

    def pickup(self) -> bool:
        return self.tap("pickup")

    def hp_pot(self) -> bool:
        return self.tap("hp_pot")

    def mp_pot(self) -> bool:
        return self.tap("mp_pot")

    def down_jump(self, *, hold_ms: Optional[int] = None) -> bool:
        """下跳：下 + 跳的原子组合。"""
        return self.combo(["down", "jump"])

    def climb_rope(self, direction: Optional[str] = None, duration_s: float = 0.0) -> bool:
        """爬绳/梯子：可选方向 + 跳；duration_s>0 时保持按键。"""
        keys = [k for k in (direction, "jump") if k]
        if duration_s > 0:
            if not self.combo(keys):
                return False
            return self.hid.wait_interruptible(duration_s)
        return self.combo(keys)

    # -- 可中断等待与作用域 ------------------------------------------------
    def wait(self, duration_s: float) -> bool:
        """可中断等待；高优接管时提前返回 False。"""
        return self.hid.wait_interruptible(duration_s)

    @contextmanager
    def held(self, actions: List[str]) -> Iterator[None]:
        """上下文：按下 actions，退出时 release_all（try/finally）。"""
        keys = [self._resolve(a) for a in actions]
        self.hid.send_input([InputEvent(k, ACTION_DOWN) for k in keys])
        try:
            yield
        finally:
            self.hid.release_all(bypass_override=True)
