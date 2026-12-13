"""kvm/hid_client.py
===================================================================
TCP HID 网关客户端（Phase 1 / Capture & HID Transport）。

严格实现 SKILL.md 中规定的接口与安全不变量：

* 持久 socket，``TCP_NODELAY=1``，线程锁，自动重连；NDJSON 行协议。
* 多步组合（down+jump / dir+teleport）经 ``send_input`` 原子事件数组下发。
* 网关 ``human_active``（``human_priority=true``）时置 ``human_paused=True``
  并释放已按住的键。
* 暴露共享对象：``hid_lock: threading.RLock``、``override_active: bool``、
  ``override_pause_event``、``override_resume_event``、``wait_interruptible(duration_s)``。
* 每次 bot HID 写入都经过内部网关守卫：``override_active`` 或
  ``human_paused`` 时丢弃/中止普通动作，除 ``bypass_override=True``
  （仅供 release_all / 紧急拆除使用）。
* 记录水平 tap 冲量（``consume_tap_impulse``），供 60Hz 小地图卡尔曼使用。
* ``try ... finally: release_all()`` 便捷上下文管理器。

单机替换（按用户要求）：``backend="local"`` 时使用注入式
``sender_fn``（默认 ctypes SendInput 实现），接口与 TCP 后端一致；
``backend="tcp"`` 的生产路径零本地合成输入。单元测试注入 FakeSender
即可，无需实机或第三方库。
"""

from __future__ import annotations

import ctypes
import json
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional

__all__ = [
    "DEFAULT_HID_HOST",
    "DEFAULT_HID_PORT",
    "MAX_LINE_BYTES",
    "ACTION_DOWN",
    "ACTION_UP",
    "ACTION_TAP",
    "InputEvent",
    "HidClient",
    "TcpHidGateway",
    "LocalSendInputBackend",
]


DEFAULT_HID_HOST = "127.0.0.1"
DEFAULT_HID_PORT = 24900
MAX_LINE_BYTES = 64 * 1024

ACTION_DOWN = "down"
ACTION_UP = "up"
ACTION_TAP = "tap"

_TAP_SIGN = {"left": -1.0, "right": 1.0, "arrowleft": -1.0, "arrowright": 1.0}


@dataclass(frozen=True)
class InputEvent:
    """单个 HID 事件；组合键由多个事件构成原子批次。"""

    key: str
    action: str
    hold_ms: int = 0

    def __post_init__(self) -> None:
        if self.action not in (ACTION_DOWN, ACTION_UP, ACTION_TAP):
            raise ValueError(f"bad input action: {self.action}")
        if not self.key:
            raise ValueError("empty key")


def _down(key: str) -> InputEvent:
    return InputEvent(key, ACTION_DOWN)


def _up(key: str) -> InputEvent:
    return InputEvent(key, ACTION_UP)


def _tap(key: str, hold_ms: int = 40) -> InputEvent:
    return InputEvent(key, ACTION_TAP, hold_ms)


class TcpHidGateway:
    """持久 TCP 传输：TCP_NODELAY=1 + 行缓冲 NDJSON + 自动重连。"""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        auth_token: Optional[str] = None,
        connect_timeout_s: float = 1.0,
        max_reconnect: int = 2,
        socket_factory: Optional[Callable[[], socket.socket]] = None,
    ):
        if not 0 <= port <= 65535:
            raise ValueError("port out of range")
        self.host = host
        self.port = port
        self.auth_token = auth_token
        self.connect_timeout_s = connect_timeout_s
        self.max_reconnect = max_reconnect
        self._socket_factory = socket_factory
        self._sock: Optional[socket.socket] = None
        self._file: Any = None
        self._lock = threading.RLock()
        self._closed = False

    def _new_socket(self) -> socket.socket:
        if self._socket_factory is not None:
            sock = self._socket_factory()
        else:
            sock = socket.create_connection(
                (self.host, self.port), timeout=self.connect_timeout_s
            )
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return sock

    def connect(self) -> bool:
        with self._lock:
            if self._sock is not None:
                return True
            if self._closed:
                return False
            try:
                self._sock = self._new_socket()
                self._file = self._sock.makefile("rwb")
                if self.auth_token:
                    self._write_line({"op": "auth", "token": self.auth_token})
                return True
            except OSError:
                self._sock = None
                self._file = None
                return False

    def _write_line(self, obj: dict[str, Any]) -> None:
        assert self._file is not None
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"
        if len(data) > MAX_LINE_BYTES:
            raise ValueError("NDJSON line exceeds 64KB")
        self._file.write(data)
        self._file.flush()

    def read_line(self) -> Optional[dict[str, Any]]:
        """读取网关推送的一行（供状态线程使用）。非阻塞语义由调用方超时控制。"""
        with self._lock:
            if self._file is None:
                return None
            raw = self._file.readline(MAX_LINE_BYTES)
            if not raw:
                return None
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None

    def send(self, obj: dict[str, Any]) -> bool:
        """发送一行 NDJSON；断线时自动重连并重试 max_reconnect 次。"""
        with self._lock:
            for attempt in range(self.max_reconnect + 1):
                if self._sock is None and not self.connect():
                    return False
                try:
                    self._write_line(obj)
                    return True
                except (OSError, ValueError):
                    self._drop()
                    if attempt >= self.max_reconnect:
                        return False
                    if not self.connect():
                        return False
            return False

    def _drop(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._file = None
        self._sock = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._drop()


class LocalSendInputBackend:
    """单机键鼠后端（仅 backend="local" 使用）。

    默认使用 ctypes SendInput；无法加载 user32 时退化为 no-op 记录器，
    保证模块在任意平台可导入与测试。生产双机路径不会实例化本类。
    """

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    MAPVK_VK_TO_VSC = 0

    _VK = {
        "left": 0x25, "right": 0x27, "up": 0x26, "down": 0x28,
        "jump": 0x20, "teleport": 0x10, "attack": 0x11,
        "skill_1": 0x31, "skill_2": 0x32, "pickup": 0x5A,
        "hp_pot": 0x70, "mp_pot": 0x71,
    }

    def __init__(self, key_map: Optional[dict[str, int]] = None):
        self.key_map = dict(self._VK)
        if key_map:
            self.key_map.update(key_map)
        self.sent: List[tuple[str, str]] = []
        self._lock = threading.Lock()
        self._user32: Any = None
        try:  # pragma: no cover - 仅在 Windows 生效
            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        except Exception:
            self._user32 = None

    def _vk(self, key: str) -> int:
        k = key.strip().lower()
        if k in self.key_map:
            return self.key_map[k]
        if k.startswith("vk") and k[2:].isdigit():
            return int(k[2:])
        if len(k) == 1:
            return ord(k.upper())
        raise ValueError(f"unknown key binding: {key}")

    def send(self, events: List[InputEvent]) -> bool:  # pragma: no cover - 需实机
        with self._lock:
            for ev in events:
                vk = self._vk(ev.key)
                if self._user32 is None:
                    self.sent.append((ev.key, ev.action))
                    continue
                try:
                    if ev.action == "down":
                        self._user32.keybd_event(vk, 0, 0, 0)
                    elif ev.action == "up":
                        self._user32.keybd_event(vk, 0, self.KEYEVENTF_KEYUP, 0)
                    elif ev.action == "tap":
                        self._user32.keybd_event(vk, 0, 0, 0)
                        time.sleep(max(0, ev.hold_ms) / 1000.0)
                        self._user32.keybd_event(vk, 0, self.KEYEVENTF_KEYUP, 0)
                    self.sent.append((ev.key, ev.action))
                except Exception:
                    return False
            return True


class HidClient:
    """HID 输出端，对外接口严格匹配 SKILL.md Phase 1-2。"""

    def __init__(
        self,
        *,
        backend: str = "local",
        host: str = DEFAULT_HID_HOST,
        port: int = DEFAULT_HID_PORT,
        auth_token: Optional[str] = None,
        sender_fn: Optional[Callable[[List[InputEvent]], bool]] = None,
    ):
        if backend not in ("tcp", "local"):
            raise ValueError("backend must be 'tcp' or 'local'")
        self.backend = backend
        self.hid_lock: threading.RLock = threading.RLock()

        # 共享高优接管/优先级信号（供 override_server 与 CharacterActions 使用）
        self.override_active: bool = False
        self.override_pause_event = threading.Event()
        self.override_resume_event = threading.Event()
        self.human_paused: bool = False

        self._held_keys: set[str] = set()
        self._tap_impulse = 0.0
        self._tap_lock = threading.Lock()

        if backend == "tcp":
            self.gateway = TcpHidGateway(host, port, auth_token=auth_token)
            self._local: Optional[LocalSendInputBackend] = None
        else:
            self.gateway = None
            self._local = LocalSendInputBackend()
            self._sender_fn = sender_fn or self._local.send

    # -- 连接/关闭 ---------------------------------------------------------
    def connect(self) -> bool:
        return self.gateway.connect() if self.gateway is not None else True

    def close(self) -> None:
        # 拆除时必须 bypass override，保证按键释放
        try:
            self.release_all(bypass_override=True)
        finally:
            if self.gateway is not None:
                self.gateway.close()

    # -- 网关状态同步 ------------------------------------------------------
    def apply_gateway_status(self, status: dict[str, Any]) -> None:
        """消费网关状态帧，honor human_active/human_priority。"""
        human_active = bool(status.get("human_active", False))
        human_priority = bool(status.get("human_priority", False))
        if human_active and human_priority:
            if not self.human_paused:
                self.human_paused = True
                self.release_all(bypass_override=True)
        elif not human_active:
            self.human_paused = False

    def set_override(self, active: bool) -> None:
        """高优接管切换（由 override_server 调用）。"""
        self.override_active = bool(active)
        if active:
            self.override_pause_event.set()
            self.override_resume_event.clear()
            self.release_all(bypass_override=True)
        else:
            self.override_pause_event.clear()
            self.override_resume_event.set()

    # -- 内部守卫 ----------------------------------------------------------
    def _guard_allows(self, bypass_override: bool) -> bool:
        if bypass_override:
            return True
        return not (self.override_active or self.human_paused)

    def _transport_send(self, events: List[InputEvent]) -> bool:
        if self.gateway is not None:
            return self.gateway.send(
                {"op": "input", "events": [e.__dict__ for e in events]}
            )
        return bool(self._sender_fn(events))

    def _record_taps(self, events: List[InputEvent]) -> None:
        impulse = 0.0
        for ev in events:
            if ev.action in (ACTION_DOWN, ACTION_TAP):
                impulse += _TAP_SIGN.get(ev.key.lower(), 0.0)
        if impulse:
            with self._tap_lock:
                self._tap_impulse += impulse

    def consume_tap_impulse(self) -> float:
        """取出并清零累计的水平 tap 冲量（左 -1 / 右 +1）。"""
        with self._tap_lock:
            value = self._tap_impulse
            self._tap_impulse = 0.0
            return value

    # -- 核心动作 ----------------------------------------------------------
    def send_input(
        self, events: List[InputEvent], *, bypass_override: bool = False
    ) -> bool:
        """原子下发一批事件；被守卫拒绝时返回 False 且不做任何副作用。"""
        if not events:
            return True
        if not self._guard_allows(bypass_override):
            return False
        with self.hid_lock:
            if not self._guard_allows(bypass_override):
                return False
            ok = self._transport_send(events)
            if ok:
                for ev in events:
                    if ev.action == ACTION_DOWN:
                        self._held_keys.add(ev.key)
                    elif ev.action == ACTION_UP:
                        self._held_keys.discard(ev.key)
                self._record_taps(events)
            return ok

    def send_combo(
        self, keys: List[str], *, bypass_override: bool = False
    ) -> bool:
        """便捷组合：同时按下 keys 再全部释放，作为一次原子批次下发。"""
        events = [_down(k) for k in keys] + [_up(k) for k in reversed(keys)]
        return self.send_input(events, bypass_override=bypass_override)

    def release_all(self, *, bypass_override: bool = True) -> bool:
        """释放所有已按住键；默认 bypass override，供紧急拆除使用。

        即使没有已按住键也下发一次空批次，确保网关侧状态同步。
        """
        with self.hid_lock:
            keys = list(self._held_keys)
            events = [_up(k) for k in keys]
            if not events:
                # 无按键时也通知网关，便于对端清理陈旧状态
                ok = self._transport_send([])
                self._held_keys.clear()
                return ok
            ok = self._transport_send(events)
            if ok:
                self._held_keys.clear()
            return ok

    # -- 可中断睡眠 --------------------------------------------------------
    def wait_interruptible(self, duration_s: float) -> bool:
        """可被 override/human 暂停打断的睡眠。

        返回 True 表示睡满 duration_s，False 表示被高优接管提前打断。
        """
        deadline = time.monotonic() + max(0.0, duration_s)
        while True:
            if self.override_active or self.human_paused or self.override_pause_event.is_set():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            self.override_pause_event.wait(timeout=min(0.025, remaining))

    @contextmanager
    def held(self, keys: List[str]) -> Iterator[None]:
        """上下文管理器：进入时按下 keys，退出时 release_all（try/finally）。"""
        self.send_input([_down(k) for k in keys])
        try:
            yield
        finally:
            self.release_all(bypass_override=True)
