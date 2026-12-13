"""kvm/local_input.py
=====================================================================
单机键鼠注入后端（``hid.backend = "local"`` 时使用）。

与 ``HidClient`` 的契约完全一致：只需一个 ``sender_fn(events) -> bool``。
本模块提供该 callable 的三种实现，按配置切换：

* ``interception``（推荐）：Interception 驱动级注入，绕过 SendInput 的
  UIPI/前台限制，可被 DirectInput/RawInput 游戏识别；需要
  ``pip install interception-python`` 与驱动安装。
* ``postmessage``：``PostMessageW`` 直接把按键消息投递给**目标窗口**，
  不抢占前台；对使用标准消息循环的应用有效，对 RawInput 游戏无效。
* ``sendinput``：``SendInput`` 扫描码注入，只能打到**当前前台窗口**；
  不需要任何第三方依赖，是最后的兜底。

安全不变量（单机模式最怕“把按键打进编辑器”）：

* ``require_foreground`` 默认开启：``sendinput``/``interception`` 路径在
  目标窗口不是前台时**直接丢弃**该批事件并计数，不做任何注入。
* ``postmessage`` 路径只投递给显式 ``target_hwnd``，同样不碰前台。
* 本模块从不主动抢焦点；``focus_on_start`` 只在显式配置时调用一次
  （由 ``WindowFrameSource`` 负责）。
"""

from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "DRIVER_CHOICES",
    "VK_DEFAULT",
    "resolve_driver",
    "LocalInputBackend",
    "probe_local_input",
]

DRIVER_CHOICES = ("auto", "interception", "postmessage", "sendinput")

#: 逻辑键名 -> 虚拟键码。与 ``hid_client.LocalSendInputBackend`` 保持同一套
#: 默认绑定；游戏内改键时用配置 ``hid.local.key_map`` 覆盖。
VK_DEFAULT: Dict[str, int] = {
    "left": 0x25,
    "right": 0x27,
    "up": 0x26,
    "down": 0x28,
    "jump": 0x20,
    "teleport": 0x10,
    "attack": 0x11,
    "skill_1": 0x31,
    "skill_2": 0x32,
    "pickup": 0x5A,
    "hp_pot": 0x70,
    "mp_pot": 0x71,
}

_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_GA_ROOT = 2
_MAPVK_VK_TO_VSC = 0


_proto_lock = threading.Lock()
_proto_done = False
_proto_user32: Any = None


def _windll() -> Any:
    return getattr(ctypes, "windll", None)


def _user32() -> Any:
    """取 user32 并一次性设置原型（64 位下 hwnd 必须按 c_void_p 传）。"""
    global _proto_done, _proto_user32
    with _proto_lock:
        if _proto_done:
            return _proto_user32
        _proto_done = True
        w = _windll()
        try:
            u = w.user32 if w is not None else None
        except Exception:
            u = None
        if u is None:
            return None
        _HANDLE = ctypes.c_void_p
        try:
            u.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
            u.SendInput.restype = ctypes.c_uint
            u.MapVirtualKeyW.argtypes = [ctypes.c_uint, ctypes.c_uint]
            u.MapVirtualKeyW.restype = ctypes.c_uint
            u.PostMessageW.argtypes = [_HANDLE, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ssize_t]
            u.PostMessageW.restype = ctypes.c_bool
            u.GetForegroundWindow.argtypes = []
            u.GetForegroundWindow.restype = _HANDLE
            u.GetAncestor.argtypes = [_HANDLE, ctypes.c_uint]
            u.GetAncestor.restype = _HANDLE
        except Exception:
            pass
        _proto_user32 = u
        return u


# ---------------------------------------------------------------------------
# SendInput 结构体（仅 Windows 可用；其它平台构造时直接判不可用）
# ---------------------------------------------------------------------------
class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_uint16),
        ("wScan", ctypes.c_uint16),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_uint32), ("u", _INPUTUNION)]


def _scan_code(vk: int) -> int:
    u = _user32()
    if u is None:
        return 0
    try:
        return int(u.MapVirtualKeyW(int(vk), _MAPVK_VK_TO_VSC))
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# 驱动实现
# ---------------------------------------------------------------------------
class _SendInputDriver:
    """SendInput 扫描码注入（前台窗口）。"""

    name = "sendinput"
    requires_foreground = True

    def __init__(self) -> None:
        self._u = _user32()

    def available(self) -> bool:
        return self._u is not None

    def _send(self, items: Sequence[_INPUT]) -> bool:
        if self._u is None or not items:
            return False
        arr = (_INPUT * len(items))(*items)
        try:
            sent = int(self._u.SendInput(len(items), arr, ctypes.sizeof(_INPUT)))
        except Exception:
            return False
        return sent == len(items)

    def key(self, vk: int, action: str, hold_ms: int = 0) -> bool:
        scan = _scan_code(vk)
        flags_base = _KEYEVENTF_SCANCODE if scan else 0

        def _ev(up: bool) -> _INPUT:
            item = _INPUT()
            item.type = _INPUT_KEYBOARD
            item.u.ki = _KEYBDINPUT(
                wVk=0 if scan else int(vk),
                wScan=int(scan),
                dwFlags=flags_base | (_KEYEVENTF_KEYUP if up else 0),
                time=0,
                dwExtraInfo=None,
            )
            return item

        if action == "down":
            return self._send([_ev(False)])
        if action == "up":
            return self._send([_ev(True)])
        ok = self._send([_ev(False)])
        time.sleep(max(0, int(hold_ms)) / 1000.0)
        return self._send([_ev(True)]) and ok

    def move(self, dx: int, dy: int) -> bool:
        item = _INPUT()
        item.type = _INPUT_MOUSE
        item.u.mi = _MOUSEINPUT(dx=int(dx), dy=int(dy), dwFlags=_MOUSEEVENTF_MOVE)
        return self._send([item])

    def click(self, button: str = "left") -> bool:
        down, up = (
            (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP)
            if str(button).lower() != "right"
            else (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP)
        )
        items = []
        for flag in (down, up):
            item = _INPUT()
            item.type = _INPUT_MOUSE
            item.u.mi = _MOUSEINPUT(dwFlags=flag)
            items.append(item)
        return self._send(items)


class _PostMessageDriver:
    """PostMessageW 投递到目标窗口（不抢前台）。"""

    name = "postmessage"
    requires_foreground = False

    def __init__(self, hwnd: int) -> None:
        self.hwnd = int(hwnd)
        self._u = _user32()

    def available(self) -> bool:
        return self._u is not None and self.hwnd != 0

    def key(self, vk: int, action: str, hold_ms: int = 0) -> bool:
        if not self.available():
            return False
        scan = _scan_code(vk)
        lparam_down = 1 | (int(scan) << 16)
        lparam_up = lparam_down | 0xC0000000
        try:
            if action == "down":
                return bool(self._u.PostMessageW(self.hwnd, _WM_KEYDOWN, int(vk), lparam_down))
            if action == "up":
                return bool(self._u.PostMessageW(self.hwnd, _WM_KEYUP, int(vk), lparam_up))
            ok = bool(self._u.PostMessageW(self.hwnd, _WM_KEYDOWN, int(vk), lparam_down))
            time.sleep(max(0, int(hold_ms)) / 1000.0)
            ok = bool(self._u.PostMessageW(self.hwnd, _WM_KEYUP, int(vk), lparam_up)) and ok
            return ok
        except Exception:
            return False

    def move(self, dx: int, dy: int) -> bool:
        return False

    def click(self, button: str = "left") -> bool:
        return False


class _InterceptionDriver:
    """Interception 驱动级注入（需 interception-python 与驱动）。"""

    name = "interception"
    requires_foreground = True

    def __init__(self) -> None:
        self._ctx: Any = None
        self._import_error: Optional[str] = None
        try:
            from interception import Interception  # type: ignore

            self._ctx = Interception()
            self._Interception = Interception
        except Exception as exc:  # 未安装 / 驱动未就绪
            self._import_error = repr(exc)
            self._ctx = None

    def available(self) -> bool:
        return self._ctx is not None

    def _stroke(self, scan: int, up: bool) -> bool:
        if self._ctx is None:
            return False
        try:
            from interception import KeyStroke  # type: ignore

            state = 0x0001 if up else 0x0000  # KEY_UP / KEY_DOWN
            stroke = KeyStroke(int(scan) + 1, state)
            return bool(self._ctx.send(self._ctx.keyboard, stroke))
        except Exception:
            return False

    def key(self, vk: int, action: str, hold_ms: int = 0) -> bool:
        scan = _scan_code(vk)
        if not scan:
            return False
        if action == "down":
            return self._stroke(scan, False)
        if action == "up":
            return self._stroke(scan, True)
        ok = self._stroke(scan, False)
        time.sleep(max(0, int(hold_ms)) / 1000.0)
        return self._stroke(scan, True) and ok

    def move(self, dx: int, dy: int) -> bool:
        return False

    def click(self, button: str = "left") -> bool:
        return False


def resolve_driver(driver: str = "auto", *, target_hwnd: Optional[int] = None) -> str:
    """``auto`` -> interception（若可用），否则 sendinput。

    不默认选 ``postmessage``：Unity/RawInput 客户端基本收不到投递消息，
    表现为「按键无反应」，比「前台守卫丢弃」更难排查。需要无前台投放时
    在配置里显式写 ``driver: "postmessage"``。
    """
    d = str(driver or "auto").lower()
    if d not in DRIVER_CHOICES:
        d = "auto"
    if d != "auto":
        return d
    if _InterceptionDriver().available():
        return "interception"
    return "sendinput"


def _build_driver(
    driver: str, *, target_hwnd: Optional[int] = None
) -> Any:
    if driver == "interception":
        return _InterceptionDriver()
    if driver == "postmessage":
        return _PostMessageDriver(int(target_hwnd or 0))
    return _SendInputDriver()


# ---------------------------------------------------------------------------
# 对外后端
# ---------------------------------------------------------------------------
class LocalInputBackend:
    """单机键鼠后端：``HidClient(backend="local", sender_fn=backend.send)``。"""

    def __init__(
        self,
        *,
        driver: str = "auto",
        target_hwnd: Optional[int] = None,
        require_foreground: bool = True,
        key_map: Optional[Dict[str, int]] = None,
        driver_impl: Any = None,
        foreground_fn: Optional[Callable[[int], bool]] = None,
    ):
        self._lock = threading.Lock()
        self.target_hwnd = int(target_hwnd) if target_hwnd else 0
        self.key_map: Dict[str, int] = dict(VK_DEFAULT)
        if key_map:
            for k, v in dict(key_map).items():
                try:
                    self.key_map[str(k).strip().lower()] = int(v)
                except (TypeError, ValueError):
                    continue
        self._foreground_fn = foreground_fn or self._default_foreground
        self.sent: List[tuple] = []
        self.dropped_not_foreground = 0
        self.dropped_errors = 0
        self.last_error = ""
        self._resolve_error = ""

        if driver_impl is not None:
            self._driver = driver_impl
            self.driver = str(getattr(driver_impl, "name", "injected"))
        else:
            self.driver = resolve_driver(driver, target_hwnd=self.target_hwnd)
            self._driver = _build_driver(self.driver, target_hwnd=self.target_hwnd)
        if not self._driver.available():
            self._resolve_error = (
                getattr(self._driver, "_import_error", "")
                or f"{self.driver} 驱动不可用（缺依赖或缺少目标窗口）"
            )
        # postmessage 把消息投递给窗口本身，不依赖前台；其余必须前台。
        self.require_foreground = bool(require_foreground) and bool(
            getattr(self._driver, "requires_foreground", True)
        )

    # -- 状态 --------------------------------------------------------------
    def _default_foreground(self, hwnd: int) -> bool:
        u = _user32()
        if u is None or not hwnd:
            return True  # 非 Windows / 无目标：不阻断（由 driver 自行失败）
        try:
            fg = int(u.GetForegroundWindow() or 0)
            if not fg:
                return False
            root = int(u.GetAncestor(fg, _GA_ROOT) or fg)
            return root == int(hwnd) or fg == int(hwnd)
        except Exception:
            return True

    def available(self) -> bool:
        return bool(self._driver.available())

    def target_is_foreground(self) -> bool:
        if not self.target_hwnd:
            return True
        try:
            return bool(self._foreground_fn(self.target_hwnd))
        except Exception:
            return False

    def describe(self) -> str:
        parts = [f"driver={self.driver}"]
        if self.target_hwnd:
            parts.append(f"目标窗口=0x{self.target_hwnd:X}")
        parts.append("需前台" if self.require_foreground else "不依赖前台")
        if not self.available():
            parts.append(f"不可用：{self._resolve_error or '驱动未就绪'}")
        return " · ".join(parts)

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": "local",
            "driver": self.driver,
            "available": self.available(),
            "target_hwnd": self.target_hwnd,
            "require_foreground": self.require_foreground,
            "foreground": self.target_is_foreground(),
            "sent": len(self.sent),
            "dropped_not_foreground": self.dropped_not_foreground,
            "dropped_errors": self.dropped_errors,
            "last_error": self.last_error,
        }

    # -- 键码 --------------------------------------------------------------
    def resolve_vk(self, key: str) -> int:
        k = str(key or "").strip().lower()
        if not k:
            raise ValueError("empty key")
        if k in self.key_map:
            return int(self.key_map[k])
        if k.startswith("vk") and k[2:].isdigit():
            return int(k[2:])
        if len(k) == 1:
            return ord(k.upper())
        raise ValueError(f"unknown key binding: {key}")

    # -- 发送 --------------------------------------------------------------
    def send(self, events: Sequence[Any]) -> bool:
        """``HidClient`` 的 ``sender_fn``：事件数组一次性下发。"""
        if not events:
            return True
        with self._lock:
            if self.require_foreground and not self.target_is_foreground():
                self.dropped_not_foreground += 1
                self.last_error = "目标窗口不在前台，事件已丢弃"
                return False
            ok = True
            for ev in events:
                try:
                    vk = self.resolve_vk(getattr(ev, "key", ""))
                except ValueError as exc:
                    self.dropped_errors += 1
                    self.last_error = str(exc)
                    ok = False
                    continue
                action = str(getattr(ev, "action", ""))
                hold = int(getattr(ev, "hold_ms", 0) or 0)
                try:
                    if not self._driver.key(vk, action, hold):
                        self.dropped_errors += 1
                        self.last_error = f"{self.driver} 拒绝事件 {action}/{vk}"
                        ok = False
                except Exception as exc:
                    self.dropped_errors += 1
                    self.last_error = repr(exc)
                    ok = False
                if ok:
                    self.sent.append((getattr(ev, "key", ""), action))
            return ok

    # -- 鼠标（可选，仅 SendInput/Interception 支持）------------------------
    def move(self, dx: int, dy: int) -> bool:
        fn = getattr(self._driver, "move", None)
        return bool(fn(int(dx), int(dy))) if callable(fn) else False

    def click(self, button: str = "left") -> bool:
        fn = getattr(self._driver, "click", None)
        return bool(fn(str(button))) if callable(fn) else False


def probe_local_input(
    driver: str = "auto",
    *,
    target_hwnd: Optional[int] = None,
    require_foreground: bool = True,
) -> Dict[str, Any]:
    """只读探测：解析驱动、是否可用、前台状态；不发送任何按键。"""
    backend = LocalInputBackend(
        driver=driver,
        target_hwnd=target_hwnd,
        require_foreground=require_foreground,
    )
    ok = backend.available()
    detail = backend.describe()
    fg = backend.target_is_foreground()
    if ok and backend.require_foreground and not fg:
        detail += "；目标窗口当前不在前台，注入会被丢弃"
    return {
        "ok": ok,
        "driver": backend.driver,
        "target_hwnd": backend.target_hwnd,
        "require_foreground": backend.require_foreground,
        "foreground": fg,
        "detail": detail,
        "available_drivers": [
            d for d in ("interception", "postmessage", "sendinput")
            if (
                _InterceptionDriver().available() if d == "interception"
                else (_user32() is not None if d == "postmessage" else _SendInputDriver().available())
            )
        ],
    }
