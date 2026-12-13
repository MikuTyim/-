"""kvm/override_server.py
===================================================================
小游戏高优接管 TCP 服务（Phase 6，本轮随 Phase 1 一并落地）。

严格实现 SKILL.md Phase 6-1 的线协议与安全约束：

* Plaintext Loopback TCP NDJSON，默认 ``127.0.0.1:24910``，
  ``TCP_NODELAY=1``，单行上限 64KB。只绑定/只接受 loopback。
* ``noreply=true`` 静默执行零回包；否则回 ``{"id": ..., "ok": bool, ...}``。
* Ops: ping / start / heartbeat / move_px / mouse_down / mouse_up /
  click / release_all / end。
* ``start``：ttl_ms 钳制 500..30000（默认 2000）；中断 bot 睡眠
  (``override_pause_event``)、拿 ``hid_lock``、释放 bot 按键、切换
  ``mouse_mode``（保存 prior mode）；允许 reconnect takeover（新
  ``session_seq``，释放旧 owner 的按键）。
* 像素坐标 -> signed 16-bit HID：
  ``round(((clamp(c) + 0.5) / dim) * 65535) - 32768``。
* 非 active -> ``code="not_active"``；非 owner -> ``code="not_owner"``。
* ``KvmOverrideMover``：单一合并线程 latest-wins 处理 noreply 60Hz
  move_px，不持 ``_state_lock``；严格 DAG 锁层级
  ``_state_lock -> drain pending -> hid_lock -> _stats_lock`` 防 AB-BA。
* 看门狗（20-50ms）与 socket finally：TTL 到期 / 断线 / 漏发 end 时
  自动释放鼠标键盘、恢复 mouse_mode、清理状态、resume bot 循环。
* 状态暴露：``override_active`` / ``override_game_type`` /
  ``override_phase`` / ``override_started_at`` 供 runtime_engine 使用。

单机替换：鼠标输出经可注入 ``mouse_sink`` 完成，默认按 HID 后端选择
（local -> ctypes SetCursorPos/mouse_event；tcp -> 网关 NDJSON）。
单元测试注入 NullMouseSink 与 fake clock，零实机、零第三方依赖。
"""

from __future__ import annotations

import ctypes
import json
import math
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set, Tuple

from .hid_client import HidClient

__all__ = [
    "DEFAULT_OVERRIDE_HOST",
    "DEFAULT_OVERRIDE_PORT",
    "MAX_LINE_BYTES",
    "TTL_MIN_MS",
    "TTL_MAX_MS",
    "TTL_DEFAULT_MS",
    "WATCHDOG_INTERVAL_S",
    "map_coord",
    "MouseSink",
    "NullMouseSink",
    "LocalMouseSink",
    "GatewayMouseSink",
    "KvmOverrideMover",
    "KvmOverrideServer",
    "build_mouse_sink",
]


DEFAULT_OVERRIDE_HOST = "127.0.0.1"
DEFAULT_OVERRIDE_PORT = 24910
MAX_LINE_BYTES = 64 * 1024
TTL_MIN_MS = 500
TTL_MAX_MS = 30000
TTL_DEFAULT_MS = 2000
WATCHDOG_INTERVAL_S = 0.03  # 30ms，落在 20-50ms 区间

Coord = Tuple[float, float, float, float]  # x, y, width, height


# ---------------------------------------------------------------------------
# 坐标映射：像素 -> signed 16-bit HID
# ---------------------------------------------------------------------------
def map_coord(c: float, dim: float) -> int:
    """``round(((clamp(c) + 0.5) / dim) * 65535) - 32768``。

    clamp 到 [0, dim-1]，dim<=0 抛 ValueError。输出位于 [-32768, 32767]。
    ``c`` 为 NaN/Inf 时同样抛 ValueError（非有限坐标会静默产生垃圾位移）。
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    if not math.isfinite(float(c)):
        raise ValueError("coord must be finite")
    cc = int(c)
    if cc < 0:
        cc = 0
    elif cc > dim - 1:
        cc = int(dim - 1)
    return int(round(((cc + 0.5) / dim) * 65535)) - 32768


# ---------------------------------------------------------------------------
# 鼠标输出端（可注入）
# ---------------------------------------------------------------------------
class MouseSink:
    """鼠标输出抽象接口。"""

    def move(self, hid_x: int, hid_y: int) -> bool:
        raise NotImplementedError

    def down(self, button: str) -> bool:
        raise NotImplementedError

    def up(self, button: str) -> bool:
        raise NotImplementedError

    def set_mode(self, mode: str) -> str:
        """切换 mouse_mode，返回切换前的 mode（prior mode）。"""
        raise NotImplementedError

    def restore_mode(self, prior_mode: str) -> bool:
        raise NotImplementedError

    def release_all(self, held: Set[str]) -> bool:
        """释放所有按住的鼠标键。"""
        raise NotImplementedError

    def close(self) -> None:
        pass


class NullMouseSink(MouseSink):
    """记录型 sink，供单元测试使用。"""

    def __init__(self, *, prior_mode: str = "absolute"):
        self.prior_mode = prior_mode
        self.mode = prior_mode
        self.moves: list = []
        self.pressed: list = []
        self.released: list = []
        self.restores: list = []
        self.lock = threading.Lock()

    def move(self, hid_x: int, hid_y: int) -> bool:
        with self.lock:
            self.moves.append((hid_x, hid_y))
        return True

    def down(self, button: str) -> bool:
        with self.lock:
            self.pressed.append(button)
        return True

    def up(self, button: str) -> bool:
        with self.lock:
            self.released.append(button)
        return True

    def set_mode(self, mode: str) -> str:
        with self.lock:
            prior = self.mode
            self.mode = mode
            return prior

    def restore_mode(self, prior_mode: str) -> bool:
        with self.lock:
            self.restores.append(prior_mode)
            self.mode = prior_mode
            return True

    def release_all(self, held: Set[str]) -> bool:
        with self.lock:
            for button in list(held):
                self.released.append(button)
        return True


class LocalMouseSink(MouseSink):
    """单机键鼠后端（仅 backend="local" 使用）。

    无法加载 user32 时退化为记录器，保证跨平台可导入与测试。
    """

    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_ABSOLUTE = 0x8000
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040

    _BUTTONS = {
        "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
        "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
    }

    def __init__(self, *, screen_size: Optional[Tuple[int, int]] = None):
        self.mode = "absolute"
        self.moves: list = []
        self._user32: Any = None
        self._screen = screen_size
        try:  # pragma: no cover - 仅 Windows 生效
            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            if self._screen is None:
                self._screen = (
                    int(self._user32.GetSystemMetrics(0)),
                    int(self._user32.GetSystemMetrics(1)),
                )
        except Exception:
            self._user32 = None
            if self._screen is None:
                self._screen = (1920, 1080)

    def move(self, hid_x: int, hid_y: int) -> bool:  # pragma: no cover - 需实机
        self.moves.append((hid_x, hid_y))
        if self._user32 is None:
            return True
        sw, sh = self._screen
        # HID 归一化坐标 -> 屏幕像素
        px = int(round(((hid_x + 32768) / 65535) * max(0, sw - 1)))
        py = int(round(((hid_y + 32768) / 65535) * max(0, sh - 1)))
        if self.mode == "absolute":
            self._user32.SetCursorPos(px, py)
        else:
            # 相对模式：以绝对坐标之差近似（网关若支持 move_px 可覆盖此行为）
            self._user32.mouse_event(self.MOUSEEVENTF_MOVE, px, py, 0, 0)
        return True

    def down(self, button: str) -> bool:  # pragma: no cover - 需实机
        spec = self._BUTTONS.get(button.lower())
        if spec is None:
            return False
        if self._user32 is not None:
            self._user32.mouse_event(spec[0], 0, 0, 0, 0)
        return True

    def up(self, button: str) -> bool:  # pragma: no cover - 需实机
        spec = self._BUTTONS.get(button.lower())
        if spec is None:
            return False
        if self._user32 is not None:
            self._user32.mouse_event(spec[1], 0, 0, 0, 0)
        return True

    def set_mode(self, mode: str) -> str:
        prior = self.mode
        self.mode = mode or "absolute"
        return prior

    def restore_mode(self, prior_mode: str) -> bool:
        self.mode = prior_mode or "absolute"
        return True

    def release_all(self, held: Set[str]) -> bool:  # pragma: no cover - 需实机
        for b in list(held):
            self.up(b)
        return True


class GatewayMouseSink(MouseSink):
    """TCP 网关路径：把鼠标动作按 NDJSON 转发给 HID 网关。"""

    def __init__(self, hid_client: HidClient):
        self.hid = hid_client
        self.mode = "absolute"

    def _send(self, obj: dict) -> bool:
        gw = self.hid.gateway
        if gw is None:
            return False
        return gw.send(obj)

    def move(self, hid_x: int, hid_y: int) -> bool:
        return self._send({"op": "mouse_move", "x": hid_x, "y": hid_y})

    def down(self, button: str) -> bool:
        return self._send({"op": "mouse_down", "button": button})

    def up(self, button: str) -> bool:
        return self._send({"op": "mouse_up", "button": button})

    def set_mode(self, mode: str) -> str:
        prior = self.mode
        self.mode = mode or "absolute"
        self._send({"op": "mouse_mode", "mode": self.mode})
        return prior

    def restore_mode(self, prior_mode: str) -> bool:
        self.mode = prior_mode or "absolute"
        return self._send({"op": "mouse_mode", "mode": self.mode})

    def release_all(self, held: Set[str]) -> bool:
        ok = True
        for b in list(held):
            ok = self.up(b) and ok
        return ok


def build_mouse_sink(hid_client: HidClient) -> MouseSink:
    """按 HID 后端选择默认 mouse sink。"""
    if hid_client.backend == "tcp":
        return GatewayMouseSink(hid_client)
    return LocalMouseSink()


# ---------------------------------------------------------------------------
# 合并移动线程
# ---------------------------------------------------------------------------
class KvmOverrideMover:
    """latest-wins 合并线程：60Hz noreply move_px 不经 _state_lock。

    锁层级：worker 仅持本对象 ``_lock`` 取出 pending，随后调用
    ``send_fn``（其内部拿 hid_lock）。因此与 ``_state_lock`` 之间
    不存在反向获取，配合 server 的 DAG 顺序避免 AB-BA。
    """

    def __init__(self, send_fn: Callable[[Coord], bool]):
        self._send_fn = send_fn
        self._lock = threading.Lock()
        self._pending: Optional[Coord] = None
        self._event = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_sent: Optional[Coord] = None

    def submit(self, coord: Coord) -> None:
        with self._lock:
            self._pending = coord  # latest-wins：直接覆盖旧值
        self._event.set()

    def drain(self) -> Optional[Coord]:
        """取出并清空 pending（调用者需按 DAG 顺序调用）。"""
        with self._lock:
            coord = self._pending
            self._pending = None
            return coord

    def clear_pending(self) -> None:
        with self._lock:
            self._pending = None

    def has_pending(self) -> bool:
        with self._lock:
            return self._pending is not None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._event.wait(0.02)
            self._event.clear()
            if self._stop.is_set():
                break
            coord = self.drain()
            if coord is None:
                continue
            try:
                self._send_fn(coord)
                self.last_sent = coord
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="kvm-override-mover", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


# ---------------------------------------------------------------------------
# 服务端
# ---------------------------------------------------------------------------
@dataclass
class OverrideSnapshot:
    override_active: bool
    override_game_type: str
    override_phase: str
    override_started_at: Optional[float]
    session_seq: int
    ttl_ms: int
    owner_id: Optional[int]
    held_buttons: Set[str] = field(default_factory=set)
    moves_sent: int = 0
    timeouts: int = 0

    def as_dict(self) -> dict:
        return {
            "override_active": self.override_active,
            "override_game_type": self.override_game_type,
            "override_phase": self.override_phase,
            "override_started_at": self.override_started_at,
            "session_seq": self.session_seq,
            "ttl_ms": self.ttl_ms,
            "owner_id": self.owner_id,
            "held_buttons": sorted(self.held_buttons),
            "moves_sent": self.moves_sent,
            "timeouts": self.timeouts,
        }


class KvmOverrideServer:
    """回环 NDJSON 高优接管服务。

    ``clock`` 可注入以便测试 TTL；``bot_pause_callback(bool)`` 供
    runtime_engine 注入 grabber.set_paused 等低算力暂停动作。
    """

    def __init__(
        self,
        hid_client: HidClient,
        *,
        host: str = DEFAULT_OVERRIDE_HOST,
        port: int = DEFAULT_OVERRIDE_PORT,
        mouse_sink: Optional[MouseSink] = None,
        bot_pause_callback: Optional[Callable[[bool], None]] = None,
        clock: Callable[[], float] = time.monotonic,
        watchdog_interval_s: float = WATCHDOG_INTERVAL_S,
    ):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("override server must bind loopback only")
        self.hid = hid_client
        self.host = host
        self.port = port
        self.clock = clock
        self.bot_pause_callback = bot_pause_callback
        self.mouse_sink = mouse_sink or build_mouse_sink(hid_client)
        # 看门狗周期按 SKILL.md 约束收敛到 20-50ms；注入值仅用于测试提速，
        # 越界一律回落默认值（此前该参数被忽略，注入无效）。
        try:
            interval = float(watchdog_interval_s)
        except (TypeError, ValueError):
            interval = WATCHDOG_INTERVAL_S
        if not (0.02 <= interval <= 0.05):
            interval = WATCHDOG_INTERVAL_S
        self.watchdog_interval_s = interval

        # 共享锁直接引用 HidClient 的 RLock，保证 DAG 中 hid_lock 唯一
        self.hid_lock = hid_client.hid_lock
        self._state_lock = threading.RLock()
        self._stats_lock = threading.Lock()

        self._mover = KvmOverrideMover(send_fn=self._send_move)

        self._active = False
        self._owner_id: Optional[int] = None
        self._session_seq = 0
        self._game_type = "none"
        self._phase = ""
        self._started_at: Optional[float] = None
        self._ttl_ms = TTL_DEFAULT_MS
        self._last_activity = 0.0
        self._saved_mode: Optional[str] = None
        self._held_buttons: Set[str] = set()
        self._moves_sent = 0
        self._timeouts = 0

        self._stop = threading.Event()
        self._listen_sock: Optional[socket.socket] = None
        self._bound_port = 0
        self._clients: Set[socket.socket] = set()
        self._owner_sockets: Dict[int, socket.socket] = {}
        self._clients_lock = threading.Lock()
        self._watchdog: Optional[threading.Thread] = None
        self._next_conn_id = 1

    # -- 状态暴露 ----------------------------------------------------------
    @property
    def override_active(self) -> bool:
        return self._active

    @property
    def override_game_type(self) -> str:
        return self._game_type

    @property
    def override_phase(self) -> str:
        return self._phase

    @property
    def override_started_at(self) -> Optional[float]:
        return self._started_at

    @property
    def bound_port(self) -> int:
        """实际监听端口（``port=0`` 时由内核分配）。未启动返回 0。"""
        return self._bound_port

    @property
    def listening(self) -> bool:
        return self._listen_sock is not None

    def snapshot(self) -> OverrideSnapshot:
        with self._state_lock:
            return OverrideSnapshot(
                override_active=self._active,
                override_game_type=self._game_type,
                override_phase=self._phase,
                override_started_at=self._started_at,
                session_seq=self._session_seq,
                ttl_ms=self._ttl_ms,
                owner_id=self._owner_id,
                held_buttons=set(self._held_buttons),
                moves_sent=self._moves_sent,
                timeouts=self._timeouts,
            )

    # -- 坐标 / 发送 -------------------------------------------------------
    @staticmethod
    def _map_coord(coord: Coord) -> Tuple[int, int]:
        x, y, width, height = coord
        return map_coord(x, width), map_coord(y, height)

    def _send_move(self, coord: Coord) -> bool:
        """在 hid_lock 下发送一次移动（DAG 末端，不拿 state_lock）。

        非接管期一律丢弃：``end``/TTL/断线之后合并线程里可能还残留最后一次
        60Hz 移动，若不拦截会把真人接管中的鼠标瞬间拽走。
        """
        if not self._active:
            return False
        hx, hy = self._map_coord(coord)
        with self.hid_lock:
            ok = self.mouse_sink.move(hx, hy)
        if ok:
            with self._stats_lock:
                self._moves_sent += 1
        return ok

    # -- 生命周期清理 ------------------------------------------------------
    def _release_mouse_locked(self) -> None:
        """在 hid_lock 内释放所有鼠标按键。"""
        with self.hid_lock:
            self.mouse_sink.release_all(self._held_buttons)
            self._held_buttons.clear()

    def _cleanup(self, reason: str) -> None:
        """统一收尾：释放键鼠、恢复 mode、清状态、resume bot。"""
        with self._state_lock:
            if not self._active:
                return
            self._mover.clear_pending()
            self._release_mouse_locked()
            with self.hid_lock:
                # set_override(False) 内部释放 bot 按键并置 override_resume_event
                self.hid.set_override(False)
            if self._saved_mode is not None:
                with self.hid_lock:
                    self.mouse_sink.restore_mode(self._saved_mode)
                self._saved_mode = None
            self._active = False
            self._owner_id = None
            self._game_type = "none"
            self._phase = ""
            self._started_at = None
            if self.bot_pause_callback is not None:
                try:
                    self.bot_pause_callback(False)
                except Exception:
                    pass
        if reason == "ttl_expired":
            with self._stats_lock:
                self._timeouts += 1

    # -- 请求处理 ----------------------------------------------------------
    @staticmethod
    def _coord_from_req(req: dict) -> Optional[Coord]:
        """解析 (x, y, width, height)；非法/非有限/非正维度返回 None。"""
        values = []
        for key, fallback in (("x", 0), ("y", 0), ("width", 1), ("height", 1)):
            raw = req.get(key, fallback)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(val):
                return None
            values.append(val)
        x, y, width, height = values
        if width <= 0 or height <= 0:
            return None
        return (x, y, width, height)

    def handle_request(self, req: dict, conn_id: int) -> Optional[dict]:
        """处理一条 NDJSON 请求；noreply 返回 None（零回包）。

        任何 op 携带 ``noreply: true`` 都按零回包执行（此前只有 move_px 生效）。
        单条请求的畸形字段不得杀死连接线程：这里统一回落 ``bad_request``。
        """
        if not isinstance(req, dict):
            return {"ok": False, "code": "bad_request"}
        noreply = req.get("noreply") is True
        req_id = req.get("id")
        try:
            resp = self._dispatch(req, conn_id, req.get("op"), req_id)
        except (TypeError, ValueError, OverflowError) as exc:
            resp = {"id": req_id, "ok": False, "code": "bad_request", "error": str(exc)}
        return None if noreply else resp

    def _dispatch(
        self, req: dict, conn_id: int, op: Any, req_id: Any
    ) -> Optional[dict]:
        # noreply 60Hz move_px 快路径：只读原子标志，不拿 _state_lock
        if op == "move_px" and req.get("noreply") is True:
            if not self._active or self._owner_id != conn_id:
                return None
            coord = self._coord_from_req(req)
            if coord is None:  # 静默路径不能回错，直接丢弃该帧
                return None
            self._last_activity = self.clock()
            self._mover.submit(coord)
            return None

        if op == "ping":
            return {"id": req_id, "ok": True}

        if op == "start":
            return self._op_start(req, conn_id)

        # 其余控制操作要求 active + owner
        if not self._active:
            return {"id": req_id, "ok": False, "code": "not_active"}
        if self._owner_id != conn_id:
            return {"id": req_id, "ok": False, "code": "not_owner"}

        self._last_activity = self.clock()
        with self._state_lock:
            if op == "heartbeat":
                return {"id": req_id, "ok": True, "session_seq": self._session_seq}

            if op == "move_px":
                # DAG: state -> drain pending -> hid_lock(在 _send_move 内) -> stats
                self._mover.drain()
                coord = self._coord_from_req(req)
                if coord is None:
                    return {"id": req_id, "ok": False, "code": "bad_request"}
                ok = self._send_move(coord)
                return {"id": req_id, "ok": ok}

            if op in ("mouse_down", "mouse_up", "click"):
                return self._op_mouse(op, req, req_id)

            if op == "release_all":
                # 鼠标键 + 键盘键一并释放：小游戏客户端只发 release_all 时，
                # 不能留下任何一直被按住的键（例如它自己悄悄按下过的方向键）。
                self._release_mouse_locked()
                with self.hid_lock:
                    self.hid.release_all(bypass_override=True)
                return {"id": req_id, "ok": True}

            if op == "end":
                self._cleanup("end")
                return {"id": req_id, "ok": True}

            return {"id": req_id, "ok": False, "code": "unknown_op"}

    def _op_start(self, req: dict, conn_id: int) -> dict:
        req_id = req.get("id")
        raw_ttl = req.get("ttl_ms", TTL_DEFAULT_MS)
        try:
            ttl = int(raw_ttl)
        except (TypeError, ValueError):
            ttl = TTL_DEFAULT_MS
        ttl = max(TTL_MIN_MS, min(TTL_MAX_MS, ttl))

        with self._state_lock:
            # takeover：清掉旧 owner 的按键与待发移动
            self._mover.clear_pending()
            # 连锁 takeover 时必须以「本次接管前的机器人模式」为恢复目标；
            # 若每层都覆盖 _saved_mode，退出时会恢复到上一层的小游戏模式。
            keep_saved = self._saved_mode if self._active else None
            with self.hid_lock:
                if self._held_buttons:
                    self.mouse_sink.release_all(self._held_buttons)
                    self._held_buttons.clear()
                # interrupt bot sleeps + release bot keys + 置 override_active
                self.hid.set_override(True)
                prior = self.mouse_sink.set_mode(
                    str(req.get("mouse_mode") or "absolute")
                )
            self._saved_mode = keep_saved if keep_saved is not None else prior

            self._session_seq += 1
            self._active = True
            self._owner_id = conn_id
            self._game_type = str(req.get("game_type", "none"))
            self._phase = str(req.get("phase", ""))
            self._ttl_ms = ttl
            now = self.clock()
            self._started_at = now
            self._last_activity = now

            if req.get("release_all", True):
                with self.hid_lock:
                    self.hid.release_all(bypass_override=True)

            if self.bot_pause_callback is not None:
                try:
                    self.bot_pause_callback(True)
                except Exception:
                    pass

        return {
            "id": req_id,
            "ok": True,
            "session_seq": self._session_seq,
            "ttl_ms": ttl,
        }

    def _op_mouse(self, op: str, req: dict, req_id: Any) -> dict:
        button = str(req.get("button", "left"))
        with self.hid_lock:
            if op == "mouse_down":
                ok = self.mouse_sink.down(button)
                if ok:
                    self._held_buttons.add(button)
            elif op == "mouse_up":
                ok = self.mouse_sink.up(button)
                self._held_buttons.discard(button)
            else:  # click：按下失败也必须补一次抬起，避免指针状态卡在按下
                pressed = self.mouse_sink.down(button)
                released = self.mouse_sink.up(button)
                self._held_buttons.discard(button)
                ok = pressed and released
        return {"id": req_id, "ok": ok}

    # -- 看门狗 / 断线 ------------------------------------------------------
    def _cleanup_if_expired(self) -> bool:
        """在 state 锁内二次校验 TTL，命中才收尾。

        看门狗先无锁判定、再调 ``_cleanup`` 会与 60Hz heartbeat 竞态：
        判定到期到真正清理之间如果刚好来了一帧心跳，就会把活会话掐掉。
        """
        with self._state_lock:
            if not self._active:
                return False
            if (self.clock() - self._last_activity) * 1000.0 <= self._ttl_ms:
                return False
        self._cleanup("ttl_expired")
        return True

    def _watchdog_loop(self, interval_s: float) -> None:
        while not self._stop.is_set():
            if self._stop.wait(interval_s):
                break
            with self._state_lock:
                if not self._active:
                    continue
                owner = self._owner_id
            if self._cleanup_if_expired():
                continue
            # 断线回收：owner 对应 socket 已关闭
            if owner is not None and not self._is_owner_connected(owner):
                self._cleanup("disconnect")

    def _is_owner_connected(self, conn_id: int) -> bool:
        """owner socket 仍在活跃集合即视为已连接（断开时 _on_disconnect 会移除）。"""
        with self._clients_lock:
            return conn_id in self._owner_sockets

    def _on_disconnect(self, conn_id: int) -> None:
        with self._clients_lock:
            self._owner_sockets.pop(conn_id, None)
        with self._state_lock:
            if self._active and self._owner_id == conn_id:
                self._cleanup("disconnect")

    # -- 网络服务 ----------------------------------------------------------
    def _client_loop(self, conn: socket.socket, conn_id: int) -> None:
        buf = b""
        skip_line = False  # 正在丢弃一条超长（>64KB）未终结帧
        try:
            with self._clients_lock:
                self._clients.add(conn)
                self._owner_sockets[conn_id] = conn
            while not self._stop.is_set():
                try:
                    data = conn.recv(MAX_LINE_BYTES)
                except OSError:
                    break
                if not data:
                    break
                buf += data
                # 单行上限 64KB：迟迟不发换行会让缓冲区无限增长（内存耗尽型
                # 攻击）。整条丢弃到下一个换行，再从行首重新对齐。
                if skip_line:
                    if b"\n" in buf:
                        buf = buf.split(b"\n", 1)[1]
                        skip_line = False
                    else:
                        buf = b""
                        continue
                elif b"\n" not in buf and len(buf) > MAX_LINE_BYTES:
                    buf = b""
                    skip_line = True
                    continue
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if len(line) > MAX_LINE_BYTES:
                        continue
                    try:
                        req = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    try:
                        resp = self.handle_request(req, conn_id)
                    except Exception as exc:  # noqa: BLE001 - 单条请求不得杀死连接
                        resp = {
                            "id": None,
                            "ok": False,
                            "code": "internal_error",
                            "error": str(exc),
                        }
                    if resp is None:  # noreply：零回包
                        continue
                    try:
                        conn.sendall(json.dumps(resp).encode("utf-8") + b"\n")
                    except OSError:
                        return
        finally:
            with self._clients_lock:
                self._clients.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
            self._on_disconnect(conn_id)

    def start(self) -> None:
        """启动监听、看门狗与合并线程（幂等）。"""
        if self._listen_sock is not None:
            return
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.2)
        except OSError:
            try:
                sock.close()
            except OSError:
                pass
            raise
        self._listen_sock = sock
        self._bound_port = int(sock.getsockname()[1])
        self._mover.start()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            args=(self.watchdog_interval_s,),
            name="kvm-override-watchdog",
            daemon=True,
        )
        self._watchdog.start()

    def serve_forever(self) -> None:
        """阻塞式 accept 循环。"""
        if self._listen_sock is None:
            self.start()
        assert self._listen_sock is not None
        while not self._stop.is_set():
            try:
                conn, addr = self._listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            # 只接受 loopback
            if addr[0] not in ("127.0.0.1", "::1", "localhost"):
                conn.close()
                continue
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with self._clients_lock:
                cid = self._next_conn_id
                self._next_conn_id += 1
            threading.Thread(
                target=self._client_loop,
                args=(conn, cid),
                name=f"kvm-override-client-{cid}",
                daemon=True,
            ).start()

    def shutdown(self) -> None:
        self._stop.set()
        self._cleanup("shutdown")
        self._mover.stop()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        self._bound_port = 0
        with self._clients_lock:
            clients = list(self._clients)
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if self._watchdog is not None:
            self._watchdog.join(timeout=1.0)
        self.mouse_sink.close()
