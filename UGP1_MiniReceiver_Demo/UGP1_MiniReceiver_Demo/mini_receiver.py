"""UGP1 安全加密对外输出 —— 独立接收端测试小程序 (GUI + CLI + SDK).

本工具包完全独立于主程序运行，无需放入主程序目录，可解压在任意位置使用。
功能特性:
- 独立零第三方依赖（内置 OpenSSL 3.0 ctypes 绑定与 UGP1 协议客户端 `secure_ipc.py`）
- 自动记忆配对密钥（粘贴一次后自动保存在本目录 `receiver_config.json` 中）
- 完整的 UGP1 协议栈：
  * 动态管道名派生 (`\\\\.\\pipe\\ugp1_<sha256[:20]>`) 或自定义管道名
  * X25519 ECDHE 临时密钥交换 + 256-bit PSK HMAC-SHA256 双向认证握手
  * HKDF-SHA256 会话密钥派生 + AES-256-GCM 逐帧解密与严格递增序号防重放
- 直观的实时遥测监视面板（支持窗口置顶）：
  * 实时展示 `in_minigame` (是否在小游戏中)、`game_type` (`shapes` / `mushroom`)、`phase`、`round_id`
  * 实时展示动作指令 (`NONE` / `MOVE` / `CLICK`)、`action_id`、窗口客户区坐标 `client_point`、屏幕坐标 `screen_point`、通信延迟 `latency_ms`
  * 实时展示最新解密的原始 JSON 数据帧（方便开发者对照字段调试）
- 可选的本机硬件级 `SendInput` 测试控鼠执行器（带 `F7` 全局紧急中断热键），仅用于测试验证坐标准确性
"""

import argparse
import ctypes
import json
import os
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from secure_ipc import (
    MSG_ENCRYPTED_DATA,
    MSG_HEARTBEAT,
    AuthError,
    SecureIpcClient,
    SecureIpcError,
    derive_pipe_name,
    validate_pipe_name,
)

HERE = Path(__file__).resolve().parent
LOCAL_CONFIG_FILE = HERE / "receiver_config.json"

# ---------------------------------------------------------------------------
# Windows SendInput 硬件级鼠标注入与 DPI 感知辅助函数（供接收端测试控鼠验证使用）
# ---------------------------------------------------------------------------

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
VK_F7 = 0x76
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TokenIntegrityLevel = 25
SECURITY_MANDATORY_HIGH_RID = 0x3000
ERROR_ACCESS_DENIED = 5
UIPI_WARNING_MSG = "⚠️ 目标游戏窗口以管理员权限运行，请右键以管理员身份运行本接收端，否则鼠标控制将被系统拦截"

ULONG_PTR = ctypes.c_size_t
_SELF_INTEGRITY_RID: Optional[int] = None


def _get_process_integrity_rid(h_proc: Any) -> Optional[int]:
    """Query the Windows Mandatory Integrity Control (MIC) RID for a process handle."""
    if sys.platform != "win32" or not h_proc:
        return None
    try:
        adv32 = ctypes.WinDLL("advapi32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h_token = wintypes.HANDLE()
        if not adv32.OpenProcessToken(wintypes.HANDLE(h_proc), TOKEN_QUERY, ctypes.byref(h_token)):
            return None
        try:
            needed = wintypes.DWORD(0)
            adv32.GetTokenInformation(h_token, TokenIntegrityLevel, None, 0, ctypes.byref(needed))
            if needed.value == 0:
                return None
            buf = ctypes.create_string_buffer(needed.value)
            if not adv32.GetTokenInformation(h_token, TokenIntegrityLevel, buf, needed.value, ctypes.byref(needed)):
                return None
            sid_ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
            if not sid_ptr:
                return None
            adv32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
            adv32.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
            adv32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
            adv32.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
            count_ptr = adv32.GetSidSubAuthorityCount(sid_ptr)
            if not count_ptr or count_ptr[0] == 0:
                return None
            rid_ptr = adv32.GetSidSubAuthority(sid_ptr, count_ptr[0] - 1)
            if not rid_ptr:
                return None
            return int(rid_ptr[0])
        finally:
            k32.CloseHandle(h_token)
    except Exception:
        return None


def _is_target_hwnd_uipi_blocked(target_hwnd: int) -> bool:
    """Check if target_hwnd belongs to an elevated (High/System) process while our process is Medium integrity."""
    global _SELF_INTEGRITY_RID
    if sys.platform != "win32" or not target_hwnd:
        return False
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        if _SELF_INTEGRITY_RID is None:
            _SELF_INTEGRITY_RID = _get_process_integrity_rid(k32.GetCurrentProcess()) or 0x2000
        if _SELF_INTEGRITY_RID >= SECURITY_MANDATORY_HIGH_RID:
            return False

        if not u32.IsWindow(wintypes.HWND(target_hwnd)):
            return False
        pid = wintypes.DWORD(0)
        u32.GetWindowThreadProcessId(wintypes.HWND(target_hwnd), ctypes.byref(pid))
        if not pid.value:
            return False

        ctypes.set_last_error(0)
        h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not h_proc:
            if ctypes.get_last_error() == ERROR_ACCESS_DENIED:
                return True
            return False
        try:
            target_rid = _get_process_integrity_rid(h_proc)
            if target_rid is not None and target_rid >= SECURITY_MANDATORY_HIGH_RID > _SELF_INTEGRITY_RID:
                return True
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        pass
    return False


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _send_input_move(x: int, y: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        u32 = ctypes.windll.user32
        vx = u32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = u32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(1, u32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(1, u32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        norm_x = int(round(((int(x) - vx) * 65535) / max(1, vw - 1)))
        norm_y = int(round(((int(y) - vy) * 65535) / max(1, vh - 1)))
        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=norm_x,
                dy=norm_y,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            ),
        )
        sent = u32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            return bool(u32.SetCursorPos(int(x), int(y)))
        return True
    except Exception:
        return False


def _send_input_left_click(x: int, y: int, hold_sec: float = 0.025) -> bool:
    if sys.platform != "win32":
        return False
    try:
        _send_input_move(x, y)
        u32 = ctypes.windll.user32
        down = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0))
        up = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0))
        u32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
        if hold_sec > 0:
            time.sleep(hold_sec)
        u32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
        return True
    except Exception:
        return False


def _client_to_screen(hwnd: int, cx: int, cy: int) -> Optional[tuple[int, int]]:
    if sys.platform != "win32" or not hwnd:
        return None
    try:
        u32 = ctypes.windll.user32
        if not u32.IsWindow(wintypes.HWND(hwnd)):
            return None
        pt = POINT(int(cx), int(cy))
        if u32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    return None


def _load_saved_config() -> Dict[str, Any]:
    try:
        if LOCAL_CONFIG_FILE.is_file():
            data = json.loads(LOCAL_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_local_config(token_hex: str, pipe_name: str) -> None:
    try:
        LOCAL_CONFIG_FILE.write_text(
            json.dumps({"token_hex": token_hex.strip(), "pipe_name": pipe_name.strip()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 核心接收端控制器 (可被外部 Python 脚本直接 import 复用)
# ---------------------------------------------------------------------------

class MiniReceiverController:
    """极简外部加密接收端核心控制器：解密 UGP1 数据帧、计算通信延迟，并支持回调与可选的测试控鼠执行。"""

    def __init__(
        self,
        pipe_name: str = "auto",
        token_hex: str = "",
        execute_mouse: bool = False,
        on_frame_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.pipe_name = (pipe_name or "auto").strip()
        self.token_hex = (token_hex or "").strip()
        self.execute_mouse = bool(execute_mouse)
        self.on_frame_callback = on_frame_callback

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hotkey_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.connected = False
        self.status_text = "未连接 — 请粘贴 64 位配对密钥并点击「连接加密管道」"
        self.frames_received = 0
        self.actions_executed = 0
        self.last_seq = 0
        self.last_latency_ms = 0.0
        self.in_minigame = False
        self.last_game_type = "none"
        self.last_phase = "IDLE"
        self.last_round_id = 0
        self.last_action = "NONE"
        self.last_action_id = 0
        self.last_client_pt = None
        self.last_screen_pt = None
        self.last_target_hwnd = 0
        self.last_client_rect = None
        self.last_slot = None
        self.last_raw_payload: Dict[str, Any] = {}
        self.last_error = ""

        # 已执行的最新 CLICK action_id（防止重复点击同一动作）
        self._last_executed_click_id = -1
        self._uipi_cache: Dict[int, bool] = {}

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "connected": self.connected,
                "status_text": self.status_text,
                "pipe_name": self.pipe_name,
                "execute_mouse": self.execute_mouse,
                "frames_received": self.frames_received,
                "actions_executed": self.actions_executed,
                "last_seq": self.last_seq,
                "last_latency_ms": round(self.last_latency_ms, 3),
                "in_minigame": self.in_minigame,
                "last_game_type": self.last_game_type,
                "last_phase": self.last_phase,
                "last_round_id": self.last_round_id,
                "last_action": self.last_action,
                "last_action_id": self.last_action_id,
                "last_client_pt": self.last_client_pt,
                "last_screen_pt": self.last_screen_pt,
                "last_target_hwnd": self.last_target_hwnd,
                "last_client_rect": self.last_client_rect,
                "last_slot": self.last_slot,
                "last_raw_payload": dict(self.last_raw_payload),
                "last_error": self.last_error,
            }

    def set_execute_mouse(self, enabled: bool) -> None:
        with self._lock:
            self.execute_mouse = bool(enabled)

    def start(self, pipe_name: Optional[str] = None, token_hex: Optional[str] = None) -> None:
        if pipe_name is not None:
            self.pipe_name = pipe_name.strip() or "auto"
        if token_hex is not None:
            self.token_hex = token_hex.strip()

        if len(self.token_hex) != 64:
            with self._lock:
                self.last_error = "配对密钥格式无效（需为 64 位十六进制字符串）"
                self.status_text = f"❌ {self.last_error}"
            return
        try:
            bytes.fromhex(self.token_hex)
        except ValueError:
            with self._lock:
                self.last_error = "配对密钥包含非十六进制字符"
                self.status_text = f"❌ {self.last_error}"
            return

        if not self.pipe_name or self.pipe_name.lower() == "auto":
            self.pipe_name = derive_pipe_name(self.token_hex)
        else:
            try:
                self.pipe_name = validate_pipe_name(self.pipe_name)
            except Exception as e:
                with self._lock:
                    self.last_error = f"管道名称非法: {e}"
                    self.status_text = f"❌ {self.last_error}"
                return

        _save_local_config(self.token_hex, pipe_name or "auto")

        self.stop()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="MiniReceiverWorker")
        self._thread.start()

        if self._hotkey_thread is None or not self._hotkey_thread.is_alive():
            self._hotkey_thread = threading.Thread(target=self._f7_listener_loop, daemon=True, name="MiniReceiverF7")
            self._hotkey_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self.connected = False
            self.status_text = "已断开连接 (STOPPED)"

    def _f7_listener_loop(self) -> None:
        if sys.platform != "win32":
            return
        u32 = ctypes.windll.user32
        was_down = False
        while not self._stop_evt.is_set():
            try:
                state = u32.GetAsyncKeyState(VK_F7)
                is_down = bool(state & 0x8000)
                if is_down and not was_down:
                    with self._lock:
                        if self.execute_mouse:
                            self.execute_mouse = False
                            self.status_text = "⚠️ F7 紧急中断：已停止接收端鼠标执行"
                was_down = is_down
            except Exception:
                pass
            time.sleep(0.03)

    def _resolve_screen_coords(self, payload: Dict[str, Any]) -> Optional[tuple[int, int]]:
        hwnd = int(payload.get("target_hwnd") or 0)
        cpt = payload.get("client_point")
        if hwnd and isinstance(cpt, (list, tuple)) and len(cpt) == 2 and cpt[0] is not None and cpt[1] is not None:
            conv = _client_to_screen(hwnd, int(cpt[0]), int(cpt[1]))
            if conv is not None:
                return conv
        spt = payload.get("screen_point")
        if isinstance(spt, (list, tuple)) and len(spt) == 2 and spt[0] is not None and spt[1] is not None:
            return (int(spt[0]), int(spt[1]))
        return None

    def _check_hwnd_uipi(self, hwnd: int) -> bool:
        if sys.platform != "win32" or not hwnd:
            return False
        cached = self._uipi_cache.get(hwnd)
        if cached is not None:
            return cached
        blocked = _is_target_hwnd_uipi_blocked(hwnd)
        self._uipi_cache[hwnd] = blocked
        return blocked

    def _handle_payload(self, seq_id: int, payload: Dict[str, Any]) -> None:
        now_ns = time.perf_counter_ns()
        sent_ns = int(payload.get("perf_ns") or payload.get("mono_ns") or 0)
        if sent_ns > 0 and now_ns >= sent_ns:
            latency_ms = (now_ns - sent_ns) / 1_000_000.0
        else:
            ts = float(payload.get("ts") or 0.0)
            latency_ms = max(0.0, (time.time() - ts) * 1000.0) if ts > 0 else 0.0

        in_minigame = bool(payload.get("in_minigame", False))
        action = str(payload.get("action") or "NONE").upper()
        action_id = int(payload.get("action_id") or 0)
        game_type = str(payload.get("game_type") or "none")
        phase = str(payload.get("phase") or "IDLE")
        round_id = int(payload.get("round_id") or 0)
        cpt = payload.get("client_point")
        spt = payload.get("screen_point")
        hwnd = int(payload.get("target_hwnd") or 0)
        crect = payload.get("client_rect")
        slot = payload.get("slot")

        if seq_id <= 1 or payload.get("running") is False:
            self._last_executed_click_id = -1
        elif action == "CLICK" and 0 < action_id < self._last_executed_click_id:
            self._last_executed_click_id = -1

        uipi_blocked = self._check_hwnd_uipi(hwnd) if hwnd > 0 else False

        do_exec = False
        with self._lock:
            self.frames_received += 1
            self.last_seq = int(seq_id)
            self.last_latency_ms = latency_ms
            self.in_minigame = in_minigame
            self.last_game_type = game_type
            self.last_phase = phase
            self.last_round_id = round_id
            self.last_action = action
            self.last_action_id = action_id
            self.last_client_pt = cpt
            self.last_screen_pt = spt
            self.last_target_hwnd = hwnd
            self.last_client_rect = crect
            self.last_slot = slot
            self.last_raw_payload = payload
            if uipi_blocked:
                self.last_error = UIPI_WARNING_MSG
                self.status_text = UIPI_WARNING_MSG
            do_exec = self.execute_mouse

        if self.on_frame_callback is not None:
            try:
                self.on_frame_callback(payload)
            except Exception:
                pass

        if not do_exec or not in_minigame or action == "NONE":
            return

        target_xy = self._resolve_screen_coords(payload)
        if target_xy is None:
            return

        tx, ty = target_xy
        if action == "MOVE":
            if _send_input_move(tx, ty):
                with self._lock:
                    self.actions_executed += 1
        elif action == "CLICK":
            if action_id < self._last_executed_click_id:
                self._last_executed_click_id = -1
            if action_id > 0 and action_id == self._last_executed_click_id:
                return
            self._last_executed_click_id = action_id
            if _send_input_left_click(tx, ty, hold_sec=0.025):
                with self._lock:
                    self.actions_executed += 1

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            client = SecureIpcClient(
                token_hex=self.token_hex,
                pipe_name=self.pipe_name if self.pipe_name.lower() != "auto" else None,
            )
            try:
                with self._lock:
                    self.connected = False
                    self.status_text = f"正在连接 \\\\.\\pipe\\{self.pipe_name} ..."
                client.connect(timeout_sec=2.5)
                with self._lock:
                    self.connected = True
                    self._last_executed_click_id = -1
                    self._uipi_cache.clear()
                    self.last_error = ""
                    self.status_text = "✅ 已建立加密连接 (X25519 + AES-256-GCM)"

                while not self._stop_evt.is_set():
                    msg_type, payload = client.read_frame(timeout_sec=1.5)
                    seq_id = int(payload.get("seq") or client._last_seq_id or 0)
                    if msg_type == MSG_ENCRYPTED_DATA:
                        self._handle_payload(seq_id, payload)
                    elif msg_type == MSG_HEARTBEAT:
                        if payload.get("running") is False:
                            self._last_executed_click_id = -1
            except AuthError as e:
                with self._lock:
                    self.connected = False
                    self.last_error = f"双向认证失败 (请检查配对密钥是否一致): {e}"
                    self.status_text = f"❌ {self.last_error}"
                client.close()
                time.sleep(1.5)
            except SecureIpcError as e:
                with self._lock:
                    self.connected = False
                    self.last_error = str(e)
                    self.status_text = f"等待发送端管道就绪... ({e})"
                client.close()
                time.sleep(0.8)
            except Exception as e:
                with self._lock:
                    self.connected = False
                    self.last_error = str(e)
                    self.status_text = f"连接异常: {e}"
                client.close()
                time.sleep(1.0)
            finally:
                client.close()


# ---------------------------------------------------------------------------
# Tkinter 独立可视化测试界面 (GUI)
# ---------------------------------------------------------------------------

def run_gui(initial_pipe: str, initial_token: str, initial_exec: bool) -> None:
    import tkinter as tk

    ctrl = MiniReceiverController(
        pipe_name=initial_pipe,
        token_hex=initial_token,
        execute_mouse=initial_exec,
    )

    root = tk.Tk()
    root.title("UGP1 安全加密对外输出 —— 独立接收端测试小程序")
    root.geometry("640x680")
    root.configure(bg="#0f172a")
    root.resizable(True, True)

    lbl_style = {"bg": "#0f172a", "fg": "#e2e8f0", "font": ("Microsoft YaHei UI", 9)}
    val_style = {"bg": "#0f172a", "fg": "#38bdf8", "font": ("Consolas", 10, "bold")}

    header = tk.Frame(root, bg="#1e293b", padx=12, pady=10)
    header.pack(fill="x")
    top_bar = tk.Frame(header, bg="#1e293b")
    top_bar.pack(fill="x")
    tk.Label(
        top_bar,
        text="🔐 UGP1 加密命名管道 · 独立接收端测试与接口调试工具",
        bg="#1e293b",
        fg="#f8fafc",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(side="left")

    pin_var = tk.BooleanVar(value=True)
    root.attributes("-topmost", True)

    def on_toggle_pin() -> None:
        root.attributes("-topmost", bool(pin_var.get()))

    tk.Checkbutton(
        top_bar,
        text="📌 窗口置顶",
        variable=pin_var,
        command=on_toggle_pin,
        bg="#1e293b",
        fg="#38bdf8",
        selectcolor="#0f172a",
        activebackground="#1e293b",
        activeforeground="#38bdf8",
        font=("Microsoft YaHei UI", 9),
    ).pack(side="right")

    tk.Label(
        header,
        text="协议栈: X25519 ECDHE 密钥协商 + 256-bit PSK HMAC 双向认证 + AES-256-GCM 逐帧认证解密",
        bg="#1e293b",
        fg="#94a3b8",
        font=("Microsoft YaHei UI", 8),
    ).pack(anchor="w", pady=(2, 0))

    body = tk.Frame(root, bg="#0f172a", padx=14, pady=10)
    body.pack(fill="both", expand=True)

    # 配对密钥与管道名设置
    cfg_frame = tk.LabelFrame(
        body,
        text=" 1. 通道配对参数 (从发送端网页「安全加密对外输出」复制 64 位配对密钥) ",
        bg="#0f172a",
        fg="#94a3b8",
        font=("Microsoft YaHei UI", 9),
        padx=10,
        pady=8,
    )
    cfg_frame.pack(fill="x", pady=(0, 8))

    tk.Label(cfg_frame, text="配对密钥 (64位HEX):", **lbl_style).grid(row=0, column=0, sticky="w", pady=3)
    token_var = tk.StringVar(value=initial_token)
    ent_token = tk.Entry(
        cfg_frame,
        textvariable=token_var,
        width=52,
        bg="#1e293b",
        fg="#f8fafc",
        insertbackground="#f8fafc",
        font=("Consolas", 9),
    )
    ent_token.grid(row=0, column=1, sticky="we", padx=(6, 0), pady=3)

    tk.Label(cfg_frame, text="管道名称 (默认 auto):", **lbl_style).grid(row=1, column=0, sticky="w", pady=3)
    pipe_var = tk.StringVar(value=initial_pipe or "auto")
    ent_pipe = tk.Entry(
        cfg_frame,
        textvariable=pipe_var,
        width=32,
        bg="#1e293b",
        fg="#f8fafc",
        insertbackground="#f8fafc",
        font=("Consolas", 9),
    )
    ent_pipe.grid(row=1, column=1, sticky="w", padx=(6, 0), pady=3)
    cfg_frame.columnconfigure(1, weight=1)

    # 控制按钮区
    btn_frame = tk.Frame(body, bg="#0f172a")
    btn_frame.pack(fill="x", pady=(0, 8))

    def on_connect() -> None:
        ctrl.start(pipe_name=pipe_var.get(), token_hex=token_var.get())

    def on_disconnect() -> None:
        ctrl.stop()

    def on_paste_token() -> None:
        try:
            clip = root.clipboard_get().strip()
            if clip:
                token_var.set(clip)
                if len(clip) == 64:
                    ctrl.start(pipe_name=pipe_var.get(), token_hex=clip)
        except Exception:
            pass

    tk.Button(
        btn_frame,
        text="⚡ 连接加密管道",
        command=on_connect,
        bg="#0284c7",
        fg="#ffffff",
        activebackground="#0369a1",
        relief="flat",
        padx=12,
        pady=4,
        font=("Microsoft YaHei UI", 9, "bold"),
    ).pack(side="left", padx=(0, 6))

    tk.Button(
        btn_frame,
        text="⏹ 断开连接",
        command=on_disconnect,
        bg="#334155",
        fg="#e2e8f0",
        relief="flat",
        padx=10,
        pady=4,
        font=("Microsoft YaHei UI", 9),
    ).pack(side="left", padx=(0, 6))

    tk.Button(
        btn_frame,
        text="📋 粘贴密钥并连接",
        command=on_paste_token,
        bg="#1e293b",
        fg="#38bdf8",
        relief="flat",
        padx=10,
        pady=4,
        font=("Microsoft YaHei UI", 9),
    ).pack(side="left", padx=(0, 8))

    exec_var = tk.BooleanVar(value=initial_exec)

    def on_toggle_exec() -> None:
        ctrl.set_execute_mouse(exec_var.get())

    chk_exec = tk.Checkbutton(
        btn_frame,
        text="启用本机测试控鼠 (F7 紧急停止)",
        variable=exec_var,
        command=on_toggle_exec,
        bg="#0f172a",
        fg="#4ade80",
        selectcolor="#1e293b",
        activebackground="#0f172a",
        activeforeground="#4ade80",
        font=("Microsoft YaHei UI", 9, "bold"),
    )
    chk_exec.pack(side="right")

    # 实时遥测面板
    stat_frame = tk.LabelFrame(
        body,
        text=" 2. 实时解密遥测与动作指令 ",
        bg="#0f172a",
        fg="#94a3b8",
        font=("Microsoft YaHei UI", 9),
        padx=10,
        pady=6,
    )
    stat_frame.pack(fill="x")

    rows = [
        ("连接状态:", "status_text"),
        ("当前派生管道:", "pipe_name"),
        ("是否在小游戏中 (in_minigame):", "in_minigame"),
        ("小游戏类型 / 阶段 / 轮次:", "game_phase"),
        ("当前动作指令 (action / id):", "action_info"),
        ("窗口客户区坐标 (client_point):", "client_pt"),
        ("桌面屏幕坐标 (screen_point):", "screen_pt"),
        ("已收加密帧数 / 已执行动作:", "counters"),
        ("单向传输延迟 (latency_ms):", "latency"),
    ]
    ui_labels: Dict[str, tk.Label] = {}
    for idx, (title, key) in enumerate(rows):
        tk.Label(stat_frame, text=title, **lbl_style).grid(row=idx, column=0, sticky="w", pady=2)
        v_lbl = tk.Label(stat_frame, text="--", **val_style)
        v_lbl.grid(row=idx, column=1, sticky="w", padx=(10, 0), pady=2)
        ui_labels[key] = v_lbl

    # 原始 JSON 预览框
    raw_frame = tk.LabelFrame(
        body,
        text=" 3. 最新解密 JSON 数据帧载荷 (Payload Preview) ",
        bg="#0f172a",
        fg="#94a3b8",
        font=("Microsoft YaHei UI", 9),
        padx=8,
        pady=6,
    )
    raw_frame.pack(fill="both", expand=True, pady=(8, 0))

    raw_text = tk.Text(
        raw_frame,
        height=9,
        bg="#090d16",
        fg="#a7f3d0",
        font=("Consolas", 9),
        relief="flat",
        wrap="none",
    )
    raw_text.pack(fill="both", expand=True)

    last_rendered_seq = -1

    def refresh_ui() -> None:
        nonlocal last_rendered_seq
        snap = ctrl.get_snapshot()
        if exec_var.get() != snap["execute_mouse"]:
            exec_var.set(snap["execute_mouse"])

        ui_labels["status_text"].config(
            text=snap["status_text"],
            fg=("#fbbf24" if snap["last_error"] else "#4ade80") if snap["connected"] else ("#f87171" if snap["last_error"] else "#fbbf24"),
        )
        ui_labels["pipe_name"].config(text=f"\\\\.\\pipe\\{snap['pipe_name']}")
        ui_labels["in_minigame"].config(
            text="🟢 TRUE (当前处于小游戏活跃态)" if snap["in_minigame"] else "⚪ FALSE (非小游戏 / 空闲待机)",
            fg="#4ade80" if snap["in_minigame"] else "#94a3b8",
        )
        ui_labels["game_phase"].config(
            text=f"{snap['last_game_type']}  |  {snap['last_phase']}  |  Round #{snap['last_round_id']}"
        )
        ui_labels["action_info"].config(
            text=f"{snap['last_action']}  (action_id={snap['last_action_id']}, slot={snap['last_slot']})",
            fg="#facc15" if snap["last_action"] == "CLICK" else ("#38bdf8" if snap["last_action"] == "MOVE" else "#94a3b8"),
        )
        ui_labels["client_pt"].config(text=str(snap["last_client_pt"] or "--"))
        ui_labels["screen_pt"].config(text=str(snap["last_screen_pt"] or "--"))
        ui_labels["counters"].config(
            text=f"Frames: {snap['frames_received']} (seq={snap['last_seq']})  |  Executed: {snap['actions_executed']}"
        )
        ui_labels["latency"].config(text=f"{snap['last_latency_ms']:.2f} ms")

        if snap["last_seq"] != last_rendered_seq and snap["last_raw_payload"]:
            last_rendered_seq = snap["last_seq"]
            formatted = json.dumps(snap["last_raw_payload"], ensure_ascii=False, indent=2)
            raw_text.delete("1.0", "end")
            raw_text.insert("1.0", formatted)

        root.after(80, refresh_ui)

    if len(initial_token) == 64:
        ctrl.start(pipe_name=initial_pipe, token_hex=initial_token)

    def on_close() -> None:
        ctrl.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(100, refresh_ui)
    root.mainloop()


def main() -> None:
    _enable_dpi_awareness()
    parser = argparse.ArgumentParser(description="UGP1 安全加密对外输出 —— 独立接收端测试小程序")
    parser.add_argument("--pipe", type=str, default="", help="Windows 命名管道名称 (默认 auto 根据密钥自动派生)")
    parser.add_argument("--token-hex", type=str, default="", help="64位十六进制配对密钥")
    parser.add_argument("--execute", action="store_true", help="启动时默认开启本机鼠标移动/点击执行")
    parser.add_argument("--headless", action="store_true", help="无界面命令行模式运行并打印实时解密帧")
    args = parser.parse_args()

    saved = _load_saved_config()
    token = (args.token_hex or "").strip() or str(saved.get("token_hex") or "").strip()
    pipe = (args.pipe or "").strip() or str(saved.get("pipe_name") or "auto").strip() or "auto"

    if args.headless:
        if len(token) != 64:
            print("[ERROR] 无界面模式需要提供 64 位配对密钥: --token-hex <64位HEX>", file=sys.stderr)
            sys.exit(2)
        ctrl = MiniReceiverController(pipe_name=pipe, token_hex=token, execute_mouse=args.execute)
        ctrl.start()
        print(f"[MiniReceiver] 已启动监听 \\\\.\\pipe\\{ctrl.pipe_name} (按 Ctrl+C 退出, 按 F7 停止控鼠)...")
        try:
            while True:
                time.sleep(0.5)
                s = ctrl.get_snapshot()
                print(
                    f"\r[{s['status_text']}] in_game={s['in_minigame']} game={s['last_game_type']}/{s['last_phase']} "
                    f"seq={s['last_seq']} act={s['last_action']}#{s['last_action_id']} "
                    f"client={s['last_client_pt']} screen={s['last_screen_pt']} lat={s['last_latency_ms']:.2f}ms   ",
                    end="",
                    flush=True,
                )
        except KeyboardInterrupt:
            ctrl.stop()
            print("\n[MiniReceiver] 已退出。")
    else:
        run_gui(pipe, token, args.execute)


if __name__ == "__main__":
    main()
