"""Secure IPC: Hardened Windows Named Pipe with X25519 ECDHE + PSK HMAC Mutual Auth + AES-256-GCM.

UGP1 Protocol:
- Transport: Windows Named Pipe (\\\\.\\pipe\\<pipe_name>) with first-instance exclusive creation (FILE_FLAG_FIRST_PIPE_INSTANCE, nMaxInstances=4 for seamless reconnect handover) and single active session serial servicing.
- Kernel Hardening: Current user SID DACL (FILE_ALL_ACCESS only), FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_REJECT_REMOTE_CLIENTS.
- Handshake:
    0x01 SERVER_HELLO: s_pub (32B) + s_nonce (16B) + s_mac (32B HMAC-SHA256(psk, b'UGP1-S-HELLO' + s_pub + s_nonce))
    0x02 CLIENT_AUTH:  c_pub (32B) + c_nonce (16B) + c_mac (32B HMAC-SHA256(psk, b'UGP1-C-AUTH' + s_pub + s_nonce + c_pub + c_nonce))
    0x03 SERVER_FINISH: finish_mac (32B HMAC-SHA256(confirm_key, b'UGP1-READY' + s_pub + c_pub))
- Session Encryption:
    Derived via HKDF-SHA256(salt=s_nonce+c_nonce, info=b'UGP1-SESSION-KEYS' + HMAC(psk, b'UGP1-PSK-BIND')) from X25519 ECDH shared secret:
      s2c_key (32B), s2c_iv_salt (4B), confirm_key (32B).
    Frames (0x10 ENCRYPTED_DATA, 0x11 HEARTBEAT):
      nonce = s2c_iv_salt + uint64_le(seq_id) (12B)
      aad   = b'UGP1' + msg_type(1B) + uint64_le(seq_id) (13B)
      payload = uint64_le(seq_id) + AESGCM(s2c_key).encrypt(nonce, json_utf8, aad) (ciphertext + 16B tag)
"""

import ctypes
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import struct
import sys
import threading
import time
from ctypes import wintypes
from typing import Any, Dict, Optional, Tuple

from openssl_crypto import AESGCM, X25519PrivateKey, X25519PublicKey, hkdf_sha256

PIPE_ACCESS_DUPLEX = 0x00000003
FILE_FLAG_OVERLAPPED = 0x40000000
FILE_FLAG_FIRST_PIPE_INSTANCE = 0x00080000
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
PIPE_REJECT_REMOTE_CLIENTS = 0x00000008

GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

WAIT_OBJECT_0 = 0x00000000
ERROR_FILE_NOT_FOUND = 2
ERROR_BROKEN_PIPE = 109
ERROR_PIPE_BUSY = 231
ERROR_PIPE_NOT_CONNECTED = 233
ERROR_PIPE_CONNECTED = 535
ERROR_IO_PENDING = 997


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]


if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv32 = ctypes.WinDLL("advapi32", use_last_error=True)

    _k32.GetCurrentProcess.argtypes = []
    _k32.GetCurrentProcess.restype = wintypes.HANDLE

    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL

    _k32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    _k32.CreateEventW.restype = wintypes.HANDLE

    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.WaitForSingleObject.restype = wintypes.DWORD

    _k32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _k32.CreateNamedPipeW.restype = wintypes.HANDLE

    _k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED)]
    _k32.ConnectNamedPipe.restype = wintypes.BOOL

    _k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
    _k32.DisconnectNamedPipe.restype = wintypes.BOOL

    _k32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _k32.PeekNamedPipe.restype = wintypes.BOOL

    _k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _k32.CreateFileW.restype = wintypes.HANDLE

    _k32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(OVERLAPPED),
    ]
    _k32.ReadFile.restype = wintypes.BOOL

    _k32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(OVERLAPPED),
    ]
    _k32.WriteFile.restype = wintypes.BOOL

    _k32.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    _k32.GetOverlappedResult.restype = wintypes.BOOL

    _k32.CancelIo.argtypes = [wintypes.HANDLE]
    _k32.CancelIo.restype = wintypes.BOOL

    try:
        _CancelIoEx = _k32.CancelIoEx
        _CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED)]
        _CancelIoEx.restype = wintypes.BOOL
    except AttributeError:
        _CancelIoEx = None

    _k32.GetNamedPipeClientProcessId.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG)]
    _k32.GetNamedPipeClientProcessId.restype = wintypes.BOOL
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _k32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    _adv32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    _adv32.OpenProcessToken.restype = wintypes.BOOL
    _adv32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _adv32.GetTokenInformation.restype = wintypes.BOOL
    _adv32.GetLengthSid.argtypes = [ctypes.c_void_p]
    _adv32.GetLengthSid.restype = wintypes.DWORD
    _adv32.InitializeAcl.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD]
    _adv32.InitializeAcl.restype = wintypes.BOOL
    _adv32.AddAccessAllowedAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    _adv32.AddAccessAllowedAce.restype = wintypes.BOOL
    _adv32.InitializeSecurityDescriptor.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    _adv32.InitializeSecurityDescriptor.restype = wintypes.BOOL
    _adv32.SetSecurityDescriptorDacl.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        ctypes.c_void_p,
        wintypes.BOOL,
    ]
    _adv32.SetSecurityDescriptorDacl.restype = wintypes.BOOL

MAGIC = b"UGP1"
HEADER_STRUCT = struct.Struct("<4sBI")  # magic (4B), msg_type (1B), payload_len (uint32 LE)
HEADER_SIZE = HEADER_STRUCT.size       # 9 bytes
MAX_PAYLOAD_LEN = 16384

MSG_SERVER_HELLO = 0x01
MSG_CLIENT_AUTH = 0x02
MSG_SERVER_FINISH = 0x03
MSG_ENCRYPTED_DATA = 0x10
MSG_HEARTBEAT = 0x11
MSG_DISCONNECT = 0xFF

PIPE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
DEFAULT_PIPE_NAME = "mxd_ug_ipc_v1"


def derive_pipe_name(token_hex: str) -> str:
    """Deterministically derive a hidden Windows named pipe name from the 256-bit pairing token."""
    raw = bytes.fromhex(str(token_hex).strip())
    digest = hashlib.sha256(b"UGP1-PIPE-DERIVE-V2:" + raw).hexdigest()[:20]
    return f"ugp1_{digest}"


def validate_pipe_name(name: str) -> str:
    name = str(name).strip()
    if not PIPE_NAME_PATTERN.match(name):
        raise ValueError(f"Invalid pipe name: '{name}'. Must match ^[A-Za-z0-9_.-]{{3,64}}$")
    return name


def pipe_path_from_name(name: str) -> str:
    return "\\\\.\\pipe\\" + validate_pipe_name(name)


def create_user_sid_security_attributes() -> Tuple[SECURITY_ATTRIBUTES, Any]:
    """Build a SECURITY_ATTRIBUTES struct with DACL granting FILE_ALL_ACCESS only to the current user SID."""
    TOKEN_QUERY = 0x0008
    TokenUser = 1
    ACL_REVISION = 2
    FILE_ALL_ACCESS = 0x001F01FF
    SECURITY_DESCRIPTOR_REVISION = 1

    tok = wintypes.HANDLE()
    if not _adv32.OpenProcessToken(_k32.GetCurrentProcess(), TOKEN_QUERY, ctypes.byref(tok)):
        raise OSError(ctypes.get_last_error(), "OpenProcessToken failed")
    try:
        needed = wintypes.DWORD(0)
        _adv32.GetTokenInformation(tok, TokenUser, None, 0, ctypes.byref(needed))
        tok_buf = ctypes.create_string_buffer(needed.value)
        if not _adv32.GetTokenInformation(tok, TokenUser, tok_buf, needed.value, ctypes.byref(needed)):
            raise OSError(ctypes.get_last_error(), "GetTokenInformation failed")
        sid_ptr = ctypes.cast(tok_buf, ctypes.POINTER(ctypes.c_void_p))[0]
        sid_len = _adv32.GetLengthSid(sid_ptr)
        acl_size = 8 + 12 + sid_len + 16
        acl_buf = ctypes.create_string_buffer(acl_size)
        if not _adv32.InitializeAcl(acl_buf, acl_size, ACL_REVISION):
            raise OSError(ctypes.get_last_error(), "InitializeAcl failed")
        if not _adv32.AddAccessAllowedAce(acl_buf, ACL_REVISION, FILE_ALL_ACCESS, sid_ptr):
            raise OSError(ctypes.get_last_error(), "AddAccessAllowedAce failed")
        sd_buf = ctypes.create_string_buffer(64)
        if not _adv32.InitializeSecurityDescriptor(sd_buf, SECURITY_DESCRIPTOR_REVISION):
            raise OSError(ctypes.get_last_error(), "InitializeSecurityDescriptor failed")
        if not _adv32.SetSecurityDescriptorDacl(sd_buf, True, acl_buf, False):
            raise OSError(ctypes.get_last_error(), "SetSecurityDescriptorDacl failed")
        sa = SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = ctypes.cast(sd_buf, ctypes.c_void_p)
        sa.bInheritHandle = False
        # Return buffer references so they stay alive while CreateNamedPipeW runs
        return sa, (tok_buf, acl_buf, sd_buf)
    finally:
        _k32.CloseHandle(tok)


def get_client_process_info(pipe_handle) -> Tuple[Optional[int], Optional[str]]:
    """Query client PID and executable filename using kernel32 APIs."""
    if sys.platform != "win32" or not pipe_handle:
        return None, None
    try:
        pid = wintypes.ULONG()
        h_val = wintypes.HANDLE(int(pipe_handle))
        if _k32.GetNamedPipeClientProcessId(h_val, ctypes.byref(pid)):
            client_pid = int(pid.value)
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            h_proc = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, client_pid)
            if h_proc:
                try:
                    buf = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(1024)
                    if _k32.QueryFullProcessImageNameW(h_proc, 0, buf, ctypes.byref(size)):
                        exe_name = os.path.basename(buf.value)
                        return client_pid, exe_name
                finally:
                    _k32.CloseHandle(h_proc)
            return client_pid, "unknown.exe"
    except Exception:
        pass
    return None, None


class SecureIpcError(Exception):
    """Base exception for Secure IPC errors."""


class AuthError(SecureIpcError):
    """Authentication or verification failure."""


def _cancel_and_drain_overlapped(h_pipe, ov: OVERLAPPED) -> None:
    """Cancel a pending Overlapped I/O operation and block until the kernel driver completes the IRP."""
    if sys.platform != "win32" or not h_pipe or h_pipe == INVALID_HANDLE_VALUE:
        return
    try:
        if _CancelIoEx is not None:
            _CancelIoEx(h_pipe, ctypes.byref(ov))
        else:
            _k32.CancelIo(h_pipe)
    except Exception:
        pass
    try:
        transferred = wintypes.DWORD(0)
        _k32.GetOverlappedResult(h_pipe, ctypes.byref(ov), ctypes.byref(transferred), True)
    except Exception:
        pass


def _read_exact(h_pipe, num_bytes: int, deadline: float) -> bytes:
    """Read exactly num_bytes from the pipe using Overlapped I/O."""
    result = bytearray()
    while len(result) < num_bytes:
        needed = num_bytes - len(result)
        ov = OVERLAPPED()
        ov.hEvent = _k32.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            raise SecureIpcError("CreateEventW failed")
        buf = (ctypes.c_ubyte * needed)()
        io_pending = False
        try:
            bytes_read = wintypes.DWORD(0)
            ctypes.set_last_error(0)
            ok = _k32.ReadFile(h_pipe, buf, needed, ctypes.byref(bytes_read), ctypes.byref(ov))
            err = ctypes.get_last_error()
            if ok:
                result.extend(bytes(buf[: bytes_read.value]))
            elif err == ERROR_IO_PENDING:
                io_pending = True
                time_left = max(0.001, deadline - time.perf_counter())
                wait_ms = max(1, int(time_left * 1000))
                res = _k32.WaitForSingleObject(ov.hEvent, wait_ms)
                if res == WAIT_OBJECT_0:
                    ctypes.set_last_error(0)
                    if not _k32.GetOverlappedResult(h_pipe, ctypes.byref(ov), ctypes.byref(bytes_read), False):
                        ge = ctypes.get_last_error()
                        if ge == ERROR_IO_PENDING:
                            _cancel_and_drain_overlapped(h_pipe, ov)
                        io_pending = False
                        if ge == ERROR_BROKEN_PIPE:
                            raise SecureIpcError("Pipe connection broken (client disconnected)")
                        raise SecureIpcError(f"GetOverlappedResult error: winerror={ge}")
                    io_pending = False
                    result.extend(bytes(buf[: bytes_read.value]))
                else:
                    _cancel_and_drain_overlapped(h_pipe, ov)
                    io_pending = False
                    raise SecureIpcError("ReadFile timed out")
            elif err == ERROR_BROKEN_PIPE:
                raise SecureIpcError("Pipe connection broken (client disconnected)")
            else:
                raise SecureIpcError(f"ReadFile error: winerror={err}")
        finally:
            if io_pending:
                _cancel_and_drain_overlapped(h_pipe, ov)
            _k32.CloseHandle(ov.hEvent)
    return bytes(result)


def _write_raw_frame(h_pipe, msg_type: int, payload: bytes, deadline: float):
    """Write a full UGP1 binary frame using Overlapped I/O."""
    if len(payload) > MAX_PAYLOAD_LEN:
        raise ValueError(f"Payload length {len(payload)} exceeds maximum {MAX_PAYLOAD_LEN}")
    header = HEADER_STRUCT.pack(MAGIC, msg_type, len(payload))
    data = header + payload

    total_written = 0
    while total_written < len(data):
        chunk = data[total_written:]
        ov = OVERLAPPED()
        ov.hEvent = _k32.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            raise SecureIpcError("CreateEventW failed")
        buf = (ctypes.c_ubyte * len(chunk)).from_buffer_copy(chunk)
        io_pending = False
        try:
            written = wintypes.DWORD(0)
            ctypes.set_last_error(0)
            ok = _k32.WriteFile(h_pipe, buf, len(chunk), ctypes.byref(written), ctypes.byref(ov))
            err = ctypes.get_last_error()
            if ok:
                total_written += written.value
            elif err == ERROR_IO_PENDING:
                io_pending = True
                time_left = max(0.001, deadline - time.perf_counter())
                wait_ms = max(1, int(time_left * 1000))
                res = _k32.WaitForSingleObject(ov.hEvent, wait_ms)
                if res == WAIT_OBJECT_0:
                    ctypes.set_last_error(0)
                    if not _k32.GetOverlappedResult(h_pipe, ctypes.byref(ov), ctypes.byref(written), False):
                        ge = ctypes.get_last_error()
                        if ge == ERROR_IO_PENDING:
                            _cancel_and_drain_overlapped(h_pipe, ov)
                        io_pending = False
                        if ge == ERROR_BROKEN_PIPE:
                            raise SecureIpcError("Pipe broken during write")
                        raise SecureIpcError(f"GetOverlappedResult error: winerror={ge}")
                    io_pending = False
                    total_written += written.value
                else:
                    _cancel_and_drain_overlapped(h_pipe, ov)
                    io_pending = False
                    raise SecureIpcError("WriteFile timed out")
            elif err == ERROR_BROKEN_PIPE:
                raise SecureIpcError("Pipe broken during write")
            else:
                raise SecureIpcError(f"WriteFile error: winerror={err}")
        finally:
            if io_pending:
                _cancel_and_drain_overlapped(h_pipe, ov)
            _k32.CloseHandle(ov.hEvent)


def _read_raw_frame(h_pipe, deadline: float) -> Tuple[int, bytes]:
    """Read a full UGP1 binary frame using Overlapped I/O."""
    header_buf = _read_exact(h_pipe, HEADER_SIZE, deadline)
    magic, msg_type, payload_len = HEADER_STRUCT.unpack(header_buf)
    if magic != MAGIC:
        raise SecureIpcError(f"Invalid frame magic: {magic!r}")
    if payload_len > MAX_PAYLOAD_LEN:
        raise SecureIpcError(f"Frame payload length {payload_len} exceeds limit {MAX_PAYLOAD_LEN}")

    payload = _read_exact(h_pipe, payload_len, deadline) if payload_len > 0 else b""
    return msg_type, payload


class SecureIpcServer:
    """Hardened Windows Named Pipe IPC Server with UGP1 authentication and session encryption."""

    def __init__(self, token_hex_or_pipe: Optional[str] = None, token_hex: Optional[str] = None, pipe_name: Optional[str] = None):
        tok = token_hex
        pn = pipe_name
        if tok is None and token_hex_or_pipe is not None:
            s = str(token_hex_or_pipe).strip()
            if len(s) == 64:
                tok = s
            else:
                pn = s
        self.token_hex = tok or secrets.token_hex(32)
        if len(self.token_hex) != 64:
            raise ValueError("Token must be a 64-character hex string (32 bytes)")
        if pn:
            self.pipe_name = validate_pipe_name(pn)
        else:
            self.pipe_name = derive_pipe_name(self.token_hex)

        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._connected = False
        self._client_pid: Optional[int] = None
        self._client_name: Optional[str] = None
        self._frames_sent = 0
        self._clicks_sent = 0
        self._rejected_count = 0
        self._last_error: Optional[str] = None

        self._event_queue: queue.Queue = queue.Queue(maxsize=1024)
        self._latest_move_lock = threading.Lock()
        self._latest_move: Optional[Dict[str, Any]] = None

        self._s2c_key: Optional[bytes] = None
        self._s2c_iv_salt: Optional[bytes] = None
        self._seq_id = 0
        self._first_pipe_created = False

        self._live_state: Dict[str, Any] = {
            "running": False,
            "in_minigame": False,
            "game_type": "none",
            "phase": "IDLE",
            "game_number": 0,
            "round_id": 0,
        }

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def client_pid(self) -> Optional[int]:
        return self._client_pid

    @property
    def client_name(self) -> Optional[str]:
        return self._client_name

    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def clicks_sent(self) -> int:
        return self._clicks_sent

    @property
    def rejected_count(self) -> int:
        return self._rejected_count

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(target=self._run_server, daemon=True, name="SecureIpcServer")
            self._worker_thread.start()

    def stop(self):
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None

    def rotate_token(self, new_token_hex: Optional[str] = None) -> str:
        with self._lock:
            new_token = new_token_hex or secrets.token_hex(32)
            if len(new_token) != 64:
                raise ValueError("Token must be a 64-character hex string (32 bytes)")
            was_running = self._running
            if was_running:
                self.stop()
            self.token_hex = new_token
            self.pipe_name = derive_pipe_name(new_token)
            self._connected = False
            if was_running:
                self.start()
            return new_token

    def set_pipe_name(self, new_name: str):
        validated = validate_pipe_name(new_name)
        with self._lock:
            if validated == self.pipe_name:
                return
            was_running = self._running
            if was_running:
                self.stop()
            self.pipe_name = validated
            if was_running:
                self.start()

    def send_event(self, data: Dict[str, Any]):
        """Enqueue discrete high-priority event (CLICK, phase change, in_minigame transition)."""
        if not self._running:
            return
        with self._lock:
            for k in ("running", "in_minigame", "game_type", "phase", "game_number", "round_id"):
                if k in data:
                    self._live_state[k] = data[k]
        try:
            self._event_queue.put_nowait(data)
        except queue.Full:
            pass

    def send_move(self, data: Dict[str, Any]):
        """Update the latest MOVE slot (coalesced, zero backlog)."""
        if not self._running:
            return
        with self._lock:
            for k in ("running", "in_minigame", "game_type", "phase", "game_number", "round_id"):
                if k in data:
                    self._live_state[k] = data[k]
        with self._latest_move_lock:
            self._latest_move = data

    def _create_pipe_handle(self, pipe_path: str) -> Tuple[Any, Any]:
        """Create a hardened named pipe instance (max_instances=4, FILE_FLAG_FIRST_PIPE_INSTANCE on first creation)."""
        max_instances = 4
        open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED
        if not self._first_pipe_created:
            open_mode |= FILE_FLAG_FIRST_PIPE_INSTANCE
        pipe_mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS
        sa, keep_alive = create_user_sid_security_attributes()
        ctypes.set_last_error(0)
        h_pipe = _k32.CreateNamedPipeW(
            pipe_path, open_mode, pipe_mode, max_instances, 65536, 65536, 0, ctypes.byref(sa)
        )
        if not h_pipe or h_pipe == INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), "CreateNamedPipeW failed")
        self._first_pipe_created = True
        return h_pipe, keep_alive

    def _run_server(self):
        """Server worker loop managing the named pipe lifecycle."""
        if sys.platform != "win32":
            self._last_error = "Secure IPC requires Windows OS"
            return

        pipe_path = pipe_path_from_name(self.pipe_name)
        self._first_pipe_created = False

        h_pipe = None
        _keep_alive = None
        try:
            h_pipe, _keep_alive = self._create_pipe_handle(pipe_path)
        except Exception as exc:
            self._last_error = f"CreateNamedPipe failed: {exc}"
            self._running = False
            return

        try:
            while not self._stop_event.is_set():
                connect_ov = OVERLAPPED()
                connect_ov.hEvent = _k32.CreateEventW(None, True, False, None)
                connected_ok = False
                io_pending = False
                try:
                    ctypes.set_last_error(0)
                    ok = _k32.ConnectNamedPipe(h_pipe, ctypes.byref(connect_ov))
                    err = ctypes.get_last_error()
                    if ok or err == ERROR_PIPE_CONNECTED:
                        connected_ok = True
                    elif err == ERROR_IO_PENDING:
                        io_pending = True
                        while not self._stop_event.is_set():
                            wait_res = _k32.WaitForSingleObject(connect_ov.hEvent, 100)
                            if wait_res == WAIT_OBJECT_0:
                                dummy = wintypes.DWORD(0)
                                ctypes.set_last_error(0)
                                if _k32.GetOverlappedResult(h_pipe, ctypes.byref(connect_ov), ctypes.byref(dummy), False):
                                    connected_ok = True
                                    io_pending = False
                                else:
                                    ge = ctypes.get_last_error()
                                    if ge != ERROR_IO_PENDING:
                                        io_pending = False
                                    self._last_error = f"Connect result error: winerror={ge}"
                                break
                        if io_pending and not connected_ok:
                            _cancel_and_drain_overlapped(h_pipe, connect_ov)
                            io_pending = False
                    else:
                        self._last_error = f"ConnectNamedPipe unexpected code: {err}"
                        time.sleep(0.1)
                finally:
                    if io_pending:
                        _cancel_and_drain_overlapped(h_pipe, connect_ov)
                    if connect_ov.hEvent:
                        _k32.CloseHandle(connect_ov.hEvent)

                if self._stop_event.is_set():
                    break
                if not connected_ok:
                    continue

                c_pid, c_name = get_client_process_info(h_pipe)
                self._client_pid = c_pid
                self._client_name = c_name

                psk = bytes.fromhex(self.token_hex)
                try:
                    s2c_key, s2c_iv_salt = self._server_handshake(h_pipe, psk)
                    self._s2c_key = s2c_key
                    self._s2c_iv_salt = s2c_iv_salt
                    self._seq_id = 0
                    self._connected = True
                    self._last_error = None
                except Exception as exc:
                    self._rejected_count += 1
                    self._last_error = f"Handshake rejected: {exc}"
                    self._connected = False
                    self._client_pid = None
                    self._client_name = None
                    try:
                        next_pipe, next_ka = self._create_pipe_handle(pipe_path)
                        _k32.DisconnectNamedPipe(h_pipe)
                        _k32.CloseHandle(h_pipe)
                        h_pipe, _keep_alive = next_pipe, next_ka
                    except Exception:
                        _k32.DisconnectNamedPipe(h_pipe)
                    time.sleep(0.02)
                    continue

                last_heartbeat = time.perf_counter()
                try:
                    while not self._stop_event.is_set() and self._connected:
                        sent_any = False

                        while True:
                            try:
                                event = self._event_queue.get_nowait()
                            except queue.Empty:
                                break
                            self._send_encrypted_json(h_pipe, MSG_ENCRYPTED_DATA, event)
                            if event.get("action") == "CLICK":
                                self._clicks_sent += 1
                            sent_any = True

                        move_to_send = None
                        with self._latest_move_lock:
                            if self._latest_move is not None:
                                move_to_send = self._latest_move
                                self._latest_move = None
                        if move_to_send is not None:
                            self._send_encrypted_json(h_pipe, MSG_ENCRYPTED_DATA, move_to_send)
                            sent_any = True

                        now = time.perf_counter()
                        if sent_any:
                            last_heartbeat = now
                        elif now - last_heartbeat >= 0.25:
                            with self._lock:
                                state_copy = dict(self._live_state)
                            hb_now_ns = time.perf_counter_ns()
                            hb_payload = {
                                "type": "heartbeat",
                                "action": "HEARTBEAT",
                                **state_copy,
                                "perf_ns": hb_now_ns,
                                "mono_ns": hb_now_ns,
                                "ts_wall_ms": int(time.time() * 1000),
                            }
                            self._send_encrypted_json(h_pipe, MSG_HEARTBEAT, hb_payload)
                            last_heartbeat = now
                            sent_any = True

                        if not sent_any:
                            ctypes.set_last_error(0)
                            if not _k32.PeekNamedPipe(h_pipe, None, 0, None, None, None):
                                pe = ctypes.get_last_error()
                                if pe in (ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED):
                                    raise SecureIpcError("Client disconnected")
                                raise SecureIpcError(f"PeekNamedPipe failed: winerror={pe}")
                            time.sleep(0.005)
                except Exception as exc:
                    self._last_error = f"Session disconnected: {exc}"
                finally:
                    self._connected = False
                    self._client_pid = None
                    self._client_name = None
                    self._s2c_key = None
                    self._s2c_iv_salt = None
                    try:
                        if not self._stop_event.is_set():
                            next_pipe, next_ka = self._create_pipe_handle(pipe_path)
                            _k32.DisconnectNamedPipe(h_pipe)
                            _k32.CloseHandle(h_pipe)
                            h_pipe, _keep_alive = next_pipe, next_ka
                        else:
                            _k32.DisconnectNamedPipe(h_pipe)
                    except Exception:
                        _k32.DisconnectNamedPipe(h_pipe)

        finally:
            if h_pipe and h_pipe != INVALID_HANDLE_VALUE:
                _k32.CloseHandle(h_pipe)
            self._connected = False
            self._running = False

    def _server_handshake(self, h_pipe, psk: bytes) -> Tuple[bytes, bytes]:
        """Perform strict 3-step UGP1 handshake on the connected pipe within 500ms."""
        deadline = time.perf_counter() + 0.50

        s_priv = X25519PrivateKey.generate()
        s_pub = s_priv.public_key().public_bytes_raw()
        s_nonce = os.urandom(16)
        s_mac = hmac.new(psk, b"UGP1-S-HELLO" + s_pub + s_nonce, hashlib.sha256).digest()
        hello_payload = s_pub + s_nonce + s_mac
        _write_raw_frame(h_pipe, MSG_SERVER_HELLO, hello_payload, deadline)

        msg_type, client_payload = _read_raw_frame(h_pipe, deadline)
        if msg_type != MSG_CLIENT_AUTH or len(client_payload) != 80:
            raise AuthError(f"Expected CLIENT_AUTH (80B), got msg_type={msg_type}, len={len(client_payload)}")

        c_pub = client_payload[0:32]
        c_nonce = client_payload[32:48]
        c_mac = client_payload[48:80]

        expected_c_mac = hmac.new(
            psk, b"UGP1-C-AUTH" + s_pub + s_nonce + c_pub + c_nonce, hashlib.sha256
        ).digest()
        if not hmac.compare_digest(c_mac, expected_c_mac):
            raise AuthError("Client authentication MAC verification failed")

        shared = s_priv.exchange(X25519PublicKey.from_public_bytes(c_pub))
        psk_bind = hmac.new(psk, b"UGP1-PSK-BIND", hashlib.sha256).digest()
        okm = hkdf_sha256(
            shared,
            length=68,
            salt=s_nonce + c_nonce,
            info=b"UGP1-SESSION-KEYS" + psk_bind,
        )

        s2c_key = okm[0:32]
        s2c_iv_salt = okm[32:36]
        confirm_key = okm[36:68]

        finish_mac = hmac.new(confirm_key, b"UGP1-READY" + s_pub + c_pub, hashlib.sha256).digest()
        _write_raw_frame(h_pipe, MSG_SERVER_FINISH, finish_mac, deadline)

        return s2c_key, s2c_iv_salt

    def _send_encrypted_json(self, h_pipe, msg_type: int, data: Dict[str, Any]):
        """Encrypt JSON dict with AES-256-GCM and send over the pipe."""
        if not self._s2c_key or not self._s2c_iv_salt:
            raise SecureIpcError("Session keys not established")

        self._seq_id += 1
        seq_id = self._seq_id
        seq_bytes = struct.pack("<Q", seq_id)
        nonce = self._s2c_iv_salt + seq_bytes
        aad = MAGIC + bytes([msg_type]) + seq_bytes

        now_perf_ns = time.perf_counter_ns()
        now_ts = time.time()
        payload_dict: Dict[str, Any] = {
            "v": 1,
            "seq": seq_id,
            "ts": now_ts,
            "perf_ns": now_perf_ns,
            "mono_ns": now_perf_ns,
        }
        payload_dict.update(data)
        payload_dict["v"] = 1
        payload_dict["seq"] = seq_id
        payload_dict["ts"] = now_ts
        payload_dict["perf_ns"] = now_perf_ns
        payload_dict["mono_ns"] = now_perf_ns

        plaintext = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        aesgcm = AESGCM(self._s2c_key)
        ciphertext = aesgcm.encrypt(nonce, plaintext, aad)

        payload = seq_bytes + ciphertext
        deadline = time.perf_counter() + 1.0
        _write_raw_frame(h_pipe, msg_type, payload, deadline)
        self._frames_sent += 1


class SecureIpcClient:
    """Client for connecting to UGP1 Named Pipe server."""

    def __init__(self, token_hex_or_pipe: Optional[str] = None, token_hex: Optional[str] = None, pipe_name: Optional[str] = None):
        tok = token_hex
        pn = pipe_name
        if tok is None and token_hex_or_pipe is not None:
            s = str(token_hex_or_pipe).strip()
            if len(s) == 64:
                tok = s
            else:
                pn = s
        self.token_hex = str(tok or "").strip()
        if pn:
            self.pipe_name = validate_pipe_name(pn)
        elif self.token_hex and len(self.token_hex) == 64:
            self.pipe_name = derive_pipe_name(self.token_hex)
        else:
            self.pipe_name = ""
        self._h_pipe = None
        self._s2c_key: Optional[bytes] = None
        self._s2c_iv_salt: Optional[bytes] = None
        self._last_seq_id = 0
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, timeout_sec: float = 2.0):
        if sys.platform != "win32":
            raise SecureIpcError("Secure IPC client requires Windows")
        if len(self.token_hex) != 64:
            raise ValueError("Token must be a 64-character hex string")
        if not self.pipe_name:
            self.pipe_name = derive_pipe_name(self.token_hex)

        pipe_path = pipe_path_from_name(self.pipe_name)
        deadline = time.perf_counter() + timeout_sec

        h_pipe = None
        last_pipe_err = 0
        while time.perf_counter() < deadline:
            ctypes.set_last_error(0)
            h = _k32.CreateFileW(
                pipe_path,
                GENERIC_READ | GENERIC_WRITE,
                0,
                None,
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                None,
            )
            err = ctypes.get_last_error()
            if h and h != INVALID_HANDLE_VALUE:
                h_pipe = h
                break
            last_pipe_err = err
            if err in (ERROR_PIPE_BUSY, ERROR_FILE_NOT_FOUND):
                time.sleep(0.02)
            else:
                raise SecureIpcError(f"CreateFile failed: winerror={err}")

        if not h_pipe:
            raise SecureIpcError(f"Named pipe connection timed out: winerror {last_pipe_err}")

        self._h_pipe = h_pipe
        try:
            psk = bytes.fromhex(self.token_hex)
            self._client_handshake(h_pipe, psk, deadline=time.perf_counter() + 0.50)
            self._connected = True
            self._last_seq_id = 0
        except Exception:
            self.close()
            raise

    def close(self):
        self._connected = False
        if self._h_pipe and self._h_pipe != INVALID_HANDLE_VALUE:
            _k32.CloseHandle(self._h_pipe)
            self._h_pipe = None
        self._s2c_key = None
        self._s2c_iv_salt = None

    def read_frame(self, timeout_sec: float = 1.0) -> Tuple[int, Dict[str, Any]]:
        """Read and decrypt next UGP1 frame."""
        if not self._connected or not self._h_pipe:
            raise SecureIpcError("Client not connected")

        deadline = time.perf_counter() + timeout_sec
        msg_type, payload = _read_raw_frame(self._h_pipe, deadline)

        if msg_type not in (MSG_ENCRYPTED_DATA, MSG_HEARTBEAT):
            raise SecureIpcError(f"Unexpected message type: {msg_type}")

        if len(payload) < 8 + 16:
            raise SecureIpcError(f"Payload too short: {len(payload)} bytes")

        seq_id = struct.unpack("<Q", payload[0:8])[0]
        if seq_id <= self._last_seq_id:
            raise SecureIpcError(f"Replay detected: seq_id {seq_id} <= last_seq_id {self._last_seq_id}")
        self._last_seq_id = seq_id

        nonce = self._s2c_iv_salt + payload[0:8]
        aad = MAGIC + bytes([msg_type]) + payload[0:8]
        ciphertext = payload[8:]

        aesgcm = AESGCM(self._s2c_key)
        try:
            plaintext = aesgcm.decrypt(nonce, ciphertext, aad)
        except Exception as exc:
            raise AuthError(f"AES-GCM decryption/authentication failed: {exc}")

        data = json.loads(plaintext.decode("utf-8"))
        return msg_type, data

    def _client_handshake(self, h_pipe, psk: bytes, deadline: float):
        msg_type, hello_payload = _read_raw_frame(h_pipe, deadline)
        if msg_type != MSG_SERVER_HELLO or len(hello_payload) != 80:
            raise AuthError(f"Expected SERVER_HELLO (80B), got msg_type={msg_type}, len={len(hello_payload)}")

        s_pub = hello_payload[0:32]
        s_nonce = hello_payload[32:48]
        s_mac = hello_payload[48:80]

        expected_s_mac = hmac.new(psk, b"UGP1-S-HELLO" + s_pub + s_nonce, hashlib.sha256).digest()
        if not hmac.compare_digest(s_mac, expected_s_mac):
            raise AuthError("Server HELLO MAC verification failed (wrong pairing token or imposter server)")

        c_priv = X25519PrivateKey.generate()
        c_pub = c_priv.public_key().public_bytes_raw()
        c_nonce = os.urandom(16)
        c_mac = hmac.new(psk, b"UGP1-C-AUTH" + s_pub + s_nonce + c_pub + c_nonce, hashlib.sha256).digest()
        auth_payload = c_pub + c_nonce + c_mac
        _write_raw_frame(h_pipe, MSG_CLIENT_AUTH, auth_payload, deadline)

        shared = c_priv.exchange(X25519PublicKey.from_public_bytes(s_pub))
        psk_bind = hmac.new(psk, b"UGP1-PSK-BIND", hashlib.sha256).digest()
        okm = hkdf_sha256(
            shared,
            length=68,
            salt=s_nonce + c_nonce,
            info=b"UGP1-SESSION-KEYS" + psk_bind,
        )

        self._s2c_key = okm[0:32]
        self._s2c_iv_salt = okm[32:36]
        confirm_key = okm[36:68]

        finish_type, finish_payload = _read_raw_frame(h_pipe, deadline)
        if finish_type != MSG_SERVER_FINISH or len(finish_payload) != 32:
            raise AuthError(f"Expected SERVER_FINISH (32B), got type={finish_type}, len={len(finish_payload)}")

        expected_finish_mac = hmac.new(confirm_key, b"UGP1-READY" + s_pub + c_pub, hashlib.sha256).digest()
        if not hmac.compare_digest(finish_payload, expected_finish_mac):
            raise AuthError("Server FINISH confirmation failed")
