"""kvm/shm_capture.py
=====================================================================
只读帧捕获层（Phase 1 / Capture & HID Transport）。

严格实现 SKILL.md 中规定的协议与安全不变量：

* 64 字节 SHM 头 ``<4sIIIIIIIQQI12x``：
  magic=b"LKVM", version=1, slot_size, active_slot(0|1), width,
  height, fmt_code(0=YUY2,1=BGR,2=NV12), data_len, seq,
  timestamp_ns, writer_pid。
* ``len(buf) >= 64 + 2 * slot_size`` 与 data_len 精确校验。
* 双缓冲防撕裂读取：H1 / payload / H2，仅接受
  Case A ``H2[:48] == H1[:48]`` 或
  Case B ``seq2 == seq1+1 and slot2 == 1-slot1`` 且尺寸/格式不变。
* ``seq1 < last_seq`` 时自动把 last_seq 归零（生产者重启）。
*客户端侧零 SHM 创建/写入/unlink：一律 ``SharedMemory(create=False)``，
  仅 ``close()`` 本地句柄。
* ``cv2.setNumThreads(1)`` 在捕获入口惰性执行，防止 OpenCV 线程池抖动。
* ``KvmFrameGrabber.set_paused(bool)`` 经 threading.Event 立即停止
  轮询/解码/缩放，暂停期 ``stalled=False`` 且 ``capture_fps=0.0``，
  恢复时不重建 SHM。
* ``read_raw(..., cancel_event=...)`` 支持高优接管时即时取消。

单机替换（按用户要求）：``LocalWindowFrameSource`` 提供与只读 SHM
源完全一致的 ``read_frame`` 接口，用于单机窗口抓帧测试；默认后端
惰性尝试 windows-capture，再退回 ctypes BitBlt，全部可通过
``grab_fn`` 注入，因而单元测试不需要任何实机或第三方库。

本模块为纯 Python 标准库实现，numpy/cv2 仅在可用时作为加速路径。
"""

from __future__ import annotations

import ctypes
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Optional

__all__ = [
    "SHM_HEADER_FMT",
    "SHM_HEADER_SIZE",
    "SHM_MAGIC",
    "SHM_VERSION",
    "FMT_YUY2",
    "FMT_BGR",
    "FMT_NV12",
    "ShmHeader",
    "CapturedFrame",
    "unpack_header",
    "pack_header",
    "expected_data_len",
    "validate_layout",
    "anti_tear_read",
    "ShmFrameSource",
    "LocalWindowFrameSource",
    "KvmFrameGrabber",
    "set_cv2_single_thread",
]

# ---------------------------------------------------------------------------
# 协议常量（SKILL.md Step 3 / Phase 1-1）
# ---------------------------------------------------------------------------
SHM_HEADER_FMT = "<4sIIIIIIIQQI12x"
SHM_HEADER_SIZE = struct.calcsize(SHM_HEADER_FMT)  # == 64
SHM_MAGIC = b"LKVM"
SHM_VERSION = 1

FMT_YUY2 = 0
FMT_BGR = 1
FMT_NV12 = 2

# 前 48 字节覆盖 magic..timestamp_ns（不含 writer_pid 与 padding），
# 用于 Case A 的防撕裂比较。
_HEADER_COMPARE_LEN = 48

_cv2_threads_lock = threading.Lock()
_cv2_threads_done = False


def set_cv2_single_thread() -> bool:
    """在捕获入口调用 ``cv2.setNumThreads(1)``。

    返回是否实际设置成功；未安装 cv2 时静默返回 False，保证纯 Python
    环境下模块仍可导入与单测。线程安全且幂等。
    """
    global _cv2_threads_done
    with _cv2_threads_lock:
        if _cv2_threads_done:
            return True
        try:
            import cv2  # type: ignore

            cv2.setNumThreads(1)
            _cv2_threads_done = True
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShmHeader:
    magic: bytes
    version: int
    slot_size: int
    active_slot: int
    width: int
    height: int
    fmt_code: int
    data_len: int
    seq: int
    timestamp_ns: int
    writer_pid: int

    def as_compare_bytes(self, raw: bytes) -> bytes:
        return bytes(raw[:_HEADER_COMPARE_LEN])


@dataclass(frozen=True)
class CapturedFrame:
    seq: int
    timestamp_ns: int
    width: int
    height: int
    fmt_code: int
    payload: bytes
    source: str = "shm"


# ---------------------------------------------------------------------------
# 纯函数：头解析 / 校验 / 防撕裂（无 SHM、无第三方依赖，便于单测）
# ---------------------------------------------------------------------------
def unpack_header(raw: bytes) -> ShmHeader:
    """从 64 字节原始头解析出字段；长度不足直接抛 ValueError。"""
    if raw is None or len(raw) < SHM_HEADER_SIZE:
        raise ValueError(
            f"SHM header too short: got {0 if raw is None else len(raw)}, "
            f"need {SHM_HEADER_SIZE}"
        )
    fields = struct.unpack_from(SHM_HEADER_FMT, raw, 0)
    return ShmHeader(
        magic=fields[0],
        version=fields[1],
        slot_size=fields[2],
        active_slot=fields[3],
        width=fields[4],
        height=fields[5],
        fmt_code=fields[6],
        data_len=fields[7],
        seq=fields[8],
        timestamp_ns=fields[9],
        writer_pid=fields[10],
    )


def pack_header(
    *,
    slot_size: int,
    active_slot: int,
    width: int,
    height: int,
    fmt_code: int,
    data_len: int,
    seq: int,
    timestamp_ns: int,
    writer_pid: int,
    magic: bytes = SHM_MAGIC,
    version: int = SHM_VERSION,
) -> bytes:
    """构造 64 字节头（供生产者模拟与单元测试使用）。"""
    return struct.pack(
        SHM_HEADER_FMT,
        magic,
        version,
        slot_size,
        active_slot,
        width,
        height,
        fmt_code,
        data_len,
        seq,
        timestamp_ns,
        writer_pid,
    )


def expected_data_len(width: int, height: int, fmt_code: int) -> int:
    """按 pixel format 计算精确的 payload 字节数。"""
    if fmt_code == FMT_YUY2:
        if width % 2 != 0:
            raise ValueError("YUY2 requires even width")
        return width * height * 2
    if fmt_code == FMT_BGR:
        return width * height * 3
    if fmt_code == FMT_NV12:
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError("NV12 requires even width and height")
        return (width * height * 3) // 2
    raise ValueError(f"unknown fmt_code: {fmt_code}")


def validate_layout(buf_len: int, header: ShmHeader) -> None:
    """校验 magic/version/缓冲容量/data_len，失败抛 ValueError。"""
    if header.magic != SHM_MAGIC:
        raise ValueError(f"bad magic: {header.magic!r}")
    if header.version != SHM_VERSION:
        raise ValueError(f"unsupported version: {header.version}")
    if header.slot_size <= 0:
        raise ValueError(f"bad slot_size: {header.slot_size}")
    if buf_len < SHM_HEADER_SIZE + 2 * header.slot_size:
        raise ValueError(
            f"buffer too small: {buf_len} < {SHM_HEADER_SIZE + 2 * header.slot_size}"
        )
    if header.active_slot not in (0, 1):
        raise ValueError(f"bad active_slot: {header.active_slot}")
    if header.data_len <= 0 or header.data_len > header.slot_size:
        raise ValueError(
            f"data_len out of slot: {header.data_len} / {header.slot_size}"
        )
    exact = expected_data_len(header.width, header.height, header.fmt_code)
    if header.data_len != exact:
        raise ValueError(f"data_len mismatch: {header.data_len} != {exact}")


def anti_tear_read(
    buf: Any,
    last_seq: int,
    *,
    source: str = "shm",
) -> tuple[Optional[CapturedFrame], int]:
    """双缓冲防撕裂读取（纯函数）。

    ``buf`` 需支持 ``len()`` 与 ``buf[a:b] -> bytes``（memoryview / bytes 均可）。
    返回 ``(frame_or_None, new_last_seq)``。撕裂时返回 ``(None, last_seq)``。

    - H1 头 -> payload 复制 -> H2 头；
    - Case A: ``H2[:48] == H1[:48]``；
    - Case B: ``H2.seq == H1.seq+1 and H2.active_slot == 1-H1.active_slot``
      且 width/height/fmt_code 未变；
    - ``seq1 < last_seq`` 视为生产者重启，last_seq 先归零再更新。
    """
    h1_raw = bytes(buf[:SHM_HEADER_SIZE])
    h1 = unpack_header(h1_raw)
    validate_layout(len(buf), h1)

    if h1.seq < last_seq:
        last_seq = 0

    slot = h1.active_slot
    payload_start = SHM_HEADER_SIZE + slot * h1.slot_size
    payload = bytes(buf[payload_start : payload_start + h1.data_len])

    h2_raw = bytes(buf[:SHM_HEADER_SIZE])
    h2 = unpack_header(h2_raw)

    case_a = h2_raw[:_HEADER_COMPARE_LEN] == h1_raw[:_HEADER_COMPARE_LEN]
    case_b = (
        h2.seq == h1.seq + 1
        and h2.active_slot == 1 - slot
        and h2.width == h1.width
        and h2.height == h1.height
        and h2.fmt_code == h1.fmt_code
    )
    if not (case_a or case_b):
        return None, last_seq

    if len(payload) != h1.data_len:
        return None, last_seq

    frame = CapturedFrame(
        seq=h1.seq,
        timestamp_ns=h1.timestamp_ns,
        width=h1.width,
        height=h1.height,
        fmt_code=h1.fmt_code,
        payload=payload,
        source=source,
    )
    return frame, h1.seq


# ---------------------------------------------------------------------------
# 像素转换 / 缩放：cv2+numpy 加速路径 + 纯 Python 回退
# ---------------------------------------------------------------------------
def _to_bgr(frame: CapturedFrame) -> bytes:
    """将 YUY2/BGR/NV12 payload 转成连续 BGR 字节。"""
    w, h, fmt = frame.width, frame.height, frame.fmt_code
    raw = frame.payload
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        arr = np.frombuffer(raw, dtype=np.uint8)
        if fmt == FMT_BGR:
            return arr.tobytes()
        if fmt == FMT_YUY2:
            return cv2.cvtColor(arr.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2).tobytes()
        if fmt == FMT_NV12:
            return cv2.cvtColor(
                arr.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12
            ).tobytes()
    except ImportError:
        pass

    # 纯 Python 回退
    if fmt == FMT_BGR:
        return raw

    out = bytearray(w * h * 3)

    def _yuv_to_rgb(y: int, u: int, v: int) -> tuple[int, int, int]:
        c = y - 16
        d = u - 128
        e = v - 128
        r = (298 * c + 409 * e + 128) >> 8
        g = (298 * c - 100 * d - 208 * e + 128) >> 8
        b = (298 * c + 516 * d + 128) >> 8
        return (
            0 if r < 0 else 255 if r > 255 else r,
            0 if g < 0 else 255 if g > 255 else g,
            0 if b < 0 else 255 if b > 255 else b,
        )

    if fmt == FMT_YUY2:
        pos = 0
        for yy in range(h):
            for xx in range(0, w, 2):
                y0, u0, y1, v0 = raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]
                pos += 4
                r, g, b = _yuv_to_rgb(y0, u0, v0)
                o = (yy * w + xx) * 3
                out[o], out[o + 1], out[o + 2] = b, g, r
                r, g, b = _yuv_to_rgb(y1, u0, v0)
                o += 3
                out[o], out[o + 1], out[o + 2] = b, g, r
        return bytes(out)

    if fmt == FMT_NV12:
        y_plane = raw[: w * h]
        uv_plane = raw[w * h :]
        for yy in range(h):
            for xx in range(w):
                y = y_plane[yy * w + xx]
                uv_idx = (yy // 2) * w + (xx // 2) * 2
                u = uv_plane[uv_idx]
                v = uv_plane[uv_idx + 1]
                r, g, b = _yuv_to_rgb(y, u, v)
                o = (yy * w + xx) * 3
                out[o], out[o + 1], out[o + 2] = b, g, r
        return bytes(out)

    raise ValueError(f"unknown fmt_code: {fmt}")


def _resize_bgr(bgr: bytes, sw: int, sh: int, dw: int, dh: int) -> bytes:
    """最近邻缩放 BGR；尺寸相同直接返回原对象。"""
    if sw == dw and sh == dh:
        return bgr
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        arr = np.frombuffer(bgr, dtype=np.uint8).reshape(sh, sw, 3)
        return cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_NEAREST).tobytes()
    except ImportError:
        pass

    out = bytearray(dw * dh * 3)
    for dy in range(dh):
        sy = min(sh - 1, (dy * sh) // dh)
        src_row = sy * sw * 3
        dst_row = dy * dw * 3
        for dx in range(dw):
            sx = min(sw - 1, (dx * sw) // dw)
            s = src_row + sx * 3
            d = dst_row + dx * 3
            out[d], out[d + 1], out[d + 2] = bgr[s], bgr[s + 1], bgr[s + 2]
    return bytes(out)


# ---------------------------------------------------------------------------
# 帧源抽象
# ---------------------------------------------------------------------------
class _FrameSource:
    """帧源统一接口：read_frame(cancel_event) / close()。"""

    def read_frame(
        self, cancel_event: Optional[threading.Event] = None
    ) -> Optional[CapturedFrame]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class ShmFrameSource(_FrameSource):
    """只读共享内存客户端。

    永不创建、写入或 unlink 共享内存；仅 attach(create=False) 与 close()。
    """

    def __init__(self, name: str, *, poll_interval_s: float = 0.001):
        set_cv2_single_thread()
        self.name = name
        self.poll_interval_s = poll_interval_s
        self._shm: Any = None
        self._buf: Any = None
        self._last_seq = 0
        self._lock = threading.Lock()
        self._closed = False
        try:
            from multiprocessing.shared_memory import SharedMemory

            self._shm = SharedMemory(name=name, create=False)
            self._buf = self._shm.buf
        except ImportError as exc:  # pragma: no cover - 非 Windows/旧 Python
            raise RuntimeError("multiprocessing.shared_memory unavailable") from exc

    def read_frame(
        self, cancel_event: Optional[threading.Event] = None
    ) -> Optional[CapturedFrame]:
        if self._closed:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        with self._lock:
            # 复用上一帧 seq：撕裂时原样返回 None，不推进 last_seq。
            frame, self._last_seq = anti_tear_read(self._buf, self._last_seq)
        if frame is None and self.poll_interval_s > 0:
            time.sleep(self.poll_interval_s)
        return frame

    def close(self) -> None:
        """仅关闭本地句柄；绝不调用 unlink()。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._shm is not None:
                try:
                    self._shm.close()
                except Exception:
                    pass
            self._buf = None


class LocalWindowFrameSource(_FrameSource):
    """单机窗口抓帧后端（临时替换 SHM，read_frame 接口保持一致）。

    ``grab_fn`` 注入一个 callable，返回 BGR 字节、numpy 数组或
    ``(width, height, bgr_bytes)``。默认后端惰性尝试 windows-capture，
    再退回 ctypes BitBlt。单元测试注入合成帧即可，无需实机。
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        grab_fn: Optional[Callable[[], Any]] = None,
        window_title: Optional[str] = None,
        hwnd: Optional[int] = None,
    ):
        set_cv2_single_thread()
        if width <= 0 or height <= 0:
            raise ValueError("window frame size must be positive")
        self.width = width
        self.height = height
        self.window_title = window_title
        self.hwnd = hwnd
        self.source = "local_window"
        self._seq = 0
        self._lock = threading.Lock()
        self._closed = False
        self._grab_fn = grab_fn or self._build_default_grabber()
        self._external_grab = grab_fn is not None

    def _build_default_grabber(self) -> Callable[[], Any]:
        # 优先 windows-capture（若已安装）
        try:
            import windows_capture  # type: ignore  # noqa: F401

            return self._grab_with_windows_capture
        except ImportError:
            pass
        return self._grab_with_ctypes

    def _grab_with_windows_capture(self) -> Any:  # pragma: no cover - 需实机
        import numpy as np  # type: ignore
        from windows_capture import WindowsCapture  # type: ignore

        if not hasattr(self, "_wc") or self._wc is None:
            kwargs = {"window_name": self.window_title} if self.window_title else {}
            if self.hwnd is not None:
                kwargs["window_handle"] = self.hwnd
            cap = WindowsCapture(**kwargs)
            holder: dict[str, Any] = {"frame": None}

            @cap.event
            def on_frame_arrived(frame: Any, control: Any) -> None:
                holder["frame"] = np.array(frame.frame.convert("RGB"))[:, :, ::-1]

            cap.start()
            self._wc = (cap, holder)
        frame = self._wc[1]["frame"]
        if frame is None:
            return None
        return frame.tobytes()

    def _grab_with_ctypes(self) -> Any:  # pragma: no cover - 需实机 Windows
        """ctypes BitBlt 抓窗口客户区，返回 BGRA->BGR 字节。"""
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]

        hwnd = self.hwnd
        if hwnd is None and self.window_title:
            hwnd = user32.FindWindowW(None, self.window_title)
        if not hwnd:
            raise RuntimeError(
                "no target window: pass grab_fn, window_title or hwnd for local source"
            )

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32),
                ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16),
                ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32),
                ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32),
                ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32),
            ]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]

        rect = RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w <= 0 or h <= 0:
            return None

        hdc = user32.GetDC(hwnd)
        memdc = gdi32.CreateCompatibleDC(hdc)
        bitmap = gdi32.CreateCompatibleBitmap(hdc, w, h)
        gdi32.SelectObject(memdc, bitmap)
        gdi32.BitBlt(memdc, 0, 0, w, h, hdc, 0, 0, 0x00CC0020 | 0x08000000)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0

        buf = (ctypes.c_ubyte * (w * h * 4))()
        gdi32.GetDIBits(memdc, bitmap, 0, h, buf, ctypes.byref(bmi), 0)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(memdc)
        user32.ReleaseDC(hwnd, hdc)

        bgra = bytes(buf)
        out = bytearray(w * h * 3)
        for i in range(w * h):
            b, g, r = bgra[i * 4], bgra[i * 4 + 1], bgra[i * 4 + 2]
            o = i * 3
            out[o], out[o + 1], out[o + 2] = b, g, r
        return bytes(out)

    def read_frame(
        self, cancel_event: Optional[threading.Event] = None
    ) -> Optional[CapturedFrame]:
        if self._closed:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        with self._lock:
            grabbed = self._grab_fn()
            if grabbed is None:
                return None
            if isinstance(grabbed, tuple) and len(grabbed) == 3:
                w, h, data = grabbed
                bgr = bytes(data)
            else:
                w, h = self.width, self.height
                bgr = bytes(grabbed) if not isinstance(grabbed, bytes) else grabbed
            expected = w * h * 3
            if len(bgr) != expected:
                raise ValueError(
                    f"local grabber returned {len(bgr)} bytes, expected {expected}"
                )
            self._seq += 1
            return CapturedFrame(
                seq=self._seq,
                timestamp_ns=time.time_ns(),
                width=w,
                height=h,
                fmt_code=FMT_BGR,
                payload=bgr,
                source=self.source,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            wc = getattr(self, "_wc", None)
            if wc is not None:
                try:
                    wc[0].stop()
                except Exception:
                    pass
                self._wc = None


# ---------------------------------------------------------------------------
# KvmFrameGrabber：暂停 / 取消 / fps / stalled / 解码缩放
# ---------------------------------------------------------------------------
class KvmFrameGrabber:
    """帧抓取器，对外暴露 SKILL.md 规定的 set_paused / read_raw 接口。"""

    def __init__(
        self,
        source: _FrameSource,
        *,
        width: int,
        height: int,
        fps_window_s: float = 1.0,
        stall_timeout_s: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ):
        set_cv2_single_thread()
        if width <= 0 or height <= 0:
            raise ValueError("work grid size must be positive")
        self.source = source
        self.width = width
        self.height = height
        self.fps_window_s = fps_window_s
        self.stall_timeout_s = stall_timeout_s
        self._clock = clock
        self._paused = threading.Event()
        self._cancel_event = threading.Event()
        self._times: Deque[float] = deque()
        self._last_success_at: Optional[float] = None
        self._last_error: Optional[str] = None
        self._lock = threading.Lock()

    # -- 暂停/取消 ---------------------------------------------------------
    def set_paused(self, paused: bool) -> None:
        """暂停时立即停止轮询/解码/缩放；不关闭也不 unlink 底层源。"""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    def cancel(self) -> None:
        """高优接管时取消进行中的 read_raw。"""
        self._cancel_event.set()

    def uncancel(self) -> None:
        self._cancel_event.clear()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    # -- 状态 --------------------------------------------------------------
    @property
    def capture_fps(self) -> float:
        """暂停期固定为 0.0。"""
        if self._paused.is_set():
            return 0.0
        now = self._clock()
        with self._lock:
            while self._times and now - self._times[0] > self.fps_window_s:
                self._times.popleft()
            return float(len(self._times)) / self.fps_window_s if self._times else 0.0

    @property
    def stalled(self) -> bool:
        """暂停期固定为 False；否则超过 stall_timeout_s 无成功帧视为停滞。"""
        if self._paused.is_set():
            return False
        if self._last_success_at is None:
            return False
        return (self._clock() - self._last_success_at) > self.stall_timeout_s

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    # -- 主入口 ------------------------------------------------------------
    def read_raw(
        self, cancel_event: Optional[threading.Event] = None
    ) -> Optional[bytes]:
        """读取一帧，解码并缩放到工作网格，返回连续 BGR 字节。

        暂停或取消时立即返回 None，且不触碰底层源。
        """
        if self._paused.is_set():
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        if self._cancel_event.is_set():
            return None

        active_cancel = cancel_event or self._cancel_event
        try:
            frame = self.source.read_frame(active_cancel)
        except Exception as exc:  # 不因单帧错误崩溃；交由上层统计 stalled
            self._last_error = repr(exc)
            return None

        if frame is None:
            return None
        if self._paused.is_set() or active_cancel.is_set():
            return None

        try:
            bgr = _to_bgr(frame)
            bgr = _resize_bgr(bgr, frame.width, frame.height, self.width, self.height)
        except Exception as exc:
            self._last_error = repr(exc)
            return None

        if self._paused.is_set() or active_cancel.is_set():
            return None

        now = self._clock()
        with self._lock:
            self._times.append(now)
            self._last_success_at = now
            self._last_error = None
        return bgr

    def close(self) -> None:
        """只关闭本地句柄；SHM 源内部保证不 unlink。"""
        self._paused.set()
        self.source.close()
