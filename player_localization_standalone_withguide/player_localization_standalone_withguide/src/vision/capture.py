"""Asynchronous client capture with a reusable DIB and independent BGR frames.

GPU window capture runs in a disposable helper process; legacy clients fall
back to cached PrintWindow/BitBlt. Frame consumers always own independent BGR storage.
"""

import time
import threading
import weakref
from collections import deque
import ctypes
from ctypes import wintypes
import numpy as np
import cv2
from typing import Callable, Optional, Tuple, Dict
from src.core.window import WindowManager
from src.vision.capture_process import IsolatedWindowCapture

try:
    from windows_capture import WindowsCapture
except Exception:
    WindowsCapture = None

# Own typed bindings: default ctypes c_int return values truncate 64-bit
# handles. use_last_error preserves the error before cleanup changes it.
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
try:
    ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:
    pass

PW_CLIENTONLY = 0x00000001
PW_RENDERFULLCONTENT = 0x00000002  # Win8.1+ 支持，捕获 DWM 渲染内容


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
        ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
        ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
        ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
        ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
        ("biClrImportant", ctypes.c_uint32),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


for _library, _name, _args, _result in (
    (user32, "GetDC", (wintypes.HWND,), wintypes.HDC),
    (user32, "ReleaseDC", (wintypes.HWND, wintypes.HDC), ctypes.c_int),
    (user32, "IsWindow", (wintypes.HWND,), wintypes.BOOL),
    (user32, "IsIconic", (wintypes.HWND,), wintypes.BOOL),
    (user32, "GetForegroundWindow", (), wintypes.HWND),
    (user32, "GetClientRect", (wintypes.HWND, ctypes.POINTER(wintypes.RECT)), wintypes.BOOL),
    (user32, "GetWindowRect", (wintypes.HWND, ctypes.POINTER(wintypes.RECT)), wintypes.BOOL),
    (user32, "GetWindowThreadProcessId", (wintypes.HWND, ctypes.POINTER(wintypes.DWORD)), wintypes.DWORD),
    (user32, "PrintWindow", (wintypes.HWND, wintypes.HDC, wintypes.UINT), wintypes.BOOL),
    (gdi32, "CreateCompatibleDC", (wintypes.HDC,), wintypes.HDC),
    (gdi32, "CreateDIBSection", (wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
                               ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD),
     wintypes.HBITMAP),
    (gdi32, "SelectObject", (wintypes.HDC, wintypes.HGDIOBJ), wintypes.HGDIOBJ),
    (gdi32, "DeleteObject", (wintypes.HGDIOBJ,), wintypes.BOOL),
    (gdi32, "DeleteDC", (wintypes.HDC,), wintypes.BOOL),
    (gdi32, "BitBlt", (wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD),
     wintypes.BOOL),
):
    _function = getattr(_library, _name)
    _function.argtypes = _args
    _function.restype = _result


class DIBSectionSurface:
    """持久化零拷贝 DIBSection 显存表面"""
    def __init__(self, width: int, height: int):
        self.width = width = int(width)
        self.height = height = int(height)
        if width <= 0 or height <= 0 or width * height > 64 * 1024 * 1024:
            raise ValueError(f"Invalid capture dimensions: {width}x{height}")
        self.screen_dc = self.mem_dc = self.hbmp = self.old_bmp = None
        self.p_bits = ctypes.c_void_p()
        self.raw_view = None
        
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # 负值 = 自上而下
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        
        def allocation_failed(operation):
            error = ctypes.get_last_error()
            raise ctypes.WinError(error or 31, (
                f"{operation} failed, capture={width}x{height}, win_error={error}"
            ))

        try:
            ctypes.set_last_error(0)
            self.screen_dc = user32.GetDC(0)
            if not self.screen_dc:
                allocation_failed("GetDC")
            ctypes.set_last_error(0)
            self.mem_dc = gdi32.CreateCompatibleDC(self.screen_dc)
            if not self.mem_dc:
                allocation_failed("CreateCompatibleDC")
            ctypes.set_last_error(0)
            self.hbmp = gdi32.CreateDIBSection(
                self.screen_dc, ctypes.byref(bmi), 0, ctypes.byref(self.p_bits), None, 0
            )
            if not self.hbmp or not self.p_bits.value:
                allocation_failed("CreateDIBSection")
            ctypes.set_last_error(0)
            selected = gdi32.SelectObject(self.mem_dc, self.hbmp)
            if not selected or selected == ctypes.c_void_p(-1).value:
                allocation_failed("SelectObject")
            self.old_bmp = selected
            # Only expose a NumPy view after every native allocation succeeds.
            self.raw_view = np.ctypeslib.as_array(
                ctypes.cast(self.p_bits.value, ctypes.POINTER(ctypes.c_uint8)),
                shape=(height, width, 4),
            )
        except Exception:
            self.release()
            raise
        # PrintWindow is unsupported by some DirectX clients. Remember that
        # per HWND instead of paying for three failed calls on every frame.
        self._capture_hwnd = None
        self._capture_mode = "auto"
        self._print_flags = None

    def _bitblt_client(self, hwnd: int) -> bool:
        client_dc = user32.GetDC(hwnd)
        if not client_dc:
            return False
        try:
            return bool(gdi32.BitBlt(
                self.mem_dc, 0, 0, self.width, self.height,
                client_dc, 0, 0, 0x00CC0020,
            ))
        finally:
            user32.ReleaseDC(hwnd, client_dc)

    def capture(self, hwnd: int) -> Optional[np.ndarray]:
        """Capture a client frame and return a view valid until the next capture.

        Cache the first successful method per HWND to avoid repeating failed
        PrintWindow calls on clients that only support BitBlt.
        """
        if self.raw_view is None or not self.mem_dc:
            return None
        if hwnd != self._capture_hwnd:
            self._capture_hwnd = hwnd
            self._capture_mode = "auto"
            self._print_flags = None
        if self._capture_mode == "bitblt":
            if self._bitblt_client(hwnd):
                return self.raw_view[:, :, :3]
            self._capture_mode = "auto"

        flags = (PW_CLIENTONLY | PW_RENDERFULLCONTENT, PW_CLIENTONLY, 0)
        if self._print_flags is not None:
            flags = (self._print_flags,) + tuple(
                flag for flag in flags if flag != self._print_flags
            )
        ok = False
        for flag in flags:
            if user32.PrintWindow(hwnd, self.mem_dc, flag):
                self._capture_mode = "print"
                self._print_flags = flag
                ok = True
                break
        # DirectX clients may reject every PrintWindow variant. Once proven,
        # use the same successful client-DC fallback directly on future frames.
        if not ok:
            ok = self._bitblt_client(hwnd)
            if ok:
                self._capture_mode = "bitblt"
                self._print_flags = None
        if not ok:
            return None
        return self.raw_view[:, :, :3]

    def capture_screen(self, left: int, top: int) -> Optional[np.ndarray]:
        """Capture the composited desktop client area for visible login overlays."""
        if self.raw_view is None or not self.mem_dc:
            return None
        if not gdi32.BitBlt(
            self.mem_dc, 0, 0, self.width, self.height,
            self.screen_dc, int(left), int(top), 0x40CC0020,
        ):
            return None
        return self.raw_view[:, :, :3]

    def release(self):
        # Idempotent, including partially constructed objects. One cleanup
        # failure must not prevent the remaining native resources being freed.
        mem_dc, old_bmp, hbmp, screen_dc = (
            self.mem_dc, self.old_bmp, self.hbmp, self.screen_dc,
        )
        self.mem_dc = self.old_bmp = self.hbmp = self.screen_dc = None
        self.raw_view = None
        self.p_bits = ctypes.c_void_p()
        operations = []
        if mem_dc and old_bmp:
            operations.append((gdi32.SelectObject, (mem_dc, old_bmp)))
        if mem_dc:
            operations.append((gdi32.DeleteDC, (mem_dc,)))
        if hbmp:
            operations.append((gdi32.DeleteObject, (hbmp,)))
        if screen_dc:
            operations.append((user32.ReleaseDC, (0, screen_dc)))
        for operation, args in operations:
            try:
                operation(*args)
            except Exception:
                pass


def capture_hwnd(hwnd: int) -> Optional[np.ndarray]:
    """单次快速捕获窗口"""
    if not hwnd or not user32.IsWindow(hwnd):
        return None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    
    surface = None
    try:
        surface = DIBSectionSurface(w, h)
        frame = surface.capture(hwnd)
        return cv2.cvtColor(surface.raw_view, cv2.COLOR_BGRA2BGR) if frame is not None else None
    except (OSError, ValueError, MemoryError, ctypes.ArgumentError):
        return None
    finally:
        if surface is not None:
            surface.release()


class ScreenCapture:
    def __init__(self, window_mgr: Optional[WindowManager] = None, use_async_thread: bool = True,
                 prefer_wgc: bool = True, max_fps: float = 60.0):
        self.window_mgr = window_mgr or WindowManager()
        self.use_async_thread = use_async_thread
        self.prefer_wgc = prefer_wgc
        self.max_fps = max(1.0, float(max_fps))
        self.backend = "pending"
        self._foreground_login_capture = False
        self._frame_overlay_provider: Optional[Callable[[np.ndarray, int], np.ndarray]] = None
        self._overlay_provider_lock = threading.Lock()
        self._timing_callback: Optional[Callable[[str, float, float, float], None]] = None
        self.last_capture_error = ""
        self._last_capture_error_log_at = 0.0

        self._latest_frame: Optional[np.ndarray] = None
        self.frame_seq: int = 0
        self._frame_lock = threading.Lock()
        self._frame_metadata = deque(maxlen=32)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # 每次切换窗口都递增。旧 WGC/GDI 线程只要发现代际不一致就自行
        # 退出，切换操作不在 Tk 主线程 join，避免窗口选择后“未响应”。
        self._capture_epoch = 0
        self._wgc_control = None
        # ``start_free_threaded`` returns immediately, so retain the wrapper;
        # otherwise its native capture may be finalized while callbacks run.
        # Old generations are deliberately retained because stopping WGC while
        # rebinding has crashed some legacy DirectX clients in practice.
        self._wgc_capture_refs = []
        self._wgc_raw_frame: Optional[np.ndarray] = None
        self._wgc_raw_lock = threading.Lock()
        self._wgc_raw_seq = 0
        self._wgc_converted_seq = 0
        self._wgc_last_accept = 0.0
        self.wgc_accepted_count = 0
        self.wgc_converted_count = 0
        self.wgc_last_error = ""
        self._wgc_convert_thread: Optional[threading.Thread] = None

        self._frame_count: int = 0
        self._fps_timer = time.perf_counter()
        self.fps: float = 0.0

        if self.use_async_thread:
            self._start_thread()

    def _start_thread(self):
        self._running = True
        self._capture_epoch += 1
        epoch = self._capture_epoch
        self._thread = threading.Thread(target=self._capture_worker, args=(epoch,), daemon=True)
        self._thread.start()

    def start_async_capture(self) -> None:
        """Start the capture worker on demand.

        The GUI constructs the capture object before Tk enters ``mainloop``.
        Delaying the WGC/GDI worker until the first UI paint prevents capture
        initialization from competing with widget construction on startup.
        """
        if self._running and self._thread is not None and self._thread.is_alive():
            self.use_async_thread = True
            return
        self.use_async_thread = True
        self._start_thread()

    def _capture_worker(self, epoch: int):
        """后台捕获线程：优先 WGC，失败后回退到 GDI PrintWindow/BitBlt。"""
        if self.prefer_wgc and WindowsCapture is not None:
            try:
                self._capture_worker_wgc_process(epoch)
                return
            except Exception as e:
                if epoch != self._capture_epoch:
                    return
                self.backend = "gdi-fallback"
                print(f"[ScreenCapture] GPU 独立捕获不可用，回退 GDI: {e}")
        self._capture_worker_gdi(epoch)

    def _capture_worker_wgc_process(self, epoch: int):
        """Consume GPU frames without running native callbacks inside the GUI."""
        if not (self.window_mgr.hwnd or self.window_mgr.find_game_window()):
            raise RuntimeError("capture target not found")
        rect = self.window_mgr.get_client_rect()
        if not rect or min(rect["width"], rect["height"]) <= 0:
            raise RuntimeError("capture client geometry unavailable")
        # get_client_rect may reacquire a closed/recreated game window. Never
        # combine its NEW geometry with the stale HWND read before that call.
        hwnd = self.window_mgr.hwnd
        if not hwnd or not user32.IsWindow(hwnd):
            raise RuntimeError("capture target invalid after geometry refresh")
        worker = IsolatedWindowCapture(hwnd, rect["width"], rect["height"], self.max_fps)
        last_frame_at = time.perf_counter()
        got_frame = False
        active_hz = self.max_fps
        try:
            while self._running and epoch == self._capture_epoch:
                if self.max_fps != active_hz:
                    worker.set_hz(self.max_fps)
                    active_hz = self.max_fps
                read_started = time.perf_counter()
                result = worker.read()
                if result is None:
                    if read_started - last_frame_at > (1.5 if got_frame else 3.0):
                        raise RuntimeError("GPU frames stalled" if got_frame else "GPU startup timed out")
                    time.sleep(0.003)
                    continue
                frame, _seq, _completed, worker_ms = result
                if not self._running or epoch != self._capture_epoch:
                    break  # Never publish a late frame from the previous HWND.
                with self._frame_lock:
                    self._latest_frame = frame
                    self.frame_seq += 1
                    self._frame_metadata.append((weakref.ref(frame),self.frame_seq,float(_completed)))
                last_frame_at = time.perf_counter()
                got_frame = True
                if self.backend != "wgc-process":
                    self.backend = "wgc-process"
                    print(f"[ScreenCapture] GPU 独立进程捕获已启用：{frame.shape[1]}x{frame.shape[0]}，上限{self.max_fps:g}FPS")
                self._update_fps()
                copy_ms = (last_frame_at - read_started) * 1000.0
                self._record_capture_timing(
                    "wgc-process", worker_ms / 1000.0, copy_ms / 1000.0,
                    (worker_ms + copy_ms) / 1000.0,
                )
        finally:
            worker.close()

    def _capture_worker_wgc(self, epoch: int):
        """Windows Graphics Capture 回调模式，始终只保留最新帧。"""
        title = getattr(self.window_mgr, "target_window_title", "冒险岛怀旧服")
        self.backend = "wgc"
        capture = WindowsCapture(cursor_capture=False, window_name=title)
        self._wgc_convert_thread = threading.Thread(
            target=self._wgc_conversion_worker, args=(epoch,), daemon=True
        )
        self._wgc_convert_thread.start()

        @capture.event
        def on_frame_arrived(frame, capture_control):
            if not self._running or epoch != self._capture_epoch:
                # 手动切窗后由新的 GDI worker 接管。这里不调用 stop：
                # 某些旧版 DirectX 客户端的 WGC stop 会导致宿主进程崩溃。
                return
            self._wgc_control = capture_control
            try:
                raw = np.asarray(frame.frame_buffer, dtype=np.uint8)
                bgra = raw.reshape((frame.height, frame.width, 4))
                # WindowsCapture 返回的通常是整个窗口（含标题栏/边框），
                # 而现有视觉模块统一使用客户区坐标。动态裁掉非客户区，
                # 使 WGC 与原 PrintWindow 的坐标系一致。
                try:
                    outer = wintypes.RECT()
                    user32.GetWindowRect(self.window_mgr.hwnd, ctypes.byref(outer))
                    client = self.window_mgr.get_client_rect()
                    if client:
                        client_w = int(client["width"])
                        client_h = int(client["height"])
                        frame_w = bgra.shape[1]
                        frame_h = bgra.shape[0]

                        # 仅当帧尺寸与客户区尺寸差值在合理窗口边框范围 (0~40px) 时才执行边框裁剪；
                        # 若差值过大，说明处于不同 DPI 缩放系，按完整画面呈现，避免严重切边
                        diff_w = frame_w - client_w
                        diff_h = frame_h - client_h
                        if 0 < diff_w <= 40 and 0 <= diff_h <= 60:
                            ox = max(0, diff_w // 2)
                            oy_rect = int(client["top"] - outer.top)
                            oy = max(0, min(oy_rect, frame_h - client_h))
                            cw = min(client_w, frame_w - ox)
                            ch = min(client_h, frame_h - oy)
                            if cw > 0 and ch > 0:
                                bgra = bgra[oy:oy+ch, ox:ox+cw]
                except Exception:
                    pass
                # 回调只保存最新 BGRA；颜色转换由独立线程限速完成。
                with self._wgc_raw_lock:
                    self._wgc_raw_frame = bgra.copy()
                    self._wgc_raw_seq += 1
                    self.wgc_accepted_count += 1
            except Exception as e:
                # 单帧损坏不应中止整个捕获线程。
                self.wgc_last_error = repr(e)

        @capture.event
        def on_closed():
            if epoch == self._capture_epoch:
                self._running = False

        # The blocking ``start()`` keeps the GIL inside the native message loop
        # on current windows-capture builds.  Wrapping it in a Python Thread is
        # insufficient: Tk and every other Python worker then stop responding.
        # Use the library's native free-threaded entry point instead.
        self._wgc_capture_refs.append(capture)
        self._wgc_control = capture.start_free_threaded()
        while self._running and epoch == self._capture_epoch:
            time.sleep(0.05)

    def _wgc_conversion_worker(self, epoch: int):
        """独立颜色转换线程；只转换最新一帧，最高 max_fps。"""
        next_convert = time.perf_counter()
        while self._running and epoch == self._capture_epoch:
            now = time.perf_counter()
            if now < next_convert:
                time.sleep(min(0.002, next_convert - now))
                continue
            with self._wgc_raw_lock:
                seq = self._wgc_raw_seq
                raw = self._wgc_raw_frame
            if raw is None or seq == self._wgc_converted_seq:
                time.sleep(0.001)
                continue
            try:
                acquire_started_at = time.perf_counter()
                bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                acquire_finished_at = time.perf_counter()
                with self._frame_lock:
                    self._latest_frame = bgr
                    self.frame_seq += 1
                    self._frame_metadata.append((weakref.ref(bgr),self.frame_seq,acquire_finished_at))
                published_at = time.perf_counter()
                self._wgc_converted_seq = seq
                self.wgc_converted_count += 1
                self._update_fps()
                self._record_capture_timing(
                    "wgc", acquire_finished_at - acquire_started_at,
                    published_at - acquire_finished_at,
                    published_at - acquire_started_at,
                )
                next_convert = max(next_convert + (1.0 / self.max_fps), time.perf_counter())
            except Exception:
                time.sleep(0.002)

    def _capture_worker_gdi(self, epoch: int):
        """后台持续零拷贝 DIBSection 高频抓帧工作线程"""
        if self.backend not in ("gdi-fallback", "gdi-manual"):
            self.backend = "gdi"
        surface: Optional[DIBSectionSurface] = None
        last_find_time = 0.0
        cur_w, cur_h = 0, 0
        next_capture_at = time.perf_counter()

        while self._running and epoch == self._capture_epoch:
            now = time.perf_counter()
            if now < next_capture_at:
                sleep_sec = next_capture_at - now
                if sleep_sec > 0.001:
                    time.sleep(min(0.002, sleep_sec))
                continue

            cycle_start = now

            # 动态探测游戏窗口
            if not self.window_mgr.hwnd or not self.window_mgr.is_valid():
                if now - last_find_time > 1.0:
                    self.window_mgr.find_game_window()
                    last_find_time = now

            hwnd = self.window_mgr.hwnd
            if not hwnd:
                time.sleep(0.05)
                next_capture_at = time.perf_counter()
                continue

            rect = wintypes.RECT()
            if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
                time.sleep(0.05)
                next_capture_at = time.perf_counter()
                continue

            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w <= 0 or h <= 0:
                time.sleep(0.05)
                next_capture_at = time.perf_counter()
                continue

            # 若尺寸改变或表面未初始化，重建持久化 DIBSectionSurface
            if surface is None or cur_w != w or cur_h != h:
                if surface:
                    surface.release()
                surface = None
                try:
                    surface = DIBSectionSurface(w, h)
                except (OSError, ValueError, MemoryError, ctypes.ArgumentError) as exc:
                    self._record_capture_error("GDI缓冲区创建", exc)
                    # A remote desktop can become temporarily unavailable.
                    # Keep the worker alive, but never retry allocation at 60Hz.
                    time.sleep(0.25)
                    next_capture_at = time.perf_counter()
                    continue
                cur_w, cur_h = w, h

            acquire_started_at = time.perf_counter()
            frame = surface.capture(hwnd)
            acquire_finished_at = time.perf_counter()
            if frame is not None:
                # The DIB is BGRA and reused next frame. OpenCV's SIMD
                # conversion produces an independent contiguous BGR buffer
                # much faster than copying the strided [:, :, :3] view.
                published_frame = cv2.cvtColor(
                    surface.raw_view, cv2.COLOR_BGRA2BGR
                )
                with self._frame_lock:
                    self._latest_frame = published_frame
                    self.frame_seq += 1
                    self._frame_metadata.append((weakref.ref(published_frame),self.frame_seq,acquire_finished_at))
                published_at = time.perf_counter()
                self._update_fps()
                self._record_capture_timing(
                    self.backend, acquire_finished_at - acquire_started_at,
                    published_at - acquire_finished_at,
                    published_at - cycle_start,
                )
                # Read the live limit each frame; switching rate does not restart capture.
                next_capture_at = max(cycle_start + (1.0 / self.max_fps), time.perf_counter())
            else:
                time.sleep(0.01)
                next_capture_at = time.perf_counter()

        if surface:
            surface.release()

    def set_max_fps(self, max_fps: float) -> None:
        """Update both GDI and WGC publication cadence without recreating threads."""
        max_fps = float(max_fps)
        if not np.isfinite(max_fps) or max_fps <= 0:
            raise ValueError("max_fps must be positive and finite")
        self.max_fps = max(1.0, max_fps)

    def set_foreground_login_capture(self, enabled: bool) -> None:
        """Show composited login UI only while reconnect is using it."""
        self._foreground_login_capture = bool(enabled)

    def set_timing_callback(
        self, callback: Optional[Callable[[str, float, float, float], None]]
    ) -> None:
        """Receive timing for each newly published frame, outside frame locks."""
        self._timing_callback = callback

    def _record_capture_timing(
        self, backend: str, acquire_sec: float, publish_sec: float,
        cycle_sec: float,
    ) -> None:
        callback = self._timing_callback
        if callback is not None:
            try:
                callback(
                    backend, acquire_sec * 1000.0, publish_sec * 1000.0,
                    cycle_sec * 1000.0,
                )
            except Exception:
                pass  # Diagnostic callbacks must not stop capture.

    def capture_visible_client(self) -> Optional[np.ndarray]:
        """Read the on-screen client; never read an occluding app as game UI."""
        hwnd = self.window_mgr.hwnd
        if not hwnd or not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
            return None
        foreground = user32.GetForegroundWindow()
        if foreground != hwnd:
            game_pid = wintypes.DWORD()
            foreground_pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(game_pid))
            user32.GetWindowThreadProcessId(foreground, ctypes.byref(foreground_pid))
            if not game_pid.value or game_pid.value != foreground_pid.value:
                return None
        rect = self.window_mgr.get_client_rect()
        if not rect or rect["width"] <= 0 or rect["height"] <= 0:
            return None
        surface = None
        try:
            surface = DIBSectionSurface(rect["width"], rect["height"])
            frame = surface.capture_screen(rect["left"], rect["top"])
            return frame.copy() if frame is not None else None
        except (OSError, ValueError, MemoryError, ctypes.ArgumentError) as exc:
            self._record_capture_error("可见客户区截图", exc)
            return None
        finally:
            if surface is not None:
                surface.release()

    def _record_capture_error(self, stage: str, exc: Exception) -> None:
        self.last_capture_error = f"{stage}: {type(exc).__name__}: {exc}"
        now = time.monotonic()
        if now - self._last_capture_error_log_at >= 5.0:
            self._last_capture_error_log_at = now
            print(f"[捕获暂时不可用] {self.last_capture_error}；安全跳过并等待恢复")

    def set_frame_overlay_provider(
        self, provider: Optional[Callable[[np.ndarray, int], np.ndarray]]
    ) -> None:
        """Set a compositing hook applied to returned frames, after capture."""
        with self._overlay_provider_lock:
            self._frame_overlay_provider = provider

    def frame_metadata(self, frame):
        """Exact ndarray identity AND its publication sequence/timestamp.

        Weak refs retain no image buffers. Unknown/copied/overlaid pictures have
        no metadata and must not be silently assigned the newest frame time.
        """
        with self._frame_lock:
            return next(((seq,at) for ref,seq,at in reversed(getattr(self,'_frame_metadata',()))
                         if ref() is frame),None)

    def capture_frame(
        self,
        roi_box: Optional[Tuple[int, int, int, int]] = None,
        copy: bool = True,
        include_overlay: bool = True,
    ) -> Optional[np.ndarray]:
        """获取当前最新游戏画面 (默认安全返回深拷贝，避免多线程绘图竞争)"""
        visible = self.capture_visible_client() if self._foreground_login_capture else None
        if visible is not None:
            frame = visible
            frame_seq = int(self.frame_seq)
        elif self.use_async_thread:
            with self._frame_lock:
                if self._latest_frame is None:
                    return None
                frame = self._latest_frame.copy() if copy else self._latest_frame
                frame_seq = int(self.frame_seq)
        else:
            # 同步模式
            if not self.window_mgr.hwnd or not self.window_mgr.is_valid():
                self.window_mgr.find_game_window()
            hwnd = self.window_mgr.hwnd
            if hwnd:
                frame = capture_hwnd(hwnd)
                if frame is not None:
                    self._update_fps()
                    self.frame_seq += 1
                    frame_seq = int(self.frame_seq)
                else:
                    return None
            else:
                return None

        with self._overlay_provider_lock:
            overlay_provider = self._frame_overlay_provider if include_overlay else None
        if overlay_provider is not None:
            try:
                composited = overlay_provider(frame.copy(), frame_seq)
                if composited is not None:
                    frame = composited
            except Exception as exc:
                print(f"[ScreenCapture] 画面叠加失败，继续使用原始采集帧: {exc}")

        if roi_box is not None:
            rx, ry, rw, rh = roi_box
            fh, fw = frame.shape[:2]
            x1 = max(0, min(rx, fw))
            y1 = max(0, min(ry, fh))
            x2 = max(x1, min(x1 + rw, fw))
            y2 = max(y1, min(y1 + rh, fh))
            return frame[y1:y2, x1:x2]
        return frame
    def rebind_window(self, hwnd: int) -> bool:
        """Rebind asynchronously; each GPU generation owns its own helper process."""
        if not hwnd or not user32.IsWindow(hwnd):
            return False
        self._foreground_login_capture = False
        # 递增 epoch 使旧 GDI/WGC worker 自动失效；不碰旧 WGC control。
        self._capture_epoch += 1
        epoch = self._capture_epoch
        self._wgc_control = None
        self._wgc_convert_thread = None
        self._wgc_raw_frame = None
        self._wgc_raw_seq = 0
        self._wgc_converted_seq = 0
        self.window_mgr.hwnd = int(hwnd)
        with self._frame_lock:
            self._latest_frame = None
            self._frame_metadata.clear()
            self.frame_seq += 1
        if self.use_async_thread:
            self._running = True
            self.backend = "pending"
            self._thread = threading.Thread(
                target=self._capture_worker, args=(epoch,), daemon=True
            )
            self._thread.start()
        return True

    def _update_fps(self):
        self._frame_count += 1
        now = time.perf_counter()
        elapsed = now - self._fps_timer
        if elapsed >= 0.5:
            self.fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_timer = now

    def release(self):
        self._running = False
        if self._wgc_control is not None:
            try:
                self._wgc_control.stop()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self._wgc_convert_thread and self._wgc_convert_thread.is_alive():
            self._wgc_convert_thread.join(timeout=0.5)
