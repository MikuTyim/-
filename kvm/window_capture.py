"""kvm/window_capture.py
=====================================================================
Windows 窗口直采后端（单机 / Moonlight 窗口场景）。

设计约束：

* 与 ``ShmFrameSource`` **完全同一契约**：``read_frame(cancel_event)``
  返回 ``CapturedFrame``，``close()`` 只释放本地句柄；``KvmFrameGrabber``
  无需任何改动即可接上（本模块内部已把客户区缩放成目标工作网格）。
* 窗口定位按**标题关键词**（不区分大小写、按关键词顺序优先），
  也接受显式 ``hwnd``；窗口重启后可自动重新绑定。
* 抓取后端可切换：``wgc``（windows-capture，能抓被遮挡的 GPU 窗口）、
  ``dxcam``（桌面复制，快）、``mss``（桌面复制兜底）、``gdi``（BitBlt/
  PrintWindow，最慢且对 D3D 窗口可能全黑）；``auto`` 按上述顺序择优。
* 缩放模式：``stretch`` 直接拉伸到目标尺寸（默认，符合“缩放到 1366x786”），
  ``fit`` 等比留黑边，``crop`` 等比居中裁剪。
* 只读：不注入输入、不改窗口状态；``focus_window`` 仅在显式开启
  ``focus_on_start`` 时调用一次。

真实查找路径下找不到窗口时构造直接抛 ``WindowNotFoundError``（快速失败，
把“标题关键词写错了”挡在启动前）；注入 ``grab_fn``/``finder`` 的单位测试
则完全脱离 Win32。非 Windows 平台可正常导入：``list_windows`` 返回空。
"""

from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .shm_capture import (
    FMT_BGR,
    CapturedFrame,
    _FrameSource,
    _resize_bgr,
    set_cv2_single_thread,
)

__all__ = [
    "IS_WINDOWS",
    "SCALE_MODES",
    "GRABBERS",
    "WindowInfo",
    "WindowNotFoundError",
    "enable_dpi_awareness",
    "list_windows",
    "match_window",
    "find_window",
    "is_foreground",
    "focus_window",
    "scale_bgr",
    "available_grabbers",
    "probe_window",
    "WindowFrameSource",
]

IS_WINDOWS: bool = hasattr(ctypes, "windll")

SCALE_MODES: Tuple[str, ...] = ("stretch", "fit", "crop")
GRABBERS: Tuple[str, ...] = ("auto", "wgc", "dxcam", "mss", "gdi")

_DEFAULT_KEYWORDS: Tuple[str, ...] = ("Moonlight", "MapleStory", "冒险岛")

#: 窗口重新绑定的最小间隔（窗口重启时避免每帧都枚举全部窗口）。
_RESCAN_INTERVAL_S = 1.0

_GWL_EXSTYLE = -20
_WS_EX_TOOLWINDOW = 0x00000080

_WM_KEYDOWN = 0x0100  # noqa: F841  (保留：便于对照 input 侧常量)
_WM_KEYUP = 0x0101  # noqa: F841

_PW_CLIENTONLY = 0x00000001
_PW_RENDERFULLCONTENT = 0x00000002
_SRCCOPY = 0x00CC0020
_CAPTUREBLT = 0x40000000
_DIB_RGB_COLORS = 0
_BI_RGB = 0


class WindowNotFoundError(RuntimeError):
    """按关键词/hwnd 找不到目标窗口。"""


# ---------------------------------------------------------------------------
# Win32 原型（一次性设置，避免 64 位下 hwnd 被截断成 32 位 int）
# ---------------------------------------------------------------------------
class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _BITMAPINFOHEADER(ctypes.Structure):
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


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


_HANDLE = ctypes.c_void_p
_proto_lock = threading.Lock()
_proto_done = False
_user32: Any = None
_gdi32: Any = None


def _setup_prototypes() -> Tuple[Any, Any]:
    """惰性设置 Win32 函数原型；非 Windows 返回 (None, None)。"""
    global _proto_done, _user32, _gdi32
    with _proto_lock:
        if _proto_done:
            return _user32, _gdi32
        _proto_done = True
        if not IS_WINDOWS:
            return None, None
        u = ctypes.windll.user32
        g = ctypes.windll.gdi32
        wnd_enum = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
            ctypes.c_bool, _HANDLE, ctypes.c_ssize_t
        )
        u.EnumWindows.argtypes = [wnd_enum, ctypes.c_ssize_t]
        u.EnumWindows.restype = ctypes.c_bool
        u.IsWindow.argtypes = [_HANDLE]
        u.IsWindow.restype = ctypes.c_bool
        u.IsWindowVisible.argtypes = [_HANDLE]
        u.IsWindowVisible.restype = ctypes.c_bool
        u.IsIconic.argtypes = [_HANDLE]
        u.IsIconic.restype = ctypes.c_bool
        u.GetWindowTextLengthW.argtypes = [_HANDLE]
        u.GetWindowTextLengthW.restype = ctypes.c_int
        u.GetWindowTextW.argtypes = [_HANDLE, ctypes.c_wchar_p, ctypes.c_int]
        u.GetWindowTextW.restype = ctypes.c_int
        u.GetClassNameW.argtypes = [_HANDLE, ctypes.c_wchar_p, ctypes.c_int]
        u.GetClassNameW.restype = ctypes.c_int
        u.GetClientRect.argtypes = [_HANDLE, ctypes.POINTER(_RECT)]
        u.GetClientRect.restype = ctypes.c_bool
        u.GetWindowRect.argtypes = [_HANDLE, ctypes.POINTER(_RECT)]
        u.GetWindowRect.restype = ctypes.c_bool
        u.ClientToScreen.argtypes = [_HANDLE, ctypes.POINTER(_POINT)]
        u.ClientToScreen.restype = ctypes.c_bool
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = _HANDLE
        u.GetAncestor.argtypes = [_HANDLE, ctypes.c_uint]
        u.GetAncestor.restype = _HANDLE
        u.SetForegroundWindow.argtypes = [_HANDLE]
        u.SetForegroundWindow.restype = ctypes.c_bool
        u.ShowWindow.argtypes = [_HANDLE, ctypes.c_int]
        u.ShowWindow.restype = ctypes.c_bool
        u.GetWindowLongW.argtypes = [_HANDLE, ctypes.c_int]
        u.GetWindowLongW.restype = ctypes.c_long
        u.GetDC.argtypes = [_HANDLE]
        u.GetDC.restype = _HANDLE
        u.GetWindowDC.argtypes = [_HANDLE]
        u.GetWindowDC.restype = _HANDLE
        u.ReleaseDC.argtypes = [_HANDLE, _HANDLE]
        u.ReleaseDC.restype = ctypes.c_int
        u.PrintWindow.argtypes = [_HANDLE, _HANDLE, ctypes.c_uint]
        u.PrintWindow.restype = ctypes.c_bool

        g.CreateCompatibleDC.argtypes = [_HANDLE]
        g.CreateCompatibleDC.restype = _HANDLE
        g.CreateCompatibleBitmap.argtypes = [_HANDLE, ctypes.c_int, ctypes.c_int]
        g.CreateCompatibleBitmap.restype = _HANDLE
        g.SelectObject.argtypes = [_HANDLE, _HANDLE]
        g.SelectObject.restype = _HANDLE
        g.BitBlt.argtypes = [
            _HANDLE, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            _HANDLE, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ]
        g.BitBlt.restype = ctypes.c_bool
        g.GetDIBits.argtypes = [
            _HANDLE, _HANDLE, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.c_uint,
        ]
        g.GetDIBits.restype = ctypes.c_int
        g.DeleteObject.argtypes = [_HANDLE]
        g.DeleteObject.restype = ctypes.c_bool
        g.DeleteDC.argtypes = [_HANDLE]
        g.DeleteDC.restype = ctypes.c_bool
        _user32, _gdi32 = u, g
        return u, g


def enable_dpi_awareness() -> bool:
    """开启 per-monitor DPI 感知，避免客户区尺寸被系统缩放。"""
    if not IS_WINDOWS:
        return False
    try:  # Windows 10 1703+
        ctx = ctypes.c_void_p(-4)  # PER_MONITOR_AWARE_V2
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctx):
            return True
    except Exception:
        pass
    try:  # Windows 8.1+
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 窗口枚举 / 匹配（纯逻辑部分可脱离 Win32 单测）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowInfo:
    """一个可见窗口的只读快照。"""

    hwnd: int
    title: str
    class_name: str = ""
    client_w: int = 0
    client_h: int = 0
    window_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
    visible: bool = True
    minimized: bool = False
    foreground: bool = False

    @property
    def client_size(self) -> Tuple[int, int]:
        return (int(self.client_w), int(self.client_h))

    @property
    def usable(self) -> bool:
        return self.client_w > 0 and self.client_h > 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "hwnd": self.hwnd,
            "title": self.title,
            "class_name": self.class_name,
            "client": [self.client_w, self.client_h],
            "rect": list(self.window_rect),
            "visible": self.visible,
            "minimized": self.minimized,
            "foreground": self.foreground,
        }


def list_windows(
    *, visible_only: bool = True, min_client: int = 1, timeout_s: float = 1.5
) -> List[WindowInfo]:
    """枚举顶层窗口（``visible_only=False`` 时含隐藏窗口）。"""
    if not IS_WINDOWS:
        return []
    u, _ = _setup_prototypes()
    if u is None:
        return []
    out: List[WindowInfo] = []
    fg = int(u.GetForegroundWindow() or 0)
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    enum_proc = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
        ctypes.c_bool, _HANDLE, ctypes.c_ssize_t
    )

    def _cb(hwnd: Any, _lparam: Any) -> bool:
        if time.monotonic() > deadline:
            return False
        h = int(hwnd or 0)
        if not h:
            return True
        vis = bool(u.IsWindowVisible(h))
        if visible_only and not vis:
            return True
        ex = int(u.GetWindowLongW(h, _GWL_EXSTYLE) or 0)
        if ex & _WS_EX_TOOLWINDOW:
            return True
        n = int(u.GetWindowTextLengthW(h))
        buf = ctypes.create_unicode_buffer(max(2, n + 1))
        u.GetWindowTextW(h, buf, len(buf))
        title = buf.value
        cls = ctypes.create_unicode_buffer(256)
        u.GetClassNameW(h, cls, 256)
        rc = _RECT()
        u.GetClientRect(h, ctypes.byref(rc))
        cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if cw < min_client or ch < min_client:
            return True
        wr = _RECT()
        u.GetWindowRect(h, ctypes.byref(wr))
        out.append(
            WindowInfo(
                hwnd=h,
                title=title,
                class_name=cls.value,
                client_w=cw,
                client_h=ch,
                window_rect=(int(wr.left), int(wr.top), int(wr.right), int(wr.bottom)),
                visible=vis,
                minimized=bool(u.IsIconic(h)),
                foreground=(h == fg),
            )
        )
        return True

    try:
        u.EnumWindows(enum_proc(_cb), 0)
    except Exception:
        return out
    return out


def describe_window(hwnd: int) -> Optional[WindowInfo]:
    """按 hwnd 直接取窗口快照（不走 EnumWindows）。

    枚举在个别 Unity 客户端上会偶发整体失败（某窗口过程卡住），
    已绑定的句柄用本函数复查最稳，也用于 ``--window-hwnd`` 指定。
    """
    if not IS_WINDOWS or not hwnd:
        return None
    u, _ = _setup_prototypes()
    if u is None:
        return None
    try:
        h = int(hwnd)
        if not u.IsWindow(h):
            return None
        n = int(u.GetWindowTextLengthW(h))
        buf = ctypes.create_unicode_buffer(max(2, n + 1))
        u.GetWindowTextW(h, buf, len(buf))
        cls = ctypes.create_unicode_buffer(256)
        u.GetClassNameW(h, cls, 256)
        rc = _RECT()
        u.GetClientRect(h, ctypes.byref(rc))
        cw, ch = int(rc.right - rc.left), int(rc.bottom - rc.top)
        wr = _RECT()
        u.GetWindowRect(h, ctypes.byref(wr))
        fg = int(u.GetForegroundWindow() or 0)
        root = int(u.GetAncestor(fg, 2) or fg) if fg else 0
        return WindowInfo(
            hwnd=h,
            title=buf.value,
            class_name=cls.value,
            client_w=cw,
            client_h=ch,
            window_rect=(int(wr.left), int(wr.top), int(wr.right), int(wr.bottom)),
            visible=bool(u.IsWindowVisible(h)),
            minimized=bool(u.IsIconic(h)),
            foreground=(h == fg or h == root),
        )
    except Exception:
        return None


def match_window(
    windows: Sequence[WindowInfo],
    keywords: Iterable[str] = _DEFAULT_KEYWORDS,
    *,
    hwnd: Optional[int] = None,
    prefer_foreground: bool = True,
    require_usable: bool = True,
) -> Optional[WindowInfo]:
    """在快照列表里挑目标窗口：``hwnd`` 优先，其次按关键词顺序包含匹配。

    关键词按配置顺序逐个尝试（先写 Moonlight 就先找 Moonlight），
    同关键词下优先前台窗口，其次面积更大的窗口（避免命中同名子窗）。
    """
    h = int(hwnd) if hwnd else 0
    if h:
        for w in windows:
            if int(w.hwnd) == h and (w.usable or not require_usable):
                return w
        return None
    keys = [str(k).strip().lower() for k in keywords if str(k).strip()]
    for key in keys:
        hits = [
            w
            for w in windows
            if key in (w.title or "").lower() and (w.usable or not require_usable)
        ]
        if not hits:
            continue
        if prefer_foreground:
            fg = [w for w in hits if w.foreground]
            if fg:
                return fg[0]
        hits.sort(key=lambda w: w.client_w * w.client_h, reverse=True)
        return hits[0]
    return None


def find_window(
    keywords: Iterable[str] = _DEFAULT_KEYWORDS,
    *,
    hwnd: Optional[int] = None,
    visible_only: bool = True,
    attempts: int = 3,
    interval_s: float = 0.15,
    require_usable: bool = True,
) -> Optional[WindowInfo]:
    """按关键词找窗口；可见窗口找不到时再退一步找隐藏窗口。

    Unity/Unity 类客户端会周期性短暂隐藏窗口（过场、最小化到托盘），
    枚举偶发落空，因此默认重试 ``attempts`` 次；最后再扫一次隐藏窗口，
    以便区分“进程在但窗口不可见”和“根本没有这个窗口”。
    """
    if hwnd:
        direct = describe_window(int(hwnd))
        if direct is not None and (direct.usable or not require_usable):
            return direct
    min_client = 1 if require_usable else 0
    tries = max(1, int(attempts))
    for i in range(tries):
        hit = match_window(
            list_windows(visible_only=visible_only, min_client=min_client),
            keywords,
            hwnd=hwnd,
            require_usable=require_usable,
        )
        if hit is not None:
            return hit
        if i + 1 < tries:
            time.sleep(max(0.02, float(interval_s)))
    if visible_only:
        return match_window(
            list_windows(visible_only=False, min_client=min_client),
            keywords,
            hwnd=hwnd,
            require_usable=require_usable,
        )
    return None


def is_foreground(hwnd: int) -> bool:
    """``hwnd``（或其顶层祖先）是否为当前前台窗口。"""
    if not IS_WINDOWS or not hwnd:
        return False
    u, _ = _setup_prototypes()
    if u is None:
        return False
    try:
        fg = int(u.GetForegroundWindow() or 0)
        if not fg:
            return False
        root = int(u.GetAncestor(fg, 2) or fg)  # GA_ROOT
        return root == int(hwnd) or fg == int(hwnd)
    except Exception:
        return False


def focus_window(hwnd: int, *, restore: bool = True) -> bool:
    """把窗口提到前台（仅在显式 ``focus_on_start`` 时调用）。"""
    if not IS_WINDOWS or not hwnd:
        return False
    u, _ = _setup_prototypes()
    if u is None:
        return False
    try:
        if restore:
            u.ShowWindow(int(hwnd), 9)  # SW_RESTORE
        return bool(u.SetForegroundWindow(int(hwnd)))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 缩放到目标工作网格
# ---------------------------------------------------------------------------
def _np():
    try:
        import numpy as np  # type: ignore

        return np
    except Exception:
        return None


def _cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


def scale_bgr(
    bgr: bytes, sw: int, sh: int, tw: int, th: int, mode: str = "stretch"
) -> bytes:
    """把 ``sw x sh`` 的 BGR 变成 ``tw x th``；``fit`` 留黑边，``crop`` 居中裁剪。"""
    if sw == tw and sh == th:
        return bgr
    mode = (mode or "stretch").lower()
    if mode not in SCALE_MODES:
        mode = "stretch"
    if mode == "stretch":
        return _resize_bgr(bgr, sw, sh, tw, th)

    np = _np()
    if np is None:  # 无 numpy 时退化为拉伸（保持可用性，不抛错）
        return _resize_bgr(bgr, sw, sh, tw, th)
    src = np.frombuffer(bgr, dtype=np.uint8).reshape(sh, sw, 3)

    if mode == "crop":
        # 目标宽高比 vs 源宽高比：按覆盖原则居中裁掉多余部分。
        want = tw / float(th)
        have = sw / float(sh)
        if have > want:
            cw = max(1, int(round(sh * want)))
            x0 = (sw - cw) // 2
            sub = np.ascontiguousarray(src[:, x0 : x0 + cw])
            return _resize_bgr(sub.tobytes(), cw, sh, tw, th)
        ch = max(1, int(round(sw / want)))
        y0 = (sh - ch) // 2
        sub = np.ascontiguousarray(src[y0 : y0 + ch, :])
        return _resize_bgr(sub.tobytes(), sw, ch, tw, th)

    # fit：等比缩到内框，再贴到黑底中央。
    ratio = min(tw / float(sw), th / float(sh))
    iw = max(1, min(tw, int(round(sw * ratio))))
    ih = max(1, min(th, int(round(sh * ratio))))
    inner = _resize_bgr(bgr, sw, sh, iw, ih)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    arr = np.frombuffer(inner, dtype=np.uint8).reshape(ih, iw, 3)
    y0 = (th - ih) // 2
    x0 = (tw - iw) // 2
    canvas[y0 : y0 + ih, x0 : x0 + iw] = arr
    return canvas.tobytes()


# ---------------------------------------------------------------------------
# 抓取后端
# ---------------------------------------------------------------------------
def _bgra_to_bgr(bgra: bytes, w: int, h: int) -> bytes:
    """BGRA -> BGR（numpy 快路径；无 numpy 退化为逐像素）。"""
    np = _np()
    if np is not None:
        arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)
        return np.ascontiguousarray(arr[:, :, :3]).tobytes()
    out = bytearray(w * h * 3)
    for i in range(w * h):
        s = i * 4
        d = i * 3
        out[d], out[d + 1], out[d + 2] = bgra[s], bgra[s + 1], bgra[s + 2]
    return bytes(out)


class _GdiGrabber:
    """BitBlt / PrintWindow 抓客户区（纯 Win32，无第三方依赖）。"""

    name = "gdi"

    def __init__(self, *, use_printwindow: bool = False):
        self.use_printwindow = bool(use_printwindow)
        self._user32, self._gdi32 = _setup_prototypes()

    def available(self) -> bool:
        return bool(IS_WINDOWS and self._user32 is not None)

    def grab(self, info: WindowInfo, *, client_only: bool = True) -> Optional[bytes]:
        u, g = self._user32, self._gdi32
        if u is None or g is None:
            return None
        hwnd = int(info.hwnd)
        if client_only:
            w, h = info.client_w, info.client_h
            hdc_src = u.GetDC(hwnd)
            src_x = src_y = 0
        else:
            l, t, r, b = info.window_rect
            w, h = int(r - l), int(b - t)
            hdc_src = u.GetWindowDC(hwnd)
            src_x = src_y = 0
        if w <= 0 or h <= 0 or not hdc_src:
            if hdc_src:
                u.ReleaseDC(hwnd, hdc_src)
            return None

        memdc = g.CreateCompatibleDC(hdc_src)
        bitmap = g.CreateCompatibleBitmap(hdc_src, w, h)
        old = g.SelectObject(memdc, bitmap)
        ok = False
        try:
            if self.use_printwindow:
                flags = _PW_RENDERFULLCONTENT | (_PW_CLIENTONLY if client_only else 0)
                ok = bool(u.PrintWindow(hwnd, memdc, flags))
            else:
                ok = bool(
                    g.BitBlt(
                        memdc, 0, 0, w, h, hdc_src, src_x, src_y,
                        _SRCCOPY | _CAPTUREBLT,
                    )
                )
            if not ok:
                return None
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # top-down
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = _BI_RGB
            buf = (ctypes.c_ubyte * (w * h * 4))()
            got = g.GetDIBits(memdc, bitmap, 0, h, buf, ctypes.byref(bmi), _DIB_RGB_COLORS)
            if got != h:
                return None
            return _bgra_to_bgr(bytes(buf), w, h)
        finally:
            try:
                if old:
                    g.SelectObject(memdc, old)
                g.DeleteObject(bitmap)
                g.DeleteDC(memdc)
            except Exception:
                pass
            u.ReleaseDC(hwnd, hdc_src)


class _ScreenRegionGrabber:
    """桌面复制类后端（dxcam / mss）：抓客户区在屏幕上占的矩形。

    优点：对 Moonlight 这类 GPU 直显窗口通常有效（BitBlt 常全黑）；
    缺点：窗口被遮挡时会抓到别的窗口，因此调用方应检查前台状态。
    """

    def __init__(self, kind: str):
        self.name = kind
        self._impl: Any = None
        self._last_error: Optional[str] = None

    def available(self) -> bool:
        try:
            if self.name == "dxcam":
                import dxcam  # type: ignore  # noqa: F401
            else:
                import mss  # type: ignore  # noqa: F401
            return True
        except Exception:
            return False

    def _rect(self, info: WindowInfo, client_only: bool) -> Tuple[int, int, int, int]:
        if not client_only:
            l, t, r, b = info.window_rect
            return (int(l), int(t), int(r), int(b))
        u, _ = _setup_prototypes()
        pt = _POINT(0, 0)
        if u is not None:
            u.ClientToScreen(int(info.hwnd), ctypes.byref(pt))
        l, t = int(pt.x), int(pt.y)
        return (l, t, l + int(info.client_w), t + int(info.client_h))

    def _ensure(self) -> Any:
        if self._impl is not None:
            return self._impl
        if self.name == "dxcam":
            import dxcam  # type: ignore

            self._impl = dxcam.create(output_color="BGR")
        else:
            import mss  # type: ignore

            self._impl = mss.mss()
        return self._impl

    def grab(self, info: WindowInfo, *, client_only: bool = True) -> Optional[bytes]:
        try:
            impl = self._ensure()
            l, t, r, b = self._rect(info, client_only)
            w, h = r - l, b - t
            if w <= 0 or h <= 0:
                return None
            if self.name == "dxcam":
                arr = impl.grab(region=(l, t, r, b))
                if arr is None:
                    return None
                np = _np()
                if np is None:
                    return None
                return np.ascontiguousarray(arr).tobytes()
            shot = impl.grab({"left": l, "top": t, "width": w, "height": h})
            return _bgra_to_bgr(bytes(shot.bgra), w, h)
        except Exception as exc:
            self._last_error = repr(exc)
            self._impl = None
            return None

    def close(self) -> None:
        try:
            if self._impl is not None and hasattr(self._impl, "close"):
                self._impl.close()
        except Exception:
            pass
        self._impl = None


class _WgcGrabber:
    """windows-capture（Windows.Graphics.Capture）：可抓被遮挡的 GPU 窗口。"""

    name = "wgc"

    def __init__(self) -> None:
        self._cap: Any = None
        self._holder: Dict[str, Any] = {"frame": None}
        self._hwnd: Optional[int] = None
        self._last_error: Optional[str] = None

    def available(self) -> bool:
        try:
            import windows_capture  # type: ignore  # noqa: F401
            import numpy  # type: ignore  # noqa: F401

            return IS_WINDOWS
        except Exception:
            return False

    def _start(self, info: WindowInfo) -> None:
        from windows_capture import WindowsCapture  # type: ignore

        cap = WindowsCapture(window_handle=int(info.hwnd), cursor_capture=False, draw_border=False)
        holder = self._holder

        @cap.event
        def on_frame_arrived(frame: Any, control: Any) -> None:  # pragma: no cover - 需实机
            try:
                holder["frame"] = frame.frame  # BGRA ndarray
            except Exception:
                holder["frame"] = None

        @cap.event
        def on_closed() -> None:  # pragma: no cover - 需实机
            holder["frame"] = None

        cap.start()
        self._cap = cap
        self._hwnd = int(info.hwnd)

    def grab(self, info: WindowInfo, *, client_only: bool = True) -> Optional[bytes]:
        try:
            if self._cap is None or self._hwnd != int(info.hwnd):
                self._start(info)
            frame = self._holder.get("frame")
            if frame is None:
                return None
            np = _np()
            if np is None:
                return None
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] < 3:
                return None
            bgr = np.ascontiguousarray(arr[:, :, :3])
            h, w = int(bgr.shape[0]), int(bgr.shape[1])
            if (w, h) != (int(info.client_w), int(info.client_h)):
                # 窗口尺寸变化后 WGC 仍按旧尺寸出帧，交给上层按当前尺寸缩放
                info_w, info_h = int(info.client_w), int(info.client_h)
                return _resize_bgr(bgr.tobytes(), w, h, info_w, info_h) if info_w and info_h else None
            return bgr.tobytes()
        except Exception as exc:
            self._last_error = repr(exc)
            self.close()
            return None

    def close(self) -> None:
        try:
            if self._cap is not None:
                self._cap.stop()
        except Exception:
            pass
        self._cap = None
        self._holder["frame"] = None


def available_grabbers() -> List[str]:
    """当前环境可用的抓取后端（不含 auto）。"""
    out: List[str] = []
    if _GdiGrabber().available():
        out.append("gdi")
    if _ScreenRegionGrabber("dxcam").available():
        out.append("dxcam")
    if _ScreenRegionGrabber("mss").available():
        out.append("mss")
    if _WgcGrabber().available():
        out.insert(0, "wgc")
    return out


def build_grabber(kind: str = "auto", *, use_printwindow: bool = False) -> Any:
    """按配置构造抓取后端；``auto`` 依次 wgc -> dxcam -> mss -> gdi。"""
    kind = (kind or "auto").lower()
    if kind == "wgc":
        return _WgcGrabber()
    if kind == "dxcam":
        return _ScreenRegionGrabber("dxcam")
    if kind == "mss":
        return _ScreenRegionGrabber("mss")
    if kind == "gdi":
        return _GdiGrabber(use_printwindow=use_printwindow)
    for cand in (_WgcGrabber(), _ScreenRegionGrabber("dxcam"),
                 _ScreenRegionGrabber("mss")):
        if cand.available():
            return cand
    return _GdiGrabber(use_printwindow=use_printwindow)


# ---------------------------------------------------------------------------
# 帧源
# ---------------------------------------------------------------------------
class WindowFrameSource(_FrameSource):
    """按窗口标题关键词抓客户区，并缩放到目标工作网格。

    ``grab_fn`` 注入后完全脱离 Win32（单元测试用）；``finder`` 同理。
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        title_keywords: Iterable[str] = _DEFAULT_KEYWORDS,
        hwnd: Optional[int] = None,
        scale_mode: str = "stretch",
        grabber: str = "auto",
        client_only: bool = True,
        dpi_aware: bool = True,
        focus_on_start: bool = False,
        grab_fn: Optional[Callable[[WindowInfo], Any]] = None,
        finder: Optional[Callable[..., Optional[WindowInfo]]] = None,
        rescan_interval_s: float = _RESCAN_INTERVAL_S,
    ):
        set_cv2_single_thread()
        if width <= 0 or height <= 0:
            raise ValueError("window work size must be positive")
        self.width = int(width)
        self.height = int(height)
        self.title_keywords: Tuple[str, ...] = tuple(
            str(k) for k in (title_keywords or _DEFAULT_KEYWORDS)
        )
        self.requested_hwnd = int(hwnd) if hwnd else None
        self.scale_mode = (scale_mode or "stretch").lower()
        if self.scale_mode not in SCALE_MODES:
            self.scale_mode = "stretch"
        self.client_only = bool(client_only)
        self.source = "window"
        self._rescan_interval_s = max(0.05, float(rescan_interval_s))
        if dpi_aware:
            enable_dpi_awareness()
        self._finder = finder or find_window
        self._grab_fn = grab_fn
        self._grabber_obj = None if grab_fn is not None else build_grabber(grabber)
        self.grabber_name = (
            "injected" if grab_fn is not None else str(getattr(self._grabber_obj, "name", grabber))
        )
        self._lock = threading.Lock()
        self._closed = False
        self._seq = 0
        self._info: Optional[WindowInfo] = None
        self._last_hwnd: Optional[int] = None
        self._failures = 0
        self._frames = 0
        self._last_error: Optional[str] = None
        self._last_rescan = 0.0
        self._resolve(force=True)
        if self._info is None and grab_fn is None and finder is None:
            raise WindowNotFoundError(
                "未找到标题含 "
                + str(list(self.title_keywords))
                + " 的窗口（可用 --window-title 指定关键词，或先用只读探针看候选）"
            )
        if focus_on_start and self._info is not None:
            focus_window(self._info.hwnd)

    # -- 窗口绑定 ----------------------------------------------------------
    def _resolve(self, *, force: bool = False) -> Optional[WindowInfo]:
        now = time.monotonic()
        if not force and self._info is not None:
            return self._info
        if not force and (now - self._last_rescan) < self._rescan_interval_s:
            return None
        self._last_rescan = now
        info: Optional[WindowInfo] = None
        # 已绑定过句柄就先按句柄复查：Unity 客户端会让 EnumWindows 偶发落空，
        # 但句柄本身通常仍有效，比重新枚举关键词可靠得多。
        if self.requested_hwnd:
            info = describe_window(self.requested_hwnd)
        if info is None and self._last_hwnd:
            info = describe_window(self._last_hwnd)
        if info is None:
            try:
                info = self._finder(self.title_keywords, hwnd=self.requested_hwnd)
            except Exception as exc:
                self._last_error = repr(exc)
                info = None
        if info is None or not info.usable:
            self._info = None
            if info is not None:
                self._last_hwnd = int(info.hwnd)
            return None
        self._info = info
        self._last_hwnd = int(info.hwnd)
        self._failures = 0
        return info

    @property
    def window_info(self) -> Optional[WindowInfo]:
        return self._info

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def is_target_foreground(self) -> bool:
        info = self._info
        return bool(info and is_foreground(info.hwnd))

    def refresh_window(self) -> Optional[WindowInfo]:
        """强制重新绑定窗口（网页端“重连窗口”用）。"""
        return self._resolve(force=True)

    def stats(self) -> Dict[str, Any]:
        info = self._info
        return {
            "backend": "window",
            "grabber": self.grabber_name,
            "frames": int(self._frames),
            "failures": int(self._failures),
            "last_error": self._last_error or "",
            "scale_mode": self.scale_mode,
            "target": [self.width, self.height],
            "hwnd": int(info.hwnd) if info else 0,
            "title": info.title if info else "",
            "client": list(info.client_size) if info else [0, 0],
            "foreground": bool(info.foreground) if info else False,
        }

    # -- 读帧 --------------------------------------------------------------
    def read_frame(
        self, cancel_event: Optional[threading.Event] = None
    ) -> Optional[CapturedFrame]:
        if self._closed:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        with self._lock:
            info = self._info if self._info is not None else self._resolve(force=True)
            if info is None:
                self._resolve()  # 触发限速重扫
                return None
            raw = self._grab(info)
            if raw is None:
                self._failures += 1
                if self._failures >= 3:
                    self._info = None  # 窗口可能被关掉/重建，下帧重扫
                return None
            sw, sh = (int(info.client_w), int(info.client_h)) if self.client_only else (
                int(info.window_rect[2] - info.window_rect[0]),
                int(info.window_rect[3] - info.window_rect[1]),
            )
            if isinstance(raw, tuple) and len(raw) == 3:
                sw, sh, payload = int(raw[0]), int(raw[1]), bytes(raw[2])
            else:
                payload = bytes(raw)
            if sw <= 0 or sh <= 0 or len(payload) != sw * sh * 3:
                self._last_error = (
                    f"grab returned {len(payload)} bytes for {sw}x{sh} "
                    f"(expected {sw * sh * 3})"
                )
                self._failures += 1
                return None
            try:
                bgr = scale_bgr(payload, sw, sh, self.width, self.height, self.scale_mode)
            except Exception as exc:
                self._last_error = repr(exc)
                self._failures += 1
                return None
            self._failures = 0
            self._frames += 1
            self._seq += 1
            return CapturedFrame(
                seq=self._seq,
                timestamp_ns=time.time_ns(),
                width=self.width,
                height=self.height,
                fmt_code=FMT_BGR,
                payload=bgr,
                source="window",
            )

    def _grab(self, info: WindowInfo) -> Any:
        if self._grab_fn is not None:
            return self._grab_fn(info)
        try:
            return self._grabber_obj.grab(info, client_only=self.client_only)
        except Exception as exc:
            self._last_error = repr(exc)
            return None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            try:
                if self._grabber_obj is not None:
                    self._grabber_obj.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 预检/诊断入口
# ---------------------------------------------------------------------------
def probe_window(
    keywords: Iterable[str] = _DEFAULT_KEYWORDS,
    *,
    hwnd: Optional[int] = None,
    width: int = 0,
    height: int = 0,
    grabber: str = "auto",
) -> Dict[str, Any]:
    """只读探测：窗口是否存在、客户区多大、抓取后端是否可用。

    返回 ``{"ok": bool, "detail": str, ...}``，供预检与只读探针复用；
    不做任何输入注入、不改窗口状态。
    """
    keys = tuple(str(k) for k in (keywords or _DEFAULT_KEYWORDS))
    tw, th = int(width or 0), int(height or 0)
    info = find_window(keys, hwnd=hwnd, require_usable=False)
    if info is None:
        wins = list_windows()
        hints = [f"{w.title!r} {w.client_w}x{w.client_h}" for w in wins if w.title][:6]
        hint = "；候选：" + "，".join(hints) if hints else "；当前没有可见标题窗口"
        return {
            "ok": False,
            "detail": f"未找到标题含 {list(keys)} 的窗口{hint}",
            "keywords": list(keys),
            "hwnd": 0,
        }
    avail = available_grabbers()
    chosen = build_grabber(grabber)
    name = str(getattr(chosen, "name", grabber))
    notes = [f"hwnd=0x{info.hwnd:X}", f"标题={info.title!r}",
             f"客户区 {info.client_w}x{info.client_h}"]
    if tw and th:
        notes.append(f"工作网格 {tw}x{th}")
    notes.append(f"抓取后端={name}（可用 {avail or ['无（将退化为 gdi）']}）")
    notes.append("前台=是" if info.foreground else "前台=否")
    if not info.visible:
        notes.append("窗口当前不可见（已隐藏/最小化到托盘）：恢复窗口后才能抓帧")
    elif info.minimized:
        notes.append("窗口已最小化（抓不到有效画面）")
    if name in ("dxcam", "mss") and not info.foreground:
        notes.append("该后端抓屏幕区域，窗口被遮挡时会抓到错误画面")
    ok = bool(info.visible) and not info.minimized and bool(avail or name == "gdi")
    return {
        "ok": ok,
        "detail": "，".join(notes),
        "keywords": list(keys),
        "hwnd": info.hwnd,
        "title": info.title,
        "client": [info.client_w, info.client_h],
        "foreground": bool(info.foreground),
        "minimized": bool(info.minimized),
        "visible": bool(info.visible),
        "grabber": name,
        "available": avail,
    }
