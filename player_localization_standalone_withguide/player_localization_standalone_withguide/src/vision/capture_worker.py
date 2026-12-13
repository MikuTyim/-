"""Hidden GPU capture helper. Never import the GUI or send keyboard/mouse input."""

import ctypes
from ctypes import wintypes
import sys
import time

import cv2

from src.core.window import WindowManager  # establishes per-monitor DPI awareness
from src.vision.capture_process import CLOSED, ERROR, FrameMailbox, OVERFLOW


def crop_client(bgra, client_width, client_height, offset_x=0, offset_y=0):
    """Preserve physical client coordinates without scaling or title-bar offsets."""
    height, width = bgra.shape[:2]
    if (width, height) == (client_width, client_height):
        return bgra
    if min(client_width, client_height) <= 0 or width < client_width or height < client_height:
        raise ValueError("GPU frame smaller than current client geometry")
    if offset_x < 0 or offset_y < 0 or offset_x + client_width > width or offset_y + client_height > height:
        raise ValueError("GPU/client border geometry does not agree")
    return bgra[offset_y:offset_y + client_height, offset_x:offset_x + client_width]


def main():
    from windows_capture import WindowsCapture

    hwnd, name, capacity = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    mailbox = FrameMailbox(name, capacity)
    # Local to this process: avoid OpenCV's 16-thread overhead and don't change
    # the monster/OCR thread settings in the parent process.
    cv2.setNumThreads(2)
    user32 = ctypes.windll.user32
    dwmapi = ctypes.windll.dwmapi
    rate = mailbox.hz
    next_publish = time.perf_counter()
    capture = None
    try:
        # HWND is exact even for duplicate or changing titles. Leave the border
        # setting at the OS default (disabling it is unsupported on older Windows).
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False)

        @capture.event
        def on_frame_arrived(frame, control):
            nonlocal rate, next_publish
            if mailbox.stopping:
                control.stop()
                return
            now = time.perf_counter()
            new_rate = mailbox.hz
            if new_rate != rate:
                rate, next_publish = new_rate, now
            if now < next_publish:
                return
            try:
                client, outer = wintypes.RECT(), wintypes.RECT()
                point = wintypes.POINT()
                if not user32.GetClientRect(hwnd, ctypes.byref(client)) or not user32.ClientToScreen(hwnd, ctypes.byref(point)):
                    raise RuntimeError("client geometry unavailable")
                if not user32.GetWindowRect(hwnd, ctypes.byref(outer)):
                    raise RuntimeError("window geometry unavailable")
                # WGC often omits invisible resize borders. Use DWM bounds only
                # when they match this actual frame, otherwise use GetWindowRect.
                extended = wintypes.RECT()
                if dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(extended), ctypes.sizeof(extended)) == 0:
                    if (extended.right - extended.left, extended.bottom - extended.top) == (frame.width, frame.height):
                        outer = extended
                bgra = crop_client(frame.frame_buffer, client.right, client.bottom,
                                   point.x - outer.left, point.y - outer.top)
                if mailbox.publish_bgra(bgra):
                    next_publish = max(next_publish + 1.0 / rate, now)
                elif mailbox.status() == OVERFLOW:
                    control.stop()
            except Exception as exc:
                mailbox.set_status(ERROR, f"{type(exc).__name__}: {exc}")
                control.stop()

        @capture.event
        def on_closed():
            if mailbox.status() not in (ERROR, OVERFLOW):
                mailbox.set_status(CLOSED, "capture target closed")

        capture.start()
    except Exception as exc:
        mailbox.set_status(ERROR, f"{type(exc).__name__}: {exc}")
    finally:
        # start() owns the native event loop entirely in this disposable helper.
        # Closing/stopping native capture can never crash the GUI process.
        capture = None
        mailbox.close()


if __name__ == "__main__":
    main()
