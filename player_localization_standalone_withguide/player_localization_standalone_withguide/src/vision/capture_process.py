"""Bounded, latest-frame-only IPC for an isolated Windows GPU capture worker."""

import ctypes
from ctypes import wintypes
import mmap
from pathlib import Path
import struct
import subprocess
import sys
import time
import uuid

import numpy as np


HEADER_SIZE = 256
READY, CLOSED, ERROR, OVERFLOW = 1, 2, 3, 4
META = struct.Struct("<Qdd")  # sequence, completion timestamp, worker cost ms
kernel32 = ctypes.windll.kernel32
kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
kernel32.CreateMutexW.restype = wintypes.HANDLE
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel32.WaitForSingleObject.restype = wintypes.DWORD
kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


class FrameMailbox:
    """One BGR frame, no queues; a named mutex prevents torn pixels/metadata."""
    def __init__(self, name, capacity, *, create=False, hz=60):
        self.capacity = int(capacity)
        self.name = name
        self.memory = mmap.mmap(-1, HEADER_SIZE + self.capacity, tagname=name)
        self.mutex = kernel32.CreateMutexW(None, False, "Local\\" + name + "_lock")
        if not self.mutex:
            self.memory.close()
            raise ctypes.WinError()
        self.last_seq = 0
        if create:
            self.memory[:HEADER_SIZE] = bytes(HEADER_SIZE)
            self.set_hz(hz)

    def acquire(self, timeout_ms=0):
        return kernel32.WaitForSingleObject(self.mutex, timeout_ms) in (0, 0x80)

    def release(self):
        kernel32.ReleaseMutex(self.mutex)

    @property
    def hz(self):
        return max(1, struct.unpack_from("<I", self.memory, 12)[0])

    def set_hz(self, hz):
        struct.pack_into("<I", self.memory, 12, max(1, int(hz)))

    @property
    def stopping(self):
        return bool(struct.unpack_from("<I", self.memory, 16)[0])

    def request_stop(self):
        struct.pack_into("<I", self.memory, 16, 1)

    def status(self):
        return struct.unpack_from("<I", self.memory, 0)[0]

    def set_status(self, status, message=""):
        encoded = str(message).encode("utf-8", errors="replace")[:207]
        self.memory[48:256] = encoded.ljust(208, b"\0")
        struct.pack_into("<I", self.memory, 0, status)

    def error(self):
        return self.memory[48:256].split(b"\0", 1)[0].decode("utf-8", errors="replace")

    def publish_bgra(self, bgra):
        import cv2
        height, width = bgra.shape[:2]
        if width * height * 3 > self.capacity:
            self.set_status(OVERFLOW, f"window resized beyond mailbox: {width}x{height}")
            return False
        if not self.acquire():
            return False  # The consumer is copying; skip instead of queueing.
        started = time.perf_counter()
        try:
            destination = np.ndarray((height, width, 3), dtype=np.uint8,
                                     buffer=self.memory, offset=HEADER_SIZE)
            cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR, dst=destination)
            completed = time.perf_counter()
            seq = META.unpack_from(self.memory, 20)[0] + 1
            struct.pack_into("<II", self.memory, 4, width, height)
            META.pack_into(self.memory, 20, seq, completed, (completed - started) * 1000)
            struct.pack_into("<I", self.memory, 0, READY)
            return True
        finally:
            self.release()

    def read(self):
        if not self.acquire():
            return None
        try:
            if self.status() != READY:
                return None
            seq, completed, worker_ms = META.unpack_from(self.memory, 20)
            if seq <= self.last_seq:
                return None
            width, height = struct.unpack_from("<II", self.memory, 4)
            if min(width, height) <= 0 or width * height * 3 > self.capacity:
                return None
            # Independent storage is essential: consumers retain old frame references.
            frame = np.ndarray((height, width, 3), dtype=np.uint8,
                               buffer=self.memory, offset=HEADER_SIZE).copy()
            self.last_seq = seq
            return frame, seq, completed, worker_ms
        finally:
            self.release()

    def close(self):
        if self.mutex:
            kernel32.CloseHandle(self.mutex)
            self.mutex = None
        self.memory.close()


class IsolatedWindowCapture:
    """Native capture cannot block the GUI's GIL or crash its process."""
    def __init__(self, hwnd, width, height, hz=60):
        name = "vision_capture_" + uuid.uuid4().hex
        capacity = max(int(width) * int(height) * 3, 1920 * 1080 * 3)
        self.mailbox = FrameMailbox(name, capacity, create=True, hz=hz)
        self.process = None
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-B", "-m", "src.vision.capture_worker",
                 str(int(hwnd)), name, str(capacity)],
                cwd=str(Path(__file__).resolve().parents[2]),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except BaseException:
            self.mailbox.close()
            raise

    def read(self):
        status = self.mailbox.status()
        if status in (CLOSED, ERROR, OVERFLOW):
            raise RuntimeError(self.mailbox.error() or f"GPU worker status={status}")
        result = self.mailbox.read()
        if result is None and self.process.poll() is not None:
            raise RuntimeError(f"GPU worker exited ({self.process.returncode})")
        return result

    def set_hz(self, hz):
        self.mailbox.set_hz(hz)

    def close(self):
        self.mailbox.request_stop()
        if self.process is not None:
            try:
                self.process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=0.3)
        self.mailbox.close()
