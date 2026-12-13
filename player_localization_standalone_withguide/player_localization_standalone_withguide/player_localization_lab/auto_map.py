"""Bounded, asynchronous, read-only map-title OCR for the web experiment."""
from __future__ import annotations

import copy
import multiprocessing
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from src.vision.map_title_review import stable_title_signature


def title_bounds(frame):
    """Find the compact title header, not the scrolling minimap canvas."""
    h, w = frame.shape[:2]
    sample = frame[:min(h, 180), :min(w, 600)]
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array([85, 20, 85], np.uint8), np.array([115, 155, 245], np.uint8))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(blue, 8)
    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        if (x <= 30 and y <= 45 and 120 <= bw <= 550 and 30 <= bh <= 140
                and 2.3 <= bw / bh <= 10 and area >= bw * bh * .45
                and x + bw < sample.shape[1] and y + bh < sample.shape[0]):
            candidates.append((int(area), int(x), int(y), int(bw), int(bh)))
    if candidates:
        _, x, y, bw, bh = max(candidates)
        return max(0, x-2), max(0, y-2), min(w, x+bw+2), min(h, y+bh+2)
    return 0, 0, min(w, 520), min(h, 140)


def signature(crop):
    # Binary glyph/background pattern: tiny cursor/antialiasing changes are not a map switch.
    return stable_title_signature(crop)


def changed(a, b):
    return a is None or float(np.mean(cv2.absdiff(a, b))) > 4.0


class BoundedEngine:
    """Cap title rescue work; restore OCR box coordinates after bounded resize."""
    def __init__(self, engine):
        self.engine = engine
        self.calls = 0
        self.backend_name = getattr(engine, 'backend_name', 'RapidOCR')
        self.prefers_full_layout = getattr(engine, 'prefers_full_layout', False)

    def __call__(self, image, **kwargs):
        if self.calls >= 2:
            raise RuntimeError('本轮标题 OCR 已达到两次调用上限')
        self.calls += 1
        scale = min(1., 960/image.shape[1], 300/image.shape[0])
        prepared = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        rows, timing = self.engine(prepared, **kwargs)
        if rows and scale < 1:
            rows = copy.deepcopy(rows)
            for row in rows:
                row[0] = [[float(x)/scale, float(y)/scale] for x, y in row[0]]
        return rows, timing


def _worker(connection, local_maps):
    """All model/DLL loading stays in this disposable, CPU-limited process."""
    try:
        from src.vision.ocr_process import _configure_worker, _new_ocr_engine
        _configure_worker()
        from src.vision.map_resolver import MapResolver
        # No downloader, network synchronization, or main-project writes.
        resolver = MapResolver(downloader=object(), local_maps_file=str(local_maps),
                               custom_mobs_file=str(Path(__file__).parent/'state'/'unused_mobs.json'))
        maps = resolver.load_local_maps()
        resolver.load_local_maps = lambda: maps
        resolver.map_title_bounds = lambda frame: (0, 0, frame.shape[1], frame.shape[0])
        init_at = time.perf_counter()
        engine = BoundedEngine(_new_ocr_engine('oneocr'))
        resolver.ocr = engine
        init_ms = (time.perf_counter()-init_at)*1000
        while True:
            crop = connection.recv()
            if crop is None:
                break
            engine.calls = 0
            started = time.perf_counter()
            name = resolver.extract_map_name_from_frame(crop)
            info = resolver.resolve_map_id_by_name(name) if name else None
            # Never force a 3x pass on every startup/frame. Reuse the 1x result;
            # rescue only plausible/empty titles, at most once per 30 seconds.
            if not info and engine.calls < 2 and resolver._allow_precision_fallback(name):
                name = resolver._extract_map_name_timed(crop, high_precision=True, pass_name='fallback3x')
                info = resolver.resolve_map_id_by_name(name) if name else None
            connection.send(dict(name=name or '', map_id=str(info['map_id']) if info else '',
                ocr_ms=(time.perf_counter()-started)*1000, init_ms=init_ms,
                backend=engine.backend_name, calls=engine.calls))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send(dict(error=f'{type(exc).__name__}: {exc}'))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class AutoMapReader:
    """Single-flight mailbox; title sentinel 4Hz, stable OCR 0.1Hz, backoff on failure."""
    def __init__(self, local_maps, automatic=True, clock=time.perf_counter):
        self.local_maps = Path(local_maps)
        self.automatic = automatic
        self.clock = clock
        self.process = self.connection = None
        self.lifecycle_lock = threading.RLock()
        self.sender = None
        self.transport_error = None
        self.pending = None
        self.last_signature = None
        self.last_bounds = None
        self.check_at = self.next_at = 0.
        self.candidate = ''
        self.hits = self.failures = 0
        self.once = False
        self.closed = False
        self.uncertain = False
        self.details = dict(status='等待首帧标题' if automatic else '手动地图模式', name='', map_id='', hits=0)

    def request(self):
        # A manual click never starts an overlapping model invocation.
        self.once = True
        self.next_at = 0.
        self.candidate = ''; self.hits = 0

    def _start(self):
        with self.lifecycle_lock:
            if self.closed: raise RuntimeError('OCR 已关闭')
            if self.process is not None and self.process.is_alive(): return
            self._stop()
            context = multiprocessing.get_context('spawn')
            self.connection, child = context.Pipe()
            self.process = context.Process(target=_worker, args=(child, self.local_maps),
                                           name='LabMapOCR', daemon=True)
            try:
                self.process.start()
            finally:
                child.close()

    def _stop(self):
        with self.lifecycle_lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            if self.process is not None:
                if self.process.pid is not None:
                    if self.process.is_alive(): self.process.terminate()
                    self.process.join(timeout=.5)
                self.process = None

    def _send(self, crop, token):
        # Pipe.send may block while the model boots. Never run it in localization.
        try:
            self._start()
            connection = self.connection
            if self.closed or connection is None: return
            connection.send(crop)
        except Exception as exc:
            if self.pending is token:
                self.transport_error = f'{type(exc).__name__}: {exc}'

    def close(self):
        self.closed = True
        self._stop()

    def _failure(self, message, now):
        self.candidate = ''; self.hits = 0
        self.failures += 1
        self.next_at = now + min(30., 2.**min(self.failures, 5))
        self.details.update(status=message, hits=0, retry_s=self.next_at-now)

    def accept(self, result, now):
        """Require two independent frames; a failed observation breaks continuity."""
        self.details.update(result)
        if result.get('error'):
            self._failure('OCR 异常：'+result['error'], now)
            return None
        map_id = result.get('map_id', '')
        if not map_id:
            self._failure('名称未匹配或存在歧义；保留手动地图入口', now)
            return None
        self.hits = min(2, self.hits+1) if map_id == self.candidate else 1
        self.candidate = map_id
        self.failures = 0
        self.details.update(hits=self.hits, retry_s=0)
        if self.hits < 2:
            self.next_at = now+.75
            self.details['status'] = '正在第二帧确认地图'
            return None
        self.once = False
        self.uncertain = False
        self.next_at = now+10.
        self.details['status'] = '地图已确认'
        return map_id

    def observe(self, frame, frame_at):
        if self.closed or (not self.automatic and not self.once):
            return None
        now = self.clock()
        if now-self.check_at >= .25 or self.last_signature is None:
            self.check_at = now
            bounds = title_bounds(frame)
            x, y, right, bottom = bounds
            current = signature(frame[y:bottom, x:right])
            if changed(self.last_signature, current):
                if self.last_signature is not None:
                    self.uncertain = True
                    self.details['status'] = '标题变化，等待重新确认'
                self.candidate = ''; self.hits = 0
                # Keep failure backoff even if unrelated/animated text changes.
                if not self.failures: self.next_at = min(self.next_at, now+.5)
                self.last_signature = current
            # Moving a crop edge alone is not a map transition. OCR may use
            # the newly measured geometry without invalidating world/camera.
            self.last_bounds = bounds
        if self.pending:
            submitted, sent_at, old_signature = self.pending
            if self.transport_error:
                error, self.transport_error = self.transport_error, None
                self._stop(); self.pending = None
                self._failure('OCR 通信失败：'+error, now)
                return None
            if now-sent_at > 22.:
                self._stop(); self.pending = None
                self._failure('OCR 超时；已终止子进程，限频重试', now)
                return None
            try:
                if self.connection is not None and self.connection.poll():
                    result = self.connection.recv()
                    self.pending = None
                    if changed(old_signature, self.last_signature):
                        self.next_at = now+.5
                        return None
                    result.update(wall_ms=(now-sent_at)*1000, frame_at=submitted)
                    return self.accept(result, now)
            except (EOFError, OSError):
                self._stop(); self.pending = None
                self._failure('OCR 子进程退出，限频重试', now)
            return None
        if now < self.next_at:
            return None
        try:
            x, y, right, bottom = self.last_bounds
            self.pending = (frame_at, now, self.last_signature.copy())
            self.transport_error = None
            self.sender = threading.Thread(target=self._send,
                args=(np.ascontiguousarray(frame[y:bottom, x:right]), self.pending), name='LabOCRMailbox', daemon=True)
            self.sender.start()
            self.details.update(status='正在识别小地图标题', roi=list(self.last_bounds))
        except (OSError, RuntimeError) as exc:
            self._stop()
            self._failure('OCR 启动失败：'+str(exc), now)
        return None
