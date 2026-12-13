"""Bounded, lossless, frame-synchronous recording for the read-only lab."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import shutil
import threading
import time

import cv2
import numpy as np


def json_default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=json_default,separators=(',',':'))


def wall_time():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


class RecordingSession:
    def __init__(self, root, metadata, max_bytes, mode='light'):
        if mode not in ('light','full'): raise ValueError('录制模式无效')
        self.mode=mode
        self.image_hz=5 if mode=='light' else None
        self.last_image_ns=None
        self.last_image_generation=None
        self.path = root / ('localization_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / 'raw').mkdir()
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        self.done = threading.Event()
        self.max_bytes = max_bytes
        self.bytes_pending = 0
        self.inflight = 0
        self.accepting = True
        self.frames = 0
        self.images = 0
        self.image_bytes = 0
        self.backpressure_samples = 0
        self.attempted = 0
        self.error = ''
        self.failures = []
        self.started = wall_time()
        self.started_ns = time.perf_counter_ns()
        self.stopped = None
        self.reason = ''
        self.metadata = copy.deepcopy(metadata)
        sources = self.metadata.pop('_artifact_sources', {})
        artifacts = {}
        for name, source in sources.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts: raise ValueError('无效的录制素材路径')
            data = Path(source).read_bytes()
            target = self.path / 'snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            artifacts[name] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        self.manifest = dict(schema_version=2, started_utc=self.started,
            monotonic_origin_ns=self.started_ns, metadata=self.metadata,
            recording_mode=mode,image_hz=self.image_hz,
            image_format=('lossless PNG compression=1 strategy=RLE, unscaled original uint8 BGR capture, no overlays'
                if mode=='light' else 'uncompressed lossless BMP, unscaled original uint8 BGR capture, no overlays'),
            scope=('Every processed frame has synchronized output. Light mode samples original images at up to 5 Hz '
                'and may postpone image samples under queue pressure; image=null records are data-only, never reuse another frame image.'),
            omitted_rolling_statistics=['timings_summary','timings_groups'] if mode=='light' else [],
            clock='capture_monotonic_ns is the capture timestamp; all *_ns times use perf_counter_ns; UTC at receive is also recorded.',
            frames_file='frames.jsonl', events_file='events.jsonl', artifacts=artifacts)
        (self.path / 'manifest.json').write_text(dump(self.manifest), encoding='utf-8')
        self.thread = threading.Thread(target=self._write, name='PlayerLabRecording', daemon=True)
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return dict(active=self.accepting, draining=not self.accepting and not self.done.is_set(),
                path=str(self.path), frames=self.frames, attempted=self.attempted,
                images=self.images,image_bytes=self.image_bytes,mode=self.mode,image_hz=self.image_hz,
                backpressure_samples=self.backpressure_samples,
                pending_bytes=self.bytes_pending, error=self.error, reason=self.reason,
                started_utc=self.started, stopped_utc=self.stopped,
                elapsed_s=(time.perf_counter_ns()-self.started_ns)/1e9 if self.stopped is None else self.duration_s)

    def _fail_locked(self, message, details=None):
        self.accepting = False
        self.error = self.error or message
        self.reason = 'error'
        self.failures.append(dict(at_utc=wall_time(), error=message, details=details))

    def begin(self, raw, identity):
        started_ns = time.perf_counter_ns()
        with self.lock:
            if not self.accepting: return None
            self.attempted += 1
            frame_id = self.attempted
            stamp=identity.get('capture_monotonic_ns',started_ns)
            generation=identity.get('generation')
            sampled=(self.mode=='full' or self.last_image_ns is None or generation!=self.last_image_generation
                or stamp-self.last_image_ns>=round(1e9/self.image_hz))
            sample_reason='full' if self.mode=='full' else 'interval'
            if self.mode=='light' and sampled and self.bytes_pending>self.max_bytes*.5:
                sampled=False;sample_reason='queue_pressure';self.backpressure_samples+=1
            # Metadata is retained on every frame, even without an image copy.
            size=(raw.nbytes if sampled else 0)+(16384 if self.mode=='light' else 0)
            if self.bytes_pending + size > self.max_bytes:
                self._fail_locked('录制写盘跟不上：缓冲区已满，已停止；未保存帧已标记', identity)
                return None
            self.bytes_pending += size
            self.inflight += 1
            if sampled:
                self.last_image_ns=stamp;self.last_image_generation=generation
        try:
            owned = raw.copy() if sampled else None
        except Exception as exc:
            with self.lock:
                self.bytes_pending -= size
                self.inflight -= 1
                self._fail_locked(str(exc), identity)
            return None
        return dict(session=self, raw=owned, size=size, frame_id=frame_id,
                    shape=list(raw.shape),dtype=str(raw.dtype),image_sampled=sampled,sample_reason=sample_reason,
                    identity=copy.deepcopy(identity), copy_ms=(time.perf_counter_ns()-started_ns)/1e6)

    def finish(self, ticket, payload=None, error=None):
        # Deep-copy before handoff: published state/its timing maps can mutate.
        try:
            if self.mode=='light' and isinstance(payload,dict):
                payload=dict(payload)
                packet=payload.get('packet')
                if isinstance(packet,dict):
                    payload['packet']={k:v for k,v in packet.items() if k not in ('timings_summary','timings_groups')}
            item = dict(ticket=ticket, payload=copy.deepcopy(payload), error=error)
        except Exception as exc:
            item = dict(ticket=ticket, payload=None, error=str(exc))
        with self.lock:
            self.queue.put_nowait(item)
            self.inflight -= 1

    def event(self, kind, data):
        with self.lock:
            if self.accepting:
                self.queue.put_nowait(dict(event=dict(kind=kind, at_utc=wall_time(),
                    monotonic_ns=time.perf_counter_ns(), data=copy.deepcopy(data))))

    def stop(self, reason='manual'):
        with self.lock:
            self.accepting = False
            if not self.reason: self.reason = reason

    def _write(self):
        previous_capture = None
        previous_generation = None
        try:
            with (self.path / 'frames.jsonl').open('w', encoding='utf-8', buffering=65536) as records, \
                 (self.path / 'events.jsonl').open('w', encoding='utf-8', buffering=65536) as events:
                while True:
                    try: item = self.queue.get(timeout=.05)
                    except queue.Empty:
                        with self.lock:
                            if not self.accepting and not self.inflight and self.queue.empty(): break
                        continue
                    if 'event' in item:
                        events.write(dump(item['event'])+'\n')
                        continue
                    ticket = item['ticket']
                    try:
                        if item['error']: raise RuntimeError(item['error'])
                        if self.frames % 30 == 0 and shutil.disk_usage(self.path).free < 256*1024**2:
                            raise OSError('磁盘剩余空间不足 256 MiB，停止录制')
                        write_started = time.perf_counter_ns()
                        raw = ticket['raw']
                        filename=image_hash=None
                        image_bytes=0
                        if raw is not None:
                            if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3:
                                raise ValueError('录制原图必须是 uint8 三通道 BGR，禁止隐式转换像素')
                            suffix='.png' if self.mode=='light' else '.bmp'
                            filename=f"raw/{ticket['frame_id']:08d}{suffix}"
                            params=([cv2.IMWRITE_PNG_COMPRESSION,1,cv2.IMWRITE_PNG_STRATEGY,cv2.IMWRITE_PNG_STRATEGY_RLE]
                                if self.mode=='light' else [])
                            ok, encoded = cv2.imencode(suffix, raw, params)
                            if not ok: raise OSError(suffix.upper()+' 编码失败')
                            (self.path / filename).write_bytes(encoded.tobytes())
                            image_hash=hashlib.sha256(encoded).hexdigest()
                            image_bytes=encoded.nbytes
                        identity = ticket['identity']
                        current = identity.get('capture_seq')
                        generation = identity.get('generation')
                        gap = max(0,current-previous_capture-1) if generation==previous_generation and isinstance(current,int) and previous_capture is not None and current>previous_capture else 0
                        record = dict(frame_id=ticket['frame_id'], image=filename,
                            image_sha256=image_hash,shape=ticket['shape'],dtype=ticket['dtype'],
                            image_sampled=ticket['image_sampled'],image_sample_reason=ticket['sample_reason'],
                            color_order='BGR', identity=identity,
                            capture_seq_gap=gap, output=item['payload'],
                            recording_copy_ms=ticket['copy_ms'],
                            writer_ms=(time.perf_counter_ns()-write_started)/1e6)
                        records.write(dump(record)+'\n')
                        previous_capture = current
                        previous_generation = generation
                        with self.lock:
                            self.frames += 1
                            self.images += int(filename is not None)
                            self.image_bytes += image_bytes
                    except Exception as exc:
                        with self.lock: self._fail_locked(str(exc), ticket['identity'])
                        events.write(dump(dict(kind='frame_error', frame_id=ticket['frame_id'],
                            identity=ticket['identity'], error=str(exc)))+'\n')
                    finally:
                        with self.lock: self.bytes_pending -= ticket['size']
        except Exception as exc:
            with self.lock: self._fail_locked(str(exc))
        finally:
            with self.lock:
                self.accepting = False
                self.stopped = wall_time()
                self.duration_s = (time.perf_counter_ns()-self.started_ns)/1e9
                summary = dict(self.manifest, stopped_utc=self.stopped, duration_s=self.duration_s,
                    frames=self.frames, attempted=self.attempted, reason=self.reason,
                    images=self.images,image_bytes=self.image_bytes,backpressure_samples=self.backpressure_samples,
                    complete=not self.error, error=self.error, failures=copy.deepcopy(self.failures))
            try: (self.path / 'manifest.json').write_text(dump(summary), encoding='utf-8')
            except OSError as exc:
                with self.lock: self.error = self.error or str(exc)
            self.done.set()


class FrameRecorder:
    def __init__(self, root, max_bytes=128*1024**2, mode='light'):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.mode=mode
        self.lock = threading.Lock()
        self.session = None

    def snapshot(self):
        with self.lock: session = self.session
        return session.snapshot() if session else dict(active=False, draining=False, path='', frames=0, error='')

    def toggle(self, metadata):
        with self.lock:
            if self.session and not self.session.done.is_set():
                if not self.session.accepting: raise ValueError('正在保存录制尾帧，请稍候')
                self.session.stop()
            else:
                self.root.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(self.root).free < 1024**3: raise ValueError('录制至少需要 1 GiB 可用磁盘空间')
                self.session = RecordingSession(self.root, metadata, self.max_bytes,metadata.get('recording_mode',self.mode))
            return self.session.snapshot()

    def begin(self, raw, identity):
        with self.lock: session = self.session
        return session.begin(raw, identity) if session else None

    def event(self, kind, data):
        with self.lock: session = self.session
        if session: session.event(kind, data)

    def close(self):
        with self.lock: session = self.session
        if session:
            session.stop('shutdown')
            session.thread.join()  # safe shutdown drains every reserved frame
