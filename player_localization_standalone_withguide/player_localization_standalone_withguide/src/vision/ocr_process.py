"""Run map-title OCR outside the latency-sensitive vision process."""

from __future__ import annotations

import multiprocessing
import atexit
import os
import threading
from multiprocessing.connection import Connection
from typing import Any, Callable


def _configure_worker() -> tuple[int, str]:
    """Give OCR limited CPU capacity without changing the main process."""
    threads = 1
    details = []
    # These limits belong only to the disposable OCR process.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    try:
        import psutil

        process = psutil.Process()
        if os.name == "nt":
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            details.append("below-normal")
        else:
            os.nice(10)
            details.append("nice+10")
        allowed = process.cpu_affinity()
        selected = allowed[-1:]
        if selected:
            process.cpu_affinity(selected)
            details.append(f"cpu={selected}")
    except Exception as exc:
        # Priority/affinity are optimizations; OCR must still work if the OS
        # refuses them (for example, inside a restricted process group).
        details.append(f"limits-unavailable:{type(exc).__name__}")
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    return threads, ",".join(details)


def _new_rapidocr_engine():
    """Keep tiny title images tiny; default RapidOCR upscales short sides to 736."""
    from rapidocr_onnxruntime import RapidOCR
    from rapidocr_onnxruntime.ch_ppocr_det.utils import DetPreProcess

    engine = RapidOCR(
        intra_op_num_threads=1, inter_op_num_threads=1,
        det_limit_type='max', det_limit_side_len=960,
    )
    detector = engine.text_det
    # Installed RapidOCR dynamically chooses 960/1500/2000 in max mode, ignoring
    # the configured cap for large crops. Override this instance only, not the
    # library or any status/potion OCR engine in the main process.
    detector.get_preprocess = lambda _max_wh: DetPreProcess(
        960, 'max', detector.mean, detector.std,
    )
    return engine


def _new_ocr_engine(backend=None):
    backend = (backend or os.environ.get('LOCAL_OCR_BACKEND','oneocr')).lower()
    if backend not in ('oneocr','rapidocr'):
        raise ValueError(f'Unsupported OCR backend: {backend}')
    if backend == 'oneocr':
        try:
            from src.vision.oneocr_backend import OneOCRAdapter
            return OneOCRAdapter()
        except (FileNotFoundError,ImportError) as exc:
            print(f'[OCR] OneOCR 不可用，回退 RapidOCR: {exc}',flush=True)
    return _new_rapidocr_engine()


def _worker_main(connection: Connection, backend=None) -> None:
    try:
        threads, limits = _configure_worker()
        engine = _new_ocr_engine(backend)
        engine_name = getattr(engine,'backend_name','RapidOCR')
        limits += f",threads={threads},engine={engine_name}"
        if engine_name == 'RapidOCR':limits += ',det-max=960'
        connection.send(("ready", limits))
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None:
                break
            operation, image, kwargs = request
            if operation != "ocr":
                connection.send(("error", "unknown OCR operation"))
                continue
            try:
                connection.send(("ok", engine(image,**kwargs)))
            except Exception as exc:
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    except Exception as exc:
        try:
            connection.send(("fatal", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class IsolatedMapOCR:
    """A callable RapidOCR-compatible proxy with a local fail-safe."""

    def __init__(self, status_callback: Callable[[str], None] | None = None,
                 *, backend=None, label="地图OCR") -> None:
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._status_callback = status_callback
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None
        self._fallback: Any = None
        self._closed = False
        self._backend = backend
        self._label = label
        self.backend_name = 'pending'

    def _notify(self, message: str) -> None:
        if self._status_callback is not None:
            try:
                self._status_callback(message)
                return
            except Exception:
                pass
        print(message)

    @property
    def prefers_full_layout(self):
        return (self.backend_name == 'OneOCR' or
                (self.backend_name == 'pending' and
                 (self._backend or os.environ.get('LOCAL_OCR_BACKEND','oneocr')).lower() == 'oneocr'))

    def _start_worker(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        parent, child = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main, args=(child,self._backend), name=self._label, daemon=True,
        )
        try:
            process.start()
        except Exception:
            parent.close()
            raise
        finally:
            child.close()
        self._process = process
        self._connection = parent
        if not parent.poll(12.0):
            raise TimeoutError("OCR worker initialization exceeded 12 seconds")
        state, details = parent.recv()
        if state != "ready":
            raise RuntimeError(f"OCR worker initialization failed: {details}")
        self.backend_name = 'OneOCR' if 'engine=OneOCR' in details else 'RapidOCR'
        self._notify(f"[{self._label}] 独立进程已启动 pid={process.pid}，{details}")

    def _stop_worker(self) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass
        if process is not None:
            try:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=0.5)
            except (OSError, ValueError):
                pass

    def __call__(self, image: Any, **kwargs) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("OCR worker has been closed")
            if self._fallback is not None:
                return self._fallback(image,**kwargs)
            try:
                self._start_worker()
                assert self._connection is not None
                self._connection.send(("ocr", image, kwargs))
                if not self._connection.poll(8.0):
                    raise TimeoutError("OCR inference exceeded 8 seconds")
                state, result = self._connection.recv()
                if state != "ok":
                    raise RuntimeError(f"OCR worker failed: {result}")
                return result
            except Exception as exc:
                self._stop_worker()
                if self._closed:
                    raise RuntimeError("OCR worker has been closed") from exc
                self._notify(f"[{self._label}] 独立进程不可用，回退本地 OCR：{exc}")
                # Never load OneOCR's private DLL/ORT into the host process,
                # even after a timeout/native crash. Fail over once, not on
                # every frame, and keep kwargs/recognition-only semantics.
                self._fallback = _new_rapidocr_engine()
                self.backend_name = 'RapidOCR (fallback)'
                return self._fallback(image,**kwargs)

    def close(self) -> None:
        self._closed = True
        self._stop_worker()


_shared_ocr = None
_shared_lock = threading.Lock()


def get_shared_ocr():
    """HUD/death/potion readers share one model, separate from title OCR."""
    global _shared_ocr
    with _shared_lock:
        if _shared_ocr is None or _shared_ocr._closed:
            _shared_ocr = IsolatedMapOCR(label='状态OCR')
        return _shared_ocr


def close_shared_ocr():
    global _shared_ocr
    with _shared_lock:
        engine,_shared_ocr = _shared_ocr,None
    if engine is not None:engine.close()


atexit.register(close_shared_ocr)
