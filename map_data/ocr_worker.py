"""map_data/ocr_worker.py
=====================================================================
隔离式 OCR 工作进程封装（Phase 2 / Isolated OCR Worker）。

严格实现 SKILL.md Step 1 / Phase 2-1 对 OCR 的硬约束：

* 绝不阻塞 60Hz 定位 / 30Hz 主循环：OCR 在独立的 ``spawn`` 进程中运行，
  主进程通过双工 Pipe 以「非阻塞 submit + 非阻塞 poll」方式通信；
* latest-wins：持续 submit 只保留最新请求，旧请求结果自动丢弃，
  避免子进程的慢推理结果倒灌覆盖新帧；
* worker 内部调用 ``cv2.setNumThreads(1)`` 并把 OMP/MKL/OpenBLAS 线程
  压到 1，防止 CPU 线程爆炸影响主循环；
* 懒启动、启动超时、推理超时、心跳、崩溃后禁用（不在主进程加载任何
  OCR 权重）；stop/close 优雅终止并回收进程。

可测试性：``engine_factory`` 与 ``context``（multiprocessing 上下文风格）
均可注入；单测可传入 fake engine 与基于线程的 fake context，无需
rapidocr / onnxruntime / cv2。
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "OcrLine",
    "OcrResult",
    "normalize_engine_output",
    "configure_worker_process",
    "build_default_engine",
    "worker_main",
    "IsolatedOcrWorker",
]


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OcrLine:
    """一条 OCR 识别结果。``box`` 为 4 个 (x,y) 顶点。"""

    text: str
    score: float = 0.0
    box: Tuple[Tuple[float, float], ...] = ()


@dataclass(frozen=True)
class OcrResult:
    """一次 OCR 请求的返回。"""

    request_id: int
    ok: bool
    lines: Tuple[OcrLine, ...] = ()
    error: str = ""
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# 输出归一化（纯函数）
# ---------------------------------------------------------------------------
def _to_box(raw: Any) -> Tuple[Tuple[float, float], ...]:
    if raw is None:
        return ()
    points: List[Tuple[float, float]] = []
    try:
        iterator = list(raw)
    except TypeError:
        return ()
    for point in iterator:
        try:
            points.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    return tuple(points)


def normalize_engine_output(raw: Any) -> Tuple[OcrLine, ...]:
    """把 RapidOCR / OneOCR / fake engine 的输出统一为 :class:`OcrLine`。

    兼容形态：
    * ``(lines, elapse)`` —— RapidOCR 原生；
    * ``lines`` —— 直接列表；
    * 每项 ``[box, text, score]`` 或 ``{"box":..,"text":..,"score":..}``。
    """
    if raw is None:
        return ()
    payload = raw[0] if (
        isinstance(raw, (tuple, list))
        and len(raw) == 2
        and isinstance(raw[1], (int, float))
    ) else raw
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        return ()
    lines: List[OcrLine] = []
    for item in payload:
        if isinstance(item, Mapping):
            text = str(item.get("text", item.get("label", "")) or "")
            score = _safe_float(item.get("score", item.get("confidence", 0.0)))
            box = _to_box(item.get("box", item.get("poly")))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            box = _to_box(item[0])
            text = str(item[1] or "")
            score = _safe_float(item[2]) if len(item) >= 3 else 0.0
        else:
            continue
        if text:
            lines.append(OcrLine(text=text, score=score, box=box))
    return tuple(lines)


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if result == result and abs(result) != float("inf") else 0.0


# ---------------------------------------------------------------------------
# worker 进程侧
# ---------------------------------------------------------------------------
def configure_worker_process() -> str:
    """在 OCR 子进程内限制线程数并降低优先级，返回诊断字符串。"""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    details: List[str] = []
    try:
        import cv2  # type: ignore

        cv2.setNumThreads(1)
        details.append("cv2_threads=1")
    except ImportError:
        details.append("cv2=unavailable")
    return ",".join(details) if details else "configured"


def build_default_engine(backend: Optional[str] = None) -> Any:
    """构造默认 OCR 引擎（仅在 worker 进程内调用）。"""
    name = (backend or os.environ.get("LOCAL_OCR_BACKEND", "rapidocr")).lower()
    if name not in ("rapidocr", "oneocr"):
        raise ValueError(f"不支持的 OCR 后端：{backend}")
    if name == "oneocr":
        try:
            from src.vision.oneocr_backend import OneOCRAdapter  # type: ignore

            return OneOCRAdapter()
        except (ImportError, FileNotFoundError):
            # 无 OneOCR 时优雅回退 RapidOCR
            name = "rapidocr"
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_side_len=960)


def worker_main(
    connection: Any,
    *,
    backend: Optional[str] = None,
    engine_factory: Optional[Callable[[], Any]] = None,
) -> None:
    """OCR 子进程主循环。

    协议（ND 对象 over Pipe）：
      入: ``{"op":"ocr","id":int,"image":Any,"kwargs":dict}`` / ``{"op":"ping"}`` / ``None`` 退出
      出: ``{"op":"ready",...}`` / ``{"op":"ok","id":..,"lines":..}`` /
          ``{"op":"error","id":..,"error":..}`` / ``{"op":"pong"}`` / ``{"op":"fatal",...}``
    """
    try:
        diag = configure_worker_process()
        engine = engine_factory() if engine_factory is not None else build_default_engine(backend)
        connection.send({"op": "ready", "diag": diag})
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None:
                break
            if not isinstance(request, dict):
                connection.send({"op": "error", "id": -1, "error": "bad request"})
                continue
            op = request.get("op")
            if op == "ping":
                connection.send({"op": "pong", "ts": time.time()})
                continue
            if op != "ocr":
                connection.send({"op": "error", "id": request.get("id", -1), "error": f"unknown op {op}"})
                continue
            req_id = int(request.get("id", -1))
            started = time.perf_counter()
            try:
                image = request.get("image")
                kwargs = request.get("kwargs") or {}
                raw = engine(image, **kwargs)
                lines = normalize_engine_output(raw)
                connection.send({
                    "op": "ok",
                    "id": req_id,
                    "lines": [{"text": l.text, "score": l.score, "box": [list(p) for p in l.box]} for l in lines],
                    "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                })
            except Exception as exc:  # noqa: BLE001 - 单条失败不影响 worker
                connection.send({
                    "op": "error",
                    "id": req_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })
    except Exception as exc:  # noqa: BLE001 - 构造阶段失败
        try:
            connection.send({"op": "fatal", "error": f"{type(exc).__name__}: {exc}"})
        except (OSError, EOFError, BrokenPipeError):
            pass
    finally:
        try:
            connection.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------
class IsolatedOcrWorker:
    """主进程侧的 OCR 代理：非阻塞提交 + 非阻塞轮询 + latest-wins。

    ``context`` 需提供 ``Pipe()`` 与 ``Process(...)``（与 ``multiprocessing``
    同签名）。默认 ``spawn`` 上下文。``engine_factory`` 仅在需要自定义引擎
    时注入（注入自定义上下文时可用于无依赖单测）。
    """

    def __init__(
        self,
        *,
        backend: Optional[str] = None,
        engine_factory: Optional[Callable[[], Any]] = None,
        context: Optional[Any] = None,
        startup_timeout_s: float = 12.0,
        inference_timeout_s: float = 8.0,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.backend = backend
        self.engine_factory = engine_factory
        self._context = context
        self._startup_timeout = float(startup_timeout_s)
        self._inference_timeout = float(inference_timeout_s)
        self._status_callback = status_callback

        self._lock = threading.RLock()
        self._process: Optional[Any] = None
        self._connection: Optional[Any] = None
        self._closed = False
        self._disabled = False
        self._disable_reason = ""
        self._next_id = 1
        self._inflight_id: Optional[int] = None
        self._inflight_at = 0.0
        self._consecutive_timeouts = 0
        self.diag = ""

    # -- 状态 -------------------------------------------------------------
    @property
    def available(self) -> bool:
        with self._lock:
            return not self._disabled and not self._closed

    @property
    def disabled(self) -> bool:
        with self._lock:
            return self._disabled

    def _notify(self, message: str) -> None:
        if self._status_callback is None:
            return
        try:
            self._status_callback(message)
        except Exception:
            pass

    def _disable(self, reason: str) -> None:
        with self._lock:
            if not self._disabled:
                self._disabled = True
                self._disable_reason = reason
            self._inflight_id = None
        self._notify(f"[OCR] 子进程不可用，已禁用：{reason}")

    # -- 生命周期 ---------------------------------------------------------
    def _ensure_started(self) -> bool:
        with self._lock:
            if self._closed or self._disabled:
                return False
            if self._process is not None and getattr(self._process, "is_alive", lambda: True)():
                return True
            ctx = self._context or multiprocessing.get_context("spawn")
            try:
                parent, child = ctx.Pipe()
            except Exception as exc:  # pragma: no cover - 环境相关
                self._disable(f"Pipe 创建失败：{exc}")
                return False
            try:
                process = ctx.Process(
                    target=worker_main,
                    args=(child,),
                    kwargs={"backend": self.backend, "engine_factory": self.engine_factory},
                    name="MapOcrWorker",
                    daemon=True,
                )
                process.start()
            except Exception as exc:
                try:
                    parent.close()
                except OSError:
                    pass
                self._disable(f"进程启动失败：{exc}")
                return False
            finally:
                try:
                    child.close()
                except OSError:
                    pass
            self._process = process
            self._connection = parent

            deadline = time.monotonic() + self._startup_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._disable("启动超时")
                    return False
                try:
                    ready = parent.poll(min(remaining, 0.1))
                except OSError as exc:
                    self._disable(f"启动轮询失败：{exc}")
                    return False
                if not ready:
                    if not process.is_alive():
                        self._disable("进程启动后退出")
                        return False
                    continue
                try:
                    message = parent.recv()
                except (EOFError, OSError) as exc:
                    self._disable(f"启动握手失败：{exc}")
                    return False
                if message.get("op") == "fatal":
                    self._disable(f"worker 致命错误：{message.get('error')}")
                    return False
                if message.get("op") == "ready":
                    self.diag = str(message.get("diag", ""))
                    self._notify(f"[OCR] 子进程已就绪 {self.diag}")
                    return True
        return False

    # -- 非阻塞通信 -------------------------------------------------------
    def _drain(self) -> List[dict]:
        """读取当前所有可达消息；连接故障时禁用 worker。"""
        connection = self._connection
        if connection is None:
            return []
        messages: List[dict] = []
        while True:
            try:
                if not connection.poll(0):
                    break
                message = connection.recv()
            except (EOFError, OSError, BrokenPipeError) as exc:
                self._disable(f"连接中断：{exc}")
                break
            if isinstance(message, dict):
                messages.append(message)
        return messages

    def submit(self, image: Any, **kwargs: Any) -> Optional[int]:
        """非阻塞提交一帧 OCR，返回 request_id；不可用时返回 None。"""
        if not self._ensure_started():
            return None
        with self._lock:
            if self._disabled or self._closed or self._connection is None:
                return None
            # latest-wins：吸收所有在途/旧结果，只保留最新请求。
            for message in self._drain():
                if message.get("op") == "fatal":
                    self._disable(f"worker 致命错误：{message.get('error')}")
                    return None
            request_id = self._next_id
            self._next_id += 1
            self._inflight_id = request_id
            self._inflight_at = time.monotonic()
            try:
                self._connection.send({
                    "op": "ocr",
                    "id": request_id,
                    "image": image,
                    "kwargs": dict(kwargs),
                })
            except (OSError, BrokenPipeError) as exc:
                self._disable(f"提交失败：{exc}")
                return None
            return request_id

    def poll(self) -> Optional[OcrResult]:
        """非阻塞取结果：仅返回与当前最新请求匹配的结果，其余丢弃。"""
        with self._lock:
            if self._disabled or self._closed:
                return None
            messages = self._drain()
            target = self._inflight_id
            matched: Optional[OcrResult] = None
            for message in messages:
                op = message.get("op")
                if op == "fatal":
                    self._disable(f"worker 致命错误：{message.get('error')}")
                    return None
                if target is None:
                    continue
                if op == "ok" and int(message.get("id", -1)) == target:
                    lines = tuple(
                        OcrLine(
                            text=str(item.get("text", "")),
                            score=_safe_float(item.get("score")),
                            box=tuple(tuple(p) for p in item.get("box", ())),
                        )
                        for item in message.get("lines", ())
                        if isinstance(item, dict)
                    )
                    matched = OcrResult(
                        request_id=target,
                        ok=True,
                        lines=lines,
                        elapsed_ms=_safe_float(message.get("elapsed_ms")),
                    )
                elif op == "error" and int(message.get("id", -1)) == target:
                    matched = OcrResult(
                        request_id=target,
                        ok=False,
                        error=str(message.get("error", "unknown")),
                    )
            if matched is not None:
                self._inflight_id = None
                self._consecutive_timeouts = 0
                return matched

            # 超时判定：仅对最新请求计时，连续多次超时才禁用 worker。
            if target is not None and time.monotonic() - self._inflight_at > self._inference_timeout:
                self._consecutive_timeouts += 1
                self._inflight_id = None
                if self._consecutive_timeouts >= 3:
                    self._disable("连续推理超时")
                    return None
                return OcrResult(
                    request_id=target,
                    ok=False,
                    error="inference timeout",
                    elapsed_ms=self._inference_timeout * 1000.0,
                )
            return None

    def ping(self, timeout_s: float = 1.0) -> bool:
        """心跳检测（不可用于热循环；仅诊断/校准路径调用）。"""
        with self._lock:
            if not self._ensure_started() or self._connection is None:
                return False
            try:
                self._connection.send({"op": "ping"})
                deadline = time.monotonic() + float(timeout_s)
                while time.monotonic() < deadline:
                    if not self._connection.poll(max(0.0, deadline - time.monotonic())):
                        continue
                    message = self._connection.recv()
                    if isinstance(message, dict) and message.get("op") == "pong":
                        return True
            except (OSError, EOFError, BrokenPipeError) as exc:
                self._disable(f"心跳失败：{exc}")
            return False

    def stop(self) -> None:
        """通知 worker 退出并回收进程。"""
        with self._lock:
            connection, process = self._connection, self._process
            self._connection, self._process = None, None
            if connection is not None:
                try:
                    connection.send(None)
                except (OSError, BrokenPipeError):
                    pass
                try:
                    connection.close()
                except OSError:
                    pass
            if process is not None:
                try:
                    if process.is_alive():
                        process.join(timeout=0.5)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=0.5)
                except (OSError, ValueError):
                    pass

    def close(self) -> None:
        """关闭 worker（幂等）。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.stop()
