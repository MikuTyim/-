"""tests/test_ocr_worker.py — 隔离 OCR 工作进程单元测试（无 rapidocr/cv2）。

用基于线程的 FakeContext/FakeConn/FakeProcess 模拟 multiprocessing 接口，
验证 latest-wins、非阻塞、心跳、崩溃禁用等核心行为。
"""
import queue
import threading
import time
import unittest

from map_data.ocr_worker import (
    IsolatedOcrWorker,
    OcrLine,
    normalize_engine_output,
    worker_main,
)


class FakeConn:
    def __init__(self, inbox, outbox):
        self.inbox, self.outbox = inbox, outbox

    def send(self, obj):
        self.outbox.put(obj)

    def recv(self, timeout=1.0):
        return self.inbox.get(timeout=timeout)

    def poll(self, t=0):
        if t and self.inbox.empty():
            end = time.monotonic() + t
            while self.inbox.empty() and time.monotonic() < end:
                time.sleep(0.001)
        return not self.inbox.empty()

    def close(self):
        pass


class FakeProcess:
    def __init__(self, target, args, kwargs, name, daemon):
        self.target, self.args, self.kwargs = target, args, kwargs
        self._alive = False
        self.t = None

    def start(self):
        self._alive = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            self.target(*self.args, **self.kwargs)
        finally:
            self._alive = False

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        if self.t is not None:
            self.t.join(timeout)

    def terminate(self):
        self._alive = False


class FakeContext:
    def Pipe(self):
        a, b = queue.Queue(), queue.Queue()
        return FakeConn(a, b), FakeConn(b, a)

    def Process(self, **kw):
        return FakeProcess(**kw)


def make_engine(text_fn=None):
    """返回一个 engine 工厂（worker 会无参调用它得到 engine 实例）。"""
    def engine(image, **kwargs):
        text = text_fn(image) if text_fn else f"MAP-{image}"
        return ([([[0, 0], [1, 0], [1, 1], [0, 1]], text, 0.9)], 0.001)

    def factory():
        return engine

    return factory


def wait_result(worker, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(0.003)
    return None


class NormalizeTests(unittest.TestCase):
    def test_rapidocr_tuple_shape(self):
        raw = ([([[0, 0], [10, 0], [10, 10], [0, 10]], "神木村", 0.98)], 0.012)
        lines = normalize_engine_output(raw)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].text, "神木村")
        self.assertAlmostEqual(lines[0].score, 0.98)
        self.assertEqual(len(lines[0].box), 4)

    def test_dict_shape(self):
        raw = [{"box": [[0, 0], [1, 1]], "text": "A", "score": 0.5}]
        lines = normalize_engine_output(raw)
        self.assertEqual(lines[0].text, "A")

    def test_none_and_noise(self):
        self.assertEqual(normalize_engine_output(None), ())
        self.assertEqual(normalize_engine_output("garbage"), ())

    def test_empty_text_dropped(self):
        raw = [([[0, 0]], "", 0.9)]
        self.assertEqual(len(normalize_engine_output(raw)), 0)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker = IsolatedOcrWorker(
            context=FakeContext(),
            engine_factory=make_engine(),
            startup_timeout_s=3,
            inference_timeout_s=2,
        )

    def tearDown(self):
        self.worker.close()

    def test_submit_poll(self):
        rid = self.worker.submit("A")
        self.assertEqual(rid, 1)
        result = wait_result(self.worker)
        self.assertIsNotNone(result)
        self.assertTrue(result.ok)
        self.assertEqual(result.lines[0].text, "MAP-A")

    def test_latest_wins(self):
        self.worker.submit("A")
        self.worker.submit("B")
        self.worker.submit("C")
        result = wait_result(self.worker)
        self.assertIsNotNone(result)
        self.assertEqual(result.request_id, 3)
        self.assertEqual(result.lines[0].text, "MAP-C")

    def test_poll_non_blocking(self):
        started = time.monotonic()
        self.assertIsNone(self.worker.poll())
        self.assertLess(time.monotonic() - started, 0.1)

    def test_ping(self):
        self.assertTrue(self.worker.ping(timeout_s=2))

    def test_engine_error_returns_not_ok(self):
        def bad_engine():
            def call(image, **kwargs):
                raise ValueError("boom")
            return call
        worker = IsolatedOcrWorker(
            context=FakeContext(), engine_factory=bad_engine, startup_timeout_s=3
        )
        worker.submit("X")
        result = wait_result(worker)
        self.assertIsNotNone(result)
        self.assertFalse(result.ok)
        self.assertIn("boom", result.error)
        worker.close()

    def test_close_is_idempotent(self):
        self.worker.close()
        self.worker.close()
        self.assertIsNone(self.worker.submit("A"))


class WorkerMainProtocolTests(unittest.TestCase):
    def test_pong_and_exit(self):
        inbox, outbox = queue.Queue(), queue.Queue()
        conn = FakeConn(inbox, outbox)
        thread = threading.Thread(
            target=worker_main,
            args=(conn,),
            kwargs={"engine_factory": make_engine()},
            daemon=True,
        )
        thread.start()
        # 首条是 ready
        ready = outbox.get(timeout=3)
        self.assertEqual(ready["op"], "ready")
        inbox.put({"op": "ping"})
        pong = outbox.get(timeout=3)
        self.assertEqual(pong["op"], "pong")
        inbox.put(None)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
