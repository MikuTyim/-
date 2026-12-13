"""kvm/shm_capture.py 单元测试：合成 SHM 缓冲，零实机、零第三方依赖。"""

import struct
import unittest
from unittest import mock

from kvm.shm_capture import (
    FMT_BGR,
    FMT_NV12,
    FMT_YUY2,
    SHM_HEADER_FMT,
    SHM_HEADER_SIZE,
    SHM_MAGIC,
    SHM_VERSION,
    CapturedFrame,
    KvmFrameGrabber,
    LocalWindowFrameSource,
    ShmFrameSource,
    anti_tear_read,
    expected_data_len,
    pack_header,
    unpack_header,
    validate_layout,
)


def make_buffer(
    *,
    width=4,
    height=4,
    fmt=FMT_BGR,
    active_slot=0,
    seq=1,
    timestamp_ns=1000,
    writer_pid=42,
    magic=SHM_MAGIC,
    version=SHM_VERSION,
    data_len=None,
    slot_size=None,
):
    """构造一块 64 + 2*slot_size 的合成 SHM 缓冲。"""
    exact = expected_data_len(width, height, fmt)
    if data_len is None:
        data_len = exact
    if slot_size is None:
        slot_size = exact
    header = pack_header(
        slot_size=slot_size,
        active_slot=active_slot,
        width=width,
        height=height,
        fmt_code=fmt,
        data_len=data_len,
        seq=seq,
        timestamp_ns=timestamp_ns,
        writer_pid=writer_pid,
        magic=magic,
        version=version,
    )
    payload0 = bytes([7]) * slot_size
    payload1 = bytes([9]) * slot_size
    return header + payload0 + payload1


def overwrite_header(buf: bytearray, **kwargs):
    """在既有缓冲上按字段覆盖 64 字节头。"""
    hdr = unpack_header(bytes(buf[:SHM_HEADER_SIZE]))
    values = {
        "slot_size": hdr.slot_size,
        "active_slot": hdr.active_slot,
        "width": hdr.width,
        "height": hdr.height,
        "fmt_code": hdr.fmt_code,
        "data_len": hdr.data_len,
        "seq": hdr.seq,
        "timestamp_ns": hdr.timestamp_ns,
        "writer_pid": hdr.writer_pid,
        "magic": hdr.magic,
        "version": hdr.version,
    }
    values.update(kwargs)
    new = pack_header(**values)
    buf[:SHM_HEADER_SIZE] = new


class TearingBuffer:
    """模拟防撕裂读取期间生产者改写 header 的缓冲。

    ``anti_tear_read`` 的读取顺序是 H1 -> payload -> H2。本对象在第一次
    header 读取时返回原始头，在 payload 读取后把 header 切换为 ``h2``，
    于是第二次 header 读取看到新头，精确复现 Case A/B/撕裂的并发时序。
    """

    def __init__(self, base: bytes, h2: bytes):
        self._data = bytearray(base)
        self._h2 = h2
        self._payload_read = False

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return self._data[key]
        if key.start in (None, 0) and key.stop == SHM_HEADER_SIZE:
            return bytes(self._h2) if self._payload_read else bytes(self._data[:SHM_HEADER_SIZE])
        result = bytes(self._data[key])
        if key.start is not None and key.start >= SHM_HEADER_SIZE:
            self._payload_read = True
        return result


def header2_from(base: bytes, **overrides) -> bytes:
    """基于 base 的头生成一份 h2，仅覆盖指定字段。"""
    hdr = unpack_header(bytes(base[:SHM_HEADER_SIZE]))
    values = {
        "slot_size": hdr.slot_size,
        "active_slot": hdr.active_slot,
        "width": hdr.width,
        "height": hdr.height,
        "fmt_code": hdr.fmt_code,
        "data_len": hdr.data_len,
        "seq": hdr.seq,
        "timestamp_ns": hdr.timestamp_ns,
        "writer_pid": hdr.writer_pid,
        "magic": hdr.magic,
        "version": hdr.version,
    }
    values.update(overrides)
    return pack_header(**values)


class TestHeaderFormat(unittest.TestCase):
    def test_header_size_and_struct(self):
        self.assertEqual(SHM_HEADER_SIZE, 64)
        self.assertEqual(struct.calcsize(SHM_HEADER_FMT), 64)

    def test_field_roundtrip(self):
        raw = pack_header(
            slot_size=100,
            active_slot=1,
            width=640,
            height=480,
            fmt_code=FMT_YUY2,
            data_len=90,
            seq=123456789,
            timestamp_ns=9876543210123,
            writer_pid=777,
        )
        h = unpack_header(raw)
        self.assertEqual(h.magic, SHM_MAGIC)
        self.assertEqual(h.version, SHM_VERSION)
        self.assertEqual(h.slot_size, 100)
        self.assertEqual(h.active_slot, 1)
        self.assertEqual((h.width, h.height), (640, 480))
        self.assertEqual(h.fmt_code, FMT_YUY2)
        self.assertEqual(h.data_len, 90)
        self.assertEqual(h.seq, 123456789)
        self.assertEqual(h.timestamp_ns, 9876543210123)
        self.assertEqual(h.writer_pid, 777)

    def test_unpack_short_header_raises(self):
        with self.assertRaises(ValueError):
            unpack_header(b"LKVM")

    def test_expected_data_len(self):
        self.assertEqual(expected_data_len(1280, 720, FMT_YUY2), 1280 * 720 * 2)
        self.assertEqual(expected_data_len(1280, 720, FMT_BGR), 1280 * 720 * 3)
        self.assertEqual(expected_data_len(1280, 720, FMT_NV12), 1280 * 720 * 3 // 2)
        with self.assertRaises(ValueError):
            expected_data_len(3, 4, FMT_YUY2)
        with self.assertRaises(ValueError):
            expected_data_len(4, 3, FMT_NV12)
        with self.assertRaises(ValueError):
            expected_data_len(4, 4, 99)

    def test_validate_layout_rejects_bad_magic_version(self):
        buf = make_buffer(magic=b"BAD!")
        with self.assertRaises(ValueError):
            validate_layout(len(buf), unpack_header(buf[:SHM_HEADER_SIZE]))
        buf = make_buffer(version=2)
        with self.assertRaises(ValueError):
            validate_layout(len(buf), unpack_header(buf[:SHM_HEADER_SIZE]))

    def test_validate_layout_rejects_small_buffer_and_bad_data_len(self):
        buf = make_buffer(slot_size=48)
        with self.assertRaises(ValueError):
            validate_layout(SHM_HEADER_SIZE, unpack_header(buf[:SHM_HEADER_SIZE]))
        buf = make_buffer(data_len=999)
        with self.assertRaises(ValueError):
            validate_layout(len(buf), unpack_header(buf[:SHM_HEADER_SIZE]))


class TestAntiTear(unittest.TestCase):
    def test_case_a_stable_header(self):
        buf = make_buffer(active_slot=0, seq=5, timestamp_ns=111)
        frame, last = anti_tear_read(buf, 0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq, 5)  # type: ignore[union-attr]
        self.assertEqual(frame.timestamp_ns, 111)  # type: ignore[union-attr]
        self.assertEqual(frame.payload, bytes([7]) * (4 * 4 * 3))  # type: ignore[union-attr]
        self.assertEqual(last, 5)

    def test_case_a_reads_correct_slot(self):
        buf = make_buffer(active_slot=1, seq=8)
        frame, last = anti_tear_read(buf, 0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.payload, bytes([9]) * (4 * 4 * 3))
        self.assertEqual(last, 8)

    def test_case_b_seq_advance_and_slot_flip(self):
        base = make_buffer(active_slot=0, seq=10, timestamp_ns=500)
        # payload 读取后生产者切到 slot1、seq+1，尺寸/格式不变
        h2 = header2_from(base, active_slot=1, seq=11, timestamp_ns=600)
        frame, last = anti_tear_read(TearingBuffer(base, h2), 9)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq, 10)  # 采用 H1 的序号
        self.assertEqual(last, 10)
        # payload 来自 H1 指向的 slot0（切换前已写完整）
        self.assertEqual(frame.payload, bytes([7]) * 48)  # type: ignore[union-attr]

    def test_case_b_rejects_dimension_change(self):
        base = make_buffer(active_slot=0, seq=10, width=4, height=4)
        # H2 改变了 width：Case B 因尺寸变化失效，Case A 因前48字节不同失效
        h2 = header2_from(base, active_slot=1, seq=11, width=8, data_len=8 * 4 * 3)
        frame, last = anti_tear_read(TearingBuffer(base, h2), 9)
        self.assertIsNone(frame)
        self.assertEqual(last, 9)

    def test_torn_header_rejected_without_seq_change(self):
        base = make_buffer(active_slot=0, seq=10, timestamp_ns=500)
        # seq 未推进（仍为10），只有时间戳被写坏：既非 Case A 也非 Case B
        h2 = header2_from(base, seq=10, timestamp_ns=999999)
        frame, last = anti_tear_read(TearingBuffer(base, h2), 9)
        self.assertIsNone(frame)
        self.assertEqual(last, 9)

    def test_producer_restart_resets_last_seq(self):
        buf = make_buffer(active_slot=0, seq=2)
        frame, last = anti_tear_read(buf, 100)
        self.assertIsNotNone(frame)
        self.assertEqual(last, 2)

    def test_memoryview_input_supported(self):
        buf = make_buffer(active_slot=0, seq=3)
        frame, last = anti_tear_read(memoryview(buf), 0)
        self.assertIsNotNone(frame)
        self.assertEqual(last, 3)


class TestShmFrameSourceReadOnly(unittest.TestCase):
    def test_attach_create_false_and_never_unlink(self):
        fake_shm = mock.MagicMock()
        fake_shm.buf = make_buffer(active_slot=0, seq=1)
        with mock.patch(
            "multiprocessing.shared_memory.SharedMemory", return_value=fake_shm
        ) as ctor:
            src = ShmFrameSource(name="LocalKVM_Frame_v1")
            ctor.assert_called_once_with(name="LocalKVM_Frame_v1", create=False)
            frame = src.read_frame()
            self.assertIsNotNone(frame)
            src.close()
            fake_shm.close.assert_called_once()
            fake_shm.unlink.assert_not_called()

    def test_close_then_read_returns_none(self):
        fake_shm = mock.MagicMock()
        fake_shm.buf = make_buffer()
        with mock.patch("multiprocessing.shared_memory.SharedMemory", return_value=fake_shm):
            src = ShmFrameSource(name="x")
            src.close()
            self.assertIsNone(src.read_frame())


class TestLocalWindowFrameSource(unittest.TestCase):
    def test_injected_grab_fn(self):
        w = h = 2
        bgr = bytes(range(w * h * 3))
        src = LocalWindowFrameSource(width=w, height=h, grab_fn=lambda: bgr)
        frame = src.read_frame()
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq, 1)  # type: ignore[union-attr]
        self.assertEqual(frame.payload, bgr)
        self.assertEqual(frame.source, "local_window")
        src.close()
        self.assertIsNone(src.read_frame())

    def test_wrong_size_raises(self):
        src = LocalWindowFrameSource(width=2, height=2, grab_fn=lambda: b"short")
        with self.assertRaises(ValueError):
            src.read_frame()


class TestKvmFrameGrabber(unittest.TestCase):
    def setUp(self):
        self.clock_value = [0.0]
        self.frame = CapturedFrame(
            seq=1,
            timestamp_ns=1,
            width=2,
            height=2,
            fmt_code=FMT_BGR,
            payload=bytes(12),
        )
        self.src = mock.MagicMock()
        self.src.read_frame.return_value = self.frame
        self.src.close = mock.MagicMock()
        self.grabber = KvmFrameGrabber(
            self.src, width=2, height=2, fps_window_s=1.0, clock=lambda: self.clock_value[0]
        )

    def test_read_raw_returns_bgr_and_records_fps(self):
        out = self.grabber.read_raw()
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 2 * 2 * 3)
        self.assertAlmostEqual(self.grabber.capture_fps, 1.0)
        self.assertFalse(self.grabber.stalled)

    def test_pause_stops_polling_no_source_touch(self):
        self.grabber.set_paused(True)
        calls = self.src.read_frame.call_count
        self.assertIsNone(self.grabber.read_raw())
        self.assertEqual(self.src.read_frame.call_count, calls)
        self.assertEqual(self.grabber.capture_fps, 0.0)
        self.assertFalse(self.grabber.stalled)
        self.grabber.set_paused(False)
        self.assertIsNotNone(self.grabber.read_raw())

    def test_cancel_event_short_circuits(self):
        ev = self.grabber.cancel_event
        ev.set()
        calls = self.src.read_frame.call_count
        self.assertIsNone(self.grabber.read_raw())
        self.assertEqual(self.src.read_frame.call_count, calls)

    def test_stalled_after_timeout(self):
        self.grabber.read_raw()
        self.clock_value[0] = 2.0  # > stall_timeout_s(1.5)
        self.assertTrue(self.grabber.stalled)
        self.grabber.set_paused(True)
        self.assertFalse(self.grabber.stalled)

    def test_exception_in_source_is_swallowed(self):
        self.src.read_frame.side_effect = RuntimeError("boom")
        self.assertIsNone(self.grabber.read_raw())
        self.assertIn("RuntimeError", self.grabber.last_error or "")


if __name__ == "__main__":
    unittest.main()
