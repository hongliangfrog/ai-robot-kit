"""OpenCVCamera 的线程逻辑测试：用假 VideoCapture，不需要 OpenCV 和真相机。"""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from emb_core.errors import HardwareError
from emb_core.interfaces import Camera
from emb_core.testing.contracts import CameraContract
from emb_hal.opencv_camera import OpenCVCamera


class FakeCapture:
    def __init__(self, fail_after: int | None = None, period_s: float = 0.002) -> None:
        self.count = 0
        self.fail_after = fail_after
        self.period_s = period_s
        self.released = False
        self.lock = threading.Lock()

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(self.period_s)
        with self.lock:
            self.count += 1
            if self.fail_after is not None and self.count > self.fail_after:
                return False, None
        img = np.zeros((6, 8, 3), dtype=np.uint8)
        img[..., 0] = 255  # BGR 的 B 通道
        return True, img

    def release(self) -> None:
        self.released = True


def camera(cap: FakeCapture, **kw: object) -> OpenCVCamera:
    return OpenCVCamera(name="wrist", capture_factory=lambda *_: cap, **kw)  # type: ignore[arg-type]


class TestOpenCVCameraContract(CameraContract, unittest.TestCase):
    def make_camera(self) -> Camera:
        return camera(FakeCapture())


class TestOpenCVCameraThreading(unittest.TestCase):
    def test_rgb_and_nonblocking(self) -> None:
        cap = FakeCapture(period_s=0.05)  # 20 fps 相机
        cam = camera(cap)
        cam.connect()
        try:
            t0 = time.perf_counter()
            frames = [cam.read() for _ in range(20)]
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.05)  # read() 不等待相机
            self.assertEqual(tuple(frames[0].color[0, 0]), (0, 0, 255))  # BGR → RGB
            self.assertGreater(cam.stats.repeated_reads, 0)
        finally:
            cam.disconnect()
        self.assertTrue(cap.released)

    def test_stale_frames_raise(self) -> None:
        cam = camera(FakeCapture(fail_after=3), stale_timeout_s=0.1)
        cam.connect()
        try:
            time.sleep(0.3)
            with self.assertRaises(HardwareError):
                cam.read()
            self.assertGreater(cam.stats.read_failures, 0)
        finally:
            cam.disconnect()

    def test_no_first_frame(self) -> None:
        cam = camera(FakeCapture(fail_after=0), first_frame_timeout_s=0.1)
        with self.assertRaises(HardwareError):
            cam.connect()
        self.assertFalse(cam.is_connected)


if __name__ == "__main__":
    unittest.main()
