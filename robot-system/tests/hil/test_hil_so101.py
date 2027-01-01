"""真机测试（hardware-in-the-loop）。默认跳过；设置 EMB_HIL=1 并完成标定后手动运行：

    EMB_HIL=1 make test-hil

运行前：手放急停；先跑 `emb self-check -e so101_teleop`；第一次运行新策略降速 50%（方案 6.4.5）。
这些测试**不在 CI 中运行**，结果记录到实验笔记。
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from emb_core.testing.contracts import ArmContract, CameraContract

ROOT = Path(__file__).resolve().parents[2]
HIL = os.environ.get("EMB_HIL") == "1"


def _load_robot_cfg() -> dict:  # type: ignore[type-arg]
    import yaml

    return yaml.safe_load(
        (ROOT / "configs" / "robot" / "so101_single.yaml").read_text(encoding="utf-8")
    )


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestSO101ArmContract(ArmContract, unittest.TestCase):
    def make_arm(self):  # type: ignore[no-untyped-def]
        from emb_hal.so101 import SO101Arm

        cfg = dict(_load_robot_cfg()["arms"]["main"])
        cfg.pop("type")
        return SO101Arm(name="main", **cfg)


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestWristCameraContract(CameraContract, unittest.TestCase):
    def make_camera(self):  # type: ignore[no-untyped-def]
        from emb_hal.opencv_camera import OpenCVCamera

        cfg = dict(_load_robot_cfg()["cameras"]["wrist"])
        cfg.pop("type")
        return OpenCVCamera(name="wrist", **cfg)


if __name__ == "__main__":
    unittest.main()
