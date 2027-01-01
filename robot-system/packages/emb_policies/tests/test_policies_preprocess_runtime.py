from __future__ import annotations

import unittest

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.types import CameraFrame, JointState, Observation
from emb_policies.preprocess import ImagePreprocess, resize_bilinear
from emb_policies.runtime_policy import RuntimePolicy


class TestPreprocess(unittest.TestCase):
    def test_identity_resize_and_layout(self) -> None:
        img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        np.testing.assert_allclose(resize_bilinear(img, 4, 5), img.astype(np.float32))
        out = ImagePreprocess(4, 5).apply(img)
        self.assertEqual(out.shape, (3, 4, 5))
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out[2, 0, 0]), 2 / 255, places=6)

    def test_downsample_constant_and_normalize(self) -> None:
        img = np.full((8, 8, 3), 255, dtype=np.uint8)
        out = ImagePreprocess(2, 2, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)).apply(img)
        np.testing.assert_allclose(out, 1.0, atol=1e-6)

    def test_roundtrip_dict_and_validation(self) -> None:
        p = ImagePreprocess(3, 4, (0.1, 0.2, 0.3), (0.4, 0.5, 0.6))
        self.assertEqual(ImagePreprocess.from_dict(p.to_dict()), p)
        with self.assertRaises(ConfigError):
            ImagePreprocess(std=(0.0, 1.0, 1.0))


class FakeRuntime:
    """模拟 emb_runtime_py.PolicyRuntime：记录输入，输出固定值。"""

    image_names = ("wrist",)
    output_dim = 4

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, list[np.ndarray]]] = []

    def reset(self) -> None:
        pass

    def infer(self, state: np.ndarray, images: list[np.ndarray] | None = None) -> np.ndarray:
        self.calls.append((state, images or []))
        return np.arange(4, dtype=np.float64)


def obs(with_image: bool = True) -> Observation:
    images = {"wrist": CameraFrame(np.zeros((6, 6, 3), np.uint8), 0.0)} if with_image else {}
    return Observation(
        stamp_s=1.0,
        joints={"main": JointState(("a", "b"), [0.1, 0.2])},
        images=images,
        features={"goal": [9.0]},
    )


class TestRuntimePolicyWrapper(unittest.TestCase):
    def test_passes_state_features_and_images(self) -> None:
        rt = FakeRuntime()
        p = RuntimePolicy(
            "m", "linear", ("main/a", "main/b"), feature_keys=("goal",), horizon=2, runtime=rt
        )
        self.assertEqual(p.spec.image_keys, ("wrist",))
        chunk = p.act(obs())
        self.assertEqual(chunk.positions_rad.shape, (2, 2))
        state, images = rt.calls[0]
        np.testing.assert_allclose(state, [0.1, 0.2, 9.0])
        self.assertEqual(images[0].shape, (6, 6, 3))
        with self.assertRaises(ValidationError):
            p.act(obs(with_image=False))

    def test_output_dim_checked(self) -> None:
        with self.assertRaises(ConfigError):
            RuntimePolicy("m", "linear", ("main/a",), horizon=1, runtime=FakeRuntime())


if __name__ == "__main__":
    unittest.main()
