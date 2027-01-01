from __future__ import annotations

import struct
import unittest

import numpy as np

from emb_core.errors import ProtocolError
from emb_core.interfaces import PolicySpec
from emb_core.types import ActionChunk, CameraFrame, JointState, Observation
from emb_inference import Message, PolicyClient, PolicyServer, decode_body, decode_prefix, encode
from emb_inference.protocol import MAGIC, PREFIX_SIZE


def roundtrip(msg: Message) -> Message:
    frame = encode(msg)
    header_len, payload_len = decode_prefix(frame[:PREFIX_SIZE])
    body = frame[PREFIX_SIZE:]
    return decode_body(body[:header_len], body[header_len : header_len + payload_len])


class TestProtocol(unittest.TestCase):
    def test_roundtrip_arrays(self) -> None:
        msg = Message(
            type="act",
            id=7,
            fields={"stamp_s": 1.5},
            arrays={
                "a": np.arange(6, dtype=np.float64).reshape(2, 3),
                "img": np.zeros((4, 5, 3), dtype=np.uint8),
                "empty": np.zeros((0,), dtype=np.float32),
            },
        )
        out = roundtrip(msg)
        self.assertEqual(out.type, "act")
        self.assertEqual(out.id, 7)
        self.assertEqual(out.fields["stamp_s"], 1.5)
        np.testing.assert_array_equal(out.arrays["a"], msg.arrays["a"])
        self.assertEqual(out.arrays["img"].dtype, np.uint8)
        self.assertEqual(out.arrays["empty"].shape, (0,))

    def test_rejects_disallowed_dtype(self) -> None:
        with self.assertRaises(ProtocolError):
            encode(Message(type="x", arrays={"o": np.array([object()])}))

    def test_rejects_bad_magic_and_version(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_prefix(struct.pack(">4sB3xII", b"XXXX", 1, 0, 0))
        with self.assertRaises(ProtocolError):
            decode_prefix(struct.pack(">4sB3xII", MAGIC, 99, 0, 0))

    def test_rejects_oversized(self) -> None:
        with self.assertRaises(ProtocolError):
            decode_prefix(struct.pack(">4sB3xII", MAGIC, 1, 1 << 30, 0))

    def test_rejects_inconsistent_array(self) -> None:
        header = b'{"type":"x","id":1,"arrays":[{"name":"a","dtype":"float64","shape":[10],"offset":0,"nbytes":80}]}'
        with self.assertRaises(ProtocolError):
            decode_body(header, b"\x00" * 16)


class _EchoPolicy:
    """输出与观测关节相同的位置，用于测试往返。"""

    def __init__(self) -> None:
        self.resets = 0

    @property
    def spec(self) -> PolicySpec:
        return PolicySpec(action_names=("main/j1", "main/j2"), horizon=3, dt_s=0.1)

    def reset(self) -> None:
        self.resets += 1

    def act(self, obs: Observation) -> ActionChunk:
        if "boom" in obs.features:
            raise RuntimeError("策略内部错误")
        q = obs.joint("main").position_rad
        return ActionChunk(obs.stamp_s, 0.1, np.tile(q, (3, 1)), self.spec.action_names)


def observation(**features: list[float]) -> Observation:
    return Observation(
        stamp_s=2.0,
        joints={"main": JointState(names=("j1", "j2"), position_rad=[0.1, -0.2], stamp_s=2.0)},
        images={"wrist": CameraFrame(color=np.full((4, 4, 3), 7, dtype=np.uint8), stamp_s=1.99)},
        features={"goal": [1.0, 2.0, 3.0], **features},
    )


class TestServerClient(unittest.TestCase):
    def test_end_to_end(self) -> None:
        policy = _EchoPolicy()
        with PolicyServer(policy, port=0, token="t0k") as server:
            _, port = server.address
            with PolicyClient(port=port, token="t0k") as client:
                self.assertEqual(client.server_info["spec"]["horizon"], 3)
                client.reset()
                chunk = client.act(observation())
                self.assertEqual(chunk.names, ("main/j1", "main/j2"))
                np.testing.assert_allclose(chunk.positions_rad[0], [0.1, -0.2])
                self.assertEqual(policy.resets, 1)
                with self.assertRaises(ProtocolError):
                    client.act(observation(boom=[1.0]))
                # 服务端在策略异常后仍然可用
                self.assertEqual(client.act(observation()).horizon, 3)

    def test_wrong_token_rejected(self) -> None:
        with PolicyServer(_EchoPolicy(), port=0, token="right") as server:
            _, port = server.address
            client = PolicyClient(port=port, token="wrong")
            with self.assertRaises(ProtocolError):
                client.connect()
            client.close()


if __name__ == "__main__":
    unittest.main()
