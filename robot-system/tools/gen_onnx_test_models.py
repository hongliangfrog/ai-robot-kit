#!/usr/bin/env python3
"""生成 C++ 后端一致性测试用的小 ONNX 模型（learning-deploy-plan C7），写入 packages/emb_runtime/tests/data/。

    $EMB_TRAIN_PY tools/gen_onnx_test_models.py [--check]

IR 版本固定为 9：onnx 包默认写 IR 14，onnxruntime 1.31 最高只认 13。

- `linear_model.onnx`：与 `linear_model.json` 相同的 y = W·x + b（输入 `observation.state` (1, 6)，输出 (1, 3)）。
  任何后端都要和 LinearBackend 给出相同输出——这就是后端一致性测试的参照。
- `tiny_policy.onnx`：两路输入：`observation.state` (1, 6) 与 `observation.images.cam` (1, 3, 4, 4)，
  输出 (1, 2 * 3) = 两步动作块：第 k 步 = W·state + b + (k + 1) * mean(image)。用来覆盖图像前处理通路和多步输出。

只依赖 onnx（不需要 torch）。模型很小（< 2 KB），直接入库；`--check` 校验已入库的文件与生成结果一致。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "packages" / "emb_runtime" / "tests" / "data"


def _linear() -> bytes:
    from onnx import TensorProto, helper, numpy_helper

    spec = json.loads((DATA / "linear_model.json").read_text())
    w = np.asarray(spec["weight"], np.float32)  # (out, in)
    b = np.asarray(spec["bias"], np.float32)
    g = helper.make_graph(
        [helper.make_node("Gemm", ["observation.state", "W", "B"], ["action"], transB=1)],
        "linear",
        [helper.make_tensor_value_info("observation.state", TensorProto.FLOAT, [1, w.shape[1]])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, w.shape[0]])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    return _save(
        helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 17)], producer_name="emb", ir_version=9
        )
    )


def _tiny_policy() -> bytes:
    from onnx import TensorProto, helper, numpy_helper

    spec = json.loads((DATA / "linear_model.json").read_text())
    w = np.asarray(spec["weight"], np.float32)
    b = np.asarray(spec["bias"], np.float32)
    nodes = [
        helper.make_node("Gemm", ["observation.state", "W", "B"], ["y"], transB=1),  # (1, 3)
        helper.make_node("ReduceMean", ["observation.images.cam"], ["m"], keepdims=0),  # 标量
        helper.make_node("Mul", ["m", "two"], ["m2"]),
        helper.make_node("Add", ["y", "m"], ["a0"]),
        helper.make_node("Add", ["y", "m2"], ["a1"]),
        helper.make_node("Concat", ["a0", "a1"], ["action"], axis=1),  # (1, 6)
    ]
    g = helper.make_graph(
        nodes,
        "tiny_policy",
        [
            helper.make_tensor_value_info("observation.state", TensorProto.FLOAT, [1, 6]),
            helper.make_tensor_value_info(
                "observation.images.cam", TensorProto.FLOAT, [1, 3, 4, 4]
            ),
        ],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 6])],
        [
            numpy_helper.from_array(w, "W"),
            numpy_helper.from_array(b, "B"),
            numpy_helper.from_array(np.asarray(2.0, np.float32), "two"),
        ],
    )
    return _save(
        helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 17)], producer_name="emb", ir_version=9
        )
    )


def _save(model: object) -> bytes:
    import onnx

    onnx.checker.check_model(model)  # type: ignore[arg-type]
    buf = io.BytesIO()
    onnx.save(model, buf)  # type: ignore[arg-type]
    return buf.getvalue()


NORMALIZER = {
    "state": {"mean": [0, 0, 0, 0, 0, 0], "std": [1, 1, 1, 1, 1, 1], "eps": 1e-8},
    "action": {"mean": [0.5, 0.5, 0.5], "std": [2, 2, 2], "eps": 1e-8},
    "images": {"cam": {"out_h": 4, "out_w": 4, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}},
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    outputs = {
        "linear_model.onnx": _linear(),
        "tiny_policy.onnx": _tiny_policy(),
        "tiny_policy.normalizer.json": (json.dumps(NORMALIZER, indent=1) + "\n").encode(),
    }
    stale = []
    for name, data in outputs.items():
        p = DATA / name
        if a.check:
            if not p.is_file() or p.read_bytes() != data:
                stale.append(name)
        else:
            p.write_bytes(data)
            print(f"已写入 {p.relative_to(ROOT)}（{len(data)} 字节）")
    if stale:
        print(f"以下测试模型不是最新（运行 tools/gen_onnx_test_models.py）：{stale}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
