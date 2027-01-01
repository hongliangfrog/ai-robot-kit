#!/usr/bin/env python3
"""由 Python 参考实现生成黄金用例（ADR-0008）。C++ 测试读取同一份文件逐项比对。

    python3 tools/gen_golden.py --write    # 重新生成 tests/golden/*.json
    python3 tools/gen_golden.py --check    # 校验文件与当前 Python 实现一致（CI）

只依赖系统 Python + numpy + PyYAML。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

import numpy as np
import yaml

from emb_core.kinematics import KinematicChain
from emb_core.types import ActionChunk, JointCommand, JointState
from emb_policies.executor import ChunkExecutor
from emb_policies.normalizer import Normalizer
from emb_safety.config import build_chain, resolve_config

GOLDEN_DIR = ROOT / "tests" / "golden"
SCHEMA_VERSION = 1
CONFIG_ROOT = ROOT / "configs"


def _r(x: Any) -> Any:
    """转为可 JSON 序列化的纯 Python 类型，浮点保留全部精度。"""
    if isinstance(x, np.ndarray):
        return [_r(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    return x


# ---------------------------------------------------------------- 安全链


def safety_cases() -> dict[str, Any]:
    planar = {
        "name": "planar2",
        "joints": [
            {"name": "j1", "xyz_m": [0, 0, 0], "rpy_rad": [0, 0, 0], "axis": [0, 0, 1]},
            {"name": "j2", "xyz_m": [0.5, 0, 0], "rpy_rad": [0, 0, 0], "axis": [0, 0, 1]},
        ],
        "tool": {"xyz_m": [0.3, 0, 0], "rpy_rad": [0, 0, 0]},
    }
    full = {
        "schema_version": 1,
        "joint_limits": {"lower_rad": [-1.0, -1.0], "upper_rad": [1.0, 1.0], "margin_rad": 0.05},
        "velocity_limits": {"max_rad_s": [2.0, 1.0]},
        "workspace": {
            "chain": planar,
            "min_xyz_m": [-0.9, -0.9, -0.1],
            "max_xyz_m": [0.9, 0.9, 0.1],
        },
        "effort_limits": {"max_abs_nm": [1.0, 1.0]},
    }
    # 场景 1：四个过滤器全开，覆盖 OK / 裁剪 / 工作空间急停 / 锁存 / 复位 / 力矩急停 / hold
    steps1 = [
        {"cmd": [0.1, 0.05], "q": [0.0, 0.0]},
        {"cmd": [2.0, 0.0], "q": [0.9, 0.0]},  # 关节限位
        {"cmd": [0.5, -0.5], "q": [0.0, 0.0]},  # 速度限制（两关节）
        {"cmd": [0.9, 0.9], "q": [0.9, 0.9], "effort": [0.2, 0.3]},  # OK，带力矩
        {"cmd": [0.3, 0.2], "q": [0.3, 0.2], "effort": [0.2, -1.5]},  # 力矩急停
        {"cmd": [0.3, 0.2], "q": [0.3, 0.2]},  # 锁存
        {"cmd": [0.3, 0.2], "q": [0.3, 0.2], "reset_before": True},
        {"cmd": [5.0, 5.0], "q": [0.1, 0.1], "hold": True},  # hold 直接通过
    ]
    # 场景 2：只有工作空间（目标在盒外 → 急停；hold 不检查）
    ws_only = {
        "schema_version": 1,
        "workspace": {
            "chain": planar,
            "min_xyz_m": [0.5, -1.0, -0.1],
            "max_xyz_m": [1.0, 1.0, 0.1],
        },
    }
    steps2 = [
        {"cmd": [0.1, 0.1], "q": [0.0, 0.0]},
        {"cmd": [2.5, 0.0], "q": [0.1, 0.2]},
        {"cmd": [0.0, 0.0], "q": [0.1, 0.2], "reset_before": True},
    ]
    # 场景 3：仓库中的 sim_arm3 配置（名称引用的链内联后使用）
    sim_cfg = resolve_config(
        json.loads((CONFIG_ROOT / "safety" / "sim_arm3.json").read_text("utf-8")), CONFIG_ROOT
    )
    steps3 = [
        {"cmd": [0.2, 0.1, -0.1], "q": [0.0, 0.0, 0.0]},
        {"cmd": [3.5, 0.0, 0.0], "q": [2.85, 0.0, 0.0]},
        {"cmd": [0.0, 1.6, 2.2], "q": [0.0, 1.6, 2.2]},
    ]
    # 场景 4：降速 + 必须有力矩数据（真机首次运行配置）
    real_like = {
        "schema_version": 1,
        "speed_scale": 0.5,
        "velocity_limits": {"max_rad_s": [2.0, 1.0]},
        "effort_limits": {"max_abs_nm": [1.0, 1.0], "require_effort": True},
    }
    steps4 = [
        {"cmd": [0.5, 0.5], "q": [0.0, 0.0], "effort": [0.1, 0.1]},  # 速度按 0.5 缩放后裁剪
        {"cmd": [0.01, 0.01], "q": [0.0, 0.0]},  # 缺力矩 → 急停
        {"cmd": [0.01, 0.01], "q": [0.0, 0.0], "effort": [0.1, 0.1], "reset_before": True},
    ]
    scenarios = []
    for cfg, steps, period in (
        (full, steps1, 0.1),
        (ws_only, steps2, 0.1),
        (sim_cfg, steps3, 1 / 30),
        (real_like, steps4, 0.1),
    ):
        chain = build_chain(cfg, period)
        out_steps = []
        for s in steps:
            if s.get("reset_before"):
                chain.reset()
            n = len(s["q"])
            state = JointState(
                names=tuple(f"j{i}" for i in range(n)),
                position_rad=s["q"],
                effort_nm=s.get("effort"),
            )
            d = chain.filter(
                JointCommand(position_rad=s["cmd"], hold=bool(s.get("hold", False))), state
            )
            out_steps.append(
                {
                    **{k: _r(v) for k, v in s.items()},
                    "expected": {
                        "level": d.level.name,
                        "hold": bool(d.command.hold),
                        "position": _r(d.command.position_rad),
                        "reasons": list(d.reasons),
                        "latched": chain.latched,
                    },
                }
            )
        scenarios.append({"config": cfg, "control_period_s": period, "steps": out_steps})
    return {"schema_version": SCHEMA_VERSION, "scenarios": scenarios}


# ---------------------------------------------------------------- 执行器


def executor_cases() -> dict[str, Any]:
    rng = np.random.default_rng(0)
    names2 = ("a", "b")
    chunks = [
        {"stamp_s": 0.0, "dt_s": 0.1, "positions": rng.normal(size=(5, 2))},
        {"stamp_s": 0.12, "dt_s": 0.1, "positions": rng.normal(size=(5, 2))},
        {"stamp_s": 0.25, "dt_s": 0.1, "positions": rng.normal(size=(5, 2))},
    ]
    queries = [-0.1, 0.0, 0.05, 0.119, 0.12, 0.2, 0.26, 0.3, 0.37, 0.4, 0.52, 0.65, 0.66, 1.0]
    scenarios = []
    for mode, k, max_chunks in (
        ("latest", 0.0, 8),
        ("ensemble", 0.0, 8),
        ("ensemble", 0.5, 8),
        ("ensemble", 0.1, 2),
    ):
        ex = ChunkExecutor(mode, ensemble_k=k, max_chunks=max_chunks)
        for c in chunks:
            ex.push(ActionChunk(c["stamp_s"], c["dt_s"], c["positions"], names2))
        scenarios.append(
            {
                "mode": mode,
                "ensemble_k": k,
                "max_chunks": max_chunks,
                "chunks": [{**c, "positions": _r(c["positions"])} for c in chunks],
                "queries": [
                    {"t_s": t, "action": _r(ex.action_at(t)), "stale": ex.is_stale(t)}
                    for t in queries
                ],
            }
        )
    # horizon = 1 的块
    single = [{"stamp_s": 0.0, "dt_s": 0.05, "positions": [[1.0, -1.0]]}]
    ex = ChunkExecutor("latest")
    ex.push(ActionChunk(0.0, 0.05, np.array(single[0]["positions"]), names2))
    scenarios.append(
        {
            "mode": "latest",
            "ensemble_k": 0.0,
            "max_chunks": 1,
            "chunks": single,
            "queries": [
                {"t_s": t, "action": _r(ex.action_at(t)), "stale": ex.is_stale(t)}
                for t in (0.0, 0.1)
            ],
        }
    )
    return {"schema_version": SCHEMA_VERSION, "scenarios": scenarios}


# ---------------------------------------------------------------- 归一化


def normalizer_cases() -> dict[str, Any]:
    scenarios = []
    for mean, std, eps, x in (
        ([0.0, 1.0, -2.0], [1.0, 2.0, 0.5], 1e-8, [0.5, 3.0, -2.5, 1.0, 1.0, 1.0]),
        ([1.0, 2.0], [0.0, 1e-12], 1e-3, [1.5, 2.0]),
    ):
        n = Normalizer(mean, std, eps)
        arr = np.asarray(x).reshape(-1, len(mean))
        scenarios.append(
            {
                "params": {"mean": mean, "std": std, "eps": eps},
                "x": x,
                "normalized": _r(n.normalize(arr).reshape(-1)),
            }
        )
    return {"schema_version": SCHEMA_VERSION, "scenarios": scenarios}


# ---------------------------------------------------------------- 运动学


def kinematics_cases() -> dict[str, Any]:
    rng = np.random.default_rng(1)
    chains = [
        yaml.safe_load((CONFIG_ROOT / "robot" / "chains" / "sim_arm3.yaml").read_text("utf-8")),
        {
            "name": "skewed4",
            "joints": [
                {
                    "name": "a",
                    "xyz_m": [0.0, 0.0, 0.1],
                    "rpy_rad": [0.1, -0.2, 0.3],
                    "axis": [0, 0, 1],
                },
                {
                    "name": "b",
                    "xyz_m": [0.05, 0.02, 0.0],
                    "rpy_rad": [0.5, 0.0, 0.0],
                    "axis": [1, 1, 0],
                },
                {
                    "name": "c",
                    "xyz_m": [0.2, 0.0, 0.01],
                    "rpy_rad": [0.0, 0.7, -0.4],
                    "axis": [0, 1, 0],
                },
                {
                    "name": "d",
                    "xyz_m": [0.1, -0.03, 0.0],
                    "rpy_rad": [0.0, 0.0, 1.2],
                    "axis": [0.2, 0.3, 0.9],
                },
            ],
            "tool": {"xyz_m": [0.05, 0.01, -0.02], "rpy_rad": [0.3, 0.2, 0.1]},
        },
    ]
    scenarios = []
    for spec in chains:
        chain = KinematicChain.from_dict(spec)
        cases = []
        for _ in range(6):
            q = rng.uniform(-np.pi, np.pi, size=chain.num_joints)
            T = chain.forward(q)
            cases.append(
                {
                    "q_rad": _r(q),
                    "xyz_m": _r(T.translation_m),
                    "rotation": _r(T.rotation.reshape(-1)),
                }
            )
        scenarios.append({"chain": spec, "cases": cases})
    return {"schema_version": SCHEMA_VERSION, "scenarios": scenarios}


def image_cases() -> dict[str, Any]:
    """图像预处理（float32 运算，C++ 比对容差 1e-4）。"""
    from emb_policies.preprocess import ImagePreprocess

    rng = np.random.default_rng(2)
    scenarios = []
    for h, w, oh, ow, mean, std in (
        (6, 8, 4, 4, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        (5, 7, 9, 11, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # 放大 + ImageNet 统计量
        (4, 4, 4, 4, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # 同尺寸
    ):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        p = ImagePreprocess(oh, ow, mean, std)
        scenarios.append(
            {
                "params": p.to_dict(),
                "h": h,
                "w": w,
                "image": _r(img.reshape(-1)),
                "output": _r(p.apply(img).reshape(-1)),
            }
        )
    return {"schema_version": SCHEMA_VERSION, "scenarios": scenarios}


GENERATORS = {
    "safety.json": safety_cases,
    "executor.json": executor_cases,
    "normalizer.json": normalizer_cases,
    "kinematics.json": kinematics_cases,
    "image.json": image_cases,
}


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1, sort_keys=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, gen in GENERATORS.items():
        text = render(gen())
        path = GOLDEN_DIR / name
        if args.write:
            path.write_text(text, encoding="utf-8")
            print(f"已写入 {path.relative_to(ROOT)}")
        elif not path.is_file() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
    if stale:
        print(
            f"黄金用例与 Python 实现不一致：{stale}。确认逻辑变更是有意的，然后运行 make golden，并同步修改 C++。"
        )
        return 1
    if args.check:
        print("黄金用例一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
