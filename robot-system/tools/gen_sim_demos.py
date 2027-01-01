#!/usr/bin/env python3
"""批量生成仿真示教（sim-closed-loop-plan S2）。

    python3 tools/gen_sim_demos.py -e sim_pick_place_expert --out $EMB_DATA_DIR/episodes/sim_pick_v1 \\
        --episodes 100 --workers 4 --noise-rad 0.01 --pause-prob 0.2

流程（每条示教）：
1. 按覆盖计划取条件（评测协议的条件 × 重复，种子确定）；
2. 任务 `reset`（场景域随机化 + 放置物体）；
3. 脚本专家驱动同一条控制循环，`EpisodeRecorder` 记录经过安全链后的指令；
4. 按任务判定结果如实标记成功 / 失败，原子写入；
5. 全部完成后运行质检，输出覆盖表和质检摘要（`generation_report.json`）。

多进程：每个进程独立组装一个会话（场景互不共享），`--workers 1` 时单进程（便于调试）。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

import numpy as np

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_core.interfaces import SkillStatus
from emb_data.episode import EpisodeRecorder, iter_episode_dirs, read_episode
from emb_data.quality import check_episode
from emb_data.schema import EpisodeMeta
from emb_data.splits import coverage
from emb_skills.loop import ControlLoop, StepVerdict


def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = load_experiment(
        job["experiment"], config_root=Path(job["config_root"]), overrides=job["overrides"]
    )
    out = Path(job["out"])
    summaries: list[dict[str, Any]] = []
    with build_session(cfg, Path(job["config_root"]), with_policy=True, with_task=True) as s:
        if s.task is None or s.policy is None or s.protocol is None:
            raise SystemExit("实验配置需要 policy、task 和 protocol")
        loop = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop)
        s.robot.connect()
        trials = s.protocol.trials()
        if job.get("condition"):
            trials = [t for t in trials if t.condition.name == job["condition"]]
            if not trials:
                raise SystemExit(f"评测协议里没有条件 {job['condition']!r}")
        for k in job["indices"]:
            trial = trials[k % len(trials)]
            seed = int(job["seed"]) * 1_000_003 + k
            rng = np.random.default_rng(seed)
            s.task.reset(s.robot, rng, trial.condition.params)
            for chain in s.safety.values():
                chain.reset()
            rec = EpisodeRecorder(action_arms=tuple(s.safety))
            t0 = s.clock.now_s()

            def step_hook(obs: Any, _: int, t0: float = t0) -> StepVerdict | None:
                return s.task.check(obs, s.clock.now_s() - t0)  # type: ignore[union-attr]

            result = loop.run(obs_hook=s.task.augment, step_hook=step_hook, record_hook=rec.record)
            ok = result.status is SkillStatus.SUCCEEDED
            params = trial.condition.params
            meta = EpisodeMeta(
                episode_id=f"{job['prefix']}{k:05d}",
                task=job["instruction"],
                robot=str(cfg.get("name", "")),
                fps=s.loop.control_hz,
                num_frames=max(rec.num_frames, 0),
                success=ok,
                object_id=str(params.get("object", cfg.get("task", {}).get("object", "object"))),
                position_id=trial.condition.name,
                lighting="sim",
                operator="scripted_expert",
                scene=str(job["experiment"]),
                state_keys=tuple(s.robot.arms),
                action_names=s.robot.action_names,
                notes=f"reason={result.reason} seed={seed}",
                tags=("sim", "expert"),
            )
            if rec.num_frames > 1:
                rec.save(out, meta)
            summaries.append(
                {"index": k, "success": ok, "reason": result.reason, "frames": rec.num_frames}
            )
    return summaries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", "-e", required=True)
    ap.add_argument("--config-root", default=str(ROOT / "configs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="sim_")
    ap.add_argument("--instruction", default="pick up the cube and place it in the bowl")
    ap.add_argument("--noise-rad", type=float, default=0.0, help="专家关节轨迹平滑噪声")
    ap.add_argument("--pause-prob", type=float, default=0.0, help="专家段间随机停顿概率")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument(
        "--condition",
        default="",
        help="只用评测协议里的这个条件（如 train_region），其余条件留给评测",
    )
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)

    overrides = list(args.overrides) + [
        f"policy.noise_rad={args.noise_rad}",
        f"policy.pause_prob={args.pause_prob}",
    ]
    workers = max(1, args.workers)
    indices = list(range(args.episodes))
    jobs = [
        {
            "experiment": args.experiment,
            "config_root": args.config_root,
            "overrides": overrides + [f"policy.seed={args.seed * 100 + w}"],
            "out": args.out,
            "indices": indices[w::workers],
            "seed": args.seed,
            "prefix": args.prefix,
            "instruction": args.instruction,
            "condition": args.condition,
        }
        for w in range(workers)
    ]
    if workers == 1:
        summaries = _worker(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summaries = [s for part in pool.map(_worker, jobs) for s in part]
    n_ok = sum(1 for s in summaries if s["success"])
    print(f"生成 {len(summaries)} 条，专家成功 {n_ok} 条（{n_ok / max(1, len(summaries)):.1%}）")

    report: dict[str, Any] = {
        "episodes": summaries,
        "expert_success_rate": n_ok / max(1, len(summaries)),
    }
    if not args.skip_check:
        metas, bad = [], []
        for d in iter_episode_dirs(args.out):
            ep = read_episode(d, load_images=True)
            metas.append(ep.meta)
            q = check_episode(ep)
            if not q.ok:
                bad.append({"episode_id": q.episode_id, "issues": [i.code for i in q.issues]})
        cov = coverage(metas)
        print(cov.render_markdown())
        print(f"质检未通过 {len(bad)} 条")
        report["quality_rejected"] = bad
        report["coverage"] = {
            "by_position": cov.by_position,
            "successes": cov.successes,
            "failures": cov.failures,
        }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "generation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
