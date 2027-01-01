"""命令行入口 `emb`。

    emb info
    emb eval --experiment sim_reach_scripted [--baseline <report.json>] [key=value ...]
    emb slam-eval --gt gt.txt --est est.txt [--align se3|sim3|origin|none]
    emb data-check --root <episodes 目录> [--split] [--unseen-objects a,b] [--unseen-positions p1,p2]
    emb teleop --experiment so101_teleop
    emb record --experiment so101_teleop --out <目录> --task "..." --object-id cup --position-id p5
    emb serve-policy --experiment <名> [--host 127.0.0.1] [--port 7450]
    emb self-check --experiment <名>
    emb plan --catalog configs/task/skills.yaml --rules configs/task/planner_rules.yaml "把杯子放到水槽"

退出码：0 成功；1 运行失败 / 检查未通过；2 用法或配置错误；3 评测回归。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from emb_core.config import find_config_root, load_experiment, load_yaml
from emb_core.errors import ConfigError, EmbError
from emb_core.log import get_logger, setup_logging
from emb_core.registry import Registry

_log = get_logger("emb")

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_REGRESSION = 0, 1, 2, 3


def _repo_root(config_root: Path) -> Path:
    return config_root.parent


def _outputs_dir(config_root: Path, name: str) -> Path:
    base = Path(os.environ.get("EMB_OUTPUT_DIR", _repo_root(config_root) / "outputs"))
    now = datetime.now()
    return base / now.strftime("%Y-%m-%d") / f"{now.strftime('%H%M%S')}_{name}"


def _load(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    root = Path(args.config_root) if args.config_root else find_config_root()
    return load_experiment(args.experiment, config_root=root, overrides=args.overrides), root


# ---------------------------------------------------------------- 子命令


def cmd_info(args: argparse.Namespace) -> int:
    reg = Registry.default()
    for kind in reg.kinds():
        print(f"{kind}: {', '.join(reg.names(kind))}")
    return EXIT_OK


def cmd_eval(args: argparse.Namespace) -> int:
    from emb_apps.build import build_session, config_hash, git_commit, write_run_config
    from emb_eval.failure_recorder import FailureRecorder
    from emb_eval.regression import RegressionThresholds, compare
    from emb_eval.report import EvalReport, ResultStreamWriter, summarize, write_report
    from emb_eval.runner import EvalRunner, TrialResult

    cfg, root = _load(args)
    with build_session(cfg, root, with_policy=True, with_task=True) as session:
        if session.policy is None or session.task is None or session.protocol is None:
            raise ConfigError("评测需要 policy、task 与 protocol")
        out = Path(args.out) if args.out else _outputs_dir(root, session.name)
        write_run_config(out, cfg)
        runner = EvalRunner(
            session.robot,
            session.policy,
            session.safety,
            session.task,
            session.clock,
            session.loop,
            session.protocol,
            auto_reset_safety=session.is_sim,
        )
        failures = (
            FailureRecorder(
                out / "failures", session.name, tuple(session.safety), session.loop.control_hz
            )
            if args.record_failures
            else None
        )
        session.robot.connect()
        estop = _maybe_start_estop(args, session)
        with ResultStreamWriter(out) as stream:

            def on_trial(result: TrialResult) -> None:
                stream.write(result)
                if failures is not None:
                    failures.finish(result)

            run = runner.run(
                on_trial=on_trial,
                record_factory=failures.recorder_for if failures is not None else None,
            )
        if estop is not None:
            estop.stop()

    report = summarize(
        run.results,
        experiment=session.name,
        protocol_fingerprint=session.protocol.fingerprint(),
        planned_trials=run.planned_trials,
        condition_order=[c.name for c in session.protocol.conditions],
        stopped_reason=run.stopped_reason,
        metadata={
            "git_commit": git_commit(_repo_root(root)),
            "config_hash": config_hash(cfg),
            "policy": cfg.get("policy", {}).get("type", ""),
            "robot": cfg.get("robot", {}).get("type", ""),
            "sim": session.is_sim,
            "failures_recorded": 0 if failures is None else failures.saved,
        },
    )
    write_report(report, run.results, out)
    print(f"总体成功率：{report.overall}")
    for c in report.conditions:
        print(f"  {c.name}: {c.success}")
    if run.stopped_reason:
        print(f"提前停止：{run.stopped_reason}")
    if failures is not None:
        print(f"失败录像：{failures.saved} 条 → {out / 'failures'}")
    print(f"报告：{out / 'report.md'}")
    code = EXIT_OK if not run.stopped_reason else EXIT_FAIL
    if args.baseline:
        result = compare(
            report,
            EvalReport.load(args.baseline),
            RegressionThresholds(max_rate_drop=args.max_drop),
        )
        (out / "regression.md").write_text(result.render_markdown(), encoding="utf-8")
        print(result.render_markdown())
        if result.regressed:
            code = EXIT_REGRESSION
    return code


def cmd_slam_eval(args: argparse.Namespace) -> int:
    from emb_mapping.trajectory import evaluate, read_tum

    metrics = evaluate(
        read_tum(args.gt),
        read_tum(args.est),
        align_mode=args.align,
        max_diff_s=args.max_diff,
        offset_s=args.offset,
        rpe_delta=args.delta,
    )
    d = metrics.to_dict()
    if args.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        a, rt, rr = metrics.ate_m, metrics.rpe_trans_m, metrics.rpe_rot_deg
        print(
            f"关联 {metrics.matched} / 真值 {metrics.gt_poses}"
            f"（覆盖率 {metrics.tracking_coverage:.1%}），轨迹长度 {metrics.gt_length_m:.2f} m"
        )
        print(
            f"ATE  (m)  : rmse {a.rmse:.4f}  mean {a.mean:.4f}  median {a.median:.4f}  max {a.max:.4f}"
        )
        print(f"RPE  (m)  : rmse {rt.rmse:.4f}  mean {rt.mean:.4f}  (delta={args.delta})")
        print(f"RPE  (deg): rmse {rr.rmse:.4f}  mean {rr.mean:.4f}")
        if args.align == "sim3":
            print(f"尺度：{metrics.scale:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return EXIT_OK


def cmd_data_check(args: argparse.Namespace) -> int:
    from emb_data.episode import iter_episode_dirs, read_episode
    from emb_data.quality import QualityThresholds, check_episode
    from emb_data.splits import check_no_leakage, coverage, split_by_group

    th = (
        QualityThresholds.from_dict(load_yaml(Path(args.thresholds)))
        if args.thresholds
        else QualityThresholds()
    )
    reports, metas = [], []
    for d in iter_episode_dirs(args.root):
        ep = read_episode(d, load_images=not args.skip_images)
        metas.append(ep.meta)
        rep = check_episode(ep, th)
        reports.append(rep)
        if not rep.ok or args.verbose:
            for issue in rep.issues:
                print(f"[{issue.severity}] {rep.episode_id} {issue.code}: {issue.message}")
    bad = [r.episode_id for r in reports if not r.ok]
    print(f"共 {len(reports)} 条，未通过 {len(bad)} 条")
    print(coverage(metas).render_markdown())
    result: dict[str, Any] = {"reports": [r.to_dict() for r in reports], "rejected": bad}
    if args.split:
        good = [m for m in metas if m.episode_id not in set(bad)]
        split = split_by_group(
            good,
            val_fraction=args.val_fraction,
            unseen_objects=[s for s in args.unseen_objects.split(",") if s],
            unseen_positions=[s for s in args.unseen_positions.split(",") if s],
            seed=args.seed,
        )
        leaks = check_no_leakage(good, split)
        if leaks:
            for p in leaks:
                print(f"[error] 划分泄漏：{p}")
            return EXIT_FAIL
        print(
            f"划分：train {len(split.train)} / val {len(split.val)} / "
            f"test {len(split.test)} / excluded {len(split.excluded)}"
        )
        result["split"] = split.to_dict()
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return EXIT_OK if not bad else EXIT_FAIL


def _maybe_start_estop(args: argparse.Namespace, session: Any) -> Any:
    """真机（`sim: false`）默认启用键盘软件急停；`--no-estop` 关闭（例如无终端的脚本运行）。"""
    if session.is_sim or getattr(args, "no_estop", False):
        return None
    from emb_safety.estop import KeyboardEStopListener

    listener = KeyboardEStopListener(session.make_estop(), key="e")
    listener.start()
    return listener


def _run_teleop(args: argparse.Namespace, record_out: Path | None) -> int:
    from emb_apps.build import build_session
    from emb_data.episode import EpisodeRecorder, file_digest
    from emb_data.schema import EpisodeMeta
    from emb_skills.loop import ControlLoop

    cfg, root = _load(args)
    session = build_session(cfg, root, with_policy=True)
    if session.policy is None:
        session.close()
        raise ConfigError("需要 policy 配置")
    loop = ControlLoop(session.robot, session.policy, session.safety, session.clock, session.loop)
    count = 0
    estop = None
    try:
        session.robot.connect()
        estop = _maybe_start_estop(args, session)
        while True:
            recorder = EpisodeRecorder(action_arms=tuple(session.safety)) if record_out else None
            if not args.yes:
                prompt = (
                    "回车开始下一条（q 退出）：" if record_out else "回车开始遥操作（q 退出）："
                )
                if input(prompt).strip().lower() == "q":
                    break
            print(f"遥操作中，最长 {session.loop.timeout_s:.0f} s；Ctrl-C 提前结束本条")
            try:
                result = loop.run(record_hook=recorder.record if recorder else None)
                print(f"结束：{result.status.value} {result.reason}，{result.steps} 步")
            except KeyboardInterrupt:
                print("本条已中断，机械臂保持当前位置")
                result = None
            if result is not None and result.reason.startswith("safety_estop"):
                # 急停后不继续采集：必须人工确认现场后重新启动程序（real-robot-safety.md 第 4 节）
                print(f"安全急停：{result.reason}。本条不保存，程序退出；确认现场安全后重新启动")
                break
            if recorder is not None and record_out is not None and recorder.num_frames > 1:
                ok = args.yes or input("本条是否成功？[y/N]：").strip().lower() == "y"
                eid = f"{args.prefix}{datetime.now().strftime('%Y%m%d_%H%M%S')}_{count:03d}"
                calib = (
                    {p.name: file_digest(p) for p in (root / "calib").glob("*.yaml")}
                    if (root / "calib").is_dir()
                    else {}
                )
                meta = EpisodeMeta(
                    episode_id=eid,
                    task=args.task,
                    robot=str(cfg.get("name", "")),
                    fps=session.loop.control_hz,
                    num_frames=recorder.num_frames,
                    success=ok,
                    object_id=args.object_id,
                    position_id=args.position_id,
                    lighting=args.lighting,
                    operator=args.operator,
                    state_keys=tuple(session.robot.arms),
                    action_names=session.robot.action_names,
                    calibration=calib,
                )
                path = recorder.save(record_out, meta)
                count += 1
                print(
                    f"已保存 {path}（第 {count} 条）；每 20 条请回放检查一次相机和标定（方案 9.1.3）"
                )
            if args.yes:
                break
    finally:
        if estop is not None:
            estop.stop()
        session.close()
    return EXIT_OK


def cmd_teleop(args: argparse.Namespace) -> int:
    return _run_teleop(args, None)


def cmd_record(args: argparse.Namespace) -> int:
    return _run_teleop(args, Path(args.out))


def cmd_serve_policy(args: argparse.Namespace) -> int:
    from emb_apps.build import build_session
    from emb_inference.server import PolicyServer

    cfg, root = _load(args)
    session = build_session(cfg, root, with_policy=True)
    if session.policy is None:
        raise ConfigError("需要 policy 配置")
    token = os.environ.get(args.token_env, "")
    ssl_ctx = None
    if args.tls_cert:
        from emb_core.tls import server_context

        ssl_ctx = server_context(args.tls_cert, args.tls_key, args.tls_client_ca or None)
    server = PolicyServer(
        session.policy, host=args.host, port=args.port, token=token, ssl_context=ssl_ctx
    )
    print(
        f"推理服务监听 {server.address}；{'已' if token else '未'}设置令牌；"
        f"{'TLS' + ('（mTLS）' if args.tls_client_ca else '') if ssl_ctx else '明文'}。Ctrl-C 退出"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return EXIT_OK


def cmd_serve_robot(args: argparse.Namespace) -> int:
    """整机常驻服务（仿真 / 真机相同，由实验配置决定）。Ctrl-C 或 SIGTERM 安全停机（先急停再断开设备）。

    装配统一走 `emb_apps.assembly.assemble(profile="service")`（评测 / 长稳 / ROS 用同一函数）。
    """
    import signal

    from emb_apps.assembly import AssemblyOptions, assemble
    from emb_apps.build import build_session
    from emb_apps.robot_service import make_http_server
    from emb_apps.selfcheck import calibration_files, run_self_check
    from emb_core.types import Pose2D

    cfg, root = _load(args)
    nav_name = cfg.get("nav")
    if not nav_name:
        raise ConfigError("serve-robot 需要实验配置中的 nav（configs/nav/<名>.yaml）")
    from emb_core.config import load_nav

    nav_cfg = load_nav(root, str(nav_name))
    token = os.environ.get(args.token_env, "")
    session = build_session(cfg, root, with_policy=False)
    asm = None
    try:
        session.robot.connect()

        def self_check() -> tuple[bool, str]:
            if args.skip_self_check or session.is_sim:
                return True, "skipped"
            rep = run_self_check(
                session.robot,
                session.safety,
                calibration_files(root, cfg),
                samples=10,
                fps_by_stamp=True,  # 这里只在真机上运行（仿真已跳过）
            )
            session.robot.connect()  # 自检结束会断开设备，重新连接
            return rep.ok, rep.render()

        init = None
        if args.initial_pose:
            x, y, yaw = (float(v) for v in args.initial_pose.split(","))
            init = Pose2D(x, y, yaw)
        opts = AssemblyOptions(
            fused_localizer=not args.no_fused_localizer,
            supervisor=not args.no_supervisor,
            safety_socket=args.safety_socket or "",
            generalist=bool(args.generalist),
            llm_url=args.llm_url or "",
            llm_model=args.llm_model or "",
            flight_recorder=None if not args.no_flight_recorder else False,
            telemetry=args.telemetry or None,
            token=token,
            version=_version(),
            skip_self_check=bool(args.skip_self_check),
            initial_pose=init,
            # 监督心跳超时：真机默认 2 s；仿真实验可在 supervisor.heartbeat_timeout_s 放宽（开发机满载时仿真线程会停顿几秒，
            # S3 演练 10-29 实测：负载 30 时空闲机器人被看门狗锁存为 estop）。真机配置不要放宽。
            supervisor_heartbeat_timeout_s=float(
                dict(cfg.get("supervisor") or {}).get("heartbeat_timeout_s", 2.0)
            ),
        )
        if not session.is_sim and opts.supervisor_heartbeat_timeout_s > 2.0:
            raise ConfigError("真机的监督心跳超时不能超过 2 s（supervisor.heartbeat_timeout_s）")
        asm = assemble(session, cfg, nav_cfg, root, "service", opts, self_check)
        service = asm.service
        from emb_apps.build_info import build_info

        bi = build_info()
        print(
            f"版本 {bi['version']}（提交 {bi['commit'] or '未知'}{'，有未提交改动' if bi['dirty'] else ''}）"
            f"  装配指纹 {asm.fingerprint()}\n装配清单：\n" + asm.render_manifest(),
            flush=True,
        )
        ok_boot = service.boot()
        # 迭代 v47：结构化启动报告（上次启动开了什么、成功与否），写进数据目录，诊断包与售后查询用
        from emb_apps.startup_report import write_startup_report

        rep_path = write_startup_report(
            Path(os.environ.get("EMB_DATA_DIR", "outputs")),
            asm,
            ok_boot,
            args.experiment if hasattr(args, "experiment") else "",
        )
        print(f"启动报告 {rep_path}", flush=True)
        if service.ota is not None:
            # 新版本首次启动：自检 + 重定位通过才确认，否则回滚到上一个版本
            note = service.ota.on_boot(ok_boot)
            if note != "none":
                print(f"OTA：{note}", flush=True)
        service.start()
        ssl_ctx = None
        if args.tls_cert:
            from emb_core.tls import server_context

            ssl_ctx = server_context(args.tls_cert, args.tls_key, args.tls_client_ca or None)
        server = make_http_server(
            service, args.host, args.port, token, asm.product["accounts"], ssl_ctx
        )

        def _term(*_a: Any) -> None:
            server.shutdown()

        signal.signal(signal.SIGTERM, _term)
        scheme = "https" if ssl_ctx is not None else "http"
        acc = asm.product["accounts"]
        tele = next((e.detail for e in asm.entries if e.name == "telemetry"), "")
        print(
            f"机器人服务 {scheme}://{args.host}:{args.port}  状态 {service.state.value}  "
            f"{'已' if token else '未'}设置令牌  账号 {len(acc.users) if acc else 0} 个  遥测 {tele}\n"
            f"操作员控制台：浏览器打开 {scheme}://{args.host}:{args.port}/ ，登录或输入令牌连接",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        if asm is not None:
            # 迭代 v45：先停车 → 急停锁存 → 停服务与心跳 / 监督线程；设备随后由 session.close() 断开
            print("停机：" + " → ".join(asm.shutdown("shutdown")), flush=True)
        session.close()
        try:
            session.robot.disconnect()
        except Exception:
            pass
    return EXIT_OK


def cmd_replay(args: argparse.Namespace) -> int:
    """开环回放录制的 episode，比较策略输出与录制动作（回放测试，方案 8.0.8）。"""
    from emb_apps.build import build_session
    from emb_data.episode import iter_episode_dirs, read_episode
    from emb_eval.replay import replay

    cfg, root = _load(args)
    with build_session(cfg, root, with_policy=True) as session:
        if session.policy is None:
            raise ConfigError("需要 policy 配置")
        joint_names = {name: arm.joint_names for name, arm in session.robot.arms.items()}
        src = Path(args.episodes)
        dirs = [src] if (src / "meta.json").is_file() else list(iter_episode_dirs(src))
        rows = []
        for d in dirs[: args.limit]:
            r = replay(
                session.policy,
                read_episode(d, load_images=True),
                joint_names,
                session.loop.policy_period_s,
                session.loop.executor_mode,
                args.divergence,
            )
            rows.append(r.to_dict())
            div = "无" if r.first_divergence is None else f"第 {r.first_divergence} 帧"
            print(
                f"{r.episode_id}: 平均误差 {r.stats['mean_error_rad']:.4f} rad，"
                f"最大 {r.stats['max_error_rad']:.4f} rad，首次偏离 {div}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    worst = max((r["max_error_rad"] for r in rows), default=0.0)
    return EXIT_OK if worst <= args.fail_above else EXIT_FAIL


def cmd_self_check(args: argparse.Namespace) -> int:
    from emb_apps.build import build_session
    from emb_apps.selfcheck import calibration_files, run_self_check

    cfg, root = _load(args)
    session = build_session(cfg, root, with_policy=False)
    rep = run_self_check(
        session.robot,
        session.safety,
        calibration_files(root, cfg),
        min_rate_hz=args.min_rate,
        min_fps=args.min_fps,
        fps_by_stamp=not session.is_sim,
    )
    print(rep.render())
    return EXIT_OK if rep.ok else EXIT_FAIL


def cmd_plan(args: argparse.Namespace) -> int:
    from emb_task.catalog import SkillCatalog, validate_plan
    from emb_task.rule_planner import RuleBasedPlanner

    catalog = SkillCatalog.load(args.catalog)
    rules = load_yaml(Path(args.rules))
    planner = RuleBasedPlanner(rules.get("rules", []), rules.get("aliases"))
    plan = planner.plan(args.instruction, {})
    final_state = validate_plan(plan, catalog, {})
    for i, s in enumerate(plan.steps, start=1):
        print(f"{i}. {s.skill} {json.dumps(dict(s.args), ensure_ascii=False)}")
    print(f"校验通过，结束状态：{final_state}")
    return EXIT_OK


# ---------------------------------------------------------------- 参数


def _add_tls(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--tls-cert", default=os.environ.get("EMB_TLS_CERT", ""), help="服务端证书（PEM）；启用 TLS"
    )
    p.add_argument("--tls-key", default=os.environ.get("EMB_TLS_KEY", ""), help="服务端私钥（PEM）")
    p.add_argument(
        "--tls-client-ca",
        default=os.environ.get("EMB_TLS_CLIENT_CA", ""),
        help="客户端 CA：给出时要求客户端证书（mTLS）",
    )


def _version() -> str:
    from emb_apps.build_info import build_info

    return str(build_info()["version"])


def cmd_user_add(args: argparse.Namespace) -> int:
    """交互式输入口令（不回显，不进 shell 历史）。"""
    import getpass

    from emb_apps.accounts import Accounts

    pw = getpass.getpass(f"{args.name} 的口令（至少 8 位）：")
    if pw != getpass.getpass("再输入一次："):
        print("两次输入不一致", file=sys.stderr)
        return EXIT_USAGE
    acc = Accounts(Path(args.data_dir) / "product" / "users.json")
    try:
        acc.add_user(args.name, pw, args.role, by="cli")
    except ValueError as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"已添加 {args.name}（{args.role}）")
    return EXIT_OK


def _add_experiment(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-estop", action="store_true", help="真机上不启用键盘软件急停（不推荐）")
    p.add_argument(
        "--experiment", "-e", required=True, help="configs/experiment/ 下的名称或 yaml 路径"
    )
    p.add_argument("--config-root", default=None, help="配置根目录（默认向上查找 configs/）")
    p.add_argument("overrides", nargs="*", help="配置覆盖 key=value")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emb", description="低成本移动操作机器人工具集")
    parser.add_argument("--log-level", default=os.environ.get("EMB_LOG_LEVEL", "INFO"))
    parser.add_argument("--log-json", action="store_true", help="日志输出为 JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="列出已注册的组件").set_defaults(func=cmd_info)

    p = sub.add_parser("eval", help="按评测协议运行评测并生成报告")
    _add_experiment(p)
    p.add_argument("--out", default=None, help="输出目录（默认 outputs/<日期>/<时间>_<实验名>）")
    p.add_argument("--baseline", default=None, help="基线 report.json，用于回归对比")
    p.add_argument(
        "--max-drop", type=float, default=0.10, help="成功率下降多少视为回归（配合显著性检验）"
    )
    p.add_argument(
        "--record-failures", action="store_true", help="保存失败试验的完整 episode 供回放"
    )
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("slam-eval", help="轨迹评测（TUM 格式，ATE / RPE）")
    p.add_argument("--gt", required=True)
    p.add_argument("--est", required=True)
    p.add_argument("--align", default="se3", choices=["none", "origin", "se3", "sim3"])
    p.add_argument("--max-diff", type=float, default=0.02, help="时间戳关联最大差值（秒）")
    p.add_argument("--offset", type=float, default=0.0, help="加到估计轨迹时间戳上的偏移（秒）")
    p.add_argument("--delta", type=int, default=1, help="RPE 帧间隔")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_slam_eval)

    p = sub.add_parser("data-check", help="数据质检、覆盖统计、防泄漏划分")
    p.add_argument("--root", required=True)
    p.add_argument("--thresholds", default=None, help="质检阈值 yaml")
    p.add_argument("--skip-images", action="store_true")
    p.add_argument("--split", action="store_true", help="同时生成 train / val / test 划分")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--unseen-objects", default="", help="逗号分隔，全部进 test")
    p.add_argument("--unseen-positions", default="", help="逗号分隔的位置 ID，全部进 test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--verbose", "-v", action="store_true")
    p.set_defaults(func=cmd_data_check)

    for name, func, helptext in (
        ("teleop", cmd_teleop, "主从臂遥操作（真机，走安全链）"),
        ("record", cmd_record, "遥操作并录制 episode"),
    ):
        p = sub.add_parser(name, help=helptext)
        _add_experiment(p)
        p.add_argument("--yes", action="store_true", help="非交互模式：只运行一条（测试 / 脚本用）")
        if name == "record":
            p.add_argument("--out", required=True)
            p.add_argument("--task", required=True, help="语言指令")
            p.add_argument("--object-id", required=True)
            p.add_argument("--position-id", required=True)
            p.add_argument("--lighting", default="unknown")
            p.add_argument("--operator", default=os.environ.get("USER", "unknown"))
            p.add_argument("--prefix", default="ep_")
        p.set_defaults(func=func)

    p = sub.add_parser(
        "serve-robot", help="机器人常驻服务：状态机 + 任务队列 + 操作员 HTTP API（ADR-0022）"
    )
    _add_experiment(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--token-env", default="EMB_ROBOT_TOKEN", help="从该环境变量读取 API 令牌")
    p.add_argument(
        "--telemetry", default=None, help="遥测输出（默认 $EMB_DATA_DIR/robot_logs/<日期>.jsonl）"
    )
    p.add_argument(
        "--initial-pose", default=None, help="开机初始位姿 x,y,yaw（默认按命名地点候选重定位）"
    )
    p.add_argument("--skip-self-check", action="store_true", help="跳过开机自检（仅仿真调试）")
    p.add_argument(
        "--generalist",
        action="store_true",
        help="启用通用能力层（ADR-0023）：自由说法、开放词汇物体、场景图、追问",
    )
    p.add_argument(
        "--llm-url",
        default="",
        help="可选：OpenAI 兼容接口（本机 http://127.0.0.1 或 https），听不懂的说法交给大模型",
    )
    p.add_argument("--llm-model", default="qwen2.5-7b-instruct")
    p.add_argument("--no-supervisor", action="store_true", help="不启用安全监督（仅调试）")
    p.add_argument("--safety-socket", default="", help="独立安全监督进程的 UDS 路径（真机推荐）")
    p.add_argument("--no-fused-localizer", action="store_true", help="不用 EKF 融合定位（对照组）")
    p.add_argument(
        "--no-flight-recorder",
        action="store_true",
        help="不保存失败现场（默认保存到 $EMB_DATA_DIR/flight_records，只存本机）",
    )
    _add_tls(p)
    p.set_defaults(func=cmd_serve_robot)

    p = sub.add_parser("user-add", help="添加控制台账号（viewer / user / operator / admin）")
    p.add_argument("name")
    p.add_argument("--role", default="user", choices=["viewer", "user", "operator", "admin"])
    p.add_argument("--data-dir", default=os.environ.get("EMB_DATA_DIR", "outputs"))
    p.set_defaults(func=cmd_user_add)

    p = sub.add_parser("serve-policy", help="把策略暴露为推理服务（默认只监听本机）")
    _add_experiment(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7450)
    p.add_argument("--token-env", default="EMB_INFERENCE_TOKEN")
    _add_tls(p)
    p.set_defaults(func=cmd_serve_policy)

    p = sub.add_parser("replay", help="开环回放录制的 episode，比较策略输出与录制动作")
    _add_experiment(p)
    p.add_argument("--episodes", required=True, help="单个 episode 目录，或包含多个 episode 的目录")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--divergence", type=float, default=0.1, help="判为偏离的最大关节误差（rad）")
    p.add_argument(
        "--fail-above", type=float, default=float("inf"), help="最大误差超过该值时退出码为 1"
    )
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("self-check", help="真机自检（不下发运动指令）")
    _add_experiment(p)
    p.add_argument("--min-rate", type=float, default=30.0)
    p.add_argument("--min-fps", type=float, default=25.0)
    p.set_defaults(func=cmd_self_check)

    p = sub.add_parser("plan", help="用规则规划器解析一条指令并校验")
    p.add_argument("--catalog", required=True)
    p.add_argument("--rules", required=True)
    p.add_argument("instruction")
    p.set_defaults(func=cmd_plan)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level, args.log_json)
    t0 = time.perf_counter()
    try:
        code = int(args.func(args))
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return EXIT_USAGE
    except EmbError as exc:
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAIL
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return EXIT_FAIL
    _log.debug("done", extra={"fields": {"elapsed_s": round(time.perf_counter() - t0, 3)}})
    return code


if __name__ == "__main__":
    sys.exit(main())
