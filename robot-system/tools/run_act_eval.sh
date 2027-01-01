#!/usr/bin/env bash
# ACT 闭环评测套件（learning-deploy-plan B6 / B7 / C2 / C3 / C4）。每个评测经 tools/env.sh 的 heavy 函数排队。
#
#   bash tools/run_act_eval.sh <套件> [<套件> ...]
#
# 套件：
#   expert     脚本专家（上限参考）：train_region / ood_far 各 50 次 + dr_light 50 次
#   act        ACT PyTorch：同上三组
#   ablation   执行方式消融（train_region 50 次）：整块执行完再推理（LeRobot 默认）、每步推理 + 时间集成
#   deploy     部署版（train_region 50 次）：ONNX Python FP32、C++ FP32、C++ INT8（动态 / 静态三种校准 / 只量化 Conv / 只量化 MatMul）
#
# dr_light：训练区域内采样，但光照扰动从 ±20%（训练时的域随机化）加大到 ±50%，看视觉策略对光照的鲁棒性。
# 结果：outputs/act_eval/<名>/report.json + run_manifest.json；汇总：python tools/summarize_act_eval.py
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/tools/env.sh"
P="$EMB_TRAIN_PY"
OUT="$ROOT/outputs/act_eval"
M="$EMB_DATA_DIR/models/act_living_room"
TRIALS="${TRIALS:-50}"
TRAIN_ONLY="task.protocol.conditions=[{name: train_region, params: {object_xy_m: [2.36, 8.60], object_noise_m: 0.04, object_yaw_noise_rad: 0.3}}]"
DR_LIGHT="task.protocol.conditions=[{name: dr_light, params: {object_xy_m: [2.36, 8.60], object_noise_m: 0.04, object_yaw_noise_rad: 0.3}}]"
LIGHT="robot.arms.main.scene.light_jitter=0.5"

run() {  # run <名> <实验> [覆盖...]
  local name="$1" exp="$2"
  shift 2
  if [ -f "$OUT/$name/report.json" ] && [ -z "${FORCE:-}" ]; then
    echo "跳过 $name（已有结果；FORCE=1 重跑）"
    return 0
  fi
  rm -rf "$OUT/$name"
  mkdir -p "$OUT"
  echo "== $name"
  heavy "kiro-eval-$name" 6G "$P" "$ROOT/tools/emb.py" eval -e "$exp" --out "$OUT/$name" \
    "task.protocol.trials_per_condition=$TRIALS" "$@" > "$OUT/$name.log" 2>&1 || true
  # 代码 / 模型 sha256 / 环境，写进结果目录（tools/run_manifest.py）
  [ -f "$OUT/$name/report.json" ] && "$P" "$ROOT/tools/run_manifest.py" "$OUT/$name" > /dev/null
  grep -E '总体|^  [a-z_]+:' "$OUT/$name.log" | tail -4 || true
}

for suite in "$@"; do
  case "$suite" in
    expert)
      run expert living_room_expert_v2
      run expert_dr_light living_room_expert_v2 "$DR_LIGHT" "$LIGHT"
      ;;
    act)
      run act living_room_act
      run act_dr_light living_room_act "$DR_LIGHT" "$LIGHT"
      ;;
    ablation)
      run act_exec_full_chunk living_room_act "$TRAIN_ONLY" loop.policy_period_s=3.3333333
      run act_temporal_ensemble living_room_act "$TRAIN_ONLY" loop.policy_period_s=0.0333333 \
        loop.executor_mode=ensemble loop.ensemble_k=0.01
      ;;
    deploy)
      run onnx_python_fp32 living_room_act_onnx "$TRAIN_ONLY" policy.impl=python
      run cpp_fp32 living_room_act_onnx "$TRAIN_ONLY" policy.impl=cpp
      for v in int8_dynamic int8_static_minmax int8_static_entropy int8_static_percentile int8_conv_only int8_matmul_only; do
        [ -f "$M/act_$v.onnx" ] && run "cpp_$v" living_room_act_onnx "$TRAIN_ONLY" policy.impl=cpp \
          "policy.model_path=$M/act_$v.onnx"
      done
      ;;
    *) echo "未知套件 $suite" >&2; exit 2 ;;
  esac
done
