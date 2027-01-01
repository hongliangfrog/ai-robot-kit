#!/usr/bin/env bash
# 示教条数消融（learning-deploy-plan B7）：同样 20k 步，示教 50 / 150 / 417 条（417 条取主训练的 20k 检查点）。
# 评测：train_region 50 次。结果：outputs/act_eval/data_<n>/。重活经 tools/env.sh 的 heavy 函数排队（工作区有 .agents/heavy.sh 时）。
#   bash tools/run_act_data_ablation.sh [50 150]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/tools/env.sh"
P="$EMB_TRAIN_PY"
STEPS="${STEPS:-20000}"
SPLIT="$EMB_DATA_DIR/splits/living_room_v2.json"
TRAIN_ONLY="task.protocol.conditions=[{name: train_region, params: {object_xy_m: [2.36, 8.60], object_noise_m: 0.04, object_yaw_noise_rad: 0.3}}]"
OUT="$ROOT/outputs/act_eval"
mkdir -p "$OUT"

evaluate() {  # evaluate <名> <权重目录>
  [ -f "$OUT/$1/report.json" ] && return 0
  heavy "kiro-eval-$1" 6G "$P" "$ROOT/tools/emb.py" eval -e living_room_act --out "$OUT/$1" \
    task.protocol.trials_per_condition=50 "$TRAIN_ONLY" "policy.pretrained_path=$2" > "$OUT/$1.log" 2>&1 || true
  [ -f "$OUT/$1/report.json" ] && "$P" "$ROOT/tools/run_manifest.py" "$OUT/$1" > /dev/null
  grep -E '总体' "$OUT/$1.log" || true
}

# 417 条（全部训练集）：主训练 60k 步里第 20k 步的检查点
evaluate data_417_20k "$EMB_DATA_DIR/runs/act_living_room/train/checkpoints/020000/pretrained_model"

for n in "${@:-50 150}"; do
  for k in $n; do
    ds="$EMB_DATA_DIR/lerobot/living_room_v2_train_$k"
    run="$EMB_DATA_DIR/runs/act_living_room_n$k"
    if [ ! -f "$ds/emb_export.json" ]; then
      rm -rf "$ds"
      heavy "kiro-export-$k" 6G "$P" "$ROOT/tools/export_lerobot.py" --episodes "$EMB_DATA_DIR/episodes/living_room_v2" \
        --split "$SPLIT" --subset train --limit "$k" --repo-id "local/living_room_v2_train_$k" --out "$ds" \
        > "$ds.export.log" 2>&1
    fi
    if [ ! -d "$run/train/checkpoints/last" ]; then
      rm -rf "$run"
      heavy "kiro-train-n$k" 8G "$P" "$ROOT/tools/train_lerobot.py" --policy act \
        --dataset-repo-id "local/living_room_v2_train_$k" --dataset-root "$ds" --split "$SPLIT" --out "$run" \
        --steps "$STEPS" --batch-size 8 -- --policy.device=cuda --log_freq=1000 --save_freq="$STEPS" \
        --wandb.enable=false --num_workers=4 > "$run.log" 2>&1
    fi
    evaluate "data_${k}_20k" "$run/train/checkpoints/last/pretrained_model"
  done
done
