#!/usr/bin/env bash
# 示教 → 划分 → LeRobot 数据集（learning-deploy-plan B2 / B3）。整个脚本是一件重活，用 tools/env.sh 的 heavy 排队：
#   source tools/env.sh && heavy kiro-act-data 6G bash tools/run_act_data.sh living_room_v2
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/tools/env.sh"
NAME="${1:?数据集名，如 living_room_v2}"
P="$EMB_TRAIN_PY"
EP="$EMB_DATA_DIR/episodes/$NAME"
SPLIT="$EMB_DATA_DIR/splits/$NAME.json"
mkdir -p "$EMB_DATA_DIR/splits" "$EMB_DATA_DIR/lerobot"
# 质检 + 划分。data-check 按位置 ID 分组防泄漏，v2 示教只有一个位置 ID（train_region，区域内连续随机），
# 所以再按 episode 随机抽 VAL_FRACTION 进验证集（分布外区域不进数据集，只在闭环评测里用）。
"$ROOT/.venv/bin/python" "$ROOT/tools/emb.py" data-check --root "$EP" --split --seed 0 --out "$SPLIT" | tail -2
"$ROOT/.venv/bin/python" - "$SPLIT" "${VAL_FRACTION:-0.1}" <<'EOF2'
import json, random, sys
path, frac = sys.argv[1], float(sys.argv[2])
d = json.load(open(path))
sp = d["split"]
if not sp["val"]:
    ids = sorted(sp["train"])
    random.Random(0).shuffle(ids)
    k = max(1, round(len(ids) * frac))
    sp["val"], sp["train"] = sorted(ids[:k]), sorted(ids[k:])
    sp["note"] = f"val 按 episode 随机抽取 {frac:.0%}（seed 0）：只有一个位置 ID，按位置分组无法划分"
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=1)
print(f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])} / excluded {len(sp.get('excluded', []))}")
EOF2
# 验证集只用于离线误差、ONNX 一致性和量化校准之外的对照，导出前 VAL_EXPORT_LIMIT 条即可（导出约 13 s / 条）
for subset in train val; do
  out="$EMB_DATA_DIR/lerobot/${NAME}_$subset"
  rm -rf "$out"
  limit=0; [ "$subset" = val ] && limit="${VAL_EXPORT_LIMIT:-10}"
  "$P" "$ROOT/tools/export_lerobot.py" --episodes "$EP" --split "$SPLIT" --subset "$subset" --limit "$limit" \
    --repo-id "local/${NAME}_$subset" --out "$out" > "$out.export.log" 2>&1 || { tail -20 "$out.export.log"; exit 1; }
  tail -1 "$out.export.log"
done
