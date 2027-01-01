#!/usr/bin/env bash
# R48：逐个构建 WDH-1 产品家族（用户手动执行，耗时较长）
#   bash tools/build_family.sh                 # 全部变体，工程产物 + 主图 + 报告
#   bash tools/build_family.sh --draft         # 低分辨率
#   VARIANTS="wdh1-diff wdh1-fold" bash tools/build_family.sh
set -u
cd "$(dirname "$0")/.."
ALL_VARIANTS=$(python3 -c "import wdh1_variants as v; print(' '.join(v.VARIANTS))")
VARIANTS=${VARIANTS:-$ALL_VARIANTS}
EXTRA=("$@")
mkdir -p _scratch
for v in $VARIANTS; do
  echo "=== $v ==="
  blender -b -P build_robot.py -- --variant "$v" --check --export --render --shots \
      --report "${EXTRA[@]}" > "_scratch/family_$v.log" 2>&1
  echo "exit=$?  log=_scratch/family_$v.log"
  grep -E "干涉检查|URDF|Traceback|Error" "_scratch/family_$v.log" | tail -12
done
python3 tools/family_compare.py
