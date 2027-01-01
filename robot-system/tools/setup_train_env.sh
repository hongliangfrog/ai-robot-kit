#!/usr/bin/env bash
# 建训练 / 导出环境（learning-deploy-plan A5）：默认 $EMB_TRAIN_VENV（tools/env.sh）
#
#   bash tools/setup_train_env.sh            # 创建（已存在则增量安装）；有锁定文件时按锁定版本装
#   bash tools/setup_train_env.sh --freeze   # 把当前环境的实际版本写回 tools/requirements-train.lock
#
# 和主环境（.venv）分开：torch / lerobot 很重，也不该进闸门的快速测试。
# 工作区包以可编辑方式装进来，训练、导出、闭环评测都在这个环境里跑。
#
# 两个文件：
#   requirements-train.txt  —— 直接依赖（人改这个）；torch / torchvision 的 +cu126 版本也在这里
#   requirements-train.lock —— 全部传递依赖的实际版本（--freeze 生成，不手改）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/tools/env.sh"     # 缓存放 /data（根分区快满了）
# PyPI 镜像：清华源下载大文件时会卡住，默认阿里云；pypi.nvidia.com 本机连不上
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"
VENV="$EMB_TRAIN_VENV"
REQ="$ROOT/tools/requirements-train.txt"
LOCK="$ROOT/tools/requirements-train.lock"
export VIRTUAL_ENV="$VENV"

if [ "${1:-}" = "--freeze" ]; then
  {
    echo "# 训练环境锁定文件：$VENV 实际验证过的全部版本（bash tools/setup_train_env.sh --freeze 生成，不手改）。"
    echo "# 不含 torch / torchvision（从 PyTorch 官方源单独装 +cu126，见 requirements-train.txt）和本仓库的可编辑包。"
    uv pip freeze | grep -vE '^(torch|torchvision)==|^-e |^emb-|@ file://'
  } > "$LOCK"
  echo "已写入 $LOCK（$(grep -vc '^#' "$LOCK") 个包）"
  exit 0
fi

TORCH_INDEX="$(sed -n 's/^--extra-index-url //p' "$REQ")"
[ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
# 1) torch / torchvision 只从 PyTorch 官方源取 +cu126 构建，不带依赖：
#    官方源把 nvidia-* 依赖指向 pypi.nvidia.com，本机连不上
mapfile -t torch_pins < <(grep -E '^torch(vision)?==' "$REQ")
uv pip install --no-deps --index-url "$TORCH_INDEX" "${torch_pins[@]}"
if [ -f "$LOCK" ]; then
  # 2a) 有锁定文件：其余全部按锁定版本装（含 torch 的 nvidia-* 运行库）
  uv pip install -r "$LOCK"
else
  # 2b) 没有锁定文件：torch 的依赖 + 直接依赖，由解析器选版本
  "$VENV/bin/python" -c "from importlib.metadata import requires; print('\n'.join(requires('torch') or []))" \
    | grep -v 'extra ==' > "${TMPDIR:-/tmp}/torch-deps.txt"
  uv pip install -r "${TMPDIR:-/tmp}/torch-deps.txt"
  grep -vE '^(--extra-index-url|torch(vision)?==)' "$REQ" > "${TMPDIR:-/tmp}/train-rest.txt"
  uv pip install -r "${TMPDIR:-/tmp}/train-rest.txt"
fi
pkgs=()
for p in emb_core emb_safety emb_hal emb_policies emb_skills emb_task emb_eval emb_data emb_mapping emb_inference emb_apps; do
  pkgs+=(-e "$ROOT/packages/$p")
done
uv pip install --no-deps "${pkgs[@]}"

"$VENV/bin/python" - <<'EOF'
import torch, lerobot, onnx, onnxruntime, mujoco
ok = torch.cuda.is_available()
print(f"torch {torch.__version__}  cuda={ok}  "
      f"{torch.cuda.get_device_name(0) + ' sm_%d%d' % torch.cuda.get_device_capability(0) if ok else ''}")
print(f"lerobot {lerobot.__version__}  onnx {onnx.__version__}  onnxruntime {onnxruntime.__version__}  mujoco {mujoco.__version__}")
if ok:
    x = torch.randn(256, 256, device="cuda")
    print("cuda matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
EOF
