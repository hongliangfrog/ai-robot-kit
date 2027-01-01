# 本机路径的唯一来源：脚本和工具只读这里导出的变量，不再各自写死路径。用法：source tools/env.sh
#
# 覆盖顺序：已在环境里设置的变量 > 仓库根目录的 .env（KEY=VALUE，被 git 忽略）> 下面的默认值。
# 默认布局：/data 存在且可写时放 /data（开发机系统盘只剩几 GB），否则放 $HOME（换电脑直接能用）。
_EMB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$_EMB_ROOT/.env" ]; then
  set -a
  # shellcheck source=/dev/null
  . "$_EMB_ROOT/.env"
  set +a
fi
if [ -z "${EMB_BASE_DIR:-}" ]; then
  if [ -d /data ] && [ -w /data ]; then EMB_BASE_DIR=/data; else EMB_BASE_DIR="$HOME"; fi
fi
export EMB_BASE_DIR
export EMB_DATA_DIR="${EMB_DATA_DIR:-$EMB_BASE_DIR/emb_data}"        # 数据集、权重、模型、划分
export EMB_CACHE_DIR="${EMB_CACHE_DIR:-$EMB_BASE_DIR/cache}"         # uv、ONNX Runtime 预编译包等下载缓存
export HF_HOME="${HF_HOME:-$EMB_DATA_DIR/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$EMB_CACHE_DIR/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$EMB_CACHE_DIR/uv-python}"
# 主环境：仓库内 .venv（make setup / uv sync 装到这里，闸门和 CI 也用它）。
# 2026-10-31 之前默认是 /data/venvs/embodied-robot，那个环境停在 Python 3.10 + MuJoCo 3.3.7、没装工作区包，已不再使用
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$_EMB_ROOT/.venv}"
export EMB_TRAIN_VENV="${EMB_TRAIN_VENV:-$EMB_BASE_DIR/venvs/emb-train}"                       # 训练 / 部署环境
export EMB_PY="${EMB_PY:-$UV_PROJECT_ENVIRONMENT/bin/python}"
export EMB_TRAIN_PY="${EMB_TRAIN_PY:-$EMB_TRAIN_VENV/bin/python}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# 确定性渲染：EMB_SOFTWARE_RENDER=1 时 EGL 走 Mesa llvmpipe（CPU 软件渲染）。
# NVIDIA EGL 渲染跨进程不是逐位相同（2026-10-31 实测：同一场景偶有 2 个像素差 1 级），闭环会把差异放大；
# 软件渲染逐位相同，但比 GPU 慢约一倍，画面与 NVIDIA 渲染也有差异（均值约 1.3 级），模型是在 NVIDIA 渲染上训练的。
if [ "${EMB_SOFTWARE_RENDER:-0}" = 1 ] && [ -f /usr/share/glvnd/egl_vendor.d/50_mesa.json ]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1
fi
# 重活排队器（工作区 .agents/heavy.sh：全机同时只跑一件重活）。没有时为空，脚本直接运行命令
if [ -z "${EMB_HEAVY+x}" ]; then
  if [ -x "$_EMB_ROOT/../.agents/heavy.sh" ]; then EMB_HEAVY="$(cd "$_EMB_ROOT/.." && pwd)/.agents/heavy.sh"; else EMB_HEAVY=""; fi
fi
export EMB_HEAVY
# heavy <名字> <内存上限> <命令...>：有排队器时排队，没有时直接执行
heavy() {
  if [ -n "$EMB_HEAVY" ]; then "$EMB_HEAVY" "$@"; else shift 2; "$@"; fi
}
# 导出给子 shell（nohup bash -c '...heavy ...' 这类用法；2026-10-31 没导出时子 shell 报 heavy 未找到）
export -f heavy 2>/dev/null || true
unset _EMB_ROOT
