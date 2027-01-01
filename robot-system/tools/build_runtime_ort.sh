#!/usr/bin/env bash
# 编译带 ONNX Runtime 后端和 Python 绑定的 C++ 运行时（learning-deploy-plan C3）。
#
#   bash tools/build_runtime_ort.sh            # → build/ort/，并把 emb_runtime_py 装进训练环境
#   BUILD_TYPE=Debug SANITIZE=ON bash tools/build_runtime_ort.sh   # ASan / UBSan
#
# ONNX Runtime 预编译包下载到 $EMB_CACHE_DIR/ort（校验 sha256）；GitHub 下载慢时脚本会断点续传。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/tools/env.sh"
ORT_VERSION=1.31.1
ORT_SHA256=c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9
CACHE="$EMB_CACHE_DIR/ort"
PY="$EMB_TRAIN_PY"
BUILD_TYPE="${BUILD_TYPE:-Release}"
SANITIZE="${SANITIZE:-OFF}"
SUFFIX=""; if [ "$SANITIZE" = ON ]; then SUFFIX=-asan; fi
BUILD_DIR="${BUILD_DIR:-$ROOT/build/ort$SUFFIX}"

mkdir -p "$CACHE"
TGZ="$CACHE/onnxruntime-linux-x64-$ORT_VERSION.tgz"
ORT_ROOT="$CACHE/onnxruntime-linux-x64-$ORT_VERSION"
if [ ! -d "$ORT_ROOT/lib" ]; then
  until echo "$ORT_SHA256  $TGZ" | sha256sum -c --status 2>/dev/null; do
    curl -sSL -C - --retry 5 --connect-timeout 30 -o "$TGZ" \
      "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/onnxruntime-linux-x64-$ORT_VERSION.tgz" || sleep 5
  done
  tar xzf "$TGZ" -C "$CACHE"
fi

PYBIND11_DIR="$("$PY" -m pybind11 --cmakedir)"
cmake -S "$ROOT/packages/emb_runtime" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DEMB_RUNTIME_WERROR=ON -DEMB_RUNTIME_SANITIZE="$SANITIZE" \
  -DEMB_RUNTIME_WITH_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT="$ORT_ROOT" \
  -DEMB_RUNTIME_BUILD_PYTHON=ON -Dpybind11_DIR="$PYBIND11_DIR" -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$PY" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_RPATH="$ORT_ROOT/lib"
cmake --build "$BUILD_DIR" -j"${JOBS:-4}"
ctest --test-dir "$BUILD_DIR" --output-on-failure

# 让训练环境能 import emb_runtime_py（.pth 指向构建目录，不复制文件）
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
[ "$SANITIZE" = ON ] || echo "$BUILD_DIR" > "$SITE/emb_runtime_py.pth"
"$PY" -c "import emb_runtime_py, sys; print('emb_runtime_py', emb_runtime_py.__file__)" 2>/dev/null || true
