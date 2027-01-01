# 训练 / 导出 / 部署评测镜像（learning-deploy-plan A5）：与本机训练环境同一份依赖（tools/requirements-train.lock）。
# 构建：docker build -f docker/train.Dockerfile -t emb-train .
# 运行：docker run --rm --gpus all -v /data/emb_data:/data/emb_data emb-train \
#         python tools/train_lerobot.py --policy act --dataset-repo-id local/<名> \
#         --dataset-root /data/emb_data/lerobot/<名> --out /data/emb_data/runs/<名> -- --policy.device=cuda
# 状态：未构建验证（本机网络拉不动 CUDA 基础镜像）；依赖版本与本机已验证的训练环境一致。
# cu126 构建：PyTorch 2.8 起 cu128 / cu129 构建去掉了 Pascal（sm_61），换 Volta 以上的卡可以改用 cu128。
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs ca-certificates ffmpeg libgl1 libglib2.0-0 libegl1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /usr/local/bin/
RUN useradd -m -u 1000 train
USER train
WORKDIR /app
ENV UV_LINK_MODE=copy EMB_DATA_DIR=/data/emb_data HF_HOME=/data/emb_data/hf_cache MUJOCO_GL=egl \
    VIRTUAL_ENV=/app/.venv PATH="/app/.venv/bin:${PATH}"
COPY --chown=train:train tools/requirements-train.txt tools/requirements-train.lock ./tools/
RUN uv venv --python 3.12 /app/.venv \
    && uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 \
         $(grep -E '^torch(vision)?==' tools/requirements-train.txt) \
    && uv pip install -r tools/requirements-train.lock
COPY --chown=train:train . .
RUN uv pip install --no-deps $(for p in packages/emb_*/; do [ -f "$p/pyproject.toml" ] && echo "-e $p"; done)
CMD ["python", "tools/train_lerobot.py", "--help"]
