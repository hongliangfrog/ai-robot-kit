# 本地开发镜像（CPU；GPU 由宿主机驱动 + NVIDIA Container Toolkit 提供，PyTorch 用 uv 装 CUDA wheel）。
# 构建：docker build -f docker/dev.Dockerfile -t emb-dev .
# 运行：docker run --rm -it --gpus all -v $PWD:/work -v $EMB_DATA_DIR:/data -e EMB_DATA_DIR=/data emb-dev
# 状态：未构建验证（按约定环境后续再装）。
FROM ubuntu:22.04 AS base

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git git-lfs curl ca-certificates \
        libgl1 libglib2.0-0 libegl1 \
    && rm -rf /var/lib/apt/lists/*

# uv（固定版本，与 porting.md 一致）
COPY --from=ghcr.io/astral-sh/uv:0.11.0 /uv /uvx /usr/local/bin/

RUN useradd -m -u 1000 dev
USER dev
WORKDIR /work
ENV UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/home/dev/.uv-python \
    EMB_DATA_DIR=/data

# 先只复制依赖声明以利用层缓存
COPY --chown=dev:dev pyproject.toml uv.lock* ./
COPY --chown=dev:dev packages ./packages
RUN uv sync --all-packages --group dev --frozen || uv sync --all-packages --group dev

COPY --chown=dev:dev . .
CMD ["bash"]
