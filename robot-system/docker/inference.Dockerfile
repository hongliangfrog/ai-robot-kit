# 策略推理服务镜像（大模型放云端 / 局域网 GPU 机器，通过 emb serve-policy 暴露）。
# 构建：docker build -f docker/inference.Dockerfile -t emb-inference .
# 运行：docker run --rm --gpus all -p 127.0.0.1:7450:7450 -e EMB_INFERENCE_TOKEN=... emb-inference \
#         emb serve-policy -e <实验> --host 0.0.0.0
# 只把端口映射到宿主机 127.0.0.1，跨机器访问走 SSH 隧道（协议没有 TLS，ADR-0007）。
# 状态：未构建验证。基础镜像 tag 在环境就绪后按驱动版本确定并锁定。
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.0 /uv /usr/local/bin/

RUN useradd -m -u 1000 svc
USER svc
WORKDIR /app
COPY --chown=svc:svc . .
RUN uv sync --all-packages --extra lerobot --no-dev
ENV PATH="/app/.venv/bin:${PATH}"
EXPOSE 7450
CMD ["emb", "serve-policy", "--help"]
