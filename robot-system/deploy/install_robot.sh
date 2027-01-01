#!/usr/bin/env bash
# 在机器人主机（Ubuntu 22.04 / Jetson）上安装常驻服务（ADR-0022）。需要 root。
#   sudo deploy/install_robot.sh [--release v2.0.0]
#
# 做的事：创建 robot 用户 → 复制代码到 /opt/embodied-robot（按 release 标签，可回滚）→ uv 安装依赖（锁文件）→
# 安装 udev 规则 → 生成 /etc/emb-robot/env（随机令牌）→ 安装并启用 systemd 服务。不会启动运动：服务开机后先自检。
set -euo pipefail

RELEASE="${2:-$(git describe --tags --always 2>/dev/null || echo dev)}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX=/opt/embodied-robot
REL_DIR="/opt/embodied-robot-releases/${RELEASE}"

if [[ $EUID -ne 0 ]]; then echo "需要 root：sudo $0" >&2; exit 1; fi
command -v uv >/dev/null || { echo "需要 uv（https://docs.astral.sh/uv/）" >&2; exit 1; }

id robot >/dev/null 2>&1 || useradd --system --create-home --groups dialout,video,plugdev robot
install -d -o robot -g robot /var/lib/emb-robot /var/log/emb-robot /etc/emb-robot

# 代码：按版本放一份，/opt/embodied-robot 指向当前版本（回滚 = 改软链接 + 重启服务）
install -d "${REL_DIR}"
rsync -a --delete --exclude .git --exclude outputs --exclude build --exclude '.venv' "${SRC}/" "${REL_DIR}/"
chown -R robot:robot "${REL_DIR}"
sudo -u robot bash -c "cd '${REL_DIR}' && UV_PROJECT_ENVIRONMENT='${REL_DIR}/.venv' uv sync --all-packages --frozen --extra robot"
ln -sfn "${REL_DIR}" "${PREFIX}"

# udev
install -m 644 "${SRC}/tools/udev/99-wheeled-humanoid.rules" /etc/udev/rules.d/
udevadm control --reload && udevadm trigger

# 环境与令牌（已存在则保留）
if [[ ! -f /etc/emb-robot/env ]]; then
  install -m 600 -o robot -g robot "${SRC}/deploy/emb-robot.env.example" /etc/emb-robot/env
  TOKEN="$(head -c 24 /dev/urandom | base64 | tr -d '/+=')"
  sed -i "s/^EMB_ROBOT_TOKEN=.*/EMB_ROBOT_TOKEN=${TOKEN}/" /etc/emb-robot/env
  echo "已生成 API 令牌（保存在 /etc/emb-robot/env）"
fi

install -m 644 "${SRC}/deploy/systemd/emb-robot.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable emb-robot.service
echo "安装完成：版本 ${RELEASE} → ${PREFIX}"
echo "上机前按 docs/guides/robot-bringup.md 完成标定与验收，然后：systemctl start emb-robot"
