#!/usr/bin/env bash
# 生成本地 CA、服务端证书、设备（客户端）证书（产品待办 P15）。只用 openssl，私钥不离开本机。
#
#   deploy/gen_certs.sh <输出目录> <服务端主机名或 IP> [设备名 ...]
#   例：deploy/gen_certs.sh /etc/emb-robot/tls robot-01.local robot-01 laptop-ops
#
# 产物：
#   ca.pem / ca.key            本地 CA（ca.key 离线保存，签完证书后可以移走）
#   server.pem / server.key    机器人服务 / 推理服务 / 机队服务端证书（SAN 含主机名与 IP）
#   <设备>.pem / <设备>.key    客户端证书（mTLS：--tls-client-ca ca.pem 时要求）
# 有效期：CA 10 年、服务端 / 设备 2 年（轮换：重新运行本脚本生成新的服务端 / 设备证书，CA 不变）。
set -euo pipefail

OUT="${1:?用法：$0 <输出目录> <主机名或IP> [设备名 ...]}"
HOST="${2:?需要服务端主机名或 IP}"
shift 2
command -v openssl >/dev/null || { echo "需要 openssl" >&2; exit 1; }
umask 077
mkdir -p "${OUT}"
cd "${OUT}"

if [[ ! -f ca.key ]]; then
  openssl genrsa -out ca.key 4096
  openssl req -x509 -new -key ca.key -sha256 -days 3650 -subj "/CN=emb-robot-local-ca" -out ca.pem
  echo "已生成 CA：${OUT}/ca.pem"
fi

if [[ "${HOST}" =~ ^[0-9.]+$ ]]; then SAN="IP:${HOST},IP:127.0.0.1,DNS:localhost"; else SAN="DNS:${HOST},DNS:localhost,IP:127.0.0.1"; fi

openssl genrsa -out server.key 2048
openssl req -new -key server.key -subj "/CN=${HOST}" -out server.csr
printf "subjectAltName=%s\nextendedKeyUsage=serverAuth\nkeyUsage=digitalSignature,keyEncipherment\n" "${SAN}" > server.ext
openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial -days 730 -sha256 -extfile server.ext -out server.pem
rm -f server.csr server.ext
echo "已生成服务端证书：${OUT}/server.pem（${SAN}）"

for DEV in "$@"; do
  [[ "${DEV}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "设备名不合法：${DEV}" >&2; exit 1; }
  openssl genrsa -out "${DEV}.key" 2048
  openssl req -new -key "${DEV}.key" -subj "/CN=${DEV}" -out "${DEV}.csr"
  printf "extendedKeyUsage=clientAuth\nkeyUsage=digitalSignature\n" > "${DEV}.ext"
  openssl x509 -req -in "${DEV}.csr" -CA ca.pem -CAkey ca.key -CAcreateserial -days 730 -sha256 -extfile "${DEV}.ext" -out "${DEV}.pem"
  rm -f "${DEV}.csr" "${DEV}.ext"
  echo "已生成设备证书：${OUT}/${DEV}.pem"
done

chmod 600 ./*.key
echo "完成。服务端启动：emb serve-robot ... --tls-cert ${OUT}/server.pem --tls-key ${OUT}/server.key [--tls-client-ca ${OUT}/ca.pem]"
