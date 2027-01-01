/* 协议自测（主机上编译运行：make -C firmware/base_mcu test）：编码 → 解析往返、CRC 已知值、坏帧丢弃。 */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "base_protocol.h"

int main(void) {
  /* CRC-16/CCITT-FALSE 标准校验值："123456789" → 0x29B1 */
  assert(base_crc16((const uint8_t *)"123456789", 9) == 0x29B1);

  uint8_t payload[14] = {0}, frame[32], out[64], type = 0, len = 0;
  float vx = 0.25f;
  memcpy(payload, &vx, 4);
  size_t n = base_encode(BASE_CMD_VEL, payload, 14, frame);
  assert(n == 20);

  base_parser_t p;
  base_parser_init(&p);
  int got = 0;
  /* 前面加噪声字节，中间插一个假的同步头 */
  const uint8_t noise[] = {0x00, 0xAA, 0x13, 0x55};
  for (size_t i = 0; i < sizeof(noise); ++i) got += base_parser_feed(&p, noise[i], &type, out, &len);
  for (size_t i = 0; i < n; ++i) got += base_parser_feed(&p, frame[i], &type, out, &len);
  assert(got == 1 && type == BASE_CMD_VEL && len == 14);
  float back;
  memcpy(&back, out, 4);
  assert(back == vx);

  /* 坏 CRC：丢弃并计数 */
  frame[n - 1] ^= 0xFF;
  unsigned bad0 = p.bad_frames;
  for (size_t i = 0; i < n; ++i) got += base_parser_feed(&p, frame[i], &type, out, &len);
  assert(got == 1 && p.bad_frames == bad0 + 1);
  printf("base_protocol: OK\n");
  return 0;
}
