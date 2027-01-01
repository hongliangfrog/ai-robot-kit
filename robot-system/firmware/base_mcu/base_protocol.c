#include "base_protocol.h"

#include <string.h>

uint16_t base_crc16(const uint8_t *data, size_t n) {
  uint16_t crc = 0xFFFF;
  for (size_t i = 0; i < n; ++i) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

size_t base_encode(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out) {
  out[0] = BASE_SYNC0;
  out[1] = BASE_SYNC1;
  out[2] = type;
  out[3] = len;
  if (len) memcpy(out + 4, payload, len);
  uint16_t crc = base_crc16(out + 2, (size_t)len + 2);
  out[4 + len] = (uint8_t)(crc & 0xFF);
  out[5 + len] = (uint8_t)(crc >> 8);
  return (size_t)len + 6;
}

void base_parser_init(base_parser_t *p) {
  p->n = 0;
  p->bad_frames = 0;
}

int base_parser_feed(base_parser_t *p, uint8_t byte, uint8_t *type, uint8_t *payload, uint8_t *len) {
  if (p->n == 0 && byte != BASE_SYNC0) return 0;
  if (p->n == 1 && byte != BASE_SYNC1) {
    p->n = (byte == BASE_SYNC0) ? 1 : 0;
    return 0;
  }
  if (p->n >= sizeof(p->buf)) {
    p->n = 0;
    p->bad_frames++;
    return 0;
  }
  p->buf[p->n++] = byte;
  if (p->n < 4) return 0;
  uint8_t n = p->buf[3];
  if ((size_t)n + 6 > sizeof(p->buf)) {
    p->n = 0;
    p->bad_frames++;
    return 0;
  }
  if (p->n < (uint8_t)(n + 6)) return 0;
  uint16_t crc = (uint16_t)p->buf[4 + n] | ((uint16_t)p->buf[5 + n] << 8);
  int ok = crc == base_crc16(p->buf + 2, (size_t)n + 2);
  if (ok) {
    *type = p->buf[2];
    *len = n;
    if (n) memcpy(payload, p->buf + 4, n);
  } else {
    p->bad_frames++;
  }
  p->n = 0;
  return ok;
}
