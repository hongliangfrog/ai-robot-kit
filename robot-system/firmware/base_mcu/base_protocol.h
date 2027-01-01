/*
 * 底盘下位机串口协议（与 packages/emb_hal/src/emb_hal/real_base.py 一致，ADR-0022）。
 *
 * 帧：0xAA 0x55 | type u8 | len u8 | payload | crc16 u16（CRC-16/CCITT-FALSE，覆盖 type..payload，小端）
 *
 * 移植：实现 base_hal.h 中的 5 个函数（串口收发、电机输出、编码器、ADC、毫秒时钟），
 * 在主循环中以 ≥ 200 Hz 调用 base_loop()。无动态内存，适用于 STM32 / ESP32 / RP2040。
 */
#ifndef EMB_BASE_PROTOCOL_H
#define EMB_BASE_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>

#define BASE_SYNC0 0xAA
#define BASE_SYNC1 0x55
#define BASE_PROTOCOL_VERSION 1

enum {
  BASE_CMD_VEL = 0x01,   /* vx f32, vy f32, wz f32, seq u16 */
  BASE_STOP = 0x02,      /* 空 */
  BASE_HEARTBEAT = 0x03, /* seq u16 */
  BASE_ODOM = 0x81,      /* x f32, y f32, yaw f32, vx f32, vy f32, wz f32, stamp_ms u32 */
  BASE_STATUS = 0x82     /* battery_mv u16, current_ma i16, flags u8, temp_c i8 */
};

enum {
  BASE_FLAG_ESTOP = 0x01,
  BASE_FLAG_MOTOR_FAULT = 0x02,
  BASE_FLAG_CHARGING = 0x04,
  BASE_FLAG_OVERCURRENT = 0x08
};

uint16_t base_crc16(const uint8_t *data, size_t n);

/* 编码一帧到 out（长度 ≥ 6 + len），返回帧长 */
size_t base_encode(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out);

/* 流式解析器 */
typedef struct {
  uint8_t buf[64];
  uint8_t n;
  uint32_t bad_frames;
} base_parser_t;

void base_parser_init(base_parser_t *p);
/* 喂一个字节；收到完整且校验通过的帧时返回 1，并写出 type / payload / len */
int base_parser_feed(base_parser_t *p, uint8_t byte, uint8_t *type, uint8_t *payload, uint8_t *len);

#endif
