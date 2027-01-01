/*
 * 底盘下位机主逻辑（参考实现，ADR-0022）：串口指令 → 运动学分解 → 轮速 PI → PWM；编码器 → 里程计积分 → 上报。
 *
 * 安全：
 * - 看门狗：WATCHDOG_MS 内没有收到任何合法帧（CMD_VEL / HEARTBEAT）→ 目标速度清零并刹车；
 * - 硬件急停输入（常闭回路）断开 → 立即切断 PWM，上报 FLAG_ESTOP，直到回路恢复 **且** 收到新的 STOP 帧；
 * - 过流：任一电机电流超过 OVERCURRENT_MA 持续 50 ms → 刹车，上报 FLAG_OVERCURRENT；
 * - 加速度限幅在下位机再做一次（上位机 SafeBase 之外的第二道）。
 *
 * 运动学：两轮差速（BASE_KIN_DIFF）或三轮全向（BASE_KIN_OMNI3，轮子在 90°/210°/330°）。
 */
#include <math.h>
#include <string.h>

#include "base_hal.h"
#include "base_protocol.h"

#ifndef BASE_KIN_OMNI3
#define BASE_KIN_DIFF 1
#endif

#define LOOP_HZ 200.0f
#define WATCHDOG_MS 300u
#define ODOM_HZ 50u
#define STATUS_HZ 5u
#define MAX_ACC_M_S2 1.0f
#define MAX_ALPHA_RAD_S2 3.0f
#define OVERCURRENT_MA 3000
#define KP 0.8f
#define KI 6.0f

typedef struct {
  float x, y, yaw, vx, vy, wz;
} odom_t;

static base_parser_t g_parser;
static float g_target[3], g_cmd[3];
static float g_integral[BASE_NUM_WHEELS];
static odom_t g_odom;
static uint32_t g_last_rx_ms, g_last_odom_ms, g_last_status_ms, g_overcurrent_since;
static int g_estop_latched;

static void put_f32(uint8_t *p, float v) { memcpy(p, &v, 4); }
static float get_f32(const uint8_t *p) {
  float v;
  memcpy(&v, p, 4);
  return v;
}

static float approach(float cur, float target, float max_delta) {
  float d = target - cur;
  if (d > max_delta) return cur + max_delta;
  if (d < -max_delta) return cur - max_delta;
  return target;
}

/* 机体速度 → 各轮线速度（m/s） */
static void inverse_kinematics(const float v[3], float wheel[BASE_NUM_WHEELS]) {
#ifdef BASE_KIN_DIFF
  wheel[0] = v[0] - v[2] * BASE_TRACK_M * 0.5f;
  wheel[1] = v[0] + v[2] * BASE_TRACK_M * 0.5f;
#else
  static const float ang[3] = {1.5707963f, 3.6651914f, 5.7595865f};
  for (int i = 0; i < 3; ++i) wheel[i] = -sinf(ang[i]) * v[0] + cosf(ang[i]) * v[1] + BASE_RADIUS_M * v[2];
#endif
}

/* 各轮线速度 → 机体速度 */
static void forward_kinematics(const float wheel[BASE_NUM_WHEELS], float v[3]) {
#ifdef BASE_KIN_DIFF
  v[0] = 0.5f * (wheel[0] + wheel[1]);
  v[1] = 0.0f;
  v[2] = (wheel[1] - wheel[0]) / BASE_TRACK_M;
#else
  static const float ang[3] = {1.5707963f, 3.6651914f, 5.7595865f};
  float a = 0, b = 0, c = 0;
  for (int i = 0; i < 3; ++i) {
    a += -sinf(ang[i]) * wheel[i];
    b += cosf(ang[i]) * wheel[i];
    c += wheel[i];
  }
  v[0] = a * (2.0f / 3.0f);
  v[1] = b * (2.0f / 3.0f);
  v[2] = c / (3.0f * BASE_RADIUS_M);
#endif
}

static void send(uint8_t type, const uint8_t *payload, uint8_t len) {
  uint8_t frame[70];
  size_t n = base_encode(type, payload, len, frame);
  hal_uart_write(frame, n);
}

static void handle_frame(uint8_t type, const uint8_t *p, uint8_t len, uint32_t now) {
  if (type == BASE_CMD_VEL && len == 14) {
    g_last_rx_ms = now;
    if (!g_estop_latched) {
      g_target[0] = get_f32(p);
      g_target[1] = get_f32(p + 4);
      g_target[2] = get_f32(p + 8);
    }
  } else if (type == BASE_HEARTBEAT && len == 2) {
    g_last_rx_ms = now;
  } else if (type == BASE_STOP) {
    g_last_rx_ms = now;
    g_target[0] = g_target[1] = g_target[2] = 0.0f;
    if (hal_estop_ok()) g_estop_latched = 0;   /* 回路恢复后，STOP 帧解除锁存 */
  }
}

void base_init(void) {
  base_parser_init(&g_parser);
  memset(&g_odom, 0, sizeof(g_odom));
  memset(g_target, 0, sizeof(g_target));
  memset(g_cmd, 0, sizeof(g_cmd));
  memset(g_integral, 0, sizeof(g_integral));
  g_last_rx_ms = g_last_odom_ms = g_last_status_ms = hal_millis();
  g_overcurrent_since = 0;
  g_estop_latched = 0;
}

void base_loop(void) {
  const float dt = 1.0f / LOOP_HZ;
  uint32_t now = hal_millis();
  uint8_t byte, type, len, payload[64];
  while (hal_uart_read(&byte)) {
    if (base_parser_feed(&g_parser, byte, &type, payload, &len)) handle_frame(type, payload, len, now);
  }

  /* 安全：急停回路、看门狗、过流 */
  if (!hal_estop_ok()) g_estop_latched = 1;
  int overcurrent = 0;
  for (int i = 0; i < BASE_NUM_WHEELS; ++i) {
    if (hal_motor_current_ma(i) > OVERCURRENT_MA) overcurrent = 1;
  }
  if (overcurrent) {
    if (!g_overcurrent_since) g_overcurrent_since = now;
  } else {
    g_overcurrent_since = 0;
  }
  int tripped = g_estop_latched || (now - g_last_rx_ms > WATCHDOG_MS) ||
                (g_overcurrent_since && now - g_overcurrent_since > 50u);
  if (tripped) g_target[0] = g_target[1] = g_target[2] = 0.0f;

  /* 加速度限幅 */
  g_cmd[0] = approach(g_cmd[0], g_target[0], MAX_ACC_M_S2 * dt);
  g_cmd[1] = approach(g_cmd[1], g_target[1], MAX_ACC_M_S2 * dt);
  g_cmd[2] = approach(g_cmd[2], g_target[2], MAX_ALPHA_RAD_S2 * dt);

  /* 轮速 PI */
  float want[BASE_NUM_WHEELS], meas[BASE_NUM_WHEELS];
  inverse_kinematics(g_cmd, want);
  for (int i = 0; i < BASE_NUM_WHEELS; ++i) {
    meas[i] = hal_wheel_speed_m_s(i);
    if (g_estop_latched) {
      g_integral[i] = 0.0f;
      hal_motor_pwm(i, 0.0f);
      continue;
    }
    float e = want[i] - meas[i];
    g_integral[i] += e * dt;
    if (g_integral[i] > 0.5f) g_integral[i] = 0.5f;
    if (g_integral[i] < -0.5f) g_integral[i] = -0.5f;
    float u = KP * e + KI * g_integral[i] + BASE_FEEDFORWARD * want[i];
    hal_motor_pwm(i, u > 1.0f ? 1.0f : (u < -1.0f ? -1.0f : u));
  }

  /* 里程计积分（机体速度 → odom 系） */
  float v[3];
  forward_kinematics(meas, v);
  float c = cosf(g_odom.yaw), s = sinf(g_odom.yaw);
  g_odom.x += (c * v[0] - s * v[1]) * dt;
  g_odom.y += (s * v[0] + c * v[1]) * dt;
  g_odom.yaw = atan2f(sinf(g_odom.yaw + v[2] * dt), cosf(g_odom.yaw + v[2] * dt));
  g_odom.vx = v[0];
  g_odom.vy = v[1];
  g_odom.wz = v[2];

  if (now - g_last_odom_ms >= 1000u / ODOM_HZ) {
    g_last_odom_ms = now;
    uint8_t p[28];
    put_f32(p, g_odom.x);
    put_f32(p + 4, g_odom.y);
    put_f32(p + 8, g_odom.yaw);
    put_f32(p + 12, g_odom.vx);
    put_f32(p + 16, g_odom.vy);
    put_f32(p + 20, g_odom.wz);
    memcpy(p + 24, &now, 4);
    send(BASE_ODOM, p, 28);
  }
  if (now - g_last_status_ms >= 1000u / STATUS_HZ) {
    g_last_status_ms = now;
    uint16_t mv = hal_battery_mv();
    int16_t ma = (int16_t)hal_total_current_ma();
    uint8_t flags = (g_estop_latched ? BASE_FLAG_ESTOP : 0) | (hal_motor_fault() ? BASE_FLAG_MOTOR_FAULT : 0) |
                    (hal_charging() ? BASE_FLAG_CHARGING : 0) | (g_overcurrent_since ? BASE_FLAG_OVERCURRENT : 0);
    int8_t temp = (int8_t)hal_temperature_c();
    uint8_t p[6];
    memcpy(p, &mv, 2);
    memcpy(p + 2, &ma, 2);
    p[4] = flags;
    p[5] = (uint8_t)temp;
    send(BASE_STATUS, p, 6);
  }
}
