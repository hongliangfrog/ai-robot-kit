/*
 * 底盘下位机硬件抽象（移植时实现这些函数；ADR-0022）。
 * 单位：速度 m/s（轮缘线速度），电流 mA，电压 mV，PWM 归一化 [-1, 1]。
 */
#ifndef EMB_BASE_HAL_H
#define EMB_BASE_HAL_H

#include <stddef.h>
#include <stdint.h>

/* ---- 机械参数（按实物修改） ---- */
#ifndef BASE_NUM_WHEELS
#ifdef BASE_KIN_OMNI3
#define BASE_NUM_WHEELS 3
#else
#define BASE_NUM_WHEELS 2
#endif
#endif
#define BASE_TRACK_M 0.36f      /* 差速：左右轮距 */
#define BASE_RADIUS_M 0.19f     /* 全向：轮子到中心距离 */
#define BASE_FEEDFORWARD 1.6f   /* PWM / (m/s) 前馈（标定：空载 1 m/s 需要的 PWM） */

uint32_t hal_millis(void);
int hal_uart_read(uint8_t *byte);                 /* 有数据返回 1 */
void hal_uart_write(const uint8_t *data, size_t n);
void hal_motor_pwm(int wheel, float duty);        /* [-1, 1]；0 = 刹车 */
float hal_wheel_speed_m_s(int wheel);             /* 编码器测速（已换算轮径、减速比） */
int32_t hal_motor_current_ma(int wheel);
int32_t hal_total_current_ma(void);
uint16_t hal_battery_mv(void);
int hal_estop_ok(void);                           /* 急停回路闭合 = 1 */
int hal_motor_fault(void);
int hal_charging(void);
int hal_temperature_c(void);

void base_init(void);
void base_loop(void);                             /* 以 200 Hz 调用 */

#endif
