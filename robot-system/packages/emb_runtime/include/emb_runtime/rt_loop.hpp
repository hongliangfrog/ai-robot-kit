// 实时周期循环与底盘速度平滑器（平台缺口 G4）。
//
// RtLoop：绝对时间调度（clock_nanosleep TIMER_ABSTIME），超期跳过错过的周期；SCHED_FIFO / 绑核 / mlockall
// 尽力而为（失败时记录原因，不抛异常）；统计抖动分位数与超期次数，口径与 Python emb_core.rt 相同。
// VelocitySmoother：与 emb_core.velocity_smoother 同算法（分轴加 / 减速限幅、同比例缩放、死区、超时归零）。
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace emb_runtime {

struct RtConfig {
  double period_s = 0.002;
  int priority = 0;          // > 0 时尝试 SCHED_FIFO
  int cpu = -1;              // >= 0 时绑核
  bool lock_memory = false;  // mlockall
};

struct RtStats {
  std::uint64_t cycles = 0;
  std::uint64_t overruns = 0;
  std::uint64_t skipped = 0;
  double max_exec_s = 0.0;
  double jitter_p50_us = 0.0;
  double jitter_p99_us = 0.0;
  double jitter_max_us = 0.0;
};

class RtLoop {
 public:
  using Step = std::function<void(double now_s)>;

  RtLoop(RtConfig cfg, Step step);

  // 应用实时设置（在调用线程上生效）；返回每项结果，例如 "sched_fifo=ok"、"mlockall=EPERM"。
  std::vector<std::string> configure();
  // 运行 max_cycles 个周期（0 = 直到 stop()）。
  RtStats run(std::uint64_t max_cycles = 0);
  void stop() { stop_.store(true); }
  RtStats stats() const;

 private:
  RtConfig cfg_;
  Step step_;
  std::atomic<bool> stop_{false};
  RtStats stats_{};
  std::vector<double> jitter_;  // 最近窗口（秒，绝对值）
  void record(double jitter_s, double exec_s);
};

struct SmootherConfig {
  std::array<double, 3> max_velocity{0.4, 0.3, 1.2};
  std::array<double, 3> min_velocity{-0.2, -0.3, -1.2};
  std::array<double, 3> max_accel{0.5, 0.5, 1.5};
  std::array<double, 3> max_decel{-0.8, -0.8, -2.0};
  std::array<double, 3> deadband{0.0, 0.0, 0.0};
  double timeout_s = 0.5;
  bool scale_velocities = true;
  bool closed_loop = false;                          // 精化 R4：以实测速度为当前速度（与 Python feedback 一致）
  std::array<double, 3> feedback_tol{0.05, 0.05, 0.1};
};

class VelocitySmoother {
 public:
  explicit VelocitySmoother(SmootherConfig cfg);
  std::array<double, 3> step(const std::array<double, 3>& cmd, double now_s);
  // 闭环：measured = 底盘实测速度；closed_loop 为 false 时忽略
  std::array<double, 3> step(const std::array<double, 3>& cmd, double now_s, const std::array<double, 3>& measured);
  std::array<double, 3> tick(double now_s);
  void reset();
  const std::array<double, 3>& velocity() const { return v_; }

 private:
  SmootherConfig c_;
  std::array<double, 3> v_{0.0, 0.0, 0.0};
  double t_ = -1.0;
  double cmd_t_ = -1.0;
  bool has_t_ = false;
  std::array<double, 3> apply(const std::array<double, 3>& target, double dt);
  void window(int i, double dt, double& lo, double& hi) const;
};

}  // namespace emb_runtime
