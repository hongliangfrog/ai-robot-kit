#include "emb_runtime/rt_loop.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

namespace emb_runtime {

namespace {

double now_mono() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

void sleep_until(double t) {
  timespec ts{};
  ts.tv_sec = static_cast<time_t>(std::floor(t));
  ts.tv_nsec = static_cast<long>((t - std::floor(t)) * 1e9);
#if defined(__linux__)
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
#else
  const double dt = t - now_mono();
  if (dt > 0) {
    timespec rel{};
    rel.tv_sec = static_cast<time_t>(std::floor(dt));
    rel.tv_nsec = static_cast<long>((dt - std::floor(dt)) * 1e9);
    nanosleep(&rel, nullptr);
  }
#endif
}

constexpr std::size_t kWindow = 5000;

}  // namespace

RtLoop::RtLoop(RtConfig cfg, Step step) : cfg_(cfg), step_(std::move(step)) {
  if (!(cfg_.period_s > 0.0)) throw std::invalid_argument("period_s 必须为正");
  if (!step_) throw std::invalid_argument("step 不能为空");
  jitter_.reserve(kWindow);
}

std::vector<std::string> RtLoop::configure() {
  std::vector<std::string> out;
#if defined(__linux__)
  if (cfg_.lock_memory) {
    out.push_back(mlockall(MCL_CURRENT | MCL_FUTURE) == 0 ? "mlockall=ok"
                                                           : std::string("mlockall=") + std::strerror(errno));
  }
  if (cfg_.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<unsigned>(cfg_.cpu), &set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    out.push_back(rc == 0 ? "affinity=ok" : std::string("affinity=") + std::strerror(rc));
  }
  if (cfg_.priority > 0) {
    sched_param sp{};
    sp.sched_priority = cfg_.priority;
    const int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    out.push_back(rc == 0 ? "sched_fifo=ok" : std::string("sched_fifo=") + std::strerror(rc));
  }
#else
  if (cfg_.lock_memory || cfg_.cpu >= 0 || cfg_.priority > 0) out.emplace_back("realtime=unsupported_platform");
#endif
  return out;
}

void RtLoop::record(double jitter_s, double exec_s) {
  ++stats_.cycles;
  stats_.max_exec_s = std::max(stats_.max_exec_s, exec_s);
  if (exec_s > cfg_.period_s) ++stats_.overruns;
  if (jitter_.size() >= kWindow) jitter_.erase(jitter_.begin(), jitter_.begin() + static_cast<long>(kWindow / 2));
  jitter_.push_back(std::fabs(jitter_s));
}

RtStats RtLoop::stats() const {
  RtStats s = stats_;
  if (!jitter_.empty()) {
    std::vector<double> j = jitter_;
    std::sort(j.begin(), j.end());
    auto pct = [&](double p) {
      const auto i = std::min(j.size() - 1, static_cast<std::size_t>(p * static_cast<double>(j.size())));
      return j[i] * 1e6;
    };
    s.jitter_p50_us = pct(0.5);
    s.jitter_p99_us = pct(0.99);
    s.jitter_max_us = j.back() * 1e6;
  }
  return s;
}

RtStats RtLoop::run(std::uint64_t max_cycles) {
  stop_.store(false);
  double next = now_mono();
  std::uint64_t n = 0;
  while (!stop_.load() && (max_cycles == 0 || n < max_cycles)) {
    const double t0 = now_mono();
    step_(t0);
    const double t1 = now_mono();
    record(t0 - next, t1 - t0);
    ++n;
    next += cfg_.period_s;
    if (t1 > next) {  // 超期：跳过已错过的周期
      const auto missed = static_cast<std::uint64_t>((t1 - next) / cfg_.period_s) + 1;
      stats_.skipped += missed;
      next += static_cast<double>(missed) * cfg_.period_s;
    }
    sleep_until(next);
  }
  return stats();
}

// ---------------------------------------------------------------- 速度平滑器

VelocitySmoother::VelocitySmoother(SmootherConfig cfg) : c_(cfg) {
  for (int i = 0; i < 3; ++i) {
    if (!(c_.max_accel[i] > 0) || !(c_.max_decel[i] < 0))
      throw std::invalid_argument("max_accel 应为正、max_decel 应为负");
    if (c_.min_velocity[i] > c_.max_velocity[i]) throw std::invalid_argument("min_velocity 不能大于 max_velocity");
  }
}

void VelocitySmoother::reset() {
  v_ = {0.0, 0.0, 0.0};
  has_t_ = false;
  cmd_t_ = -1.0;
}

void VelocitySmoother::window(int i, double dt, double& lo, double& hi) const {
  const double acc = c_.max_accel[i] * dt;
  const double dec = -c_.max_decel[i] * dt;
  const double cur = v_[i];
  if (cur > 0) {
    lo = -dec;
    hi = acc;
  } else if (cur < 0) {
    lo = -acc;
    hi = dec;
  } else {
    lo = -acc;
    hi = acc;
  }
}

std::array<double, 3> VelocitySmoother::apply(const std::array<double, 3>& target, double dt) {
  if (dt <= 0) return v_;
  std::array<double, 3> desired{}, clipped{};
  double ratio = 1.0;
  for (int i = 0; i < 3; ++i) {
    desired[i] = target[i] - v_[i];
    double lo = 0, hi = 0;
    window(i, dt, lo, hi);
    clipped[i] = std::min(hi, std::max(lo, desired[i]));
    if (std::fabs(desired[i]) > 1e-12 && std::fabs(clipped[i]) < std::fabs(desired[i]))
      ratio = std::min(ratio, std::fabs(clipped[i]) / std::fabs(desired[i]));
  }
  if (c_.scale_velocities && ratio < 1.0) {
    for (int i = 0; i < 3; ++i) {
      double lo = 0, hi = 0;
      window(i, dt, lo, hi);
      clipped[i] = std::min(hi, std::max(lo, desired[i] * ratio));
    }
  }
  for (int i = 0; i < 3; ++i) {
    v_[i] += clipped[i];
    if (std::fabs(v_[i]) < 1e-9) v_[i] = 0.0;
  }
  return v_;
}

std::array<double, 3> VelocitySmoother::step(const std::array<double, 3>& cmd, double now_s) {
  const double dt = has_t_ ? std::max(0.0, now_s - t_) : 0.0;
  t_ = now_s;
  has_t_ = true;
  cmd_t_ = now_s;
  std::array<double, 3> target{};
  for (int i = 0; i < 3; ++i) {
    double x = std::min(c_.max_velocity[i], std::max(c_.min_velocity[i], cmd[i]));
    if (std::fabs(x) < c_.deadband[i]) x = 0.0;
    target[i] = x;
  }
  return apply(target, dt);
}

std::array<double, 3> VelocitySmoother::step(const std::array<double, 3>& cmd, double now_s,
                                             const std::array<double, 3>& measured) {
  if (c_.closed_loop) {
    for (int i = 0; i < 3; ++i) {
      if (std::fabs(measured[i] - v_[i]) > c_.feedback_tol[i]) v_[i] = measured[i];
    }
  }
  return step(cmd, now_s);
}

std::array<double, 3> VelocitySmoother::tick(double now_s) {
  if (!has_t_) return {0.0, 0.0, 0.0};
  const double dt = std::max(0.0, now_s - t_);
  t_ = now_s;
  const bool stale = cmd_t_ < 0 || now_s - cmd_t_ > c_.timeout_s;
  return apply(stale ? std::array<double, 3>{0.0, 0.0, 0.0} : v_, dt);
}

}  // namespace emb_runtime
