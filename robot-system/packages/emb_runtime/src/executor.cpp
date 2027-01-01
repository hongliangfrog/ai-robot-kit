#include "emb_runtime/executor.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace emb::runtime {

namespace {
constexpr double kEps = 1e-9;
}

ExecutorMode parse_executor_mode(const std::string& s) {
  if (s == "latest") return ExecutorMode::kLatest;
  if (s == "ensemble") return ExecutorMode::kEnsemble;
  throw std::invalid_argument("mode 只能是 latest 或 ensemble：" + s);
}

ChunkExecutor::ChunkExecutor(ExecutorMode mode, double ensemble_k, std::size_t max_chunks,
                             std::size_t max_horizon, std::size_t max_dim)
    : mode_(mode),
      k_(ensemble_k),
      capacity_(mode == ExecutorMode::kLatest ? 1 : max_chunks),
      max_horizon_(max_horizon),
      max_dim_(max_dim) {
  if (max_chunks < 1 || max_horizon < 1 || max_dim < 1) {
    throw std::invalid_argument("max_chunks / max_horizon / max_dim 至少为 1");
  }
  slots_.resize(capacity_);
  scratch_.assign(max_dim_, 0.0);
  for (auto& s : slots_) s.data.assign(max_horizon_ * max_dim_, 0.0);
}

void ChunkExecutor::reset() {
  head_ = 0;
  count_ = 0;
  dim_ = 0;
}

const ChunkExecutor::Slot& ChunkExecutor::slot(std::size_t i) const {
  // i = 0 为最旧；head_ 指向下一个写入位置
  std::size_t idx = (head_ + capacity_ - count_ + i) % capacity_;
  return slots_[idx];
}

void ChunkExecutor::push(const ChunkView& c) {
  if (c.horizon < 1 || c.dim < 1 || c.data == nullptr) throw std::invalid_argument("动作块为空");
  if (!(c.dt_s > 0.0) || !std::isfinite(c.dt_s)) throw std::invalid_argument("dt_s 必须为正");
  if (c.horizon > max_horizon_ || c.dim > max_dim_) {
    throw std::invalid_argument("动作块超过预分配尺寸（max_horizon / max_dim）");
  }
  if (count_ > 0 && c.dim != dim_) throw std::invalid_argument("动作维度变化");
  if (count_ > 0 && c.stamp_s < slot(count_ - 1).stamp_s) throw std::invalid_argument("动作块时间戳倒退");
  Slot& s = slots_[head_];
  s.stamp_s = c.stamp_s;
  s.dt_s = c.dt_s;
  s.horizon = c.horizon;
  for (std::size_t i = 0; i < c.horizon * c.dim; ++i) s.data[i] = c.data[i];
  dim_ = c.dim;
  head_ = (head_ + 1) % capacity_;
  if (count_ < capacity_) ++count_;
}

bool ChunkExecutor::is_stale(double t_s) const {
  return count_ == 0 || t_s > slot(count_ - 1).end_s() + kEps;
}

double ChunkExecutor::age_s(double t_s) const {
  if (count_ == 0) return std::numeric_limits<double>::infinity();
  double a = t_s - slot(count_ - 1).end_s();
  return a > 0.0 ? a : 0.0;
}

void ChunkExecutor::interpolate(const Slot& s, double t_s, double* out) const {
  const double* p = s.data.data();
  const std::size_t d = dim_;
  if (s.horizon == 1) {
    for (std::size_t j = 0; j < d; ++j) out[j] = p[j];
    return;
  }
  double u = (t_s - s.stamp_s) / s.dt_s;
  if (u <= 0.0) {
    for (std::size_t j = 0; j < d; ++j) out[j] = p[j];
    return;
  }
  const std::size_t last = s.horizon - 1;
  if (u >= static_cast<double>(last)) {
    for (std::size_t j = 0; j < d; ++j) out[j] = p[last * d + j];
    return;
  }
  const std::size_t i = static_cast<std::size_t>(std::floor(u));
  const double frac = u - static_cast<double>(i);
  for (std::size_t j = 0; j < d; ++j) out[j] = (1.0 - frac) * p[i * d + j] + frac * p[(i + 1) * d + j];
}

bool ChunkExecutor::action_at(double t_s, double* out) const {
  if (count_ == 0) return false;
  if (mode_ == ExecutorMode::kLatest) {
    interpolate(slot(count_ - 1), t_s, out);
    return true;
  }
  // 时间集成：活动块按从旧到新编号 i，权重 exp(-k*i)，归一化（与 Python 一致）
  const std::size_t d = dim_;
  double* tmp = scratch_.data();
  for (std::size_t j = 0; j < d; ++j) out[j] = 0.0;
  double wsum = 0.0;
  std::size_t active = 0;
  for (std::size_t i = 0; i < count_; ++i) {
    const Slot& s = slot(i);
    if (s.stamp_s <= t_s + kEps && t_s <= s.end_s() + kEps) {
      const double w = std::exp(-k_ * static_cast<double>(active));
      interpolate(s, t_s, tmp);
      for (std::size_t j = 0; j < d; ++j) out[j] += w * tmp[j];
      wsum += w;
      ++active;
    }
  }
  if (active == 0) {
    interpolate(slot(count_ - 1), t_s, out);
    return true;
  }
  for (std::size_t j = 0; j < d; ++j) out[j] /= wsum;
  return true;
}

}  // namespace emb::runtime
