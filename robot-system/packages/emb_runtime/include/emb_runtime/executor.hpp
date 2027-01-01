// 动作块执行器。与 Python emb_policies.executor 一致（tests/golden/executor.json）。
// 槽位在构造时按最大 horizon / dim 预分配，action_at 不分配内存（ADR-0015）。
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace emb::runtime {

enum class ExecutorMode { kLatest, kEnsemble };

ExecutorMode parse_executor_mode(const std::string& s);

struct ChunkView {
  double stamp_s = 0.0;
  double dt_s = 0.1;
  std::size_t horizon = 0;
  std::size_t dim = 0;
  const double* data = nullptr;  // 行优先 (horizon, dim)
};

class ChunkExecutor {
 public:
  ChunkExecutor(ExecutorMode mode, double ensemble_k, std::size_t max_chunks, std::size_t max_horizon,
                std::size_t max_dim);

  void reset();
  // 非实时：复制动作块到预分配槽位。维度变化、时间戳倒退、超出预分配尺寸时抛 std::invalid_argument。
  void push(const ChunkView& chunk);

  bool has_action() const { return count_ > 0; }
  std::size_t dim() const { return dim_; }
  bool is_stale(double t_s) const;
  double age_s(double t_s) const;

  // RT-safe：写入 out[0..dim)。没有动作块时返回 false。
  bool action_at(double t_s, double* out) const;

 private:
  struct Slot {
    double stamp_s = 0.0;
    double dt_s = 0.1;
    std::size_t horizon = 0;
    std::vector<double> data;
    double end_s() const { return stamp_s + static_cast<double>(horizon - 1) * dt_s; }
  };
  const Slot& slot(std::size_t i) const;  // i = 0 最旧
  void interpolate(const Slot& s, double t_s, double* out) const;

  ExecutorMode mode_;
  double k_;
  std::size_t capacity_;
  std::size_t max_horizon_;
  std::size_t max_dim_;
  std::size_t dim_ = 0;
  std::vector<Slot> slots_;
  mutable std::vector<double> scratch_;  // 时间集成的临时缓冲区（预分配；执行器本身不是线程安全的）
  std::size_t head_ = 0;  // 下一个写入位置
  std::size_t count_ = 0;
};

}  // namespace emb::runtime
