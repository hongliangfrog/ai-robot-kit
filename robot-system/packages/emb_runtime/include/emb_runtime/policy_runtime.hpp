// 策略运行时：状态归一化 → 后端推理 → 动作反归一化 → (horizon, dim) 动作块。
// 异步执行器：推理线程 + 控制线程（ADR-0015）。
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "emb_runtime/backend.hpp"
#include "emb_runtime/executor.hpp"
#include "emb_runtime/image.hpp"
#include "emb_runtime/normalizer.hpp"

namespace emb::runtime {

// 一路相机的输入：HWC uint8 RGB。
struct ImageInput {
  const std::uint8_t* data = nullptr;
  std::size_t height = 0;
  std::size_t width = 0;
};

class PolicyRuntime {
 public:
  // normalizer 文件格式：{"state": {mean,std,eps}, "action": {mean,std,eps},
  //                      "images": {"<相机>": {out_h, out_w, mean, std}}}；为空字符串时不归一化、无图像。
  // 状态输入的张量名固定为 "observation.state"；相机 k 的张量名为 "observation.images.<k>"。
  PolicyRuntime(std::unique_ptr<InferenceBackend> backend, Normalizer state_norm, Normalizer action_norm,
                std::vector<std::pair<std::string, ImagePreprocess>> images = {});
  static PolicyRuntime create(const std::string& backend, const std::string& model_path,
                              const std::string& normalizer_path, int intra_op_threads = 1);

  std::size_t state_dim() const { return state_norm_.dim(); }
  std::size_t output_dim() const { return backend_->output_dim(); }
  std::size_t num_images() const { return images_.size(); }
  const std::string& image_name(std::size_t i) const { return images_[i].first; }
  std::string backend_name() const { return backend_->name(); }

  // 非实时。state 长度 state_dim()；images 顺序与 image_name(i) 一致。
  // 返回长度 output_dim() 的动作（horizon*dim 展平，已反归一化）。
  std::vector<double> infer(const std::vector<double>& state, const std::vector<ImageInput>& images = {});
  void reset() {}

 private:
  std::unique_ptr<InferenceBackend> backend_;
  Normalizer state_norm_, action_norm_;
  std::vector<std::pair<std::string, ImagePreprocess>> images_;
  // 每个后端输入对应的来源：-1 = 状态，k >= 0 = 第 k 路相机，-2 = 不认识（构造时报错）
  std::vector<int> input_source_;
  std::vector<std::vector<float>> input_bufs_;
  std::vector<float> out_buf_;
  std::vector<double> scratch_;
};

enum class ActionStatus { kOk = 0, kNoAction = 1, kStale = 2 };

struct RunnerStats {
  std::uint64_t inferences = 0;
  std::uint64_t lock_misses = 0;
  std::uint64_t dropped_observations = 0;   // 推理线程还没取走就被新观测覆盖
  std::uint64_t rejected_observations = 0;  // 维度不符被拒绝
  std::uint64_t inference_errors = 0;       // 推理抛异常的次数
  // 最近 kLatencyWindow 次推理耗时（环形缓冲，按时间顺序），长时间运行内存不增长
  std::vector<double> latencies_s;
};

constexpr std::size_t kLatencyWindow = 4096;

// 推理线程从"最新观测"槽取数据推理，把动作块推给执行器；控制线程调用 action_at()（RT-safe）。
class AsyncPolicyRunner {
 public:
  AsyncPolicyRunner(PolicyRuntime runtime, std::size_t horizon, std::size_t action_dim, double dt_s,
                    ExecutorMode mode = ExecutorMode::kLatest, double ensemble_k = 0.01,
                    double max_action_age_s = 0.5);
  ~AsyncPolicyRunner();
  AsyncPolicyRunner(const AsyncPolicyRunner&) = delete;
  AsyncPolicyRunner& operator=(const AsyncPolicyRunner&) = delete;

  void start();
  void stop();

  // 控制线程调用：提交观测（复制到预分配缓冲区，try_lock，拿不到锁本次丢弃并计数）。RT-safe。
  void submit_observation(double stamp_s, const double* state, std::size_t len);

  // 控制线程调用：当前时刻的动作。RT-safe。
  ActionStatus action_at(double t_s, double* out);

  // 同步推理一次（测试和预热用，非实时）。
  void infer_once(double stamp_s, const std::vector<double>& state);

  RunnerStats stats() const;
  std::size_t action_dim() const { return dim_; }

 private:
  void worker();
  void run_inference(double stamp_s, const std::vector<double>& state);

  PolicyRuntime runtime_;
  std::size_t horizon_, dim_;
  double dt_s_;
  double max_age_s_;

  mutable std::mutex exec_mu_;
  ChunkExecutor executor_;
  std::vector<double> last_out_;
  bool has_last_ = false;

  std::mutex obs_mu_;
  std::condition_variable obs_cv_;
  std::vector<double> obs_buf_;
  double obs_stamp_ = 0.0;
  bool obs_ready_ = false;

  std::atomic<bool> running_{false};
  std::thread thread_;

  mutable std::mutex stats_mu_;
  RunnerStats stats_;
  std::atomic<std::uint64_t> lock_misses_{0};
  std::atomic<std::uint64_t> dropped_{0};
  std::atomic<std::uint64_t> rejected_{0};
  std::atomic<std::uint64_t> errors_{0};
  std::vector<double> latency_ring_;
  std::size_t latency_head_ = 0;
};

}  // namespace emb::runtime
