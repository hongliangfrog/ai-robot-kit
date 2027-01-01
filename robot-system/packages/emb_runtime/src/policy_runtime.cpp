#include "emb_runtime/policy_runtime.hpp"

#include <stdexcept>

namespace emb::runtime {

namespace {
constexpr const char* kStateInput = "observation.state";
constexpr const char* kImagePrefix = "observation.images.";
}  // namespace

PolicyRuntime::PolicyRuntime(std::unique_ptr<InferenceBackend> backend, Normalizer state_norm,
                             Normalizer action_norm, std::vector<std::pair<std::string, ImagePreprocess>> images)
    : backend_(std::move(backend)),
      state_norm_(std::move(state_norm)),
      action_norm_(std::move(action_norm)),
      images_(std::move(images)) {
  if (!backend_) throw std::invalid_argument("backend 为空");
  if (action_norm_.dim() == 0 || backend_->output_dim() % action_norm_.dim() != 0) {
    throw std::invalid_argument("模型输出维度应为动作归一化维度的整数倍（horizon * action_dim）");
  }
  const auto& specs = backend_->inputs();
  bool has_state = false;
  for (const auto& spec : specs) {
    if (spec.name == kStateInput || specs.size() == 1) {
      if (spec.numel() != state_norm_.dim()) {
        throw std::invalid_argument("状态归一化维度与模型输入 " + spec.name + " 的尺寸不一致");
      }
      input_source_.push_back(-1);
      has_state = true;
    } else if (spec.name.rfind(kImagePrefix, 0) == 0) {
      const std::string cam = spec.name.substr(std::string(kImagePrefix).size());
      int idx = -2;
      for (std::size_t k = 0; k < images_.size(); ++k) {
        if (images_[k].first == cam) idx = static_cast<int>(k);
      }
      if (idx < 0) throw std::invalid_argument("模型需要相机 " + cam + "，但归一化文件没有它的预处理参数");
      if (spec.numel() != images_[static_cast<std::size_t>(idx)].second.output_size()) {
        throw std::invalid_argument("相机 " + cam + " 的预处理输出尺寸与模型输入不一致");
      }
      input_source_.push_back(idx);
    } else {
      throw std::invalid_argument("不认识的模型输入：" + spec.name);
    }
    input_bufs_.emplace_back(spec.numel(), 0.0f);
  }
  if (!has_state) throw std::invalid_argument("模型没有状态输入 observation.state");
  out_buf_.resize(backend_->output_dim());
  scratch_.resize(state_norm_.dim());
}

PolicyRuntime PolicyRuntime::create(const std::string& backend, const std::string& model_path,
                                    const std::string& normalizer_path, int intra_op_threads) {
  auto be = make_backend(backend, model_path, intra_op_threads);
  if (normalizer_path.empty()) {
    const std::size_t in = be->input_dim(), out = be->output_dim();
    return PolicyRuntime(std::move(be), Normalizer::identity(in), Normalizer::identity(out));
  }
  const Json j = Json::parse_file(normalizer_path);
  std::vector<std::pair<std::string, ImagePreprocess>> images;
  if (j.contains("images")) {
    for (const auto& kv : j.at("images").as_object()) images.emplace_back(kv.first, ImagePreprocess::from_json(kv.second));
  }
  return PolicyRuntime(std::move(be), Normalizer::from_json(j.at("state")), Normalizer::from_json(j.at("action")),
                       std::move(images));
}

std::vector<double> PolicyRuntime::infer(const std::vector<double>& state, const std::vector<ImageInput>& images) {
  if (state.size() != state_norm_.dim()) {
    throw std::invalid_argument("状态维度应为 " + std::to_string(state_norm_.dim()) + "，实际 " +
                                std::to_string(state.size()));
  }
  if (images.size() != images_.size()) {
    throw std::invalid_argument("图像路数应为 " + std::to_string(images_.size()) + "，实际 " +
                                std::to_string(images.size()));
  }
  scratch_ = state;
  state_norm_.normalize(scratch_.data(), scratch_.size());
  std::vector<InputView> views;
  views.reserve(input_bufs_.size());
  for (std::size_t i = 0; i < input_bufs_.size(); ++i) {
    auto& buf = input_bufs_[i];
    const int src = input_source_[i];
    if (src == -1) {
      for (std::size_t k = 0; k < scratch_.size(); ++k) buf[k] = static_cast<float>(scratch_[k]);
    } else {
      const ImageInput& im = images[static_cast<std::size_t>(src)];
      if (im.data == nullptr || im.height == 0 || im.width == 0) {
        throw std::invalid_argument("相机 " + images_[static_cast<std::size_t>(src)].first + " 的图像为空");
      }
      images_[static_cast<std::size_t>(src)].second.apply(im.data, im.height, im.width, buf.data());
    }
    views.push_back(InputView{buf.data(), buf.size()});
  }
  backend_->infer_multi(views, out_buf_.data());
  std::vector<double> out(out_buf_.begin(), out_buf_.end());
  action_norm_.denormalize(out.data(), out.size());
  return out;
}

// ---------------------------------------------------------------- AsyncPolicyRunner

AsyncPolicyRunner::AsyncPolicyRunner(PolicyRuntime runtime, std::size_t horizon, std::size_t action_dim,
                                     double dt_s, ExecutorMode mode, double ensemble_k, double max_action_age_s)
    : runtime_(std::move(runtime)),
      horizon_(horizon),
      dim_(action_dim),
      dt_s_(dt_s),
      max_age_s_(max_action_age_s),
      executor_(mode, ensemble_k, 8, horizon, action_dim),
      last_out_(action_dim, 0.0),
      obs_buf_(runtime_.state_dim(), 0.0) {
  if (horizon_ * dim_ != runtime_.output_dim()) {
    throw std::invalid_argument("horizon * action_dim 应等于模型输出维度");
  }
  if (runtime_.num_images() > 0) {
    // 图像模型的异步路径需要零拷贝帧缓冲（相机驱动直接写入），在接入真实相机驱动时实现；
    // 目前图像模型通过 PolicyRuntime::infer（Python RuntimePolicy）同步调用。
    throw std::invalid_argument("AsyncPolicyRunner 目前只支持纯状态输入的模型");
  }
  if (!(dt_s_ > 0.0)) throw std::invalid_argument("dt_s 必须为正");
}

AsyncPolicyRunner::~AsyncPolicyRunner() { stop(); }

void AsyncPolicyRunner::start() {
  if (running_.exchange(true)) return;
  thread_ = std::thread(&AsyncPolicyRunner::worker, this);
}

void AsyncPolicyRunner::stop() {
  if (!running_.exchange(false)) return;
  obs_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void AsyncPolicyRunner::submit_observation(double stamp_s, const double* state, std::size_t len) {
  // RT-safe：try_lock，拿不到锁本次丢弃（推理线程正在复制上一份观测）
  if (len != obs_buf_.size()) {
    rejected_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  std::unique_lock<std::mutex> lk(obs_mu_, std::try_to_lock);
  if (!lk.owns_lock()) {
    lock_misses_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (obs_ready_) dropped_.fetch_add(1, std::memory_order_relaxed);
  for (std::size_t i = 0; i < len; ++i) obs_buf_[i] = state[i];
  obs_stamp_ = stamp_s;
  obs_ready_ = true;
  lk.unlock();
  obs_cv_.notify_one();
}

void AsyncPolicyRunner::run_inference(double stamp_s, const std::vector<double>& state) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<double> out = runtime_.infer(state);
  const double latency = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  {
    std::lock_guard<std::mutex> lk(exec_mu_);
    executor_.push(ChunkView{stamp_s, dt_s_, horizon_, dim_, out.data()});
  }
  std::lock_guard<std::mutex> lk(stats_mu_);
  ++stats_.inferences;
  if (latency_ring_.size() < kLatencyWindow) {
    latency_ring_.push_back(latency);
  } else {
    latency_ring_[latency_head_] = latency;
  }
  latency_head_ = (latency_head_ + 1) % kLatencyWindow;
}

void AsyncPolicyRunner::infer_once(double stamp_s, const std::vector<double>& state) {
  run_inference(stamp_s, state);
}

void AsyncPolicyRunner::worker() {
  std::vector<double> local(obs_buf_.size());
  while (running_.load()) {
    double stamp = 0.0;
    {
      std::unique_lock<std::mutex> lk(obs_mu_);
      obs_cv_.wait(lk, [&] { return obs_ready_ || !running_.load(); });
      if (!running_.load()) break;
      local = obs_buf_;
      stamp = obs_stamp_;
      obs_ready_ = false;
    }
    try {
      run_inference(stamp, local);
    } catch (const std::exception&) {
      errors_.fetch_add(1, std::memory_order_relaxed);
      // 推理失败：不推新动作块，控制线程会因动作过期而进入 kStale，由上层停车
    }
  }
}

ActionStatus AsyncPolicyRunner::action_at(double t_s, double* out) {
  // RT-safe：try_lock 读执行器；拿不到锁沿用上一周期输出
  std::unique_lock<std::mutex> lk(exec_mu_, std::try_to_lock);
  if (!lk.owns_lock()) {
    lock_misses_.fetch_add(1, std::memory_order_relaxed);
    if (!has_last_) return ActionStatus::kNoAction;
    for (std::size_t j = 0; j < dim_; ++j) out[j] = last_out_[j];
    return ActionStatus::kOk;
  }
  if (!executor_.has_action()) return ActionStatus::kNoAction;
  const bool stale = executor_.age_s(t_s) > max_age_s_;
  executor_.action_at(t_s, out);
  lk.unlock();
  for (std::size_t j = 0; j < dim_; ++j) last_out_[j] = out[j];
  has_last_ = true;
  return stale ? ActionStatus::kStale : ActionStatus::kOk;
}

RunnerStats AsyncPolicyRunner::stats() const {
  std::lock_guard<std::mutex> lk(stats_mu_);
  RunnerStats s = stats_;
  s.lock_misses = lock_misses_.load();
  s.dropped_observations = dropped_.load();
  s.rejected_observations = rejected_.load();
  s.inference_errors = errors_.load();
  // 按时间顺序展开环形缓冲
  if (latency_ring_.size() < kLatencyWindow) {
    s.latencies_s = latency_ring_;
  } else {
    s.latencies_s.reserve(kLatencyWindow);
    for (std::size_t i = 0; i < kLatencyWindow; ++i) {
      s.latencies_s.push_back(latency_ring_[(latency_head_ + i) % kLatencyWindow]);
    }
  }
  return s;
}

}  // namespace emb::runtime
