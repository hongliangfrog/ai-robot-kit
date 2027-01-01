// ONNX Runtime 后端（EMB_RUNTIME_WITH_ONNXRUNTIME=ON 时编译）。
// 状态：未验证。按 ONNX Runtime C++ API（onnxruntime_cxx_api.h）编写，需在安装后核对。
// 约定：所有输入为 float32，第一维（batch）固定为 1（动态维按 1 处理）；一个 float32 输出 (1, output_dim)。
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "emb_runtime/backend.hpp"

namespace emb::runtime {

class OnnxBackend final : public InferenceBackend {
 public:
  OnnxBackend(const std::string& model_path, int intra_op_threads)
      : env_(ORT_LOGGING_LEVEL_WARNING, "emb_runtime"),
        mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intra_op_threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    for (std::size_t i = 0; i < session_->GetInputCount(); ++i) {
      TensorSpec spec;
      spec.name = session_->GetInputNameAllocated(i, alloc).get();
      spec.shape = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      for (auto& d : spec.shape) {
        if (d < 0) d = 1;  // 动态维（batch）按 1
      }
      specs_.push_back(spec);
    }
    if (session_->GetOutputCount() < 1) throw std::runtime_error("ONNX 模型没有输出");
    out_name_ = session_->GetOutputNameAllocated(0, alloc).get();
    auto out_shape = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    out_dim_ = 1;
    for (std::size_t k = 1; k < out_shape.size(); ++k) out_dim_ *= static_cast<std::size_t>(out_shape[k] < 0 ? 1 : out_shape[k]);
    out_shape_ = {1, static_cast<int64_t>(out_dim_)};
    for (const auto& s : specs_) in_names_.push_back(s.name.c_str());
  }

  const std::vector<TensorSpec>& inputs() const override { return specs_; }
  std::size_t output_dim() const override { return out_dim_; }
  std::string name() const override { return "onnx"; }

  void infer_multi(const std::vector<InputView>& inputs, float* output) override {
    if (inputs.size() != specs_.size()) throw std::invalid_argument("ONNX 输入个数不匹配");
    std::vector<Ort::Value> values;
    values.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (inputs[i].size != specs_[i].numel()) throw std::invalid_argument("ONNX 输入 " + specs_[i].name + " 尺寸不匹配");
      values.push_back(Ort::Value::CreateTensor<float>(mem_, const_cast<float*>(inputs[i].data), inputs[i].size,
                                                       specs_[i].shape.data(), specs_[i].shape.size()));
    }
    auto out = Ort::Value::CreateTensor<float>(mem_, output, out_dim_, out_shape_.data(), 2);
    const char* out_names[] = {out_name_.c_str()};
    session_->Run(Ort::RunOptions{nullptr}, in_names_.data(), values.data(), values.size(), out_names, &out, 1);
  }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_;
  std::unique_ptr<Ort::Session> session_;
  std::vector<TensorSpec> specs_;
  std::vector<const char*> in_names_;
  std::string out_name_;
  std::size_t out_dim_ = 0;
  std::vector<int64_t> out_shape_;
};

}  // namespace emb::runtime
