// 推理后端接口与实现（ADR-0015）。
//
// 多输入：模型输入是若干命名张量（float32，展平存储），如
//   "observation.state" (1, state_dim)、"observation.images.wrist" (1, 3, H, W)。
// 输出为一个张量 (1, horizon * action_dim)。
//
// - LinearBackend：y = W·x + b，只有一个输入（状态向量）；零依赖，用于流程联调、一致性测试和基准对照。
//   多输入模型时只使用名为 `state_input` 的那个输入（其他输入被忽略），便于用它替身测试图像通路。
// - OnnxBackend：ONNX Runtime C++ API，支持多输入（EMB_RUNTIME_WITH_ONNXRUNTIME=ON 时编译，未验证）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace emb::runtime {

struct TensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;  // 含 batch 维（固定为 1）
  std::size_t numel() const {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    return n;
  }
};

struct InputView {
  const float* data = nullptr;
  std::size_t size = 0;
};

class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;
  virtual const std::vector<TensorSpec>& inputs() const = 0;
  virtual std::size_t output_dim() const = 0;
  // 非实时（推理线程）。inputs 按 inputs() 的顺序给出；output 长度 output_dim()。
  virtual void infer_multi(const std::vector<InputView>& inputs, float* output) = 0;
  virtual std::string name() const = 0;

  // 单输入便捷接口（状态向量模型）。
  std::size_t input_dim() const { return inputs().empty() ? 0 : inputs().front().numel(); }
  void infer(const float* input, float* output) { infer_multi({InputView{input, input_dim()}}, output); }
};

class LinearBackend final : public InferenceBackend {
 public:
  LinearBackend(std::size_t in, std::size_t out, std::vector<float> weight, std::vector<float> bias,
                std::string input_name = "observation.state");
  static std::unique_ptr<LinearBackend> from_file(const std::string& path);

  const std::vector<TensorSpec>& inputs() const override { return specs_; }
  std::size_t output_dim() const override { return out_; }
  void infer_multi(const std::vector<InputView>& inputs, float* output) override;
  std::string name() const override { return "linear"; }

 private:
  std::size_t in_, out_;
  std::vector<float> w_;  // 行优先 (out, in)
  std::vector<float> b_;
  std::vector<TensorSpec> specs_;
};

// 按名称创建后端：linear（JSON 模型描述）/ onnx（.onnx 文件，需要编译选项）。
std::unique_ptr<InferenceBackend> make_backend(const std::string& backend, const std::string& model_path,
                                               int intra_op_threads = 1);

}  // namespace emb::runtime
