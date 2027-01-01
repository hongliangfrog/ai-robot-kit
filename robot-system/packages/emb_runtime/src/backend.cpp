#include "emb_runtime/backend.hpp"

#include <stdexcept>

#include "emb_runtime/json.hpp"

#ifdef EMB_RUNTIME_WITH_ONNXRUNTIME
#include "onnx_backend.hpp"
#endif

namespace emb::runtime {

LinearBackend::LinearBackend(std::size_t in, std::size_t out, std::vector<float> weight, std::vector<float> bias,
                             std::string input_name)
    : in_(in), out_(out), w_(std::move(weight)), b_(std::move(bias)) {
  if (in_ == 0 || out_ == 0) throw std::invalid_argument("线性模型维度不能为 0");
  if (w_.size() != in_ * out_) throw std::invalid_argument("weight 尺寸应为 output_dim x input_dim");
  if (b_.size() != out_) throw std::invalid_argument("bias 长度应为 output_dim");
  specs_.push_back(TensorSpec{std::move(input_name), {1, static_cast<std::int64_t>(in_)}});
}

std::unique_ptr<LinearBackend> LinearBackend::from_file(const std::string& path) {
  const Json j = Json::parse_file(path);
  std::size_t rows = 0, cols = 0;
  const auto w = j.at("weight").as_matrix(&rows, &cols);
  const auto b = j.at("bias").as_doubles("bias");
  const auto in = static_cast<std::size_t>(j.at("input_dim").as_number());
  const auto out = static_cast<std::size_t>(j.at("output_dim").as_number());
  if (rows != out || cols != in) throw std::invalid_argument("weight 形状与 input_dim / output_dim 不一致");
  const std::string name = j.contains("input_name") ? j.at("input_name").as_string() : "observation.state";
  return std::make_unique<LinearBackend>(in, out, std::vector<float>(w.begin(), w.end()),
                                         std::vector<float>(b.begin(), b.end()), name);
}

void LinearBackend::infer_multi(const std::vector<InputView>& inputs, float* output) {
  if (inputs.empty() || inputs.front().size != in_) {
    throw std::invalid_argument("线性后端需要一个长度为 input_dim 的输入");
  }
  const float* input = inputs.front().data;
  for (std::size_t o = 0; o < out_; ++o) {
    float s = b_[o];
    const float* row = &w_[o * in_];
    for (std::size_t i = 0; i < in_; ++i) s += row[i] * input[i];
    output[o] = s;
  }
}

std::unique_ptr<InferenceBackend> make_backend(const std::string& backend, const std::string& model_path,
                                               int intra_op_threads) {
  (void)intra_op_threads;
  if (backend == "linear") return LinearBackend::from_file(model_path);
  if (backend == "onnx") {
#ifdef EMB_RUNTIME_WITH_ONNXRUNTIME
    return std::make_unique<OnnxBackend>(model_path, intra_op_threads);
#else
    throw std::invalid_argument("未编译 ONNX Runtime 后端：请用 -DEMB_RUNTIME_WITH_ONNXRUNTIME=ON 重新编译");
#endif
  }
  throw std::invalid_argument("未知推理后端：" + backend + "（可选 linear / onnx）");
}

}  // namespace emb::runtime
