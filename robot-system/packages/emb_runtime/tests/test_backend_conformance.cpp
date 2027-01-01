// 推理后端一致性测试（learning-deploy-plan C7）。
//
// 任何新后端（ONNX Runtime、TensorRT、厂商 NPU SDK……）接入前都要通过同一组检查：
//   1. 输入规格：名字、形状（batch 维固定为 1）与模型一致；
//   2. 数值：同一输入下与参照实现（LinearBackend）的输出一致；
//   3. PolicyRuntime 装配：状态归一化、图像前处理、动作反归一化、多步动作块都走得通；
//   4. 错误输入（尺寸不符）抛异常，不静默出错。
// 新后端只需在 kBackends 里加一行并提供同名测试模型（tests/data/，由 tools/gen_onnx_test_models.py 生成）。
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "emb_runtime/backend.hpp"
#include "emb_runtime/policy_runtime.hpp"
#include "test_support.hpp"

using namespace emb::runtime;

namespace {

std::string data_file(const std::string& name) { return std::string(EMB_TEST_DATA_DIR) + "/" + name; }

struct BackendCase {
  const char* backend;
  const char* linear_model;  // 与 linear_model.json 等价的模型
};

// 本次编译可用的后端
std::vector<BackendCase> backends() {
  std::vector<BackendCase> out;
#ifdef EMB_RUNTIME_WITH_ONNXRUNTIME
  out.push_back({"onnx", "linear_model.onnx"});
#endif
  return out;
}

}  // namespace

TEST(BackendConformance, MatchesLinearReference) {
  auto ref = make_backend("linear", data_file("linear_model.json"));
  for (const auto& c : backends()) {
    auto be = make_backend(c.backend, data_file(c.linear_model));
    ASSERT_EQ(be->inputs().size(), static_cast<std::size_t>(1));
    EXPECT_TRUE(be->inputs()[0].name == "observation.state");
    EXPECT_EQ(be->input_dim(), ref->input_dim());
    EXPECT_EQ(be->output_dim(), ref->output_dim());
    for (int trial = 0; trial < 5; ++trial) {
      std::vector<float> x(ref->input_dim());
      for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.7f * static_cast<float>(i + 1) + static_cast<float>(trial));
      std::vector<float> a(ref->output_dim()), b(be->output_dim());
      ref->infer(x.data(), a.data());
      be->infer(x.data(), b.data());
      for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-6);
    }
  }
}

TEST(BackendConformance, RejectsWrongInputSize) {
  for (const auto& c : backends()) {
    auto be = make_backend(c.backend, data_file(c.linear_model));
    std::vector<float> x(be->input_dim() + 1, 0.0f), y(be->output_dim());
    bool threw = false;
    try {
      be->infer_multi({InputView{x.data(), x.size()}}, y.data());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
  }
}

#ifdef EMB_RUNTIME_WITH_ONNXRUNTIME
// 两路输入（状态 + 图像）、两步动作块：第 k 步 = W·s + b + (k + 1) * mean(预处理后的图像)，再反归一化。
TEST(BackendConformance, PolicyRuntimeImageAndChunk) {
  auto rt = PolicyRuntime::create("onnx", data_file("tiny_policy.onnx"), data_file("tiny_policy.normalizer.json"));
  ASSERT_EQ(rt.num_images(), static_cast<std::size_t>(1));
  EXPECT_TRUE(rt.image_name(0) == "cam");
  ASSERT_EQ(rt.output_dim(), static_cast<std::size_t>(6));
  // 8×8 的灰度 153 图像：缩放到 4×4 后仍为 153；153/255 = 0.6，(0.6 - 0.5) / 0.25 = 0.4
  std::vector<std::uint8_t> img(8 * 8 * 3, 153);
  const std::vector<double> s{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  const auto out = rt.infer(s, {ImageInput{img.data(), 8, 8}});
  const double w = 0.5, m = 0.4;
  const double bias[3] = {0.1, 0.2, 0.3};
  for (std::size_t k = 0; k < 2; ++k) {
    for (std::size_t j = 0; j < 3; ++j) {
      const double y = w * (s[j] + s[j + 3]) + bias[j] + static_cast<double>(k + 1) * m;  // 归一化空间
      EXPECT_NEAR(out[k * 3 + j], y * 2.0 + 0.5, 1e-5);                                 // action std 2、mean 0.5
    }
  }
}
#endif
