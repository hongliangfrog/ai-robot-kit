// 黄金用例一致性测试：读取 tests/golden/*.json（由 Python 参考实现生成），逐项比对（ADR-0008）。
// 路径由 CMake 通过 EMB_GOLDEN_DIR 宏传入。
#include <string>
#include <vector>

#include <cstdint>

#include "emb_runtime/executor.hpp"
#include "emb_runtime/image.hpp"
#include "emb_runtime/json.hpp"
#include "emb_runtime/kinematics.hpp"
#include "emb_runtime/normalizer.hpp"
#include "emb_runtime/safety.hpp"
#include "test_support.hpp"

using namespace emb::runtime;

namespace {
constexpr double kTol = 1e-9;

std::string golden(const std::string& name) { return std::string(EMB_GOLDEN_DIR) + "/" + name; }

int level_of(const std::string& s) {
  if (s == "OK") return 0;
  if (s == "CLAMPED") return 1;
  return 2;
}
}  // namespace

TEST(Golden, Safety) {
  const Json g = Json::parse_file(golden("safety.json"));
  ASSERT_EQ(static_cast<int>(g.at("schema_version").as_number()), 1);
  std::size_t checked = 0;
  for (const auto& sc : g.at("scenarios").as_array()) {
    SafetyChain chain = SafetyChain::from_json(sc.at("config"), sc.at("control_period_s").as_number());
    for (const auto& step : sc.at("steps").as_array()) {
      const auto cmd = step.at("cmd").as_doubles();
      const auto q = step.at("q").as_doubles();
      std::vector<double> effort;
      const bool has_effort = step.contains("effort") && !step.at("effort").is_null();
      if (has_effort) effort = step.at("effort").as_doubles();
      const bool hold = step.contains("hold") && step.at("hold").as_bool();
      if (step.contains("reset_before") && step.at("reset_before").as_bool()) chain.reset();
      const SafetyResult r = chain.filter(cmd, hold, q, has_effort ? &effort : nullptr);
      const Json& exp = step.at("expected");
      EXPECT_EQ(static_cast<int>(r.level), level_of(exp.at("level").as_string()));
      EXPECT_EQ(r.hold, exp.at("hold").as_bool());
      expect_vec_near(r.position, exp.at("position").as_doubles(), kTol);
      std::vector<std::string> reasons;
      for (const auto& x : exp.at("reasons").as_array()) reasons.push_back(x.as_string());
      EXPECT_TRUE(r.reasons == reasons);
      EXPECT_EQ(chain.latched(), exp.at("latched").as_bool());
      ++checked;
    }
  }
  EXPECT_GT(checked, static_cast<std::size_t>(10));
}

TEST(Golden, Executor) {
  const Json g = Json::parse_file(golden("executor.json"));
  std::size_t checked = 0;
  for (const auto& sc : g.at("scenarios").as_array()) {
    const ExecutorMode mode = parse_executor_mode(sc.at("mode").as_string());
    ChunkExecutor ex(mode, sc.at("ensemble_k").as_number(), static_cast<std::size_t>(sc.at("max_chunks").as_number()),
                     32, 16);
    for (const auto& c : sc.at("chunks").as_array()) {
      std::size_t rows = 0, cols = 0;
      const auto data = c.at("positions").as_matrix(&rows, &cols);
      ex.push(ChunkView{c.at("stamp_s").as_number(), c.at("dt_s").as_number(), rows, cols, data.data()});
    }
    std::vector<double> out(ex.dim());
    for (const auto& q : sc.at("queries").as_array()) {
      ASSERT_TRUE(ex.action_at(q.at("t_s").as_number(), out.data()));
      expect_vec_near(out, q.at("action").as_doubles(), kTol);
      EXPECT_EQ(ex.is_stale(q.at("t_s").as_number()), q.at("stale").as_bool());
      ++checked;
    }
  }
  EXPECT_GT(checked, static_cast<std::size_t>(10));
}

TEST(Golden, Normalizer) {
  const Json g = Json::parse_file(golden("normalizer.json"));
  for (const auto& sc : g.at("scenarios").as_array()) {
    const Normalizer n = Normalizer::from_json(sc.at("params"));
    auto x = sc.at("x").as_doubles();
    auto y = x;
    n.normalize(y.data(), y.size());
    expect_vec_near(y, sc.at("normalized").as_doubles(), kTol);
    n.denormalize(y.data(), y.size());
    expect_vec_near(y, x, 1e-9);
  }
}

TEST(Golden, ImagePreprocess) {
  const Json g = Json::parse_file(golden("image.json"));
  for (const auto& sc : g.at("scenarios").as_array()) {
    const ImagePreprocess p = ImagePreprocess::from_json(sc.at("params"));
    const auto h = static_cast<std::size_t>(sc.at("h").as_number());
    const auto w = static_cast<std::size_t>(sc.at("w").as_number());
    const auto pix = sc.at("image").as_doubles();
    std::vector<std::uint8_t> img(pix.size());
    for (std::size_t i = 0; i < pix.size(); ++i) img[i] = static_cast<std::uint8_t>(pix[i]);
    std::vector<float> out(p.output_size());
    p.apply(img.data(), h, w, out.data());
    const auto exp = sc.at("output").as_doubles();
    ASSERT_EQ(out.size(), exp.size());
    for (std::size_t i = 0; i < out.size(); ++i) EXPECT_NEAR(out[i], exp[i], 1e-4);
  }
}

TEST(Golden, Kinematics) {
  const Json g = Json::parse_file(golden("kinematics.json"));
  std::size_t checked = 0;
  for (const auto& sc : g.at("scenarios").as_array()) {
    const KinematicChain chain = KinematicChain::from_json(sc.at("chain"));
    for (const auto& c : sc.at("cases").as_array()) {
      const auto q = c.at("q_rad").as_doubles();
      Mat3 rot{};
      Vec3 pos{};
      chain.forward(q.data(), &rot, &pos);
      expect_vec_near(std::vector<double>(pos.begin(), pos.end()), c.at("xyz_m").as_doubles(), kTol);
      expect_vec_near(std::vector<double>(rot.begin(), rot.end()), c.at("rotation").as_doubles(), kTol);
      ++checked;
    }
  }
  EXPECT_GT(checked, static_cast<std::size_t>(5));
}
