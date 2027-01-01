// 单元测试：JSON、安全链边界、执行器、后端、策略运行时、异步执行器。
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "emb_runtime/backend.hpp"
#include "emb_runtime/executor.hpp"
#include "emb_runtime/image.hpp"
#include "emb_runtime/json.hpp"
#include "emb_runtime/policy_runtime.hpp"
#include "emb_runtime/safety.hpp"
#include "test_support.hpp"

using namespace emb::runtime;

namespace {
std::string data_file(const std::string& name) { return std::string(EMB_TEST_DATA_DIR) + "/" + name; }
}  // namespace

// ---------------------------------------------------------------- JSON

TEST(Json, ParsesNestedDocument) {
  const Json j = Json::parse(R"({"a": [1, 2.5, -3e2], "b": {"c": "中文\n", "d": null, "e": true}})");
  EXPECT_EQ(j.at("a").size(), static_cast<std::size_t>(3));
  EXPECT_NEAR(j.at("a").at(2).as_number(), -300.0, 1e-12);
  EXPECT_TRUE(j.at("b").at("c").as_string() == "中文\n");
  EXPECT_TRUE(j.at("b").at("d").is_null());
  EXPECT_TRUE(j.at("b").at("e").as_bool());
}

TEST(Json, UnicodeEscapes) {
  const Json j = Json::parse(R"(["\u4e2d", "\ud83d\ude00"])");
  EXPECT_TRUE(j.at(0).as_string() == "中");
  EXPECT_EQ(j.at(1).as_string().size(), static_cast<std::size_t>(4));
}

TEST(Json, RejectsMalformed) {
  EXPECT_THROW(Json::parse("{\"a\": }"), JsonError);
  EXPECT_THROW(Json::parse("[1, 2"), JsonError);
  EXPECT_THROW(Json::parse("[1] x"), JsonError);
  EXPECT_THROW(Json::parse("[NaN]"), JsonError);
  std::string deep(100, '[');
  EXPECT_THROW(Json::parse(deep), JsonError);
}

TEST(Json, NullMeansUncalibrated) {
  const Json j = Json::parse("[1.0, null]");
  EXPECT_THROW(j.as_doubles("lower_rad"), JsonError);
}

// ---------------------------------------------------------------- 安全链

TEST(Safety, RejectsBadConfig) {
  EXPECT_THROW(SafetyChain::from_json(Json::parse(R"({"schema_version": 2, "joint_limits": {}})"), 0.1),
               std::invalid_argument);
  EXPECT_THROW(SafetyChain::from_json(Json::parse(R"({"schema_version": 1, "typo": {}})"), 0.1),
               std::invalid_argument);
  EXPECT_THROW(SafetyChain::from_json(
                   Json::parse(R"({"schema_version": 1, "joint_limits": {"lower_rad": [null], "upper_rad": [1]}})"),
                   0.1),
               JsonError);
  EXPECT_THROW(
      SafetyChain::from_json(Json::parse(R"({"schema_version": 1, "workspace": {"chain": "by_name",
        "min_xyz_m": [0,0,0], "max_xyz_m": [1,1,1]}})"),
                             0.1),
      std::invalid_argument);
}

TEST(Safety, RealtimePathMatchesFullPath) {
  const Json cfg = Json::parse(R"({"schema_version": 1,
    "joint_limits": {"lower_rad": [-1, -1], "upper_rad": [1, 1], "margin_rad": 0.1},
    "velocity_limits": {"max_rad_s": [1, 1]}})");
  SafetyChain a = SafetyChain::from_json(cfg, 0.1);
  SafetyChain b = SafetyChain::from_json(cfg, 0.1);
  const std::vector<double> cmd{2.0, 0.05}, q{0.85, 0.0};
  const SafetyResult full = a.filter(cmd, false, q, nullptr);
  double out[2];
  bool hold = false;
  const SafetyLevel lvl = b.filter_rt(cmd.data(), false, q.data(), nullptr, out, &hold);
  EXPECT_EQ(static_cast<int>(lvl), static_cast<int>(full.level));
  EXPECT_NEAR(out[0], full.position[0], 1e-12);
  EXPECT_NEAR(out[1], full.position[1], 1e-12);
  EXPECT_NEAR(out[0], 0.9, 1e-12);
}

TEST(Safety, EffortLatchesUntilReset) {
  SafetyChain c = SafetyChain::from_json(
      Json::parse(R"({"schema_version": 1, "effort_limits": {"max_abs_nm": [1.0]}})"), 0.1);
  const std::vector<double> e{2.0};
  EXPECT_EQ(static_cast<int>(c.filter({0.1}, false, {0.0}, &e).level), 2);
  EXPECT_TRUE(c.latched());
  const SafetyResult r = c.filter({0.1}, false, {0.0}, nullptr);
  EXPECT_TRUE(r.hold);
  EXPECT_TRUE(r.reasons.size() == 1 && r.reasons[0] == "latched");
  c.reset();
  EXPECT_EQ(static_cast<int>(c.filter({0.1}, false, {0.0}, nullptr).level), 0);
}

// ---------------------------------------------------------------- 执行器

TEST(Executor, LatestInterpolatesAndHolds) {
  ChunkExecutor ex(ExecutorMode::kLatest, 0.0, 8, 4, 1);
  const double d[] = {0.0, 1.0, 3.0};
  ex.push(ChunkView{1.0, 0.1, 3, 1, d});
  double out = 0.0;
  ASSERT_TRUE(ex.action_at(1.05, &out));
  EXPECT_NEAR(out, 0.5, 1e-12);
  ex.action_at(5.0, &out);
  EXPECT_NEAR(out, 3.0, 1e-12);
  EXPECT_TRUE(ex.is_stale(5.0));
  EXPECT_NEAR(ex.age_s(1.5), 0.3, 1e-12);
}

TEST(Executor, RejectsInvalidChunks) {
  ChunkExecutor ex(ExecutorMode::kEnsemble, 0.01, 4, 2, 2);
  const double d[] = {0, 0, 0, 0, 0, 0};
  EXPECT_THROW(ex.push(ChunkView{0.0, 0.1, 3, 2, d}), std::invalid_argument);  // 超过 max_horizon
  ex.push(ChunkView{1.0, 0.1, 2, 2, d});
  EXPECT_THROW(ex.push(ChunkView{0.5, 0.1, 2, 2, d}), std::invalid_argument);  // 时间倒退
  EXPECT_THROW(ex.push(ChunkView{2.0, 0.1, 2, 1, d}), std::invalid_argument);  // 维度变化
  EXPECT_THROW(ex.push(ChunkView{2.0, 0.0, 2, 2, d}), std::invalid_argument);  // dt 非正
}

TEST(Executor, EnsembleRingBufferKeepsNewest) {
  ChunkExecutor ex(ExecutorMode::kEnsemble, 0.0, 2, 3, 1);
  const double a[] = {0, 0, 0}, b[] = {2, 2, 2}, c[] = {4, 4, 4};
  ex.push(ChunkView{0.0, 0.1, 3, 1, a});
  ex.push(ChunkView{0.05, 0.1, 3, 1, b});
  ex.push(ChunkView{0.1, 0.1, 3, 1, c});  // 挤掉最旧的 a
  double out = 0.0;
  ex.action_at(0.12, &out);
  EXPECT_NEAR(out, 3.0, 1e-12);  // (2 + 4) / 2
}

// ---------------------------------------------------------------- 后端与策略运行时

TEST(Backend, LinearFromFile) {
  auto be = LinearBackend::from_file(data_file("linear_model.json"));
  EXPECT_EQ(be->input_dim(), static_cast<std::size_t>(6));
  EXPECT_EQ(be->output_dim(), static_cast<std::size_t>(3));
  std::vector<float> in{1, 2, 3, 4, 5, 6}, out(3);
  be->infer(in.data(), out.data());
  // weight = [I3 * 0.5 | I3 * 0.5]，bias = [0.1, 0.2, 0.3]
  EXPECT_NEAR(out[0], 0.5f * 1 + 0.5f * 4 + 0.1f, 1e-5);
  EXPECT_NEAR(out[2], 0.5f * 3 + 0.5f * 6 + 0.3f, 1e-5);
  EXPECT_THROW(make_backend("tensorrt", "x"), std::invalid_argument);
}

TEST(PolicyRuntime, NormalizesAndDenormalizes) {
  PolicyRuntime rt = PolicyRuntime::create("linear", data_file("linear_model.json"), data_file("normalizer.json"));
  EXPECT_EQ(rt.state_dim(), static_cast<std::size_t>(6));
  const std::vector<double> s{0.1, 0.2, 0.3, 1.0, 1.0, 1.0};
  const std::vector<double> y = rt.infer(s);
  ASSERT_EQ(y.size(), static_cast<std::size_t>(3));
  // 手算：state 归一化 (s - 0) / 1 = s；线性层；action 反归一化 y*2 + 0.5
  EXPECT_NEAR(y[0], (0.5 * 0.1 + 0.5 * 1.0 + 0.1) * 2.0 + 0.5, 1e-5);
  EXPECT_THROW(rt.infer({1.0}), std::invalid_argument);
}

TEST(PolicyRuntime, RejectsWrongImageCount) {
  // 纯状态模型：多给一路图像应被拒绝（图像路数必须与归一化文件中的相机一致）。
  PolicyRuntime rt = PolicyRuntime::create("linear", data_file("linear_model.json"), data_file("normalizer.json"));
  EXPECT_EQ(rt.num_images(), static_cast<std::size_t>(0));
  const std::vector<double> s{0, 0, 0, 0, 0, 0};
  std::vector<std::uint8_t> img(4 * 4 * 3, 128);
  EXPECT_THROW(rt.infer(s, {ImageInput{img.data(), 4, 4}}), std::invalid_argument);
}

TEST(Image, PreprocessIdentitySize) {
  ImagePreprocess p;
  p.out_h = 2;
  p.out_w = 2;
  std::vector<std::uint8_t> img = {0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0};
  std::vector<float> out(p.output_size());
  p.apply(img.data(), 2, 2, out.data());
  EXPECT_NEAR(out[0], 0.0, 1e-6);  // 通道 0，像素 (0, 0)
  EXPECT_NEAR(out[1], 1.0, 1e-6);  // 通道 0，像素 (0, 1)
  EXPECT_NEAR(out[4], 0.0, 1e-6);  // 通道 1，像素 (0, 0)
}

TEST(AsyncRunner, ProducesActionsWithoutBlockingControl) {
  PolicyRuntime rt = PolicyRuntime::create("linear", data_file("linear_model.json"), "");
  AsyncPolicyRunner runner(std::move(rt), 1, 3, 0.1, ExecutorMode::kLatest, 0.0, 0.5);
  double out[3];
  EXPECT_EQ(static_cast<int>(runner.action_at(0.0, out)), static_cast<int>(ActionStatus::kNoAction));
  runner.start();
  const std::vector<double> s{1, 1, 1, 1, 1, 1};
  ActionStatus st = ActionStatus::kNoAction;
  for (int i = 0; i < 200 && st == ActionStatus::kNoAction; ++i) {
    runner.submit_observation(0.0, s.data(), s.size());
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    st = runner.action_at(0.0, out);
  }
  runner.stop();
  EXPECT_EQ(static_cast<int>(st), static_cast<int>(ActionStatus::kOk));
  EXPECT_NEAR(out[0], 0.5 + 0.5 + 0.1, 1e-5);
  EXPECT_GE(runner.stats().inferences, static_cast<std::uint64_t>(1));
  // 远超过最大动作年龄：报告过期，由上层停车
  EXPECT_EQ(static_cast<int>(runner.action_at(10.0, out)), static_cast<int>(ActionStatus::kStale));
}

TEST(AsyncRunner, BoundedLatencyHistoryAndRejectCount) {
  PolicyRuntime rt = PolicyRuntime::create("linear", data_file("linear_model.json"), "");
  AsyncPolicyRunner runner(std::move(rt), 1, 3, 0.1);
  const std::vector<double> s{1, 1, 1, 1, 1, 1};
  for (std::size_t i = 0; i < kLatencyWindow + 100; ++i) runner.infer_once(0.001 * static_cast<double>(i), s);
  const double bad[2] = {0.0, 0.0};
  runner.submit_observation(0.0, bad, 2);
  const RunnerStats st = runner.stats();
  EXPECT_EQ(st.inferences, static_cast<std::uint64_t>(kLatencyWindow + 100));
  EXPECT_EQ(st.latencies_s.size(), kLatencyWindow);
  EXPECT_EQ(st.rejected_observations, static_cast<std::uint64_t>(1));
}

TEST(AsyncRunner, RejectsMismatchedHorizon) {
  PolicyRuntime rt = PolicyRuntime::create("linear", data_file("linear_model.json"), "");
  EXPECT_THROW(AsyncPolicyRunner(std::move(rt), 2, 3, 0.1), std::invalid_argument);
}
