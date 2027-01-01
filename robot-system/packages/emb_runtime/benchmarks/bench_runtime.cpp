// 性能基准（ADR-0009）：输出 P50 / P95 / P99 / 最大延迟（微秒）。
//   emb_runtime_bench [迭代次数]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "emb_runtime/executor.hpp"
#include "emb_runtime/json.hpp"
#include "emb_runtime/policy_runtime.hpp"
#include "emb_runtime/safety.hpp"

using namespace emb::runtime;
using Clock = std::chrono::steady_clock;

namespace {

double percentile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double pos = q * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

volatile double g_sink = 0.0;  // 防止被优化掉

void bench(const std::string& name, int iters, const std::function<void(int)>& fn) {
  for (int i = 0; i < iters / 10 + 1; ++i) fn(i);  // 预热
  std::vector<double> us;
  us.reserve(static_cast<std::size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    const auto t0 = Clock::now();
    fn(i);
    us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
  }
  std::printf("%-28s n=%-7d p50=%8.3f  p95=%8.3f  p99=%8.3f  max=%8.3f us\n", name.c_str(), iters,
              percentile(us, 0.5), percentile(us, 0.95), percentile(us, 0.99), *std::max_element(us.begin(), us.end()));
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 20000;
  const std::string data = EMB_TEST_DATA_DIR;

  // 安全链（6 关节：限位 + 速度 + 力矩）
  SafetyChain chain = SafetyChain::from_json(Json::parse(R"({"schema_version": 1,
    "joint_limits": {"lower_rad": [-2,-2,-2,-2,-2,-2], "upper_rad": [2,2,2,2,2,2], "margin_rad": 0.1},
    "velocity_limits": {"max_rad_s": [1,1,1,1,1,1]},
    "effort_limits": {"max_abs_nm": [5,5,5,5,5,5]}})"),
                                             1.0 / 30.0);
  double cmd[6] = {0.1, 0.2, 0.3, 0.4, 0.5, 3.0}, q[6] = {0, 0, 0, 0, 0, 0}, eff[6] = {0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
  double out[6];
  bool hold = false;
  bench("safety_chain.filter_rt (6)", iters, [&](int) {
    chain.filter_rt(cmd, false, q, eff, out, &hold);
    g_sink = g_sink + out[0];
  });

  // 执行器（horizon 50, dim 14：ACT 双臂规模）
  const std::size_t H = 50, D = 14;
  std::vector<double> chunk(H * D);
  for (std::size_t i = 0; i < chunk.size(); ++i) chunk[i] = std::sin(static_cast<double>(i));
  ChunkExecutor latest(ExecutorMode::kLatest, 0.0, 1, H, D);
  latest.push(ChunkView{0.0, 0.02, H, D, chunk.data()});
  std::vector<double> act(D);
  bench("executor.latest (50x14)", iters, [&](int i) {
    latest.action_at(0.0005 * i, act.data());
    g_sink = g_sink + act[0];
  });
  ChunkExecutor ens(ExecutorMode::kEnsemble, 0.01, 8, H, D);
  for (int k = 0; k < 8; ++k) ens.push(ChunkView{0.02 * k, 0.02, H, D, chunk.data()});
  bench("executor.ensemble (8x50x14)", iters, [&](int i) {
    ens.action_at(0.15 + 0.00001 * i, act.data());
    g_sink = g_sink + act[0];
  });

  // 策略运行时（线性后端：只测前后处理与调度开销）
  PolicyRuntime rt = PolicyRuntime::create("linear", data + "/linear_model.json", data + "/normalizer.json");
  const std::vector<double> state{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  bench("policy_runtime.infer (linear)", iters, [&](int) {
    auto y = rt.infer(state);
    g_sink = g_sink + y[0];
  });
  return 0;
}
