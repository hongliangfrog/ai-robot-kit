#include "emb_runtime/rt_loop.hpp"

#include <stdexcept>

#include "test_support.hpp"

using emb_runtime::RtConfig;
using emb_runtime::RtLoop;
using emb_runtime::SmootherConfig;
using emb_runtime::VelocitySmoother;

TEST(RtLoop, RunsCyclesAndCountsOverruns) {
  RtConfig c;
  c.period_s = 0.001;
  int n = 0;
  RtLoop loop(c, [&](double) { ++n; });
  const auto s = loop.run(50);
  EXPECT_EQ(n, 50);
  EXPECT_EQ(s.cycles, 50u);
  EXPECT_GE(s.jitter_max_us, s.jitter_p50_us);
  RtConfig bad;
  bad.period_s = 0.0;
  const RtLoop::Step noop = [](double) {};
  EXPECT_THROW(RtLoop(bad, noop), std::invalid_argument);
}

TEST(VelocitySmoother, AccelLimitedAndDirectionKept) {
  SmootherConfig c;
  c.max_accel = {0.5, 0.5, 1.0};
  c.max_decel = {-1.0, -1.0, -2.0};
  VelocitySmoother vs(c);
  vs.step({0.4, 0.2, 0.0}, 0.0);
  const auto v = vs.step({0.4, 0.2, 0.0}, 0.1);
  EXPECT_NEAR(v[0], 0.05, 1e-9);        // 与 Python 版同算法（test_core_control_nav.py）
  EXPECT_NEAR(v[1] / v[0], 0.5, 1e-9);
}

TEST(VelocitySmoother, ClosedLoopRestartsFromMeasured) {
  SmootherConfig c;
  c.max_accel = {0.5, 0.5, 1.0};
  c.closed_loop = true;
  VelocitySmoother vs(c);
  vs.step({0.3, 0.0, 0.0}, 0.0);
  for (int k = 1; k <= 10; ++k) vs.step({0.3, 0.0, 0.0}, 0.1 * k);
  const auto v = vs.step({0.3, 0.0, 0.0}, 1.1, {0.0, 0.0, 0.0});
  EXPECT_NEAR(v[0], 0.05, 1e-9);        // 与 Python 版 test_skills_refinement.py 同一用例
}

TEST(VelocitySmoother, TimeoutRampsToZero) {
  SmootherConfig c;
  c.timeout_s = 0.3;
  VelocitySmoother vs(c);
  vs.step({0.3, 0.0, 0.0}, 0.0);
  for (int k = 1; k <= 10; ++k) vs.step({0.3, 0.0, 0.0}, 0.1 * k);
  EXPECT_NEAR(vs.velocity()[0], 0.3, 1e-9);
  const auto v = vs.tick(1.5);
  EXPECT_LT(v[0], 0.3);
}
