// 测试辅助：根据编译选项选择真正的 gtest 或兼容头文件。
#pragma once

#include <cstddef>
#include <vector>

#ifdef EMB_RUNTIME_USE_GTEST
#include <gtest/gtest.h>
#else
#include "emb_test.hpp"
#endif

inline void expect_vec_near(const std::vector<double>& a, const std::vector<double>& b, double tol) {
  EXPECT_EQ(a.size(), b.size());
  const std::size_t n = a.size() < b.size() ? a.size() : b.size();
  for (std::size_t i = 0; i < n; ++i) EXPECT_NEAR(a[i], b[i], tol);
}
