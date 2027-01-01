// gtest 宏子集的零依赖兼容实现（ADR-0009）。
// 支持：TEST、EXPECT_/ASSERT_ {TRUE, FALSE, EQ, NE, LT, LE, GT, GE, NEAR, THROW, NO_THROW}。
// 开启 EMB_RUNTIME_USE_GTEST=ON 时改用真正的 gtest，测试代码不变。
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace emb_test {

struct TestCase {
  const char* suite;
  const char* name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}

inline int& failures() {
  static int f = 0;
  return f;
}

struct FatalFailure {};

struct Registrar {
  Registrar(const char* suite, const char* name, std::function<void()> fn) {
    registry().push_back({suite, name, std::move(fn)});
  }
};

inline void report(const char* file, int line, const std::string& msg) {
  ++failures();
  std::cerr << file << ":" << line << ": 失败: " << msg << "\n";
}

template <typename A, typename B>
std::string cmp_msg(const char* ea, const char* eb, const A& a, const B& b, const char* op) {
  std::ostringstream os;
  os << ea << " " << op << " " << eb << "（实际 " << a << " vs " << b << "）";
  return os.str();
}

inline int run_all() {
  int failed_tests = 0;
  for (auto& t : registry()) {
    const int before = failures();
    try {
      t.fn();
    } catch (const FatalFailure&) {
    } catch (const std::exception& e) {
      report(__FILE__, __LINE__, std::string("未捕获异常：") + e.what());
    }
    const bool ok = failures() == before;
    if (!ok) ++failed_tests;
    std::cout << (ok ? "[  OK  ] " : "[ FAIL ] ") << t.suite << "." << t.name << "\n";
  }
  std::cout << registry().size() - static_cast<std::size_t>(failed_tests) << "/" << registry().size()
            << " 个测试通过\n";
  return failed_tests == 0 ? 0 : 1;
}

}  // namespace emb_test

#define EMB_TEST_CONCAT2(a, b) a##b
#define EMB_TEST_CONCAT(a, b) EMB_TEST_CONCAT2(a, b)

#define TEST(suite, name)                                                                      \
  static void EMB_TEST_CONCAT(emb_test_fn_, EMB_TEST_CONCAT(suite, EMB_TEST_CONCAT(_, name)))(); \
  static ::emb_test::Registrar EMB_TEST_CONCAT(emb_test_reg_,                                   \
                                               EMB_TEST_CONCAT(suite, EMB_TEST_CONCAT(_, name)))( \
      #suite, #name, &EMB_TEST_CONCAT(emb_test_fn_, EMB_TEST_CONCAT(suite, EMB_TEST_CONCAT(_, name)))); \
  static void EMB_TEST_CONCAT(emb_test_fn_, EMB_TEST_CONCAT(suite, EMB_TEST_CONCAT(_, name)))()

#define EMB_CHECK_(cond, msg, fatal)                          \
  do {                                                        \
    if (!(cond)) {                                            \
      ::emb_test::report(__FILE__, __LINE__, (msg));          \
      if (fatal) throw ::emb_test::FatalFailure{};            \
    }                                                         \
  } while (0)

#define EMB_CMP_(a, b, op, fatal) \
  EMB_CHECK_(((a)op(b)), ::emb_test::cmp_msg(#a, #b, (a), (b), #op), fatal)

#define EXPECT_TRUE(c) EMB_CHECK_((c), "期望为真：" #c, false)
#define EXPECT_FALSE(c) EMB_CHECK_(!(c), "期望为假：" #c, false)
#define ASSERT_TRUE(c) EMB_CHECK_((c), "期望为真：" #c, true)
#define ASSERT_FALSE(c) EMB_CHECK_(!(c), "期望为假：" #c, true)
#define EXPECT_EQ(a, b) EMB_CMP_(a, b, ==, false)
#define EXPECT_NE(a, b) EMB_CMP_(a, b, !=, false)
#define EXPECT_LT(a, b) EMB_CMP_(a, b, <, false)
#define EXPECT_LE(a, b) EMB_CMP_(a, b, <=, false)
#define EXPECT_GT(a, b) EMB_CMP_(a, b, >, false)
#define EXPECT_GE(a, b) EMB_CMP_(a, b, >=, false)
#define ASSERT_EQ(a, b) EMB_CMP_(a, b, ==, true)
#define ASSERT_NE(a, b) EMB_CMP_(a, b, !=, true)
#define ASSERT_LT(a, b) EMB_CMP_(a, b, <, true)
#define ASSERT_LE(a, b) EMB_CMP_(a, b, <=, true)
#define ASSERT_GT(a, b) EMB_CMP_(a, b, >, true)
#define ASSERT_GE(a, b) EMB_CMP_(a, b, >=, true)
#define EXPECT_NEAR(a, b, tol) \
  EMB_CHECK_(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (tol), \
             ::emb_test::cmp_msg(#a, #b, (a), (b), "≈"), false)
#define ASSERT_NEAR(a, b, tol) \
  EMB_CHECK_(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (tol), \
             ::emb_test::cmp_msg(#a, #b, (a), (b), "≈"), true)

#define EMB_THROW_(stmt, exc, fatal)                                         \
  do {                                                                       \
    bool emb_caught_ = false;                                                \
    try {                                                                    \
      stmt;                                                                  \
    } catch (const exc&) {                                                   \
      emb_caught_ = true;                                                    \
    } catch (...) {                                                          \
    }                                                                        \
    EMB_CHECK_(emb_caught_, "期望抛出 " #exc "：" #stmt, fatal);            \
  } while (0)
#define EXPECT_THROW(stmt, exc) EMB_THROW_(stmt, exc, false)
#define ASSERT_THROW(stmt, exc) EMB_THROW_(stmt, exc, true)
#define EXPECT_NO_THROW(stmt)                                                \
  do {                                                                       \
    try {                                                                    \
      stmt;                                                                  \
    } catch (...) {                                                          \
      ::emb_test::report(__FILE__, __LINE__, "不应抛出异常：" #stmt);         \
    }                                                                        \
  } while (0)
