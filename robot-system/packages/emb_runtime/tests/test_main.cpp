// 兼容头文件模式下的测试入口（使用真正的 gtest 时由 GTest::gtest_main 提供）。
#include "emb_test.hpp"

int main() { return emb_test::run_all(); }
