cmake_minimum_required(VERSION 3.22)
project(emb_runtime VERSION 1.3.1 LANGUAGES CXX)

# 部署运行时（ADR-0009、ADR-0015）。默认构建零第三方依赖。
option(EMB_RUNTIME_WERROR "警告视为错误（CI 开启）" OFF)
option(EMB_RUNTIME_USE_GTEST "使用系统 GTest（否则用兼容头文件 tests/emb_test.hpp）" OFF)
option(EMB_RUNTIME_WITH_ONNXRUNTIME "编译 ONNX Runtime 后端" OFF)
option(EMB_RUNTIME_BUILD_PYTHON "编译 pybind11 绑定 emb_runtime_py" OFF)
option(EMB_RUNTIME_SANITIZE "启用 ASan / UBSan（Debug 构建）" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(EMB_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
if(EMB_RUNTIME_WERROR)
  list(APPEND EMB_WARNINGS -Werror)
endif()

add_library(emb_runtime
  src/json.cpp
  src/kinematics.cpp
  src/safety.cpp
  src/executor.cpp
  src/normalizer.cpp
  src/image.cpp
  src/backend.cpp
  src/policy_runtime.cpp
  src/rt_loop.cpp
)
target_include_directories(emb_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(emb_runtime PRIVATE ${EMB_WARNINGS})
set_target_properties(emb_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(emb_runtime PUBLIC Threads::Threads)

if(EMB_RUNTIME_SANITIZE)
  target_compile_options(emb_runtime PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(emb_runtime PUBLIC -fsanitize=address,undefined)
endif()

if(EMB_RUNTIME_WITH_ONNXRUNTIME)
  # 预编译包解压后设置 ONNXRUNTIME_ROOT（含 include/ 和 lib/）
  set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 预编译包目录")
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${ONNXRUNTIME_ROOT}/include REQUIRED)
  find_library(ORT_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib REQUIRED)
  target_include_directories(emb_runtime SYSTEM PRIVATE ${ORT_INCLUDE})  # 第三方头文件的告警不受 -Werror 约束
  target_link_libraries(emb_runtime PUBLIC ${ORT_LIB})
  target_compile_definitions(emb_runtime PUBLIC EMB_RUNTIME_WITH_ONNXRUNTIME)  # 测试据此打开 ONNX 一致性用例
endif()

# ---------------------------------------------------------------- 测试
enable_testing()
set(EMB_GOLDEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/golden")
set(EMB_TEST_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

set(EMB_TEST_SOURCES tests/test_runtime.cpp tests/test_golden.cpp tests/test_rt_loop.cpp tests/test_backend_conformance.cpp)
if(EMB_RUNTIME_USE_GTEST)
  find_package(GTest REQUIRED)
  add_executable(emb_runtime_tests ${EMB_TEST_SOURCES})
  target_link_libraries(emb_runtime_tests PRIVATE emb_runtime GTest::gtest GTest::gtest_main)
  target_compile_definitions(emb_runtime_tests PRIVATE EMB_RUNTIME_USE_GTEST)
else()
  add_executable(emb_runtime_tests ${EMB_TEST_SOURCES} tests/test_main.cpp)
  target_link_libraries(emb_runtime_tests PRIVATE emb_runtime)
endif()
target_include_directories(emb_runtime_tests PRIVATE tests)
target_compile_options(emb_runtime_tests PRIVATE ${EMB_WARNINGS})
target_compile_definitions(emb_runtime_tests PRIVATE
  EMB_GOLDEN_DIR="${EMB_GOLDEN_DIR}" EMB_TEST_DATA_DIR="${EMB_TEST_DATA_DIR}")
add_test(NAME emb_runtime_tests COMMAND emb_runtime_tests)

# ---------------------------------------------------------------- 基准
add_executable(emb_runtime_bench benchmarks/bench_runtime.cpp)
target_link_libraries(emb_runtime_bench PRIVATE emb_runtime)
target_compile_options(emb_runtime_bench PRIVATE ${EMB_WARNINGS})
target_compile_definitions(emb_runtime_bench PRIVATE EMB_TEST_DATA_DIR="${EMB_TEST_DATA_DIR}"
  EMB_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../configs")

# ---------------------------------------------------------------- Python 绑定
if(EMB_RUNTIME_BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(emb_runtime_py bindings/py_module.cpp)
  target_link_libraries(emb_runtime_py PRIVATE emb_runtime)
endif()

install(TARGETS emb_runtime ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
