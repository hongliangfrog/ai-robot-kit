# 统一命令入口。所有日常操作都通过 make 完成，CI 调用同样的目标。
# 约定：Python 相关命令通过 uv 运行；`*-stdlib` 目标只依赖系统 Python + numpy + PyYAML，
# 用于还没有执行 `make setup` 的环境。

SHELL := /bin/bash
PYTHON ?= python3
UV ?= uv
BUILD_DIR ?= build/emb_runtime
CMAKE_BUILD_TYPE ?= Release

.PHONY: help setup lock fmt fmt-check lint type layers test test-cov test-stdlib check \
        check-stdlib golden golden-check cpp-configure cpp-build cpp-test cpp-bench \
        sim-eval bench-python test-gpu test-hil test-fast test-sim eval-smoke eval-release fault-drill \
        release-check clean

help:  ## 列出所有目标
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup:  ## 创建 .venv，安装全部工作区包和开发工具
	$(UV) sync --all-packages --group dev

lock:  ## 重新解析并锁定依赖（生成 / 更新 uv.lock）
	$(UV) lock

fmt:  ## 自动格式化
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

fmt-check:  ## 检查格式
	$(UV) run ruff format --check .

lint:  ## ruff lint
	$(UV) run ruff check .

type:  ## mypy 类型检查
	$(UV) run mypy

layers:  ## 检查分层依赖规则与第三方隔离规则
	$(PYTHON) tools/check_layers.py

test:  ## 运行全部 Python 测试（pytest）
	$(UV) run pytest

test-cov:  ## 带覆盖率运行测试
	$(UV) run pytest --cov --cov-report=term-missing

test-stdlib:  ## 不依赖 pytest，用系统 Python 运行全部测试
	$(PYTHON) tools/run_tests.py

golden:  ## 由 Python 参考实现重新生成黄金用例（接口变更时使用，需同步提交）
	$(PYTHON) tools/gen_golden.py --write

golden-check:  ## 检查黄金用例与当前 Python 实现一致（含错误码文档）
	$(PYTHON) tools/gen_golden.py --check
	$(PYTHON) tools/gen_error_codes.py --check

check: fmt-check lint type layers golden-check test  ## CI 等价的完整检查

check-stdlib: layers golden-check test-stdlib  ## 未安装开发工具时的最小检查

cpp-configure:
	cmake -S packages/emb_runtime -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
	      -DEMB_RUNTIME_WERROR=ON

cpp-build: cpp-configure  ## 编译 C++ 运行时
	cmake --build $(BUILD_DIR) -j

cpp-test: cpp-build  ## 运行 C++ 测试（含与 Python 的黄金用例一致性测试）
	ctest --test-dir $(BUILD_DIR) --output-on-failure

cpp-bench: cpp-build  ## 运行 C++ 性能基准
	$(BUILD_DIR)/emb_runtime_bench

sim-eval:  ## 仿真评测冒烟（未 setup 时也能运行）
	$(PYTHON) tools/emb.py eval --experiment sim_reach_scripted

bench-python:  ## Python 侧热点基准（安全链、执行器），与 C++ 基准对比
	$(PYTHON) tools/bench_python.py

test-gpu:  ## 需要 GPU 的测试（手动执行）
	EMB_GPU=1 $(UV) run pytest -m gpu

test-hil:  ## 真机测试（手动执行，务必手放急停）
	EMB_HIL=1 $(UV) run pytest tests/hil -m hil

# ---------------------------------------------------------------- 分层测试目标（docs/history/integration-readiness-todo.md P3-3）
# test-fast → test-sim → eval-smoke → eval-release：验证成本递增，CI 只跑前两个；
# eval-smoke 供本地 / 夜间任务手动或按 cron 触发（P3-4），eval-release 供发版前手动触发。

test-fast:  ## 纯单元测试 + 装配冒烟（不启动 MuJoCo，< 3 分钟），CI 默认跑这个
	$(UV) run pytest -m "not sim and not hil and not gpu"

test-sim:  ## MuJoCo 仿真测试（不含整机评测），CI 第二阶段
	$(UV) run pytest -m sim

eval-smoke:  ## 整机评测冒烟（3 回合，几分钟），发现"接上了但跑不通"类回归
	$(PYTHON) tools/eval_humanoid.py --trials 3 --out outputs/eval_smoke

eval-release:  ## 发版前整机评测（每条件 ≥ 20 次），给出 Wilson 95% 区间，人工确认后发版
	$(PYTHON) tools/eval_humanoid.py --trials 20 --out outputs/eval_release

fault-drill:  ## 故障演练：统一装配的仿真整机上逐个注入激光 / 底盘 / 定位 / 监督故障，检查停车、错误码、恢复
	$(PYTHON) tools/fault_drill.py --profile service --out outputs/fault_drill

release-check:  ## 发布检查：只读项 + 读取已有的评测 / 演练 / 长稳结果（迭代 v43）
	$(PYTHON) tools/release_check.py --eval outputs/eval_release --drill outputs/fault_drill --soak outputs/soak \
	    --out outputs/release_check.md

clean:  ## 删除构建产物（不删除 outputs/ 和数据）
	rm -rf build .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
