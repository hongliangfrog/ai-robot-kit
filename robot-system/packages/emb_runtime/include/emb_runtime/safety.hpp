// 安全链。与 Python emb_safety 逐条一致（tests/golden/safety.json，ADR-0008）。
//
// | 过滤器 | 条件 | 结果 | 原因代码 |
// | joint_limit | 目标超出 [lower+margin, upper-margin] | 裁剪，CLAMPED | joint_limit:<i> |
// | velocity_limit | 单周期位移 > max_rad_s * period_s | 限制，CLAMPED | velocity_limit:<i> |
// | workspace | 目标 TCP 超出包围盒 | 保持，ESTOP | workspace |
// | effort | 测量力矩绝对值 > 上限 | 保持，ESTOP | effort:<i> |
// | effort（require_effort） | 没有力矩数据 | 保持，ESTOP | effort_missing |
// speed_scale ∈ (0, 1] 乘到 velocity_limits 上（首次运行新策略降速）。
//
// hold 指令直接通过；ESTOP 锁存，只能 reset() 解除。
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "emb_runtime/json.hpp"
#include "emb_runtime/kinematics.hpp"

namespace emb::runtime {

constexpr int kSafetySchemaVersion = 1;

enum class SafetyLevel { kOk = 0, kClamped = 1, kEstop = 2 };

struct SafetyResult {
  SafetyLevel level = SafetyLevel::kOk;
  bool hold = false;
  std::vector<double> position;
  std::vector<std::string> reasons;
};

class SafetyChain {
 public:
  // 由安全配置 JSON 构造（workspace.chain 必须是内联对象；Python 的 resolve_config 生成）。
  static SafetyChain from_json(const Json& cfg, double control_period_s);
  static SafetyChain from_file(const std::string& path, double control_period_s);

  std::size_t num_joints() const { return n_; }
  bool latched() const { return latched_; }
  void reset() { latched_ = false; }

  // 非实时版本：返回完整结果（含原因字符串）。
  SafetyResult filter(const std::vector<double>& cmd, bool hold, const std::vector<double>& q,
                      const std::vector<double>* effort);

  // RT-safe 版本：结果写入 out（长度 n），返回级别；不产生原因字符串。
  SafetyLevel filter_rt(const double* cmd, bool hold, const double* q, const double* effort,
                        double* out, bool* out_hold);

 private:
  std::size_t n_ = 0;
  bool has_joint_ = false;
  std::vector<double> lo_, hi_;
  bool has_vel_ = false;
  std::vector<double> max_step_;
  bool has_ws_ = false;
  std::shared_ptr<KinematicChain> chain_;
  Vec3 ws_min_{}, ws_max_{};
  bool has_effort_ = false;
  std::vector<double> max_effort_;
  bool require_effort_ = false;
  bool latched_ = false;

  SafetyLevel run(const double* cmd, bool hold, const double* q, const double* effort, double* out,
                  bool* out_hold, std::vector<std::string>* reasons);
};

}  // namespace emb::runtime
