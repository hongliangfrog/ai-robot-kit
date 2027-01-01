#include "emb_runtime/safety.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace emb::runtime {

namespace {
void require_len(const std::vector<double>& v, std::size_t n, const std::string& what) {
  if (v.size() != n) throw std::invalid_argument(what + " 长度应为 " + std::to_string(n));
}
}  // namespace

SafetyChain SafetyChain::from_json(const Json& cfg, double control_period_s) {
  if (!cfg.contains("schema_version") ||
      static_cast<int>(cfg.at("schema_version").as_number()) != kSafetySchemaVersion) {
    throw std::invalid_argument("安全配置 schema_version 应为 " + std::to_string(kSafetySchemaVersion));
  }
  static const std::set<std::string> known = {"schema_version", "description", "speed_scale", "joint_limits",
                                              "velocity_limits", "workspace", "effort_limits"};
  for (const auto& kv : cfg.as_object()) {
    if (known.count(kv.first) == 0) throw std::invalid_argument("安全配置含未知字段：" + kv.first);
  }
  if (!(control_period_s > 0.0)) throw std::invalid_argument("control_period_s 必须为正");

  const double speed_scale = cfg.contains("speed_scale") ? cfg.at("speed_scale").as_number() : 1.0;
  if (!(speed_scale > 0.0 && speed_scale <= 1.0)) throw std::invalid_argument("speed_scale 应在 (0, 1]");

  SafetyChain c;
  std::size_t n = 0;
  auto set_n = [&](std::size_t m, const std::string& what) {
    if (n == 0) n = m;
    if (m != n) throw std::invalid_argument(what + " 的关节数与其他节不一致");
  };
  if (cfg.contains("joint_limits")) {
    const Json& s = cfg.at("joint_limits");
    auto lo = s.at("lower_rad").as_doubles("joint_limits.lower_rad");
    auto hi = s.at("upper_rad").as_doubles("joint_limits.upper_rad");
    require_len(hi, lo.size(), "joint_limits.upper_rad");
    const double margin = s.contains("margin_rad") ? s.at("margin_rad").as_number() : 0.0;
    if (margin < 0.0) throw std::invalid_argument("margin_rad 不能为负");
    for (std::size_t i = 0; i < lo.size(); ++i) {
      lo[i] += margin;
      hi[i] -= margin;
      if (lo[i] > hi[i]) throw std::invalid_argument("限位加余量后下限大于上限");
    }
    set_n(lo.size(), "joint_limits");
    c.has_joint_ = true;
    c.lo_ = lo;
    c.hi_ = hi;
  }
  if (cfg.contains("velocity_limits")) {
    auto v = cfg.at("velocity_limits").at("max_rad_s").as_doubles("velocity_limits.max_rad_s");
    for (double x : v) {
      if (!(x > 0.0)) throw std::invalid_argument("max_rad_s 必须全部为正");
    }
    set_n(v.size(), "velocity_limits");
    c.has_vel_ = true;
    c.max_step_.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) c.max_step_[i] = v[i] * speed_scale * control_period_s;
  }
  if (cfg.contains("workspace")) {
    const Json& s = cfg.at("workspace");
    if (!s.at("chain").is_object()) {
      throw std::invalid_argument("C++ 运行时要求 workspace.chain 为内联对象（用 Python resolve_config 生成）");
    }
    c.chain_ = std::make_shared<KinematicChain>(KinematicChain::from_json(s.at("chain")));
    auto mn = s.at("min_xyz_m").as_doubles("workspace.min_xyz_m");
    auto mx = s.at("max_xyz_m").as_doubles("workspace.max_xyz_m");
    require_len(mn, 3, "workspace.min_xyz_m");
    require_len(mx, 3, "workspace.max_xyz_m");
    for (int i = 0; i < 3; ++i) {
      if (!(mn[static_cast<std::size_t>(i)] < mx[static_cast<std::size_t>(i)])) {
        throw std::invalid_argument("工作空间 min_xyz_m 必须小于 max_xyz_m");
      }
      c.ws_min_[static_cast<std::size_t>(i)] = mn[static_cast<std::size_t>(i)];
      c.ws_max_[static_cast<std::size_t>(i)] = mx[static_cast<std::size_t>(i)];
    }
    set_n(c.chain_->num_joints(), "workspace.chain");
    c.has_ws_ = true;
  }
  if (cfg.contains("effort_limits")) {
    const Json& es = cfg.at("effort_limits");
    auto e = es.at("max_abs_nm").as_doubles("effort_limits.max_abs_nm");
    c.require_effort_ = es.contains("require_effort") && es.at("require_effort").as_bool();
    for (double x : e) {
      if (!(x > 0.0)) throw std::invalid_argument("max_abs_nm 必须全部为正");
    }
    set_n(e.size(), "effort_limits");
    c.has_effort_ = true;
    c.max_effort_ = e;
  }
  if (n == 0) throw std::invalid_argument("安全配置没有任何过滤器");
  c.n_ = n;
  return c;
}

SafetyChain SafetyChain::from_file(const std::string& path, double control_period_s) {
  return from_json(Json::parse_file(path), control_period_s);
}

SafetyLevel SafetyChain::run(const double* cmd, bool hold, const double* q, const double* effort, double* out,
                             bool* out_hold, std::vector<std::string>* reasons) {
  const std::size_t n = n_;
  auto hold_now = [&]() {
    for (std::size_t i = 0; i < n; ++i) out[i] = q[i];
    *out_hold = true;
  };
  if (latched_) {
    if (reasons != nullptr) reasons->push_back("latched");
    hold_now();
    return SafetyLevel::kEstop;
  }
  for (std::size_t i = 0; i < n; ++i) out[i] = cmd[i];
  *out_hold = hold;
  SafetyLevel level = SafetyLevel::kOk;
  auto estop = [&]() {
    latched_ = true;
    hold_now();
    return SafetyLevel::kEstop;
  };

  // 1. 关节限位
  if (has_joint_ && !*out_hold) {
    for (std::size_t i = 0; i < n; ++i) {
      const double v = std::min(std::max(out[i], lo_[i]), hi_[i]);
      if (v != out[i]) {
        out[i] = v;
        level = SafetyLevel::kClamped;
        if (reasons != nullptr) reasons->push_back("joint_limit:" + std::to_string(i));
      }
    }
  }
  // 2. 速度限制
  if (has_vel_ && !*out_hold) {
    for (std::size_t i = 0; i < n; ++i) {
      const double d = out[i] - q[i];
      const double dl = std::min(std::max(d, -max_step_[i]), max_step_[i]);
      if (dl != d) {
        out[i] = q[i] + dl;
        level = SafetyLevel::kClamped;
        if (reasons != nullptr) reasons->push_back("velocity_limit:" + std::to_string(i));
      }
    }
  }
  // 3. 工作空间
  if (has_ws_ && !*out_hold) {
    const Vec3 p = chain_->tcp_position(out);
    bool inside = true;
    for (std::size_t k = 0; k < 3; ++k) inside = inside && p[k] >= ws_min_[k] && p[k] <= ws_max_[k];
    if (!inside) {
      if (reasons != nullptr) reasons->push_back("workspace");
      return estop();
    }
  }
  // 4. 力矩保护（与指令是否 hold 无关）
  if (has_effort_ && effort == nullptr && require_effort_) {
    if (reasons != nullptr) reasons->push_back("effort_missing");
    return estop();
  }
  if (has_effort_ && effort != nullptr) {
    bool over = false;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::abs(effort[i]) > max_effort_[i]) {
        over = true;
        if (reasons != nullptr) reasons->push_back("effort:" + std::to_string(i));
      }
    }
    if (over) return estop();
  }
  return level;
}

SafetyResult SafetyChain::filter(const std::vector<double>& cmd, bool hold, const std::vector<double>& q,
                                 const std::vector<double>* effort) {
  require_len(cmd, n_, "cmd");
  require_len(q, n_, "q");
  if (effort != nullptr) require_len(*effort, n_, "effort");
  SafetyResult r;
  r.position.resize(n_);
  r.level = run(cmd.data(), hold, q.data(), effort != nullptr ? effort->data() : nullptr, r.position.data(),
                &r.hold, &r.reasons);
  return r;
}

SafetyLevel SafetyChain::filter_rt(const double* cmd, bool hold, const double* q, const double* effort,
                                   double* out, bool* out_hold) {
  return run(cmd, hold, q, effort, out, out_hold, nullptr);
}

}  // namespace emb::runtime
