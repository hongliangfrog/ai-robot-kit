#include "emb_runtime/kinematics.hpp"

#include <cmath>
#include <stdexcept>

namespace emb::runtime {

Mat3 mat3_identity() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }

Mat3 mat3_mul(const Mat3& a, const Mat3& b) {
  Mat3 r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a[i * 3 + k] * b[k * 3 + j];
      r[i * 3 + j] = s;
    }
  }
  return r;
}

Vec3 mat3_apply(const Mat3& m, const Vec3& v) {
  return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
          m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}

Mat3 rpy_to_matrix(double roll, double pitch, double yaw) {
  const double cr = std::cos(roll), sr = std::sin(roll);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  Mat3 rx{1, 0, 0, 0, cr, -sr, 0, sr, cr};
  Mat3 ry{cp, 0, sp, 0, 1, 0, -sp, 0, cp};
  Mat3 rz{cy, -sy, 0, sy, cy, 0, 0, 0, 1};
  return mat3_mul(mat3_mul(rz, ry), rx);
}

Mat3 axis_angle_to_matrix(const Vec3& a, double angle) {
  // Rodrigues：R = I + sin(θ) K + (1 - cos(θ)) K²
  const double s = std::sin(angle), c = 1.0 - std::cos(angle);
  const Mat3 k{0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0};
  const Mat3 k2 = mat3_mul(k, k);
  Mat3 r = mat3_identity();
  for (int i = 0; i < 9; ++i) r[i] += s * k[i] + c * k2[i];
  return r;
}

namespace {
Vec3 vec3_from(const Json& j, const std::string& what) {
  auto v = j.as_doubles(what);
  if (v.size() != 3) throw std::invalid_argument(what + " 长度应为 3");
  return {v[0], v[1], v[2]};
}
Vec3 opt_vec3(const Json& obj, const std::string& key) {
  return obj.contains(key) ? vec3_from(obj.at(key), key) : Vec3{0.0, 0.0, 0.0};
}
}  // namespace

KinematicChain KinematicChain::from_json(const Json& j) {
  KinematicChain chain;
  chain.name_ = j.contains("name") ? j.at("name").as_string() : "chain";
  for (const auto& jj : j.at("joints").as_array()) {
    RevoluteJoint joint;
    joint.name = jj.at("name").as_string();
    joint.origin_xyz = opt_vec3(jj, "xyz_m");
    const Vec3 rpy = opt_vec3(jj, "rpy_rad");
    joint.origin_rot = rpy_to_matrix(rpy[0], rpy[1], rpy[2]);
    Vec3 axis = vec3_from(jj.at("axis"), "axis");
    const double n = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (n < 1e-12) throw std::invalid_argument("关节 " + joint.name + " 转轴长度为零");
    joint.axis = {axis[0] / n, axis[1] / n, axis[2] / n};
    chain.joints_.push_back(joint);
  }
  if (chain.joints_.empty()) throw std::invalid_argument("运动学链至少需要一个关节");
  if (j.contains("tool") && !j.at("tool").is_null()) {
    const Json& t = j.at("tool");
    chain.tool_xyz_ = opt_vec3(t, "xyz_m");
    const Vec3 rpy = opt_vec3(t, "rpy_rad");
    chain.tool_rot_ = rpy_to_matrix(rpy[0], rpy[1], rpy[2]);
  }
  return chain;
}

void KinematicChain::forward(const double* q, Mat3* rot, Vec3* pos) const {
  Mat3 r = mat3_identity();
  Vec3 t{0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const RevoluteJoint& jt = joints_[i];
    const Vec3 dt = mat3_apply(r, jt.origin_xyz);
    t = {t[0] + dt[0], t[1] + dt[1], t[2] + dt[2]};
    r = mat3_mul(r, jt.origin_rot);
    r = mat3_mul(r, axis_angle_to_matrix(jt.axis, q[i]));
  }
  const Vec3 dt = mat3_apply(r, tool_xyz_);
  t = {t[0] + dt[0], t[1] + dt[1], t[2] + dt[2]};
  r = mat3_mul(r, tool_rot_);
  if (rot != nullptr) *rot = r;
  if (pos != nullptr) *pos = t;
}

Vec3 KinematicChain::tcp_position(const double* q) const {
  Vec3 p{};
  forward(q, nullptr, &p);
  return p;
}

}  // namespace emb::runtime
