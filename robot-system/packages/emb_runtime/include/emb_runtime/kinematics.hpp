// 串联转动关节链的正运动学。与 Python emb_core.kinematics 相同算法（tests/golden/kinematics.json）。
#pragma once

#include <array>
#include <string>
#include <vector>

#include "emb_runtime/json.hpp"

namespace emb::runtime {

using Mat3 = std::array<double, 9>;  // 行优先
using Vec3 = std::array<double, 3>;

Mat3 mat3_identity();
Mat3 mat3_mul(const Mat3& a, const Mat3& b);
Vec3 mat3_apply(const Mat3& m, const Vec3& v);
Mat3 rpy_to_matrix(double roll, double pitch, double yaw);
Mat3 axis_angle_to_matrix(const Vec3& unit_axis, double angle);

struct RevoluteJoint {
  std::string name;
  Mat3 origin_rot;
  Vec3 origin_xyz;
  Vec3 axis;  // 单位向量
};

class KinematicChain {
 public:
  // 由 {"name", "joints": [{name, xyz_m, rpy_rad, axis}], "tool": {xyz_m, rpy_rad}} 构造。
  static KinematicChain from_json(const Json& j);

  std::size_t num_joints() const { return joints_.size(); }
  const std::string& name() const { return name_; }

  // RT-safe：不分配内存。q 长度必须等于 num_joints()（调用方保证）。
  void forward(const double* q, Mat3* rot, Vec3* pos) const;
  Vec3 tcp_position(const double* q) const;

 private:
  std::string name_;
  std::vector<RevoluteJoint> joints_;
  Mat3 tool_rot_ = mat3_identity();
  Vec3 tool_xyz_{0.0, 0.0, 0.0};
};

}  // namespace emb::runtime
