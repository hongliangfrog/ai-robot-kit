// 均值-方差归一化。与 Python emb_policies.normalizer 一致（tests/golden/normalizer.json）。
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "emb_runtime/json.hpp"

namespace emb::runtime {

class Normalizer {
 public:
  Normalizer() = default;
  Normalizer(std::vector<double> mean, std::vector<double> std, double eps = 1e-8);
  static Normalizer from_json(const Json& j);
  static Normalizer from_file(const std::string& path);
  static Normalizer identity(std::size_t dim);

  std::size_t dim() const { return mean_.size(); }
  // RT-safe：原地变换长度 dim 的向量；x 的长度可以是 dim 的整数倍（逐行处理）。
  void normalize(double* x, std::size_t len) const;
  void denormalize(double* x, std::size_t len) const;

 private:
  std::vector<double> mean_;
  std::vector<double> scale_;
};

}  // namespace emb::runtime
