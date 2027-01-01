#include "emb_runtime/normalizer.hpp"

#include <algorithm>
#include <stdexcept>

namespace emb::runtime {

Normalizer::Normalizer(std::vector<double> mean, std::vector<double> std, double eps) : mean_(std::move(mean)) {
  if (std.size() != mean_.size()) throw std::invalid_argument("mean 与 std 长度不一致");
  if (!(eps > 0.0)) throw std::invalid_argument("eps 必须为正");
  scale_.resize(std.size());
  for (std::size_t i = 0; i < std.size(); ++i) scale_[i] = std::max(std[i], eps);
}

Normalizer Normalizer::from_json(const Json& j) {
  double eps = j.contains("eps") ? j.at("eps").as_number() : 1e-8;
  return Normalizer(j.at("mean").as_doubles("mean"), j.at("std").as_doubles("std"), eps);
}

Normalizer Normalizer::from_file(const std::string& path) { return from_json(Json::parse_file(path)); }

Normalizer Normalizer::identity(std::size_t dim) {
  return Normalizer(std::vector<double>(dim, 0.0), std::vector<double>(dim, 1.0), 1e-8);
}

void Normalizer::normalize(double* x, std::size_t len) const {
  const std::size_t d = mean_.size();
  for (std::size_t i = 0; i < len; ++i) x[i] = (x[i] - mean_[i % d]) / scale_[i % d];
}

void Normalizer::denormalize(double* x, std::size_t len) const {
  const std::size_t d = mean_.size();
  for (std::size_t i = 0; i < len; ++i) x[i] = x[i] * scale_[i % d] + mean_[i % d];
}

}  // namespace emb::runtime
