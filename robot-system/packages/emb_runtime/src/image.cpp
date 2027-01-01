#include "emb_runtime/image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace emb::runtime {

ImagePreprocess ImagePreprocess::from_json(const Json& j) {
  ImagePreprocess p;
  if (j.contains("out_h")) p.out_h = static_cast<std::size_t>(j.at("out_h").as_number());
  if (j.contains("out_w")) p.out_w = static_cast<std::size_t>(j.at("out_w").as_number());
  if (p.out_h == 0 || p.out_w == 0) throw std::invalid_argument("输出尺寸必须为正");
  auto triple = [&](const char* key, std::array<float, 3>* dst) {
    if (!j.contains(key)) return;
    const auto v = j.at(key).as_doubles(key);
    if (v.size() != 3) throw std::invalid_argument(std::string(key) + " 应为 3 个数");
    for (std::size_t c = 0; c < 3; ++c) (*dst)[c] = static_cast<float>(v[c]);
  };
  triple("mean", &p.mean);
  triple("std", &p.std);
  for (float s : p.std) {
    if (!(s > 0.0f)) throw std::invalid_argument("std 必须为正");
  }
  return p;
}

void ImagePreprocess::apply(const std::uint8_t* src, std::size_t h, std::size_t w, float* dst) const {
  // 与 Python resize_bilinear 相同：半像素中心，钳位到 [0, n-1]，逐步 float32 运算
  const float sy = static_cast<float>(h) / static_cast<float>(out_h);
  const float sx = static_cast<float>(w) / static_cast<float>(out_w);
  const float hmax = static_cast<float>(h - 1), wmax = static_cast<float>(w - 1);
  const std::size_t plane = out_h * out_w;
  for (std::size_t oy = 0; oy < out_h; ++oy) {
    const float ys = std::min(std::max((static_cast<float>(oy) + 0.5f) * sy - 0.5f, 0.0f), hmax);
    const auto y0 = static_cast<std::size_t>(std::floor(ys));
    const std::size_t y1 = std::min(y0 + 1, h - 1);
    const float wy = ys - static_cast<float>(y0);
    for (std::size_t ox = 0; ox < out_w; ++ox) {
      const float xs = std::min(std::max((static_cast<float>(ox) + 0.5f) * sx - 0.5f, 0.0f), wmax);
      const auto x0 = static_cast<std::size_t>(std::floor(xs));
      const std::size_t x1 = std::min(x0 + 1, w - 1);
      const float wx = xs - static_cast<float>(x0);
      for (std::size_t c = 0; c < 3; ++c) {
        const float a = src[(y0 * w + x0) * 3 + c], b = src[(y0 * w + x1) * 3 + c];
        const float d = src[(y1 * w + x0) * 3 + c], e = src[(y1 * w + x1) * 3 + c];
        const float top = a * (1.0f - wx) + b * wx;
        const float bot = d * (1.0f - wx) + e * wx;
        const float v = (top * (1.0f - wy) + bot * wy) / 255.0f;
        dst[c * plane + oy * out_w + ox] = (v - mean[c]) / std[c];
      }
    }
  }
}

}  // namespace emb::runtime
