// 图像预处理（部署前处理，与 Python emb_policies.preprocess 逐项一致，tests/golden/image.json）。
//
// 输入：HWC uint8 RGB；输出：CHW float32，步骤：
//   1. 双线性缩放到 (out_h, out_w)，半像素中心对齐（align_corners=False，与 PyTorch F.interpolate 一致）；
//   2. 除以 255；
//   3. 按通道 (x - mean[c]) / std[c]。
// 实时路径：调用方提供输出缓冲区，函数本身不分配内存。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "emb_runtime/json.hpp"

namespace emb::runtime {

struct ImagePreprocess {
  std::size_t out_h = 224;
  std::size_t out_w = 224;
  std::array<float, 3> mean{0.0f, 0.0f, 0.0f};
  std::array<float, 3> std{1.0f, 1.0f, 1.0f};

  static ImagePreprocess from_json(const Json& j);
  std::size_t output_size() const { return 3 * out_h * out_w; }

  // RT-safe：src 为 (h, w, 3) uint8，dst 长度 output_size()。
  void apply(const std::uint8_t* src, std::size_t h, std::size_t w, float* dst) const;
};

}  // namespace emb::runtime
