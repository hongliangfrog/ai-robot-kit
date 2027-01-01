// pybind11 绑定：模块名 emb_runtime_py（EMB_RUNTIME_BUILD_PYTHON=ON 时构建）。
// 2026-10-29 已在 pybind11 3.0.1 + ONNX Runtime 1.31.1 上验证（learning-deploy-plan C3）。
// Python 侧由 emb_policies.runtime_policy.RuntimePolicy 使用。
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>
#include <vector>

#include "emb_runtime/image.hpp"
#include "emb_runtime/policy_runtime.hpp"
#include "emb_runtime/safety.hpp"

namespace py = pybind11;
using namespace emb::runtime;

namespace {

using U8Array = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using F64Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

class PyPolicyRuntime {
 public:
  PyPolicyRuntime(const std::string& model_path, const std::string& backend, const std::string& normalizer_path,
                  int threads)
      : rt_(PolicyRuntime::create(backend, model_path, normalizer_path, threads)) {}

  py::array_t<double> infer(F64Array state, const std::vector<U8Array>& images) {
    std::vector<double> s(state.data(), state.data() + state.size());
    std::vector<ImageInput> views;
    views.reserve(images.size());
    for (const auto& img : images) {
      if (img.ndim() != 3 || img.shape(2) != 3) throw std::invalid_argument("图像形状应为 (H, W, 3)");
      views.push_back(ImageInput{img.data(), static_cast<std::size_t>(img.shape(0)),
                                 static_cast<std::size_t>(img.shape(1))});
    }
    std::vector<double> out;
    {
      py::gil_scoped_release release;  // 推理期间释放 GIL（numpy 缓冲区由上面的 images 保持存活）
      out = rt_.infer(s, views);
    }
    return py::array_t<double>(static_cast<py::ssize_t>(out.size()), out.data());
  }

  void reset() { rt_.reset(); }
  std::size_t state_dim() const { return rt_.state_dim(); }
  std::size_t output_dim() const { return rt_.output_dim(); }
  std::vector<std::string> image_names() const {
    std::vector<std::string> names;
    for (std::size_t i = 0; i < rt_.num_images(); ++i) names.push_back(rt_.image_name(i));
    return names;
  }

 private:
  PolicyRuntime rt_;
};

}  // namespace

PYBIND11_MODULE(emb_runtime_py, m) {
  m.doc() = "emb_runtime C++ 部署运行时的 Python 绑定";

  py::class_<PyPolicyRuntime>(m, "PolicyRuntime")
      .def(py::init<const std::string&, const std::string&, const std::string&, int>(), py::arg("model_path"),
           py::arg("backend"), py::arg("normalizer_path") = "", py::arg("threads") = 1)
      .def("infer", &PyPolicyRuntime::infer, py::arg("state"), py::arg("images") = std::vector<U8Array>{})
      .def("reset", &PyPolicyRuntime::reset)
      .def_property_readonly("state_dim", &PyPolicyRuntime::state_dim)
      .def_property_readonly("output_dim", &PyPolicyRuntime::output_dim)
      .def_property_readonly("image_names", &PyPolicyRuntime::image_names);

  py::class_<SafetyChain>(m, "SafetyChain")
      .def_static("from_file", &SafetyChain::from_file, py::arg("path"), py::arg("control_period_s"))
      .def(
          "filter",
          [](SafetyChain& c, const std::vector<double>& cmd, bool hold, const std::vector<double>& q,
             py::object effort) {
            std::vector<double> e;
            const bool has = !effort.is_none();
            if (has) e = effort.cast<std::vector<double>>();
            SafetyResult r = c.filter(cmd, hold, q, has ? &e : nullptr);
            return py::make_tuple(static_cast<int>(r.level), r.hold, r.position, r.reasons);
          },
          py::arg("cmd"), py::arg("hold"), py::arg("q"), py::arg("effort") = py::none())
      .def("reset", &SafetyChain::reset)
      .def_property_readonly("latched", &SafetyChain::latched);

  py::class_<ImagePreprocess>(m, "ImagePreprocess")
      .def(py::init<>())
      .def_readwrite("out_h", &ImagePreprocess::out_h)
      .def_readwrite("out_w", &ImagePreprocess::out_w)
      .def("apply", [](const ImagePreprocess& p, U8Array img) {
        if (img.ndim() != 3 || img.shape(2) != 3) throw std::invalid_argument("图像形状应为 (H, W, 3)");
        py::array_t<float> out({static_cast<py::ssize_t>(3), static_cast<py::ssize_t>(p.out_h),
                                static_cast<py::ssize_t>(p.out_w)});
        p.apply(img.data(), static_cast<std::size_t>(img.shape(0)), static_cast<std::size_t>(img.shape(1)),
                out.mutable_data());
        return out;
      });
}
