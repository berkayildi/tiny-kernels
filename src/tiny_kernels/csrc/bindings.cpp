// Python bindings for all CUDA kernels in one extension.
#include <torch/extension.h>

#include <optional>

torch::Tensor softmax(torch::Tensor x);
torch::Tensor layer_norm(torch::Tensor x, std::optional<torch::Tensor> weight,
                         std::optional<torch::Tensor> bias, double eps);
torch::Tensor matmul(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softmax", &softmax, "Row-wise softmax over the last dimension");
  m.def("layer_norm", &layer_norm, "LayerNorm over the last dimension", py::arg("x"),
        py::arg("weight") = py::none(), py::arg("bias") = py::none(), py::arg("eps") = 1e-5);
  m.def("matmul", &matmul, "Tiled matrix multiply of two 2-D tensors");
}
