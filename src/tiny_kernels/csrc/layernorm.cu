// LayerNorm over the last dimension. One thread block per row.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <optional>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

// Welford state: count, mean and sum of squared deviations from the mean.
struct Welford {
  float n;
  float mean;
  float m2;
};

__device__ __forceinline__ Welford merge(Welford a, Welford b) {
  if (b.n == 0.f) return a;
  if (a.n == 0.f) return b;
  const float n = a.n + b.n;
  const float d = b.mean - a.mean;
  const float wb = b.n / n;
  return {n, a.mean + d * wb, a.m2 + b.m2 + d * d * a.n * wb};
}

__device__ __forceinline__ Welford warp_reduce(Welford v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    Welford o{__shfl_xor_sync(0xffffffff, v.n, offset),
              __shfl_xor_sync(0xffffffff, v.mean, offset),
              __shfl_xor_sync(0xffffffff, v.m2, offset)};
    v = merge(v, o);
  }
  return v;
}

template <typename scalar_t>
__global__ void layernorm_kernel(scalar_t* __restrict__ out, const scalar_t* __restrict__ in,
                                 const scalar_t* __restrict__ weight,
                                 const scalar_t* __restrict__ bias, int64_t n_cols, float eps) {
  const int64_t row = blockIdx.x;
  const scalar_t* in_row = in + row * n_cols;
  scalar_t* out_row = out + row * n_cols;

  // Pass 1: Welford per thread, then warp and block reduce.
  Welford v{0.f, 0.f, 0.f};
  for (int64_t c = threadIdx.x; c < n_cols; c += kThreads) {
    v = merge(v, {1.f, static_cast<float>(in_row[c]), 0.f});
  }
  v = warp_reduce(v);

  __shared__ Welford partial[kWarps];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < kWarps ? partial[lane] : Welford{0.f, 0.f, 0.f};
    v = warp_reduce(v);
    if (lane == 0) partial[0] = v;
  }
  __syncthreads();
  const float mean = partial[0].mean;
  const float rstd = rsqrtf(partial[0].m2 / partial[0].n + eps);

  // Pass 2: normalise, scale and shift.
  for (int64_t c = threadIdx.x; c < n_cols; c += kThreads) {
    float y = (static_cast<float>(in_row[c]) - mean) * rstd;
    if (weight) y *= static_cast<float>(weight[c]);
    if (bias) y += static_cast<float>(bias[c]);
    out_row[c] = static_cast<scalar_t>(y);
  }
}

std::optional<torch::Tensor> check_param(const char* name, const std::optional<torch::Tensor>& p,
                                         const torch::Tensor& x, int64_t n_cols) {
  if (!p.has_value()) return std::nullopt;
  TORCH_CHECK(p->dim() == 1 && p->size(0) == n_cols && p->scalar_type() == x.scalar_type() &&
                  p->device() == x.device(),
              "layer_norm: ", name, " must be a 1-D ", x.scalar_type(), " tensor of size ", n_cols,
              " on ", x.device());
  return p->contiguous();
}

}  // namespace

torch::Tensor layer_norm(torch::Tensor x, std::optional<torch::Tensor> weight,
                         std::optional<torch::Tensor> bias, double eps) {
  TORCH_CHECK(x.is_cuda(), "layer_norm: input must be a CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "layer_norm: input must have at least one dimension");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "layer_norm: unsupported dtype ", x.scalar_type());
  const int64_t n_cols = x.size(-1);
  // A float count is exact up to 2^24.
  TORCH_CHECK(n_cols <= (int64_t{1} << 24), "layer_norm: last dimension too large");
  auto w = check_param("weight", weight, x, n_cols);
  auto b = check_param("bias", bias, x, n_cols);
  const c10::cuda::CUDAGuard guard(x.device());
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const int64_t n_rows = n_cols == 0 ? 0 : xc.numel() / n_cols;
  if (n_rows == 0) return out;
  TORCH_CHECK(n_rows <= INT32_MAX, "layer_norm: too many rows");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, xc.scalar_type(), "layer_norm", [&] {
    layernorm_kernel<scalar_t><<<static_cast<unsigned>(n_rows), kThreads, 0, stream>>>(
        out.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(),
        w ? w->data_ptr<scalar_t>() : nullptr, b ? b->data_ptr<scalar_t>() : nullptr, n_cols,
        static_cast<float>(eps));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
