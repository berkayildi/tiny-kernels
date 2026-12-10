// Row-wise softmax over the last dimension. One thread block per row.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cfloat>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

struct MaxSum {
  float m;
  float s;
};

// Merge two partial (max, sum) pairs; a max of -inf means an empty partial.
__device__ __forceinline__ MaxSum merge(MaxSum a, MaxSum b) {
  if (a.m == -INFINITY) return b;
  if (b.m == -INFINITY) return a;
  float m = fmaxf(a.m, b.m);
  return {m, a.s * __expf(a.m - m) + b.s * __expf(b.m - m)};
}

__device__ __forceinline__ MaxSum warp_reduce(MaxSum v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    MaxSum o{__shfl_xor_sync(0xffffffff, v.m, offset), __shfl_xor_sync(0xffffffff, v.s, offset)};
    v = merge(v, o);
  }
  return v;
}

template <typename scalar_t>
__global__ void softmax_kernel(scalar_t* __restrict__ out, const scalar_t* __restrict__ in,
                               int64_t n_cols) {
  const int64_t row = blockIdx.x;
  const scalar_t* in_row = in + row * n_cols;
  scalar_t* out_row = out + row * n_cols;

  // Pass 1: online max and sum per thread, then warp and block reduce.
  MaxSum v{-INFINITY, 0.f};
  for (int64_t c = threadIdx.x; c < n_cols; c += kThreads) {
    float x = static_cast<float>(in_row[c]);
    v = merge(v, {x, 1.f});
  }
  v = warp_reduce(v);

  __shared__ MaxSum partial[kWarps];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < kWarps ? partial[lane] : MaxSum{-INFINITY, 0.f};
    v = warp_reduce(v);
    if (lane == 0) partial[0] = v;
  }
  __syncthreads();
  const float row_max = partial[0].m;
  const float inv_sum = 1.f / partial[0].s;

  // Pass 2: write the normalised output.
  for (int64_t c = threadIdx.x; c < n_cols; c += kThreads) {
    float x = static_cast<float>(in_row[c]);
    out_row[c] = static_cast<scalar_t>(__expf(x - row_max) * inv_sum);
  }
}

}  // namespace

torch::Tensor softmax(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda(), "softmax: input must be a CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "softmax: input must have at least one dimension");
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf ||
                  x.scalar_type() == at::kBFloat16,
              "softmax: unsupported dtype ", x.scalar_type());
  const c10::cuda::CUDAGuard guard(x.device());
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const int64_t n_cols = xc.size(-1);
  const int64_t n_rows = n_cols == 0 ? 0 : xc.numel() / n_cols;
  if (n_rows == 0) return out;
  TORCH_CHECK(n_rows <= INT32_MAX, "softmax: too many rows");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, xc.scalar_type(), "softmax", [&] {
    softmax_kernel<scalar_t><<<static_cast<unsigned>(n_rows), kThreads, 0, stream>>>(
        out.data_ptr<scalar_t>(), xc.data_ptr<scalar_t>(), n_cols);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softmax", &softmax, "Row-wise softmax over the last dimension");
}
