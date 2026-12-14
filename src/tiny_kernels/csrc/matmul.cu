// Tiled matrix multiply. Shared-memory tiles and a 4x4 register tile per thread.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kTM = 4;
constexpr int kTN = 4;
constexpr int kThreads = (kBM / kTM) * (kBN / kTN);

template <typename scalar_t>
__global__ void __launch_bounds__(kThreads)
    matmul_kernel(scalar_t* __restrict__ c, const scalar_t* __restrict__ a,
                  const scalar_t* __restrict__ b, int64_t M, int64_t N, int64_t K) {
  // A is stored transposed. The pad of 2 puts the 32 writes of a warp in 32 banks.
  __shared__ float As[kBK][kBM + 2];
  __shared__ float Bs[kBK][kBN];
  const int tid = threadIdx.x;
  const int tx = tid % (kBN / kTN);
  const int ty = tid / (kBN / kTN);
  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kBM;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kBN;

  float acc[kTM][kTN] = {};
  for (int64_t k0 = 0; k0 < K; k0 += kBK) {
    // Consecutive threads read consecutive addresses of A and B: coalesced loads.
    for (int i = tid; i < kBM * kBK; i += kThreads) {
      const int r = i / kBK, k = i % kBK;
      const int64_t gr = row0 + r, gk = k0 + k;
      As[k][r] = (gr < M && gk < K) ? static_cast<float>(a[gr * K + gk]) : 0.f;
    }
    for (int i = tid; i < kBK * kBN; i += kThreads) {
      const int k = i / kBN, col = i % kBN;
      const int64_t gk = k0 + k, gc = col0 + col;
      Bs[k][col] = (gk < K && gc < N) ? static_cast<float>(b[gk * N + gc]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kBK; ++k) {
      float ra[kTM], rb[kTN];
#pragma unroll
      for (int i = 0; i < kTM; ++i) ra[i] = As[k][ty * kTM + i];
#pragma unroll
      for (int j = 0; j < kTN; ++j) rb[j] = Bs[k][tx * kTN + j];
#pragma unroll
      for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kTM; ++i) {
    const int64_t gr = row0 + ty * kTM + i;
    if (gr >= M) continue;
#pragma unroll
    for (int j = 0; j < kTN; ++j) {
      const int64_t gc = col0 + tx * kTN + j;
      if (gc < N) c[gr * N + gc] = static_cast<scalar_t>(acc[i][j]);
    }
  }
}

}  // namespace

torch::Tensor matmul(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "matmul: inputs must be CUDA tensors");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "matmul: inputs must be 2-D");
  TORCH_CHECK(a.size(1) == b.size(0), "matmul: shapes ", a.sizes(), " and ", b.sizes(),
              " do not match");
  TORCH_CHECK(a.device() == b.device(), "matmul: inputs must be on the same device");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "matmul: dtypes ", a.scalar_type(), " and ",
              b.scalar_type(), " do not match");
  TORCH_CHECK(a.scalar_type() == at::kFloat || a.scalar_type() == at::kHalf ||
                  a.scalar_type() == at::kBFloat16,
              "matmul: unsupported dtype ", a.scalar_type());
  const c10::cuda::CUDAGuard guard(a.device());
  const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  auto c = torch::empty({M, N}, a.options());
  if (M == 0 || N == 0) return c;
  if (K == 0) return c.zero_();
  const int64_t grid_x = (N + kBN - 1) / kBN, grid_y = (M + kBM - 1) / kBM;
  TORCH_CHECK(grid_x <= INT32_MAX && grid_y <= 65535, "matmul: matrix too large");
  auto ac = a.contiguous();
  auto bc = b.contiguous();
  const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ac.scalar_type(), "matmul", [&] {
    matmul_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        c.data_ptr<scalar_t>(), ac.data_ptr<scalar_t>(), bc.data_ptr<scalar_t>(), M, N, K);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
