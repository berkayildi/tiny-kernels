// Tiled matrix multiply. fp16 uses tensor cores with WMMA, other dtypes use SIMT FMA.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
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

// WMMA: 4 warps per 64x64 tile, each warp owns a 32x32 tile of 2x2 16x16 fragments.
constexpr int kWBM = 64;
constexpr int kWBN = 64;
constexpr int kWBK = 32;
constexpr int kWThreads = 128;
// Pads keep WMMA pointers 32-byte aligned and move rows off the same banks.
constexpr int kLdA = kWBK + 8;
constexpr int kLdB = kWBN + 8;
constexpr int kLdC = kWBN + 4;

__global__ void __launch_bounds__(kWThreads)
    matmul_wmma_kernel(half* __restrict__ c, const half* __restrict__ a,
                       const half* __restrict__ b, int64_t M, int64_t N, int64_t K) {
  // WMMA needs sm_70. A build with no sm_70 target traps, so it cannot return garbage.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  __shared__ __align__(32) half As[kWBM][kLdA];
  __shared__ __align__(32) half Bs[kWBK][kLdB];
  __shared__ __align__(32) float Cs[kWBM][kLdC];
  const int tid = threadIdx.x;
  const int wm = (tid / 32) / 2, wn = (tid / 32) % 2;
  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kWBM;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kWBN;
  const half zero = __float2half(0.f);

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
  }
  for (int64_t k0 = 0; k0 < K; k0 += kWBK) {
    for (int i = tid; i < kWBM * kWBK; i += kWThreads) {
      const int r = i / kWBK, k = i % kWBK;
      const int64_t gr = row0 + r, gk = k0 + k;
      As[r][k] = (gr < M && gk < K) ? a[gr * K + gk] : zero;
    }
    for (int i = tid; i < kWBK * kWBN; i += kWThreads) {
      const int k = i / kWBN, col = i % kWBN;
      const int64_t gk = k0 + k, gc = col0 + col;
      Bs[k][col] = (gk < K && gc < N) ? b[gk * N + gc] : zero;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kWBK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &As[wm * 32 + i * 16][kk], kLdA);
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &Bs[kk][wn * 32 + j * 16], kLdB);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

  // Stage the fp32 tile in shared memory, then write fp16 with bounds checks.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      wmma::store_matrix_sync(&Cs[wm * 32 + i * 16][wn * 32 + j * 16], acc[i][j], kLdC,
                              wmma::mem_row_major);
    }
  }
  __syncthreads();
  for (int i = tid; i < kWBM * kWBN; i += kWThreads) {
    const int r = i / kWBN, col = i % kWBN;
    const int64_t gr = row0 + r, gc = col0 + col;
    if (gr < M && gc < N) c[gr * N + gc] = __float2half(Cs[r][col]);
  }
#elif defined(__CUDA_ARCH__)
  __trap();
#endif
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
  static_assert(kBM == kWBM && kBN == kWBN, "both kernels use the same output tile");
  const int64_t grid_x = (N + kBN - 1) / kBN, grid_y = (M + kBM - 1) / kBM;
  TORCH_CHECK(grid_x <= INT32_MAX && grid_y <= 65535, "matmul: matrix too large");
  auto ac = a.contiguous();
  auto bc = b.contiguous();
  const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (ac.scalar_type() == at::kHalf && at::cuda::getCurrentDeviceProperties()->major >= 7) {
    matmul_wmma_kernel<<<grid, kWThreads, 0, stream>>>(
        reinterpret_cast<half*>(c.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(ac.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(bc.data_ptr<at::Half>()), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ac.scalar_type(), "matmul", [&] {
    matmul_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
        c.data_ptr<scalar_t>(), ac.data_ptr<scalar_t>(), bc.data_ptr<scalar_t>(), M, N, K);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
