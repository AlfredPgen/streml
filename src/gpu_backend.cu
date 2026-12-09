// streml - optional CUDA backend (built only with -DENABLE_CUDA=ON).
//
// STATUS: EXPERIMENTAL. This file could not be compiled or run in the environment where streml was developed
// (no CUDA toolkit / GPU available); it is provided as a straightforward cuBLAS port of the CPU block kernel:
//   decode packed block on the device -> T = A^T V (SGEMM) -> host mixing -> Out += A C (SGEMM, FP64 accumulation).
// The CPU path is always available and is used automatically when no device is found.
#include "engine.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace streml {

#define CU_CHECK(x)                                                                                   \
  do {                                                                                                \
    cudaError_t _e = (x);                                                                             \
    if (_e != cudaSuccess) fail("CUDA error %s at %s:%d", cudaGetErrorString(_e), __FILE__, __LINE__); \
  } while (0)
#define CB_CHECK(x)                                                                    \
  do {                                                                                 \
    cublasStatus_t _s = (x);                                                           \
    if (_s != CUBLAS_STATUS_SUCCESS) fail("cuBLAS error %d at %s:%d", (int)_s, __FILE__, __LINE__); \
  } while (0)

struct GpuBackend {
  size_t Npad = 0, N = 0, bpv = 0;
  bool dosage8 = false;
  cublasHandle_t h = nullptr;
  float* dV = nullptr;      size_t capV = 0;   // Npad x n_in
  double* dOut = nullptr;   size_t capO = 0;   // Npad x n_out (FP64 accumulators)
  float* dTmp = nullptr;    size_t capTmp = 0; // Npad x n_out (FP32 per-block result)
  float* dA = nullptr;                         // Npad x KB decoded block (column-major)
  uint8_t* dPacked = nullptr;                  // KB x bpv
  float* dLut = nullptr;                       // KB x 256
  float* dT = nullptr;      size_t capT = 0;   // KB x n_in
  float* dC = nullptr;      size_t capC = 0;   // KB x n_out
  std::vector<float> hT, hC;
  std::vector<double> hOut;
  int n_in = 0, n_out = 0, m = 0;
};

static const int GKB = (int)GenoStore::KB;

__global__ void decode2_kernel(const uint8_t* packed, const float* lut, float* A, size_t Npad, size_t bpv, int m) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Npad * (size_t)m) return;
  size_t q = idx / Npad, i = idx % Npad;
  unsigned code = (packed[q * bpv + (i >> 2)] >> (2 * (i & 3))) & 3u;
  A[idx] = lut[q * 4 + code];
}
__global__ void decode8_kernel(const uint8_t* packed, const float* lut, float* A, size_t Npad, size_t bpv, int m) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Npad * (size_t)m) return;
  size_t q = idx / Npad, i = idx % Npad;
  A[idx] = lut[q * 256 + packed[q * bpv + i]];
}
__global__ void accum_kernel(const float* src, double* dst, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += (double)src[idx];
}

bool gpu_available() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
  return n > 0;
}
GpuBackend* gpu_create(size_t Npad, size_t N, size_t bpv, bool dosage8) {
  GpuBackend* g = new GpuBackend();
  g->Npad = Npad; g->N = N; g->bpv = bpv; g->dosage8 = dosage8;
  CB_CHECK(cublasCreate(&g->h));
  CU_CHECK(cudaMalloc(&g->dA, Npad * (size_t)GKB * sizeof(float)));
  CU_CHECK(cudaMalloc(&g->dPacked, (size_t)GKB * bpv));
  CU_CHECK(cudaMalloc(&g->dLut, (size_t)GKB * 256 * sizeof(float)));
  return g;
}
void gpu_destroy(GpuBackend* g) {
  if (!g) return;
  cudaFree(g->dV); cudaFree(g->dOut); cudaFree(g->dTmp); cudaFree(g->dA); cudaFree(g->dPacked); cudaFree(g->dLut); cudaFree(g->dT); cudaFree(g->dC);
  if (g->h) cublasDestroy(g->h);
  delete g;
}
template <class Tp>
static void ensure(Tp*& p, size_t& cap, size_t need) {
  if (cap >= need) return;
  if (p) cudaFree(p);
  CU_CHECK(cudaMalloc(&p, need * sizeof(Tp)));
  cap = need;
}
void gpu_begin_pass(GpuBackend* g, const float* Vf, int n_in, int n_out) {
  g->n_in = n_in; g->n_out = n_out;
  if (n_in > 0) {
    ensure(g->dV, g->capV, g->Npad * (size_t)n_in);
    ensure(g->dT, g->capT, (size_t)GKB * n_in);
    CU_CHECK(cudaMemcpy(g->dV, Vf, g->Npad * (size_t)n_in * sizeof(float), cudaMemcpyHostToDevice));
  }
  if (n_out > 0) {
    ensure(g->dOut, g->capO, g->Npad * (size_t)n_out);
    ensure(g->dTmp, g->capTmp, g->Npad * (size_t)n_out);
    ensure(g->dC, g->capC, (size_t)GKB * n_out);
    CU_CHECK(cudaMemset(g->dOut, 0, g->Npad * (size_t)n_out * sizeof(double)));
  }
}
void gpu_pass1(GpuBackend* g, const uint8_t* packed, const float* lut, int m, double* T) {
  g->m = m;
  const size_t lw = g->dosage8 ? 256 : 4;
  CU_CHECK(cudaMemcpy(g->dPacked, packed, (size_t)m * g->bpv, cudaMemcpyHostToDevice));
  CU_CHECK(cudaMemcpy(g->dLut, lut, (size_t)m * lw * sizeof(float), cudaMemcpyHostToDevice));
  size_t total = g->Npad * (size_t)m;
  unsigned blocks = (unsigned)((total + 255) / 256);
  if (g->dosage8) decode8_kernel<<<blocks, 256>>>(g->dPacked, g->dLut, g->dA, g->Npad, g->bpv, m);
  else decode2_kernel<<<blocks, 256>>>(g->dPacked, g->dLut, g->dA, g->Npad, g->bpv, m);
  CU_CHECK(cudaGetLastError());
  const float one = 1.f, zero = 0.f;
  // T (m x n_in, column-major) = A^T (m x Npad) * V (Npad x n_in)
  CB_CHECK(cublasSgemm(g->h, CUBLAS_OP_T, CUBLAS_OP_N, m, g->n_in, (int)g->Npad, &one, g->dA, (int)g->Npad, g->dV, (int)g->Npad, &zero, g->dT, m));
  g->hT.resize((size_t)m * g->n_in);
  CU_CHECK(cudaMemcpy(g->hT.data(), g->dT, (size_t)m * g->n_in * sizeof(float), cudaMemcpyDeviceToHost));
  for (int q = 0; q < m; q++) for (int b = 0; b < g->n_in; b++) T[(size_t)q * g->n_in + b] = (double)g->hT[(size_t)b * m + q];
}
void gpu_pass2(GpuBackend* g, const float* C, size_t ldC, int m) {
  if (g->n_out <= 0) return;
  // device C is m x n_out column-major: column o = host row o of C
  g->hC.resize((size_t)m * g->n_out);
  for (int o = 0; o < g->n_out; o++) memcpy(&g->hC[(size_t)o * m], C + (size_t)o * ldC, (size_t)m * sizeof(float));
  CU_CHECK(cudaMemcpy(g->dC, g->hC.data(), (size_t)m * g->n_out * sizeof(float), cudaMemcpyHostToDevice));
  const float one = 1.f, zero = 0.f;
  CB_CHECK(cublasSgemm(g->h, CUBLAS_OP_N, CUBLAS_OP_N, (int)g->Npad, g->n_out, m, &one, g->dA, (int)g->Npad, g->dC, m, &zero, g->dTmp, (int)g->Npad));
  size_t total = g->Npad * (size_t)g->n_out;
  accum_kernel<<<(unsigned)((total + 255) / 256), 256>>>(g->dTmp, g->dOut, total);
  CU_CHECK(cudaGetLastError());
}
void gpu_end_pass(GpuBackend* g, double* Vout, size_t ldout) {
  if (g->n_out <= 0) return;
  g->hOut.resize(g->Npad * (size_t)g->n_out);
  CU_CHECK(cudaMemcpy(g->hOut.data(), g->dOut, g->Npad * (size_t)g->n_out * sizeof(double), cudaMemcpyDeviceToHost));
  for (int o = 0; o < g->n_out; o++) memcpy(Vout + (size_t)o * ldout, &g->hOut[(size_t)o * g->Npad], g->N * sizeof(double));
}

}  // namespace streml
