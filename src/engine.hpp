// streml - streaming genotype "pass" engine.
// One pass computes, for a block of input vectors V (N x n_in):
//   pass 1:  T = Z^T V                         (FP32 GEMM, FP64 accumulation; Z = standardised genotypes)
//   mixing:  T'[j] = d_j * Mix_{group(j)} T[j] (tiny per-variant linear map; encodes variance components,
//                                               multi-trait covariance matrices, GxE, per-group splitting...)
//   pass 2:  Out = Z T'                        (N x n_out)
// plus optional per-group bilinear forms  v_a^T Z_k D Z_k^T v_b  ("Gram pairs") as a by-product of pass 1.
// The dense N x N GRM is never formed.
//
// Missing genotypes are not mean-imputed: unless PassSpec::raw is set, Z is replaced by D_s Z where s_i is the
// inverse (weighted) call rate of individual i, i.e. every pair (i,k) is normalised by the variants observed in both
// (separable model N_ik = S q_i q_k of the pairwise-complete divisor); the diagonal correction lives in GenoData::dcorr.
//
// Dense variants go through the tiled FP32 kernels; rare variants stored as carrier lists go through sparse kernels
// whose cost is proportional to the number of carriers.
#pragma once
#include "geno.hpp"

namespace streml {

struct MixEntry {
  int out, in;
  double coef;
};
struct PassSpec {
  int n_in = 0, n_out = 0;
  std::vector<std::vector<MixEntry>> mix;        // per variant group; empty => pass 1 only
  std::vector<std::pair<int, int>> gram_pairs;   // input column pairs (a,b)
  bool gram_by_jk = false;                       // also accumulate Gram pairs per jackknife block
  int only_jk = -1;                              // restrict the pass to one jackknife block
  bool diag_mode = false;                        // out[:,k] = sum_{j in k} d_j * lut(code_ij); ignores inputs
  bool collect_T = false;                        // return T = Z^T V for every (local) variant
  int lut_mode = 0;                              // 0 standardised genotype, 1 squared, 2 missing indicator
  bool raw = false;                              // no call-rate scaling (missing entries simply contribute 0)
  const double* ext_T = nullptr;                 // skip pass 1 and use this T (M_local x n_in, by variant) instead
};
struct PassOut {
  std::vector<double> gram;     // [group * npairs + p]   (un-normalised: includes d_j, not 1/S_k)
  std::vector<double> gram_jk;  // [(jk * n_groups + group) * npairs + p]
  std::vector<double> T_all;    // [j_local * n_in + b] when collect_T
};

struct GpuBackend;  // optional (ENABLE_CUDA)

class Engine {
 public:
  explicit Engine(GenoData& g);
  ~Engine();
  // Vin: column-major N x n_in (leading dim ldin). Vout: column-major N x n_out (overwritten).
  void run(const PassSpec& spec, const double* Vin, size_t ldin, double* Vout, size_t ldout, PassOut* out = nullptr);
  // un-normalised, unscaled diagonal of each group: d[k*N + i] = sum_{j in k} d_j z_ij^2 (missing -> 0)
  void diag(std::vector<double>& d);
  // weighted missing count per group: u[k*N + i] = sum_{j in k} d_j [g_ij missing]
  void missing_weight(std::vector<double>& u);
  // computes the call-rate scaling, exact GRM diagonals and diagonal corrections (idempotent; called lazily by run)
  void prepare_missing();

  GenoData& g;
  size_t tile = 512;       // samples per cache tile (multiple of 64); shrunk automatically when N is small
  size_t io_vars = 4096;   // read-ahead piece (variants) of the sequential streams used outside the pass engine
  size_t read_ahead = 0;   // out-of-core: work items whose genotypes helper threads read in advance (0 = workers read their own)
  bool use_gpu = false;
  // statistics
  uint64_t n_pass = 0;
  double sec_total = 0, cpu_total = 0;             // wall / CPU seconds spent inside passes
  double colvar1 = 0, colvar2 = 0;                 // column*variant units processed in pass 1 / pass 2 (dense)
  double gflops() const;   // achieved FP32 FMA rate (2 flops per FMA) of the dense kernels over all passes

  struct Work;   // per-thread scratch and accumulators
  struct Locks;  // try-locks on sample tiles / stripes of the output

 private:
  std::vector<Work*> work_;
  ABuf<float> vf_, vr_;
  size_t vf_cap_ = 0, vr_cap_ = 0;
  ABuf<double> or_;
  size_t tile_eff_ = 512, n_stripe_ = 1;
  Locks* tile_locks_ = nullptr;
  Locks* stripe_locks_ = nullptr;
  GpuBackend* gpu_ = nullptr;
  Work& work(int tid);
  size_t prep_dense(const PassSpec& sp, Work& w, const uint8_t* ptr, size_t d0, size_t m);
  void harvest_dense(const PassSpec& sp, Work& w, int nb, std::vector<double>* T_all);
  void mix_dense(const PassSpec& sp, Work& w, int nb);
  // one thread takes a super-block of dense variants through pass 1, mixing and pass 2 (ptr == nullptr: read it from disk)
  void dense_task(const PassSpec& sp, Work& w, int tid, const uint8_t* ptr, size_t d0, size_t m, const float* Vf, double* Vout,
                  size_t ldout, std::vector<double>* T_all);
  void gpu_block(const PassSpec& sp, Work& w, const uint8_t* ptr, size_t d0, size_t m, std::vector<double>* T_all);
  void sparse_task(const PassSpec& sp, Work& w, int tid, const SparseChunk& ch, size_t sidx0, size_t a, size_t b, const float* Vr,
                   size_t Bp, const double* CS, double* Or, size_t Bpo, std::vector<double>* T_all);
};

// GPU hooks (implemented in gpu_backend.cu when built with -DENABLE_CUDA=ON; otherwise stubs)
bool gpu_available();
GpuBackend* gpu_create(size_t Npad, size_t N, size_t bpv, bool dosage8);
void gpu_destroy(GpuBackend*);
// Uploads the float input block once per pass; Out is accumulated on the device in FP64 and fetched at the end.
void gpu_begin_pass(GpuBackend*, const float* Vf, int n_in, int n_out);
// packed: m variants x bpv bytes (already permuted into kernel order); lut: m x 4 (or m x 256) floats.
// Returns T (m x n_in, row-major) to the host.
void gpu_pass1(GpuBackend*, const uint8_t* packed, const float* lut, int m, double* T);
// C: n_out x m row-major coefficients (host). Accumulates Out += Z C^T on the device.
void gpu_pass2(GpuBackend*, const float* C, size_t ldC, int m);
void gpu_end_pass(GpuBackend*, double* Vout, size_t ldout);

}  // namespace streml
