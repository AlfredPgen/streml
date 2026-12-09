// streml - the linear mixed model "problem" and matrix-free operators for its covariance components
#pragma once
#include "engine.hpp"
#include "pheno.hpp"

namespace streml {

struct SparseGrm {  // symmetric, full CSR storage
  size_t n = 0;
  std::vector<size_t> rowptr;
  std::vector<uint32_t> col;
  std::vector<float> val;
  std::string name;
  void mul(const double* x, double* y) const;
  double diag(size_t i) const;
};
struct DenseGrm {  // symmetric N x N in FP32, rows padded to a multiple of 64
  size_t n = 0, ld = 0;
  ABuf<float> a;
  std::string name;
  void init(size_t n_) { n = n_; ld = ((n + 63) / 64) * 64; a.resize(n * ld); }
  float& at(size_t i, size_t j) { return a.p[i * ld + j]; }
  float at(size_t i, size_t j) const { return a.p[i * ld + j]; }
  void mul(const double* X, size_t ldx, int ncol, double* Y, size_t ldy) const;  // Y = A X
};
struct GxeFactor {
  std::string name;
  std::vector<std::vector<double>> D;  // one weight vector per level (indicator) or a single quantitative vector
};

// GCTA-compatible GRM files
// lowerN: number of variants observed in both individuals of each pair (GCTA's .grm.N.bin)
void write_grm_bin(const std::string& prefix, const std::vector<SampleId>& ids, const std::vector<float>& lower, const std::vector<float>& lowerN);
void read_grm_bin(const std::string& prefix, std::vector<SampleId>& ids, std::vector<float>& lower);
void read_grm_ids(const std::string& prefix, std::vector<SampleId>& ids);

struct Problem {
  size_t N = 0;
  int T = 1;
  std::vector<std::string> trait_names;
  std::vector<double> Y;       // N x T column-major: scaled, projected, zero where masked
  std::vector<double> yscale;  // per-trait scale factor (original = scaled * yscale)
  std::vector<std::vector<uint8_t>> mask;
  std::vector<size_t> nobs;
  bool common_mask = true;     // all traits observed on the same individuals
  bool common_proj = true;     // all traits share the same fixed-effect design
  Projector proj;
  GenoData* geno = nullptr;
  Engine* eng = nullptr;
  bool use_geno = true;
  std::vector<GxeFactor> gxe;
  std::vector<SparseGrm> sparse;
  std::vector<DenseGrm> dense;
  std::vector<double> res_diag;  // empty = identity
  std::vector<int> binary;       // per trait
  std::vector<double> case_frac, prevalence;
  // Summary-statistics mode (single trait). Y then holds the reconstructed part of the phenotype that lies in the
  // span of the genotypes; 'ghost' is the remaining sum of squares (y'y - Y'Y >= 0). That remainder is orthogonal to
  // every genotype-derived component, so it only ever meets the residual variance: y'Py gains ghost / Ve.
  double ghost = 0;
  bool from_sumstats = false;
  std::vector<double> sumstat_z, sumstat_n;  // per local variant (NaN where a variant has no statistic)
  std::vector<double> Xraw;      // the common design matrix before any mask (N x ncov_raw), kept for pairwise REML
  int ncov_raw = 0;

  int n_geno() const { return (use_geno && geno) ? geno->n_groups : 0; }
  int n_comp() const { return n_geno() + (int)gxe.size() + (int)sparse.size() + (int)dense.size(); }
  std::vector<std::string> comp_names() const;
  size_t dof() const { size_t d = 0; for (int t = 0; t < T; t++) d += nobs[t] - (size_t)proj.rank[t]; return d; }
  size_t n_union() const { return N; }
};

class KOps {
 public:
  explicit KOps(Problem& p);
  Problem& P;
  size_t N;
  int T, C, Cg, Ce, Cs, Cd, Ltot;
  double S_all = 0;
  std::vector<std::vector<double>> diagK;  // C x N: exact diagonal of each (normalised) component
  void compute_diag();
  // Y = mask o [ sum_c K_c X G_c + resdiag o (X R) ]  for nrhs stacked vectors (each N x T, column-major)
  void applyV(const std::vector<Mat>& G, const Mat& R, const double* X, double* Y, int nrhs);
  // Bilinear forms bil(c,p) = x_a^T K_c x_b for column pairs p=(a,b) of X (N x ncol), and products
  // prod[(c*nprod + q)*N + i] = (K_c x_{prod_cols[q]})_i.  Either output may be skipped (nullptr / empty).
  void forms(const double* X, int ncol, const std::vector<std::pair<int, int>>& pairs, Mat* bil,
             const std::vector<int>& prod_cols, double* prod, bool by_jk = false, std::vector<double>* bil_jk = nullptr);
  // Same as the product part of forms(), restricted to one jackknife block of variants (genotype components only)
  void prod_jk(const double* X, int ncol, int jk, double* prod);
  uint64_t n_applyV = 0, n_forms = 0;
  double cols_applyV = 0;

 private:
  std::vector<double> buf_in_, buf_out_;
  bool dall_ready_ = false;
  std::vector<double> dall_;                 // diagonal correction of the pooled GRM
  std::vector<std::vector<double>> dgxe_;    // ... of each GxE component
  void missing_terms();
};

}  // namespace streml
