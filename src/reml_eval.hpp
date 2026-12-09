// streml - REML evaluators: exact dense (reference / small N), stochastic PCG, and Krylov/SLQ (single GRM)
#pragma once
#include "reml_core.hpp"
#include <memory>

namespace streml {

// constant added to every evaluator's logL so that values follow GCTA's convention
//   logL = -1/2 [ log|V| + log|X'V^-1 X| + y'Py ]   on the ORIGINAL (unscaled) phenotype scale
double logl_constant(const Problem& P);

// ---------------- exact dense evaluator (builds N x N matrices; reference implementation) ----------------
class DenseEvaluator : public Evaluator {
 public:
  DenseEvaluator(Problem& P, KOps& K);
  void eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) override;
  double logl(const ModelSpec& spec, const VecD& theta) override;
  std::string name() const override { return "Exact (dense) AI"; }
  // exact tr(P dV_i) for all theta (used by tests to measure stochastic trace estimators)
  void exact_traces(const ModelSpec& spec, const VecD& theta, VecD& tr);

 private:
  Problem& P;
  KOps& K;
  size_t N, ntot;
  int T, C;
  std::vector<Mat> Kc;
  std::vector<size_t> row_t, row_i;
  std::vector<long> pos;
  Mat Xq;
  VecD yv;
  bool build(const ModelSpec& spec, const VecD& theta, Mat& Pm, VecD& w, double& logdet, double& yPy);
  void traces_from_P(const ModelSpec& spec, const Mat& Pm, VecD& tr);
};

// ---------------- stochastic AI-REML with block preconditioned CG ----------------
struct PcgOptions {
  int n_probes = 15;            // base probes (each is solved once per trait block)
  double cg_tol = 1e-4;
  int cg_maxit = 300;
  uint64_t seed = 1;
  bool hutchpp = false;         // Hutch++ (sketch + deflated Hutchinson) instead of plain Hutchinson
  bool control_variate = true;  // calibrate probe weights to exactly known traces
  bool warm_start = true;
  int lanczos_steps = 50;       // for the stochastic log-determinant (logL / LRT)
  bool verbose = false;
};
class PcgEvaluator : public Evaluator {
 public:
  PcgEvaluator(Problem& P, KOps& K, const PcgOptions& o);
  void eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) override;
  double logl(const ModelSpec& spec, const VecD& theta) override;
  std::string name() const override { return o.hutchpp ? "Stochastic AI (PCG, Hutch++)" : "Stochastic AI (PCG, Hutchinson)"; }
  // inexact Newton: the CG tolerance is tightened as the REML iteration converges (never looser than --cg-tol,
  // never tighter than what the FP32 kernels can deliver)
  void hint_step(double last_dmax) override { tol_cur = std::max(2e-6, std::min(o.cg_tol, 0.05 * last_dmax)); }
  // stochastic estimates of tr(P dV_i) for all theta at the given parameters (diagnostics / tests)
  void trace_estimates(const ModelSpec& spec, const VecD& theta, VecD& tr, VecD* tr_se = nullptr);
  uint64_t total_cg_iters = 0, total_cg_cols = 0;
  VecD cv_weights;  // probe weights after calibration

 private:
  Problem& P;
  KOps& K;
  PcgOptions o;
  size_t N, NT;
  int T, C, B;
  int nP = 0, nZ = 1;        // stacked probe count; distinct per-trait probe vectors per base probe
  std::vector<double> Zp;    // nP stacked probes (projected, masked)
  std::vector<double> Zc;    // compact probe vectors: B x nZ columns of length N
  Mat cvQ, cvQtQinv;         // centred control-variate covariates and (Q'Q)^-1
  std::vector<double> warm_y, warm_z, warm_ai, warm_s;
  int warm_ai_n = 0;
  std::vector<double> jinv;  // N x T x T block-Jacobi inverse
  double tol_cur = 1e-4;
  void setup();
  void build_precond(const std::vector<Mat>& G, const Mat& R);
  void apply_precond(const double* r, double* z) const;
  void applyA(const std::vector<Mat>& G, const Mat& R, const double* X, double* Y, int nrhs);
  int pcg(const std::vector<Mat>& G, const Mat& R, const double* Bm, double* X, int nrhs, bool warm, bool& ok);
  void dv_forms(const ModelSpec& spec, const double* X, int ncol, const std::vector<std::pair<int, int>>& sv, Mat& vals,
                const std::vector<int>& prod_cols, double* prod, const std::vector<std::pair<int, int>>* extra = nullptr, Mat* extra_bil = nullptr);
};

// ---------------- Krylov / stochastic-Lanczos-quadrature REML for a single GRM ----------------
// One (block) Lanczos run on the projected GRM yields quadrature rules that make the REML likelihood, its
// gradient and its AI matrix explicit functions of (G, R) for ANY number of traits; all REML iterations,
// constrained fits and LRTs are then free of further genotype passes. Cost: ~m passes with (T + B) columns.
struct SlqOptions {
  int n_probes = 30;
  int max_steps = 120, min_steps = 8, check_every = 2;
  double tol = 2e-5;  // stop when REML estimates on the reduced model change by less than this between checks
  uint64_t seed = 1;
  bool control_variate = true;
  bool verbose = true;
  std::string checkpoint;  // Lanczos state is saved to <checkpoint>.slq at every convergence check
  bool resume = false;
};
class SlqEvaluator : public Evaluator {
 public:
  SlqEvaluator(Problem& P, KOps& K, const SlqOptions& o);
  static bool applicable(const Problem& P, std::string* why = nullptr);
  void prepare(const ModelSpec& spec, const VecD& theta0);  // runs the Lanczos passes (adaptive stopping)
  void eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) override;
  double logl(const ModelSpec& spec, const VecD& theta) override;
  std::string name() const override { return "Krylov/SLQ AI"; }
  int steps_done = 0;

 private:
  Problem& P;
  KOps& K;
  SlqOptions o;
  size_t N;
  int T, B;
  // quadrature rules
  VecD ld_node, ld_w;          // log-det nodes / weights (all probes pooled)
  std::vector<int> ld_probe;
  VecD probe_a, probe_n2;      // calibration weight and squared norm per probe
  Mat cvQ, cvQtQinv;
  VecD d_node;                 // data nodes
  Mat d_c;                     // rows: T-vector per data node
  void make_rules(const std::vector<VecD>& al, const std::vector<VecD>& be, const Mat& H, const Mat& Cy, int nb);
};

// ---------------- many traits on one GRM: every heritability and every pairwise genetic correlation ----------------
// One block-Lanczos run from all traits (reml_pairs.cpp); the univariate and bivariate REML fits then run on the reduced
// model without further genotype passes. Writes <out>.h2.tsv and <out>.rg.tsv.
struct PairwiseOptions {
  int n_probes = 15;
  int max_steps = 120, min_steps = 8;
  double tol = 2e-5;       // stop when no variance estimate changes by more than this between checks
  uint64_t seed = 1;
  bool control_variate = true;
  bool lrt = true;         // likelihood-ratio tests of h2 = 0 and rG = 0
  bool constrain = true;
  double fit_tol = 1e-4;
  int fit_maxit = 100;
  double basis_gb = 0;     // memory allowed for the Lanczos basis (0 = no limit)
  bool exact = false;      // run the block to exhaustion: exact REML without probes (small N)
  bool by_pattern = false; // traits observed in different individuals: one Lanczos run per set of individuals also where the exact route applies
  int max_runs = 15;       // Lanczos runs allowed when traits are observed in different individuals and N is too large for the exact route
};
bool pairwise_applicable(const Problem& P, std::string* why = nullptr);
void run_pairwise_reml(Problem& P, KOps& K, const PairwiseOptions& o, const std::string& out);

// ---------------- a region from summary statistics and its in-sample LD matrix (no genotypes) ----------------
// write_ld_matrix stores the LD of the loaded variants (<out>.ld.bin, .ld.snps, .ld.info); run_ld_reml fits the
// single-trait REML model from such a matrix and the association statistics of the same individuals.
void write_ld_matrix(Problem& P, const std::string& out);
void run_ld_reml(const std::string& sumstats_path, const std::string& ld_prefix, const PairwiseOptions& o, double n_override, const std::string& out);

}  // namespace streml
