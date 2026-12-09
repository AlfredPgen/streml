// streml - REML model specification (any number of traits / components), constraints, AI-REML outer loop
#pragma once
#include "kops.hpp"
#include <functional>

namespace streml {

// Parameters: for each random component c = 0..C-1 a symmetric T x T matrix G_c, plus the residual matrix R
// (stored as component index C). theta packs the lower triangles: idx(c,s,t), s >= t.
struct ModelSpec {
  int T = 1, C = 1;
  std::vector<uint8_t> fixed;   // theta_i held at fixed_val[i]
  VecD fixed_val;
  struct RgCon { int c, s, t; double r; };  // G_c[s,t] = r * sqrt(G_c[s,s] G_c[t,t])
  std::vector<RgCon> rgcon;

  void init(int T_, int C_) { T = T_; C = C_; fixed.assign((size_t)n_theta(), 0); fixed_val.assign((size_t)n_theta(), 0.0); rgcon.clear(); }
  int ntri() const { return T * (T + 1) / 2; }
  int n_theta() const { return (C + 1) * ntri(); }
  int idx(int c, int s, int t) const { if (s < t) std::swap(s, t); return c * ntri() + s * (s + 1) / 2 + t; }
  void fix(int c, int s, int t, double v) { fixed[(size_t)idx(c, s, t)] = 1; fixed_val[(size_t)idx(c, s, t)] = v; }
  bool is_rgcon(int i) const { for (const RgCon& r : rgcon) if (idx(r.c, r.s, r.t) == i) return true; return false; }
  std::vector<int> free_idx() const;
  void apply_constraints(VecD& theta) const;
  Mat jacobian(const VecD& theta) const;  // n_theta x n_free
  void unpack(const VecD& theta, std::vector<Mat>& G, Mat& R) const;
  VecD pack(const std::vector<Mat>& G, const Mat& R) const;
};

struct EvalOut {
  VecD score;     // d logL / d phi  (free parameters)
  Mat AI;         // average information (phi space)
  Mat mc_cov;     // Monte-Carlo covariance of the score estimate (phi space); empty if exact
  double yPy = NAN;
  int cg_iters = 0;
  bool ok = true;
  std::string note;
};
struct Evaluator {
  virtual ~Evaluator() {}
  virtual void eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) = 0;
  virtual double logl(const ModelSpec& spec, const VecD& theta) = 0;  // REML log-likelihood (GCTA convention); may be stochastic
  virtual std::string name() const = 0;
  // called by the outer loop after every update with the largest parameter change (inexact-Newton accuracy control)
  virtual void hint_step(double last_dmax) {}
  virtual void save_state(const std::string& path) {}
  virtual bool load_state(const std::string& path) { return false; }
};

struct FitOptions {
  int maxit = 30;
  double tol = 1e-4;       // max absolute change of any (co)variance parameter, in units of phenotypic variance
  bool constrain = true;   // keep variances >= 0 / covariance matrices PSD
  bool verbose = true;
  bool want_logl = true;
  std::string checkpoint;  // write theta after every iteration
  bool resume = false;
  std::string label;
};
struct FitResult {
  VecD theta;
  Mat cov;        // covariance of theta (AI^-1 + Monte-Carlo part), n_theta x n_theta
  Mat cov_ai;     // AI^-1 part only
  bool converged = false;
  int iters = 0, n_free = 0, n_bound = 0;
  double logl = NAN;
  int total_cg = 0;
};
// Summary-statistics mode: contribution of Problem::ghost (sum of squares outside the span of the genotypes) to
// y'Py, the score and the AI matrix. With Ve the residual variance: y'Py += g/Ve, dlogL/dVe += g/(2 Ve^2),
// AI(Ve,Ve) += g/(2 Ve^3); nothing else changes because every genetic component annihilates that part of y.
void add_ghost_terms(const Problem& P, const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out);
double ghost_ypy(const Problem& P, const ModelSpec& spec, const VecD& theta);
VecD default_start(const ModelSpec& spec, const Mat& pheno_cov);
FitResult reml_fit(const ModelSpec& spec_in, Evaluator& ev, const VecD& theta0, const FitOptions& fo);

// delta-method standard error of f(theta)
double delta_se(const std::function<double(const VecD&)>& f, const VecD& theta, const Mat& cov, double* value = nullptr);

struct LrtResult { bool done = false; double logl0 = NAN, lrt = NAN, pval = NAN; int df = 0; std::string label; bool boundary = true; };

// Writes GCTA-style .hsq (and a .mt.txt matrix report for multi-trait fits). theta / cov are on the scaled-trait
// scale; they are transformed back with Problem::yscale.
void write_reml_report(const std::string& out_prefix, const Problem& P, const ModelSpec& spec, const FitResult& fit,
                       const std::vector<LrtResult>& lrts, const std::string& method);

}  // namespace streml
