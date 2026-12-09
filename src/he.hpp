// streml - moment-based baselines: randomized Haseman-Elston regression and in-sample LD score regression
#pragma once
#include "reml_core.hpp"

namespace streml {

struct HeOptions {
  int n_probes = 20;
  int jk_blocks = 100;
  uint64_t seed = 1;
  bool jackknife = true;
  bool lhs_jackknife = true;  // leave-one-block-out the trace terms as well (extra pass; single-mask case)
  int max_cols = 512;         // cap on probe columns when traits have different missingness patterns
  bool bend = true;
  int se_method = 0;          // 0 = auto (analytic when applicable, else jackknife), 1 = analytic, 2 = jackknife
};
// Randomized HE regression (method of moments) for all traits and all trait pairs in one or two streaming
// passes; block-jackknife standard errors; PSD bending of the genetic covariance matrices.
// Returns the fitted model (scaled-trait scale) so that callers can use it as REML starting values.
FitResult run_he(Problem& P, KOps& K, const HeOptions& o, const std::string& out_prefix, bool write_report = true);

struct LdscOptions {
  int jk_blocks = 200;
  bool free_intercept = true;
};
void run_ldsc(Problem& P, KOps& K, const LdscOptions& o, const std::string& out_prefix);

}  // namespace streml
