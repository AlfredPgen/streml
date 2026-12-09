// streml - LD scores, LDAK-style LD weights, MAF/LD stratification (GREML-LDMS), alpha model
#pragma once
#include "geno.hpp"

namespace streml {

struct LdOptions {
  double window_kb = 1000;   // LD window (each side)
  size_t max_sample = 4000;  // individuals used to estimate LD (random subsample)
  int max_span = 2000;       // cap on the number of neighbours per side
  uint64_t seed = 1;
  bool ldak = false;         // also compute LDAK-style weights
};
// Fills g.ldscore (sum of bias-adjusted r^2 within the window, including the variant itself). If ldak_w is given
// and o.ldak is set, also solves the local non-negative quadratic programmes  min ||1 - R2 w||, w >= 0.
void compute_ld_scores(GenoData& g, const LdOptions& o, std::vector<double>* ldak_w);
// GREML-LDMS: n_ld_bins LD-score quantile bins within each MAF bin. maf_bounds are interior boundaries.
void assign_ldms_groups(GenoData& g, int n_ld_bins, const std::vector<double>& maf_bounds);
void assign_annot_groups(GenoData& g, const std::string& path);  // file: variant-id  group-label
void assign_chr_groups(GenoData& g);
// alpha model: Var(per-allele effect) ~ [2p(1-p)]^alpha  =>  weight of the standardised variant *= [2p(1-p)]^(1+alpha)
void apply_alpha(GenoData& g, double alpha);
void drop_empty_groups(GenoData& g);  // re-indexes groups after zero-weight variants were set to group -1

}  // namespace streml
