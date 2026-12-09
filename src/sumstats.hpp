// streml - GWAS summary statistics: writing them from individual-level data, reading them, and turning them
// (together with the genotypes of the SAME individuals) into the sufficient statistics of the REML likelihood.
#pragma once
#include "kops.hpp"

namespace streml {

// One linear-regression association test per variant and trait, covariates projected out of phenotype and genotype
// (missing genotypes are mean-imputed). Three streaming passes at most.
// Output columns: CHR SNP BP A1 A2 FREQ N BETA SE Z P   (A1 = effect allele, FREQ = its frequency).
void write_sumstats(Problem& P, const std::string& out_prefix);

struct SumstatsInfo {
  size_t rows = 0, matched = 0, flipped = 0, allele_mismatch = 0, not_in_panel = 0, unusable = 0;
  bool has_n = false;
  double n_median = 0;
};
// Reads a whitespace-delimited table with a header line and aligns it with the loaded variants.
// z[j]: z-score for the counted allele (GenoData::a1) of local variant j, NaN if there is none; n[j]: sample size.
// Recognised columns (case-insensitive): SNP|ID|RSID|MARKERNAME|VARIANT_ID, A1|EA|EFFECT_ALLELE|ALLELE1,
// A2|NEA|OTHER_ALLELE|ALLELE0 (or REF + ALT next to A1), Z|ZSCORE|T_STAT, BETA|B|EFFECT (or OR), SE|STDERR, P|PVAL,
// N|NOBS|OBS_CT|NEFF. The z-score is taken from Z, else BETA/SE, else sign(BETA) and P.
SumstatsInfo read_sumstats(const std::string& path, const GenoData& g, double n_override, std::vector<double>& z, std::vector<double>& n);

struct PseudoOptions {
  int cg_max_iter = 200;
  double cg_tol = 1e-4;
};
// In-sample summary-statistics REML. With y the (unit-variance, covariate-adjusted) GWAS phenotype and Z the
// standardised genotypes of the same individuals, the REML likelihood depends on y only through Z'y and y'y:
//   y = y_par + y_perp,  y_par in span(Z),  and every genetic covariance component vanishes on y_perp.
// Z'y is recovered from the z-scores; y_par = argmin |y| s.t. Z'y = Z'y_gwas is obtained by conjugate gradients on the
// (singular, consistent) system K y_par = Z D Z'y / S; |y_perp|^2 = y'y - |y_par|^2 becomes Problem::ghost.
// Fills P.Y, P.ghost and P.yscale; requires a single trait and genotype-derived components only.
void sumstats_pseudo_phenotype(Problem& P, KOps& K, const PseudoOptions& o);

}  // namespace streml
