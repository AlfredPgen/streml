#include "sumstats.hpp"
#include "linalg.hpp"
#include <algorithm>
#include <fstream>
#include <unordered_map>

namespace streml {

// ------------------------------------------------------------------------------------------------------------
void write_sumstats(Problem& P, const std::string& out_prefix) {
  if (!P.geno || !P.eng) fail("--write-sumstats requires genotype data");
  if (par::size() > 1) fail("--write-sumstats is not supported under MPI (run it as a single process)");
  const double t0 = wall_time();
  GenoData& g = *P.geno;
  const size_t N = P.N, M = g.M();
  const int T = P.T;
  // input block: [ y_1 .. y_T | covariate basis Q (once if shared, else per trait) ]
  const bool shared = P.common_mask && P.common_proj;
  std::vector<int> qoff((size_t)T), qn((size_t)T);
  int ncol = T;
  for (int t = 0; t < T; t++) {
    qn[(size_t)t] = P.proj.rank[(size_t)t];
    if (shared && t > 0) { qoff[(size_t)t] = qoff[0]; continue; }
    qoff[(size_t)t] = ncol;
    ncol += qn[(size_t)t];
  }
  std::vector<double> X((size_t)ncol * N);
  memcpy(X.data(), P.Y.data(), (size_t)T * N * sizeof(double));
  for (int t = 0; t < T; t++) {
    if (shared && t > 0) break;
    if (qn[(size_t)t]) memcpy(&X[(size_t)qoff[(size_t)t] * N], P.proj.Q[(size_t)t].data(), (size_t)qn[(size_t)t] * N * sizeof(double));
  }
  PassSpec sp;
  sp.n_in = ncol; sp.collect_T = true; sp.raw = true;
  PassOut pa, pb, pc;
  P.eng->run(sp, X.data(), N, nullptr, N, &pa);
  // per-variant sum of squares (and missing count) within each trait's sample
  const int nm = P.common_mask ? 1 : T;
  std::vector<double> Mk((size_t)nm * N);
  for (int t = 0; t < nm; t++) for (size_t i = 0; i < N; i++) Mk[(size_t)t * N + i] = P.mask[(size_t)t][i] ? 1.0 : 0.0;
  sp.n_in = nm; sp.lut_mode = 1;
  P.eng->run(sp, Mk.data(), N, nullptr, N, &pb);
  bool any_missing = false;
  for (size_t j = 0; j < M; j++) if (g.miss[j] > 0) { any_missing = true; break; }
  if (any_missing) { sp.lut_mode = 2; P.eng->run(sp, Mk.data(), N, nullptr, N, &pc); }
  for (int t = 0; t < T; t++) {
    const std::string path = T == 1 ? out_prefix + ".sumstats.tsv" : out_prefix + "." + P.trait_names[(size_t)t] + ".sumstats.tsv";
    FILE* f = fopen(path.c_str(), "w");
    if (!f) fail("cannot write %s", path.c_str());
    setvbuf(f, nullptr, _IOFBF, (size_t)4 << 20);
    fprintf(f, "CHR\tSNP\tBP\tA1\tA2\tFREQ\tN\tBETA\tSE\tZ\tP\n");
    const double* y = &P.Y[(size_t)t * N];
    const double yy = dot(y, y, N), nobs = (double)P.nobs[(size_t)t];
    const int c = qn[(size_t)t], mc = P.common_mask ? 0 : t;
    size_t nout = 0;
    double sum_chi = 0;
    for (size_t j = 0; j < M; j++) {
      if (!(g.scale[j] > 0)) continue;
      const double* ta = &pa.T_all[j * (size_t)ncol];
      const double num = ta[t], s = pb.T_all[j * (size_t)nm + mc];
      double qq = 0;
      for (int k = 0; k < c; k++) qq += ta[qoff[(size_t)t] + k] * ta[qoff[(size_t)t] + k];
      const double den = s - qq;
      const double nj = any_missing ? nobs - pc.T_all[j * (size_t)nm + mc] : nobs;
      if (!(den > 1e-8 * std::max(s, 1e-300))) continue;
      // residual variance among the nj individuals with an observed genotype (their share of y'y is taken as nj / n)
      const double dfj = nj - c - 1;
      if (!(dfj > 0)) continue;
      const double u = num * num / den, sig2 = std::max(yy * nj / nobs - u, 1e-300) / dfj;
      const double b = num / den, se = std::sqrt(sig2 / den), z = b / se;
      const double fac = (double)g.scale[j] * P.yscale[(size_t)t];
      fprintf(f, "%s\t%s\t%u\t%s\t%s\t%.6g\t%.0f\t%.6g\t%.6g\t%.6f\t%.4e\n", g.chr[j].c_str(), g.id[j].c_str(), g.pos[j], g.a1[j].c_str(), g.a2[j].c_str(),
              (double)g.freq[j], nj, b * fac, se * fac, z, chi2_sf(z * z, 1));
      nout++;
      sum_chi += z * z;
    }
    fclose(f);
    LOG.info("Association statistics of %s for %zu variants (linear regression, %d covariate column(s) incl. intercept; mean chi2 %.3f) saved to %s",
             P.trait_names[(size_t)t].c_str(), nout, c, nout ? sum_chi / (double)nout : 0.0, path.c_str());
  }
  LOG.info("Summary statistics written in %.1f s", wall_time() - t0);
}

// ------------------------------------------------------------------------------------------------------------
static std::string upper(std::string s) { for (char& c : s) c = (char)toupper((unsigned char)c); return s; }

SumstatsInfo read_sumstats(const std::string& path, const GenoData& g, double n_override, std::vector<double>& z, std::vector<double>& n) {
  std::ifstream in(path);
  if (!in) fail("cannot open summary statistics file %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  if (!std::getline(in, line)) fail("%s is empty", path.c_str());
  split_ws(line, tok);
  auto find = [&](std::initializer_list<const char*> names) {
    for (const char* nm : names)
      for (size_t c = 0; c < tok.size(); c++) { std::string h = upper(tok[c]); if (!h.empty() && h[0] == '#') h = h.substr(1); if (h == nm) return (int)c; }
    return -1;
  };
  const int c_snp = find({"SNP", "ID", "RSID", "MARKERNAME", "VARIANT_ID", "MARKER", "VARIANT", "RS"});
  const int c_a1 = find({"A1", "EA", "EFFECT_ALLELE", "ALLELE1", "TESTED_ALLELE"});
  int c_a2 = find({"A2", "NEA", "OTHER_ALLELE", "ALLELE0", "ALLELE2", "NON_EFFECT_ALLELE"});
  const int c_ref = find({"REF"}), c_alt = find({"ALT"});
  const int c_z = find({"Z", "ZSCORE", "Z_SCORE", "T_STAT", "TSTAT", "Z_STAT"});
  const int c_b = find({"BETA", "B", "EFFECT", "LOG_ODDS", "LOGOR"});
  const int c_or = find({"OR", "ODDS_RATIO"});
  const int c_se = find({"SE", "STDERR", "SE_BETA", "STANDARD_ERROR", "LOG(OR)_SE"});
  const int c_p = find({"P", "PVAL", "P_VALUE", "PVALUE", "P-VALUE"});
  const int c_n = find({"N", "NOBS", "OBS_CT", "NEFF", "N_EFF", "NMISS", "SAMPLESIZE", "N_TOTAL"});
  if (c_snp < 0) fail("%s: no variant identifier column (SNP / ID / RSID / MARKERNAME / VARIANT_ID)", path.c_str());
  if (c_a1 < 0) fail("%s: no effect-allele column (A1 / EA / EFFECT_ALLELE / ALLELE1)", path.c_str());
  const bool have_eff = c_b >= 0 || c_or >= 0;
  const int mode = c_z >= 0 ? 0 : ((have_eff && c_se >= 0) ? 1 : ((have_eff && c_p >= 0) ? 2 : -1));
  if (mode < 0) fail("%s: need a Z column, or BETA (or OR) with SE, or BETA (or OR) with P", path.c_str());
  std::unordered_map<std::string, uint32_t> where;
  where.reserve(g.M() * 2);
  for (size_t j = 0; j < g.M(); j++) where.emplace(g.id[j], (uint32_t)j);
  z.assign(g.M(), NAN);
  n.assign(g.M(), NAN);
  SumstatsInfo si;
  si.has_n = c_n >= 0 || n_override > 0;
  size_t need = (size_t)std::max({c_snp, c_a1, c_a2, c_ref, c_alt, c_z, c_b, c_or, c_se, c_p, c_n}) + 1;
  std::vector<double> ns;
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.empty()) continue;
    si.rows++;
    if (tok.size() < need) { si.unusable++; continue; }
    auto it = where.find(tok[(size_t)c_snp]);
    if (it == where.end()) { si.not_in_panel++; continue; }
    const size_t j = it->second;
    if (z[j] == z[j]) continue;  // duplicate identifier: first row wins
    double zz = NAN, v, v2;
    auto effect = [&](double& e) {
      if (c_b >= 0) return parse_double(tok[(size_t)c_b], e);
      if (!parse_double(tok[(size_t)c_or], e) || !(e > 0)) return false;
      e = std::log(e);
      return true;
    };
    if (mode == 0) { if (parse_double(tok[(size_t)c_z], v)) zz = v; }
    else if (mode == 1) { if (effect(v) && parse_double(tok[(size_t)c_se], v2) && v2 > 0) zz = v / v2; }
    else { if (effect(v) && parse_double(tok[(size_t)c_p], v2) && v2 > 0 && v2 <= 1) zz = (v < 0 ? -1.0 : 1.0) * std::fabs(norm_ppf(0.5 * v2)); }
    if (!std::isfinite(zz)) { si.unusable++; continue; }
    const std::string a1 = upper(tok[(size_t)c_a1]);
    std::string a2;
    if (c_a2 >= 0) a2 = upper(tok[(size_t)c_a2]);
    else if (c_ref >= 0 && c_alt >= 0) a2 = upper(tok[(size_t)c_ref]) == a1 ? upper(tok[(size_t)c_alt]) : upper(tok[(size_t)c_ref]);
    const std::string g1 = upper(g.a1[j]), g2 = upper(g.a2[j]);
    int sign = 0;
    if (a1 == g1 && (a2.empty() || a2 == g2)) sign = 1;
    else if (a1 == g2 && (a2.empty() || a2 == g1)) sign = -1;
    if (!sign) { si.allele_mismatch++; continue; }
    double nn = n_override;
    if (!(nn > 0) && c_n >= 0) { if (!parse_double(tok[(size_t)c_n], nn) || !(nn > 0)) { si.unusable++; continue; } }
    z[j] = sign * zz;
    n[j] = nn > 0 ? nn : NAN;
    si.matched++;
    if (sign < 0) si.flipped++;
    if (nn > 0) ns.push_back(nn);
  }
  if (!ns.empty()) { std::nth_element(ns.begin(), ns.begin() + (long)(ns.size() / 2), ns.end()); si.n_median = ns[ns.size() / 2]; }
  LOG.info("Summary statistics %s: %zu rows; %zu matched to loaded variants (%zu with the other allele as effect allele), %zu not among the loaded variants, "
           "%zu with non-matching alleles, %zu unusable%s",
           path.c_str(), si.rows, si.matched, si.flipped, si.not_in_panel, si.allele_mismatch, si.unusable,
           si.has_n ? strprintf("; median N = %.0f", si.n_median).c_str() : "; no N column");
  if (si.matched == 0) fail("no variant of %s matches the loaded genotypes (identifiers and alleles must agree)", path.c_str());
  return si;
}

// ------------------------------------------------------------------------------------------------------------
void sumstats_pseudo_phenotype(Problem& P, KOps& K, const PseudoOptions& o) {
  if (!P.geno || !P.eng) fail("--sumstats requires genotype data of the GWAS individuals");
  if (P.T != 1) fail("--sumstats: a single trait is supported");
  if (K.C != K.Cg || K.Cg == 0) fail("--sumstats: only genotype-derived components are supported (no GRM files, --env or --residual-weights)");
  if (!P.res_diag.empty()) fail("--sumstats cannot be combined with --residual-weights");
  const double t0 = wall_time();
  GenoData& g = *P.geno;
  const size_t N = P.N, M = g.M();
  const int c = P.proj.rank[0];
  const double dof = (double)N - c;
  // den_j = z_j' M z_j from the panel: sum of squares minus the part explained by the covariates
  std::vector<double> ones(N, 1.0);
  PassSpec sp;
  sp.n_in = 1; sp.collect_T = true; sp.raw = true; sp.lut_mode = 1;
  PassOut ps, pq;
  P.eng->run(sp, ones.data(), N, nullptr, N, &ps);
  if (c > 0) { sp.n_in = c; sp.lut_mode = 0; P.eng->run(sp, P.proj.Q[0].data(), N, nullptr, N, &pq); }
  // T_j = z_j' M y recovered from the regression t statistic: t^2 = u (n-c-1) / (y'y - u) with u = T^2 / den
  std::vector<double> Tv(M, 0.0);
  double sum_chi = 0, n_used = 0, wsum = 0;
  size_t used = 0, n_bad = 0;
  std::vector<double> nvals;
  for (size_t j = 0; j < M; j++) {
    if (g.group[j] < 0) continue;
    const double zj = P.sumstat_z[j];
    if (!(zj == zj)) fail("internal error: variant %s is in the model but has no summary statistic", g.id[j].c_str());
    double qq = 0;
    for (int k = 0; k < c; k++) qq += pq.T_all[j * (size_t)c + k] * pq.T_all[j * (size_t)c + k];
    const double s = ps.T_all[j], den = s - qq;
    const double npanel = (double)N * (1.0 - (double)g.miss[j]);
    const double nj = (P.sumstat_n[j] == P.sumstat_n[j]) ? P.sumstat_n[j] : npanel;
    nvals.push_back(nj / npanel);
    if (!(den > 0) || !(nj - c - 1 > 0)) { n_bad++; continue; }
    // u = T^2/den solves t^2 = u (nj-c-1) / (yy_j - u), with yy_j = dof * nj / N the share of y'y among genotyped individuals
    Tv[j] = zj * std::sqrt(den * dof * (nj / (double)N) / (nj - c - 1 + zj * zj));
    sum_chi += zj * zj; used++; n_used += nj;
    wsum += g.weight[j] / g.S[(size_t)g.group[j]] * Tv[j] * Tv[j];
  }
  if (used == 0) fail("--sumstats: no usable variant");
  std::nth_element(nvals.begin(), nvals.begin() + (long)(nvals.size() / 2), nvals.end());
  const double ratio = nvals[nvals.size() / 2];
  LOG.info("\nSummary-statistics mode: %zu variants with statistics, mean chi2 = %.3f, mean GWAS N = %.0f; genotype panel N = %zu (median N ratio %.3f)",
           used, sum_chi / (double)used, n_used / (double)used, N, ratio);
  if (std::fabs(ratio - 1.0) > 0.05)
    fail("--sumstats with --fit / --moments needs the genotypes of the GWAS individuals themselves: the statistics come from N ~ %.0f but the panel has %zu "
         "individuals. A REML likelihood built on the LD of a different (or smaller) sample is not valid without regularising that LD, which streml does not "
         "do. For a reference-panel analysis use --ldsc --sumstats (LD score regression).", n_used / (double)used, N);
  if (std::fabs(ratio - 1.0) > 0.005)
    LOG.warn("the GWAS sample size differs from the genotype panel by %.1f%%: variance components will be off by roughly that much", 100 * std::fabs(ratio - 1.0));
  // right-hand side x = M K y = M Z D T / S  (pass 2 only)
  std::vector<double> x(N), y(N, 0.0), r(N), p(N), Ap((size_t)K.Cg * N), q(N);
  {
    PassSpec s2;
    s2.n_in = 1; s2.n_out = 1; s2.raw = true; s2.ext_T = Tv.data();
    s2.mix.assign((size_t)g.n_groups, std::vector<MixEntry>());
    for (int k = 0; k < g.n_groups; k++) s2.mix[(size_t)k].push_back({0, 0, 1.0 / g.S[(size_t)k]});
    P.eng->run(s2, ones.data(), N, x.data(), N, nullptr);
    P.proj.apply_trait(0, x.data());
  }
  // conjugate gradients on the singular but consistent system (M K M) y = x, started at 0 => minimum-norm solution
  auto applyK = [&](const double* v, double* out) {
    K.forms(v, 1, {}, nullptr, {0}, Ap.data());
    for (size_t i = 0; i < N; i++) { double sm = 0; for (int k = 0; k < K.Cg; k++) sm += Ap[(size_t)k * N + i]; out[i] = sm; }
    P.proj.apply_trait(0, out);
  };
  // The products run through FP32 kernels, so the system is consistent only to ~1e-6: the iteration is stopped at
  // that level at the latest, and the best iterate is kept if the residual starts to grow (singular systems amplify
  // rounding noise along the null space once the consistent part has converged).
  const double tol = std::max(o.cg_tol, 2e-6);
  r = x; p = x;
  double rs = dot(r.data(), r.data(), N);
  const double x0 = std::sqrt(rs);
  int it = 0, best_it = 0;
  double rel = 1.0, best_rel = 1.0;
  std::vector<double> ybest;
  if (x0 > 0)
    for (it = 1; it <= o.cg_max_iter; it++) {
      applyK(p.data(), q.data());
      const double pq2 = dot(p.data(), q.data(), N);
      if (!(pq2 > 0)) break;
      const double a = rs / pq2;
      axpy(a, p.data(), y.data(), N);
      axpy(-a, q.data(), r.data(), N);
      const double rs2 = dot(r.data(), r.data(), N);
      rel = std::sqrt(rs2) / x0;
      if (rel < best_rel) { best_rel = rel; best_it = it; if (rel < 1e-3) ybest = y; }
      if (rel <= tol) break;
      if (it - best_it >= 15 || rel > 100 * best_rel) break;  // stagnation / divergence
      const double b = rs2 / rs;
      for (size_t i = 0; i < N; i++) p[i] = r[i] + b * p[i];
      rs = rs2;
    }
  if (rel > best_rel && !ybest.empty()) { y = ybest; rel = best_rel; it = best_it; }
  const double ypar = dot(y.data(), y.data(), N);
  // consistency: y_par' K y_par must reproduce T' D T / S
  applyK(y.data(), q.data());
  const double yky = dot(y.data(), q.data(), N);
  double ghost = dof - ypar;
  LOG.info("  phenotype component inside the span of the genotypes reconstructed by CG: %d iterations, relative residual %.1e", std::min(it, o.cg_max_iter), rel);
  if (rel > 1e-2) LOG.warn("--sumstats: the reconstruction stopped at a relative residual of %.1e; estimates may be inaccurate (raise --sumstats-cg-iter)", rel);
  LOG.info("  share of the phenotypic sum of squares inside the span: %.4f (y'Ky from the statistics %.2f, from the reconstruction %.2f)", ypar / dof, wsum, yky);
  if (n_bad) LOG.warn("--sumstats: %zu variants had no usable denominator and were given a zero statistic", n_bad);
  if (ghost < 0) {
    if (ghost < -0.02 * dof)
      LOG.warn("--sumstats: the reconstructed phenotype has %.1f%% more variance than a unit-variance trait; the statistics look inconsistent with these genotypes "
               "(different individuals, mixed-model statistics, or a wrong N?)", -100 * ghost / dof);
    ghost = 0;
  }
  P.Y = y;
  P.ghost = ghost;
  P.from_sumstats = true;
  P.yscale.assign(1, 1.0);
  LOG.info("  pseudo-phenotype ready in %.1f s; variance components are reported for a trait standardised to unit variance", wall_time() - t0);
}

}  // namespace streml
