#include "ld.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <fstream>
#include <map>
#include <numeric>
#include <unordered_map>
#include <omp.h>

namespace streml {

void apply_alpha(GenoData& g, double alpha) {
  if (alpha == -1.0) return;
  for (size_t j = 0; j < g.M(); j++) {
    double f = g.freq[j], h = 2 * f * (1 - f);
    g.weight[j] *= std::pow(h, 1.0 + alpha);
  }
}

void compute_ld_scores(GenoData& g, const LdOptions& o, std::vector<double>* ldak_w) {
  double t0 = wall_time();
  const size_t M = g.M(), N = g.N;
  g.ldscore.assign(M, 1.0);
  if (ldak_w) ldak_w->assign(M, 1.0);
  if (M == 0) return;
  // subsample of individuals
  std::vector<uint32_t> idx;
  if (N <= o.max_sample) { idx.resize(N); std::iota(idx.begin(), idx.end(), 0u); }
  else {
    std::vector<uint32_t> all(N);
    std::iota(all.begin(), all.end(), 0u);
    Xoshiro rng(o.seed * 7919 + 13);
    for (size_t i = 0; i < o.max_sample; i++) { size_t k = i + (size_t)(rng.uniform() * (double)(N - i)); if (k >= N) k = N - 1; std::swap(all[i], all[k]); }
    idx.assign(all.begin(), all.begin() + (long)o.max_sample);
    std::sort(idx.begin(), idx.end());
  }
  const size_t n = idx.size(), npad = ((n + 63) / 64) * 64;
  const double win = o.window_kb * 1000.0;
  const size_t CC = 256;
  const bool want_ldak = o.ldak && ldak_w;
  const size_t FL = 256;  // flank used by the LDAK-style local QP
  std::vector<float> winbuf;  // decoded rows [wlo, whi)
  size_t wlo = 0, whi = 0;
  std::vector<int32_t> where(N, -1);
  for (size_t k = 0; k < n; k++) where[idx[k]] = (int32_t)k;
  // Rows are centred on the observed genotypes and scaled to unit norm with missing entries left at 0; the factor
  // 1/sqrt(call rate) turns the plain dot product of two rows into (approximately) the pairwise-complete correlation
  // sum_{both observed} a_i b_i / sqrt(sum_{both} a_i^2 sum_{both} b_i^2) instead of a mean-imputed one.
  auto decode_rows = [&](size_t a, size_t b, float* dst) {  // rows a..b-1 -> dst (contiguous)
#pragma omp parallel
    {
      GenoData::Fetch f;
      std::vector<uint8_t> codes(n);
      const uint8_t mc = g.store.dosage8 ? 255 : 3;
#pragma omp for schedule(dynamic, 16)
      for (size_t j = a; j < b; j++) {
        float* row = dst + (j - a) * npad;
        g.fetch_codes(j, idx.data(), n, where.data(), codes.data(), f);
        float lut[256];
        if (g.store.dosage8) g.lut256(j, lut); else g.lut4(j, lut);
        double m = 0;
        size_t nobs = 0;
        for (size_t i = 0; i < n; i++) if (codes[i] != mc) { m += lut[codes[i]]; nobs++; }
        m = nobs ? m / (double)nobs : 0.0;
        double ss = 0;
        for (size_t i = 0; i < n; i++) { if (codes[i] != mc) { row[i] = lut[codes[i]] - (float)m; ss += (double)row[i] * row[i]; } else row[i] = 0.f; }
        float inv = (ss > 1e-12 && nobs > 1) ? (float)(1.0 / std::sqrt(ss * (double)nobs / (double)n)) : 0.f;
        for (size_t i = 0; i < n; i++) row[i] *= inv;
        for (size_t i = n; i < npad; i++) row[i] = 0.f;
      }
    }
  };
  // Centre chunks are processed in batches of one chunk per thread: the decoded window covering the whole batch is
  // shared read-only, and every thread computes the correlations (and the local weight problem) of its own chunk.
  struct Chunk { size_t c0, c1, lo, hi; };
  const size_t nbatch = (size_t)std::max(1, omp_get_max_threads());
  const double adj = n > 2 ? 1.0 / (double)(n - 2) : 0.0;
  for (size_t cb = 0; cb < M;) {
    std::vector<Chunk> chunks;
    size_t c = cb;
    while (chunks.size() < nbatch && c < M) {
      size_t c0 = c, c1 = std::min(M, c0 + CC);
      size_t lo = c0, hi = c1;
      while (lo > 0 && c0 - lo < (size_t)o.max_span && g.chr[lo - 1] == g.chr[c0] && (double)g.pos[c0] - (double)g.pos[lo - 1] <= win) lo--;
      while (hi < M && hi - c1 < (size_t)o.max_span && g.chr[hi] == g.chr[c1 - 1] && (double)g.pos[hi] - (double)g.pos[c1 - 1] <= win) hi++;
      chunks.push_back({c0, c1, lo, hi});
      c = c1;
    }
    size_t blo = chunks[0].lo, bhi = chunks[0].hi;
    for (const Chunk& ck : chunks) { blo = std::min(blo, ck.lo); bhi = std::max(bhi, ck.hi); }
    // slide the decoded window to [blo, bhi)
    if (blo >= whi || winbuf.empty()) { wlo = blo; whi = blo; winbuf.clear(); }
    if (blo > wlo) {
      size_t keep = whi - blo;
      memmove(winbuf.data(), winbuf.data() + (blo - wlo) * npad, keep * npad * sizeof(float));
      wlo = blo;
    }
    winbuf.resize((bhi - wlo) * npad);
    if (bhi > whi) { decode_rows(whi, bhi, winbuf.data() + (whi - wlo) * npad); whi = bhi; }
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t ci = 0; ci < chunks.size(); ci++) {
      const size_t c0 = chunks[ci].c0, c1 = chunks[ci].c1, lo = chunks[ci].lo, hi = chunks[ci].hi;
      const size_t L = hi - lo, mc = c1 - c0;
      std::vector<float> Tm(mc * L);
      const float* FLp = winbuf.data() + (lo - wlo) * npad;   // rows lo..hi
      const float* Fc = winbuf.data() + (c0 - wlo) * npad;    // rows c0..c1
      kern::dots(Fc, npad, (int)mc, FLp, npad, (int)L, npad, Tm.data());
      for (size_t a = 0; a < mc; a++) {
        size_t j = c0 + a;
        double s = 0;
        for (size_t b = 0; b < L; b++) {
          size_t l = lo + b;
          if (g.chr[l] != g.chr[j]) continue;
          if (std::fabs((double)g.pos[l] - (double)g.pos[j]) > win) continue;
          double r = Tm[a * L + b], r2 = std::min(1.0, r * r);
          s += l == j ? 1.0 : r2 - (1 - r2) * adj;
        }
        g.ldscore[j] = s;
      }
      if (want_ldak) {
        // local problem on [qa, qb) = centre +- FL
        size_t qa = c0 > lo + FL ? c0 - FL : lo, qb = std::min(hi, c1 + FL);
        size_t q = qb - qa;
        std::vector<float> R(q * q);
        const float* Fq = winbuf.data() + (qa - wlo) * npad;
        kern::dots(Fq, npad, (int)q, Fq, npad, (int)q, npad, R.data());
        const double thr = 2.0 / (double)n;  // ignore r^2 indistinguishable from sampling noise
        std::vector<double> A(q * q);
        for (size_t a = 0; a < q; a++)
          for (size_t b = 0; b < q; b++) {
            double r2 = std::min(1.0, (double)R[a * q + b] * R[a * q + b]);
            bool near = g.chr[qa + a] == g.chr[qa + b] && std::fabs((double)g.pos[qa + a] - (double)g.pos[qa + b]) <= win;
            A[a * q + b] = a == b ? 1.0 : ((near && r2 > thr) ? r2 : 0.0);
          }
        // non-negative least squares for A w = 1 by projected coordinate descent
        std::vector<double> w(q, 0.0), res(q, 1.0), cn(q);
        for (size_t a = 0; a < q; a++) { double s = 0; for (size_t b = 0; b < q; b++) s += A[a * q + b]; w[a] = 1.0 / s; }
        for (size_t a = 0; a < q; a++) { double s = 0; for (size_t b = 0; b < q; b++) s += A[a * q + b] * w[b]; res[a] = 1.0 - s; }
        for (size_t b = 0; b < q; b++) { double s = 0; for (size_t a = 0; a < q; a++) s += A[a * q + b] * A[a * q + b]; cn[b] = s; }
        for (int sweep = 0; sweep < 40; sweep++) {
          double chg = 0;
          for (size_t b = 0; b < q; b++) {
            double gsum = 0;
            for (size_t a = 0; a < q; a++) gsum += A[a * q + b] * res[a];
            double nw = std::max(0.0, w[b] + gsum / cn[b]), d = nw - w[b];
            if (d != 0) { for (size_t a = 0; a < q; a++) res[a] -= A[a * q + b] * d; w[b] = nw; chg = std::max(chg, std::fabs(d)); }
          }
          if (chg < 1e-5) break;
        }
        for (size_t j = c0; j < c1; j++) (*ldak_w)[j] = w[j - qa];
      }
    }
    cb = c;
  }
  double mean = 0;
  for (size_t j = 0; j < M; j++) mean += g.ldscore[j];
  LOG.info("LD scores computed for %zu variants from %zu individuals (window %.0f kb) in %.1f s; mean LD score %.3f", M, n, o.window_kb,
           wall_time() - t0, mean / (double)M);
  if (want_ldak) {
    size_t nz = 0;
    for (size_t j = 0; j < M; j++) nz += (*ldak_w)[j] > 0;
    LOG.info("  LDAK-style weights: %zu of %zu variants have non-zero weight", nz, M);
  }
}

static void set_groups_from_labels(GenoData& g, const std::vector<std::string>& label) {
  if (par::size() > 1) fail("label-based variant groups (--strata-file / --strata-chrom) are not supported under MPI");
  // deterministic group order: sorted labels (identical on all MPI ranks only if every rank sees all labels;
  // callers under MPI pass labels derived from globally known boundaries)
  std::map<std::string, int> ids;
  for (size_t j = 0; j < g.M(); j++) if (!label[j].empty()) ids[label[j]] = 0;
  int k = 0;
  g.group_names.clear();
  for (auto& kv : ids) { kv.second = k++; g.group_names.push_back(kv.first); }
  g.n_groups = std::max(1, k);
  if (k == 0) g.group_names.assign(1, "G");
  g.group.assign(g.M(), -1);
  for (size_t j = 0; j < g.M(); j++) if (!label[j].empty() && g.weight[j] > 0) g.group[j] = ids[label[j]];
  g.finalize_groups();
}

void assign_ldms_groups(GenoData& g, int n_ld_bins, const std::vector<double>& maf_bounds) {
  const size_t M = g.M();
  std::vector<double> b = maf_bounds;
  std::sort(b.begin(), b.end());
  size_t nmaf = b.size() + 1;
  auto maf_bin = [&](double maf) { size_t k = 0; while (k < b.size() && maf >= b[k]) k++; return k; };
  // global LD-score quantiles within each MAF bin
  std::vector<std::vector<double>> thr(nmaf);
  for (size_t mb = 0; mb < nmaf; mb++) {
    std::vector<double> v;
    for (size_t j = 0; j < M; j++) if (g.weight[j] > 0 && maf_bin(g.maf(j)) == mb) v.push_back(g.ldscore[j]);
    par::gather(v);
    std::sort(v.begin(), v.end());
    for (int q = 1; q < n_ld_bins; q++) thr[mb].push_back(v.empty() ? 0.0 : v[std::min(v.size() - 1, v.size() * (size_t)q / (size_t)n_ld_bins)]);
  }
  // group id = maf_bin * n_ld_bins + ld_bin (globally consistent across MPI ranks); empty groups are dropped
  g.n_groups = (int)nmaf * n_ld_bins;
  g.group_names.assign((size_t)g.n_groups, "");
  for (size_t mb = 0; mb < nmaf; mb++)
    for (int lb = 0; lb < n_ld_bins; lb++) {
      double lo = mb == 0 ? 0.0 : b[mb - 1], hi = mb == b.size() ? 0.5 : b[mb];
      g.group_names[mb * (size_t)n_ld_bins + (size_t)lb] = strprintf("maf%.3f-%.3f_ld%d", lo, hi, lb + 1);
    }
  g.group.assign(M, -1);
  for (size_t j = 0; j < M; j++) {
    if (!(g.weight[j] > 0)) continue;
    size_t mb = maf_bin(g.maf(j));
    int lb = 0;
    while (lb < (int)thr[mb].size() && g.ldscore[j] > thr[mb][(size_t)lb]) lb++;
    g.group[j] = (int)(mb * (size_t)n_ld_bins) + lb;
  }
  drop_empty_groups(g);
  LOG.info("GREML-LDMS stratification: %d variant groups (%zu MAF bins x %d LD-score bins)", g.n_groups, nmaf, n_ld_bins);
  for (int k = 0; k < g.n_groups; k++) LOG.info("  group %2d %-26s %llu variants", k + 1, g.group_names[(size_t)k].c_str(), (unsigned long long)g.Mk[(size_t)k]);
}

void assign_annot_groups(GenoData& g, const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::unordered_map<std::string, std::string> m;
  std::string line;
  std::vector<std::string> tok;
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.size() >= 2) m[tok[0]] = tok[1];
  }
  std::vector<std::string> label(g.M());
  size_t miss = 0;
  for (size_t j = 0; j < g.M(); j++) {
    auto it = m.find(g.id[j]);
    if (it == m.end()) { miss++; continue; }
    label[j] = it->second;
  }
  set_groups_from_labels(g, label);
  LOG.info("Variant groups from %s: %d groups; %zu variants without a label are excluded", path.c_str(), g.n_groups, miss);
}
void assign_chr_groups(GenoData& g) {
  std::vector<std::string> label(g.M());
  for (size_t j = 0; j < g.M(); j++) label[j] = "chr" + g.chr[j];
  set_groups_from_labels(g, label);
  LOG.info("Variant groups by chromosome: %d groups", g.n_groups);
}
void drop_empty_groups(GenoData& g) {
  for (size_t j = 0; j < g.M(); j++) if (!(g.weight[j] > 0)) g.group[j] = -1;
  g.finalize_groups();
  std::vector<int> remap((size_t)g.n_groups, -1);
  std::vector<std::string> names;
  int k = 0;
  for (int q = 0; q < g.n_groups; q++) if (g.Mk[(size_t)q] > 0) { remap[(size_t)q] = k++; names.push_back(q < (int)g.group_names.size() ? g.group_names[(size_t)q] : strprintf("G%d", q + 1)); }
  if (k == 0) fail("no variants with positive weight remain");
  for (size_t j = 0; j < g.M(); j++) if (g.group[j] >= 0) g.group[j] = remap[(size_t)g.group[j]];
  g.n_groups = k;
  g.group_names = names;
  g.finalize_groups();
}

}  // namespace streml
