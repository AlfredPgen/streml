#include "pca.hpp"
#include "linalg.hpp"
#include <algorithm>

namespace streml {

void randomized_pca(GenoData& g, Engine& eng, int k, int oversample, int power_iters, uint64_t seed, PcaResult& res) {
  double t0 = wall_time();
  const size_t N = g.N;
  int l = std::min<int>((int)N, k + oversample);
  if (k > l) k = l;
  double S_all = 0;
  for (int q = 0; q < g.n_groups; q++) S_all += g.S[(size_t)q];
  PassSpec sp;
  sp.n_in = l; sp.n_out = l;
  sp.mix.assign((size_t)g.n_groups, std::vector<MixEntry>());
  for (int q = 0; q < g.n_groups; q++) for (int b = 0; b < l; b++) sp.mix[(size_t)q].push_back({b, b, 1.0 / S_all});
  std::vector<double> Q((size_t)l * N), Y((size_t)l * N);
  for (int b = 0; b < l; b++) fill_normal(&Q[(size_t)b * N], N, seed, 9000 + (uint64_t)b);
  eng.prepare_missing();
  std::vector<double> dall;
  if (g.has_missing) {
    dall.assign(N, 0.0);
    for (int q = 0; q < g.n_groups; q++) for (size_t i = 0; i < N; i++) dall[i] += g.S[(size_t)q] * g.dcorr[(size_t)q][i] / S_all;
  }
  for (int it = 0; it <= power_iters; it++) {
    tall_orthonormalize(Q.data(), N, N, l);
    eng.run(sp, Q.data(), N, Y.data(), N, nullptr);
    if (!dall.empty()) for (int b = 0; b < l; b++) for (size_t i = 0; i < N; i++) Y[(size_t)b * N + i] += dall[i] * Q[(size_t)b * N + i];
    if (it < power_iters) Q.swap(Y);
  }
  // Rayleigh-Ritz: B = Q' K Q
  Mat Bm;
  tall_cross(Q.data(), Y.data(), N, N, N, l, l, Bm);
  for (int i = 0; i < l; i++) for (int j = 0; j < i; j++) { double s = 0.5 * (Bm((size_t)i, (size_t)j) + Bm((size_t)j, (size_t)i)); Bm((size_t)i, (size_t)j) = s; Bm((size_t)j, (size_t)i) = s; }
  VecD ev; Mat Wm;
  sym_eigen(Bm, ev, Wm);
  Mat Sel((size_t)l, (size_t)k);
  res.k = k;
  res.evals.assign((size_t)k, 0.0);
  for (int c = 0; c < k; c++) {
    int src = l - 1 - c;  // descending
    res.evals[(size_t)c] = ev[(size_t)src];
    for (int i = 0; i < l; i++) Sel((size_t)i, (size_t)c) = Wm((size_t)i, (size_t)src);
  }
  tall_mul_small(Q.data(), N, N, l, Sel, k);
  res.U.assign(Q.begin(), Q.begin() + (long)((size_t)k * N));
  LOG.info("Randomized PCA: %d components (%d passes with %d vectors) in %.1f s; top eigenvalues: %s", k, power_iters + 1, l, wall_time() - t0,
           [&]() { std::string s; for (int c = 0; c < std::min(k, 5); c++) s += strprintf("%.3f ", res.evals[(size_t)c]); return s; }().c_str());
}

void write_pca(const std::string& prefix, const GenoData& g, const PcaResult& res) {
  if (!LOG.is_root) return;
  FILE* f = fopen((prefix + ".eigenval").c_str(), "w");
  if (!f) fail("cannot write %s.eigenval", prefix.c_str());
  for (int c = 0; c < res.k; c++) fprintf(f, "%.6f\n", res.evals[(size_t)c]);
  fclose(f);
  f = fopen((prefix + ".eigenvec").c_str(), "w");
  if (!f) fail("cannot write %s.eigenvec", prefix.c_str());
  for (size_t i = 0; i < g.N; i++) {
    fprintf(f, "%s %s", g.samples[i].fid.c_str(), g.samples[i].iid.c_str());
    for (int c = 0; c < res.k; c++) fprintf(f, " %.6g", res.U[(size_t)c * g.N + i]);
    fprintf(f, "\n");
  }
  fclose(f);
  LOG.info("PCA results saved to %s.eigenval / %s.eigenvec", prefix.c_str(), prefix.c_str());
}

}  // namespace streml
