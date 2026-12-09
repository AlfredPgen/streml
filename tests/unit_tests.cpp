// streml unit tests (self-contained; no external data). Run: ./unit_tests  [filter-substring]
#include "geno_io.hpp"
#include "he.hpp"
#include "kernels.hpp"
#include "ld.hpp"
#include "pca.hpp"
#include "reml_eval.hpp"
#include "sumstats.hpp"
#include <algorithm>
#include <fstream>
#include <omp.h>
#include <functional>


using namespace streml;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                                             \
  do {                                                                                          \
    g_checks++;                                                                                 \
    if (!(cond)) { g_fail++; printf("    FAILED: %s  (%s:%d)\n", #cond, __FILE__, __LINE__); }  \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                                               \
  do {                                                                                                                      \
    g_checks++;                                                                                                             \
    double _a = (a), _b = (b), _t = (tol);                                                                                  \
    if (!(std::fabs(_a - _b) <= _t)) { g_fail++; printf("    FAILED: |%s - %s| = |%.6g - %.6g| > %.3g  (%s:%d)\n", #a, #b, _a, _b, _t, __FILE__, __LINE__); } \
  } while (0)

struct TestData {
  GenoData g;
  std::unique_ptr<Engine> eng;
  Problem P;
  std::vector<std::vector<float>> Z;     // dense standardised genotypes (variant-major, missing = 0) for naive references
  std::vector<std::vector<uint8_t>> Mi;  // missing indicators
};

// random genotypes with block LD, optional missingness / dosage storage
// sparse_mode: 0 = all variants dense, 1 = rare variants as carrier lists, 2 = every variant as a carrier list
static void make_geno(TestData& d, size_t N, size_t M, uint64_t seed, double miss = 0.01, bool dosage8 = false, bool on_disk = false,
                      int sparse_mode = 0, double rare_frac = 0.0) {
  GenoData& g = d.g;
  g.N = N;
  static int n_store = 0;
  g.store.init(N, dosage8, on_disk, on_disk ? strprintf("%s/streml_ut_%d_%d.cache", port::temp_dir().c_str(), port::process_id(), n_store++) : "");
  Xoshiro rng(seed);
  std::vector<uint8_t> rec(g.store.bpv);
  std::vector<float> u(2 * N);
  for (size_t j = 0; j < M; j++) {
    double p = 0.05 + 0.9 * rng.uniform();
    if (rng.uniform() < rare_frac) p = 0.004 + 0.02 * rng.uniform();
    bool fresh = (j % 8 == 0);
    memset(rec.data(), 0xFF, rec.size());
    double sum = 0;
    size_t nn = 0;
    std::vector<float> raw(N);
    for (size_t i = 0; i < N; i++) {
      float dos = 0;
      for (int h = 0; h < 2; h++) { if (fresh || rng.uniform() < 0.3) u[2 * i + h] = (float)rng.uniform(); dos += u[2 * i + h] < p; }
      if (dosage8) dos = std::min(2.0f, std::max(0.0f, dos + (float)(0.3 * (rng.uniform() - 0.5))));
      bool ms = rng.uniform() < miss;
      if (dosage8) { int c = ms ? 255 : (int)std::lround(dos * 127.0); rec[i] = (uint8_t)c; raw[i] = ms ? NAN : (float)c / 127.0f; }
      else { int c = ms ? 3 : (int)dos; rec[i >> 2] = (uint8_t)((rec[i >> 2] & ~(3 << (2 * (i & 3)))) | (c << (2 * (i & 3)))); raw[i] = ms ? NAN : (float)c; }
      if (!ms) { sum += raw[i]; nn++; }
    }
    double f = sum / (2.0 * nn);
    if (f <= 0.002 || f >= 0.998) { j--; continue; }
    size_t nz = 0;
    for (size_t i = 0; i < N; i++) nz += !(raw[i] == 0.f);
    g.add_variant(rec.data(), !dosage8 && (sparse_mode == 2 || (sparse_mode == 1 && nz * 16 < N)));
    g.freq.push_back((float)f); g.mu.push_back((float)(2 * f)); g.scale.push_back((float)(1.0 / std::sqrt(2 * f * (1 - f))));
    g.chr.push_back("1"); g.pos.push_back((uint32_t)(1000 * (j + 1))); g.id.push_back(strprintf("v%zu", j)); g.a1.push_back("A"); g.a2.push_back("C");
    g.info.push_back(1.f); g.miss.push_back((float)(1.0 - (double)nn / (double)N));
    std::vector<float> z(N);
    std::vector<uint8_t> mi(N);
    for (size_t i = 0; i < N; i++) { mi[i] = raw[i] != raw[i]; z[i] = mi[i] ? 0.f : (raw[i] - g.mu.back()) * g.scale.back(); }
    d.Z.push_back(z);
    d.Mi.push_back(mi);
  }
  g.store.finalize();
  g.weight.assign(M, 1.0);
  g.ldscore.assign(M, 1.0);
  g.set_single_group();
  g.finalize_groups();
  g.M_global = M;
  for (size_t i = 0; i < N; i++) g.samples.push_back({strprintf("f%zu", i), strprintf("i%zu", i)});
  d.eng.reset(new Engine(g));
}
static void set_groups(TestData& d, int K) {
  GenoData& g = d.g;
  Xoshiro rng(99);
  for (size_t j = 0; j < g.M(); j++) { g.group[j] = (int)(rng.next() % (uint64_t)K); g.weight[j] = 0.5 + rng.uniform(); }
  g.n_groups = K;
  g.group_names.clear();
  for (int k = 0; k < K; k++) g.group_names.push_back(strprintf("grp%d", k + 1));
  g.finalize_groups();
}
// phenotypes from the model; per-trait missingness and covariates
static void make_problem(TestData& d, int T, uint64_t seed, double pmiss, int ncov, bool trait_cov = false) {
  Problem& P = d.P;
  GenoData& g = d.g;
  const size_t N = g.N, M = g.M();
  P.N = N; P.T = T; P.geno = &g; P.eng = d.eng.get(); P.use_geno = true;
  Xoshiro rng(seed);
  std::vector<double> y((size_t)T * N, 0.0);
  std::vector<double> b((size_t)T);
  for (size_t j = 0; j < M; j++) {
    double common = rng.normal();
    for (int t = 0; t < T; t++) b[(size_t)t] = (0.7 * common + 0.7 * rng.normal()) * std::sqrt((0.3 + 0.1 * t) / M);
    for (int t = 0; t < T; t++) for (size_t i = 0; i < N; i++) y[(size_t)t * N + i] += d.Z[j][i] * b[(size_t)t];
  }
  for (size_t i = 0; i < N; i++) { double ce = rng.normal(); for (int t = 0; t < T; t++) y[(size_t)t * N + i] += std::sqrt(0.5) * (0.5 * ce + 0.87 * rng.normal()) + 0.3 * t; }
  P.mask.assign((size_t)T, std::vector<uint8_t>(N, 1));
  P.nobs.assign((size_t)T, 0);
  for (int t = 0; t < T; t++) for (size_t i = 0; i < N; i++) { if (rng.uniform() < pmiss) P.mask[(size_t)t][i] = 0; P.nobs[(size_t)t] += P.mask[(size_t)t][i]; }
  P.common_mask = pmiss == 0;
  P.common_proj = P.common_mask && !trait_cov;
  std::vector<std::vector<double>> Xt((size_t)T);
  std::vector<int> nct((size_t)T);
  std::vector<double> cov((size_t)(ncov + 1) * N);
  for (auto& v : cov) v = rng.normal();
  for (int t = 0; t < T; t++) {
    int nc = 1 + ncov + ((trait_cov && t == T - 1) ? 1 : 0);
    nct[(size_t)t] = nc;
    Xt[(size_t)t].assign((size_t)nc * N, 1.0);
    for (int c = 1; c < nc; c++) memcpy(&Xt[(size_t)t][(size_t)c * N], &cov[(size_t)(c - 1) * N], N * sizeof(double));
    for (int c = 1; c < nc; c++) for (size_t i = 0; i < N; i++) y[(size_t)t * N + i] += 0.2 * cov[(size_t)(c - 1) * N + i];
  }
  P.proj.build(N, P.mask, Xt, nct);
  if (!trait_cov) { P.Xraw = Xt[0]; P.ncov_raw = nct[0]; }
  P.Y = y;
  P.yscale.assign((size_t)T, 1.0);
  for (int t = 0; t < T; t++) {
    double* yt = &P.Y[(size_t)t * N];
    P.proj.apply_trait(t, yt);
    double sc = std::sqrt(dot(yt, yt, N) / ((double)P.nobs[(size_t)t] - P.proj.rank[(size_t)t]));
    P.yscale[(size_t)t] = sc;
    for (size_t i = 0; i < N; i++) yt[i] /= sc;
    P.trait_names.push_back(strprintf("t%d", t + 1));
  }
}
static Mat pheno_cov(const Problem& P) {
  Mat pc((size_t)P.T, (size_t)P.T);
  for (int s = 0; s < P.T; s++) for (int t = 0; t < P.T; t++)
    pc((size_t)s, (size_t)t) = dot(&P.Y[(size_t)s * P.N], &P.Y[(size_t)t * P.N], P.N) / std::sqrt((double)(P.nobs[(size_t)s] - P.proj.rank[(size_t)s]) * (double)(P.nobs[(size_t)t] - P.proj.rank[(size_t)t]));
  return pc;
}

// ------------------------------------------------------------------------------------------------
static void test_linalg() {
  Xoshiro rng(1);
  size_t n = 40;
  Mat A(n, n);
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j <= i; j++) { double v = rng.normal(); A(i, j) = v; A(j, i) = v; }
  VecD ev; Mat V;
  sym_eigen(A, ev, V);
  double err = 0, orth = 0;
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) {
    double s = 0, o = 0;
    for (size_t k = 0; k < n; k++) { s += V(i, k) * ev[k] * V(j, k); o += V(k, i) * V(k, j); }
    err = std::max(err, std::fabs(s - A(i, j))); orth = std::max(orth, std::fabs(o - (i == j)));
  }
  CHECK(err < 1e-10); CHECK(orth < 1e-10);
  for (size_t k = 1; k < n; k++) CHECK(ev[k] >= ev[k - 1]);
  // SPD inverse and Cholesky solve
  Mat S(n, n);
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) { double s = 0; for (size_t k = 0; k < n; k++) s += A(i, k) * A(j, k); S(i, j) = s + (i == j ? 1.0 : 0.0); }
  Mat Si = S;
  double ld = 0;
  CHECK(sym_inverse(Si, &ld));
  Mat I = matmul(S, Si);
  double ierr = 0;
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) ierr = std::max(ierr, std::fabs(I(i, j) - (i == j)));
  CHECK(ierr < 1e-8);
  VecD ev2; Mat V2;
  sym_eigen(S, ev2, V2);
  double ld2 = 0;
  for (double x : ev2) ld2 += std::log(x);
  CHECK_NEAR(ld, ld2, 1e-8);
  // tridiagonal eigen-solver vs dense
  VecD dd(12), ee(11);
  for (auto& x : dd) x = 2 + rng.uniform();
  for (auto& x : ee) x = 0.5 * rng.normal();
  Mat Tm(12, 12);
  for (size_t i = 0; i < 12; i++) { Tm(i, i) = dd[i]; if (i + 1 < 12) { Tm(i, i + 1) = ee[i]; Tm(i + 1, i) = ee[i]; } }
  VecD te, fc, de; Mat DV;
  tridiag_eigen(dd, ee, te, fc);
  sym_eigen(Tm, de, DV);
  for (size_t k = 0; k < 12; k++) { CHECK_NEAR(te[k], de[k], 1e-10); CHECK_NEAR(fc[k] * fc[k], DV(0, k) * DV(0, k), 1e-9); }
  // bending
  Mat Bm(3, 3);
  double bv[9] = {1, 0.9, -0.9, 0.9, 1, 0.9, -0.9, 0.9, 1};
  for (int i = 0; i < 9; i++) Bm.a[(size_t)i] = bv[i];
  CHECK(sym_min_eig(Bm) < 0);
  CHECK(bend_psd(Bm, 1e-4) >= 1);
  CHECK(sym_min_eig(Bm) > 0);
  CHECK_NEAR(norm_ppf(0.975), 1.959964, 1e-5);
  CHECK_NEAR(norm_cdf(norm_ppf(0.123)), 0.123, 1e-10);
  CHECK_NEAR(chi2_sf(3.841459, 1), 0.05, 1e-6);
  CHECK_NEAR(chi2_sf(5.991465, 2), 0.05, 1e-6);
  CHECK_NEAR(chi2_sf(11.0705, 5), 0.05, 1e-5);
}

// inverse weighted call rate of every individual, computed naively
static std::vector<double> naive_scale(TestData& d) {
  GenoData& g = d.g;
  size_t N = g.N;
  double Stot = 0;
  std::vector<double> u(N, 0.0), s(N);
  for (size_t j = 0; j < g.M(); j++) { if (g.group[j] < 0) continue; Stot += g.weight[j]; for (size_t i = 0; i < N; i++) if (d.Mi[j][i]) u[i] += g.weight[j]; }
  for (size_t i = 0; i < N; i++) s[i] = Stot / (Stot - u[i]);
  return s;
}
// per-group products D_s Z_k D Z_k' D_s V / S_k (scaled = true) or Z_k D Z_k' V / S_k (raw)
static void naive_products(TestData& d, const std::vector<double>& V, int B, std::vector<double>& ref, bool scaled = true) {
  GenoData& g = d.g;
  size_t N = g.N;
  int K = g.n_groups;
  std::vector<double> s = scaled ? naive_scale(d) : std::vector<double>(N, 1.0);
  ref.assign((size_t)K * B * N, 0.0);
  for (size_t j = 0; j < g.M(); j++) {
    int k = g.group[j];
    for (int b = 0; b < B; b++) {
      double t = 0;
      for (size_t i = 0; i < N; i++) t += (double)d.Z[j][i] * s[i] * V[(size_t)b * N + i];
      double c = t * g.weight[j] / g.S[(size_t)k];
      for (size_t i = 0; i < N; i++) ref[((size_t)k * B + b) * N + i] += c * d.Z[j][i] * s[i];
    }
  }
}
// band_eigen_rows against the dense solver: eigenvalues and U'C for several sizes and bandwidths
static void test_band_eigen() {
  Xoshiro rng(77);
  const size_t cases[][3] = {{1, 0, 2}, {7, 1, 3}, {40, 3, 4}, {61, 9, 5}, {120, 25, 7}, {90, 89, 2}, {300, 40, 12}};
  for (const auto& cs : cases) {
    const size_t n = cs[0], bw = std::min(cs[1], n - 1), r = cs[2];
    Mat A(n, n), C(n, r);
    std::vector<double> lb(n * (bw + 1), 0.0);
    for (size_t j = 0; j < n; j++)
      for (size_t d = 0; d <= bw && j + d < n; d++) {
        const double v = rng.normal() + (d == 0 ? 3.0 : 0.0);
        lb[j * (bw + 1) + d] = v;
        A(j + d, j) = v; A(j, j + d) = v;
      }
    for (double& v : C.a) v = rng.normal();
    VecD ev, ev2;
    Mat U;
    sym_eigen(A, ev, U);
    Mat Z = C;
    band_eigen_rows(lb, n, bw, Z, ev2);
    double de = 0, dz = 0, sc = 0;
    for (size_t k = 0; k < n; k++) {
      de = std::max(de, std::fabs(ev[k] - ev2[k]));
      sc = std::max(sc, std::fabs(ev[k]));
      // eigenvectors are defined up to sign: compare the outer products of the rows of U'C
      for (size_t a = 0; a < r; a++) {
        double u = 0;
        for (size_t i = 0; i < n; i++) u += U(i, k) * C(i, a);
        dz = std::max(dz, std::fabs(u * u - Z(k, a) * Z(k, a)));
        if (a > 0) {
          double u0 = 0;
          for (size_t i = 0; i < n; i++) u0 += U(i, k) * C(i, 0);
          dz = std::max(dz, std::fabs(u * u0 - Z(k, a) * Z(k, 0)));
        }
      }
    }
    CHECK_NEAR(de / sc, 0.0, 1e-11);
    CHECK_NEAR(dz, 0.0, 1e-8);
  }
}

static void test_engine(bool dosage8, bool on_disk, int sparse_mode = 0) {
  TestData d;
  make_geno(d, 777, 900, 5, 0.02, dosage8, on_disk, sparse_mode, sparse_mode ? 0.4 : 0.0);
  set_groups(d, 3);
  if (sparse_mode == 1) { CHECK(d.g.store.Ms > 50); CHECK(d.g.store.M > 50); }
  if (sparse_mode == 2) CHECK(d.g.store.M == 0);
  GenoData& g = d.g;
  size_t N = g.N;
  int B = 5, K = 3;
  std::vector<double> V((size_t)B * N), Out((size_t)K * B * N), ref;
  fill_normal(V.data(), V.size(), 3, 7);
  PassSpec sp;
  sp.n_in = B; sp.n_out = K * B;
  sp.mix.resize((size_t)K);
  for (int k = 0; k < K; k++) for (int b = 0; b < B; b++) sp.mix[(size_t)k].push_back({k * B + b, b, 1.0 / g.S[(size_t)k]});
  sp.gram_pairs = {{0, 0}, {1, 2}};
  PassOut po;
  d.eng->tile = 128;
  d.eng->run(sp, V.data(), N, Out.data(), N, &po);
  naive_products(d, V, B, ref);
  double err = 0, mx = 0;
  for (size_t i = 0; i < ref.size(); i++) { err = std::max(err, std::fabs(ref[i] - Out[i])); mx = std::max(mx, std::fabs(ref[i])); }
  CHECK(err < 2e-5 * mx);
  // Gram by-products: v_a' K_k v_b (un-normalised)
  for (int k = 0; k < K; k++) {
    double g00 = 0, g12 = 0;
    for (size_t i = 0; i < N; i++) { g00 += V[i] * ref[((size_t)k * B + 0) * N + i]; g12 += V[N + i] * ref[((size_t)k * B + 2) * N + i]; }
    CHECK_NEAR(po.gram[(size_t)k * 2] / g.S[(size_t)k], g00, 2e-5 * std::fabs(g00) + 1e-6);
    CHECK_NEAR(po.gram[(size_t)k * 2 + 1] / g.S[(size_t)k], g12, 2e-5 * std::fabs(g00) + 1e-6);
  }
  // combined mode with a mixing matrix equals the weighted sum of the split outputs
  PassSpec sc;
  sc.n_in = B; sc.n_out = B;
  sc.mix.resize((size_t)K);
  double wk[3] = {0.3, 1.1, 0.6};
  for (int k = 0; k < K; k++) for (int b = 0; b < B; b++) sc.mix[(size_t)k].push_back({b, b, wk[k] / g.S[(size_t)k]});
  std::vector<double> O2((size_t)B * N);
  d.eng->run(sc, V.data(), N, O2.data(), N, nullptr);
  double err2 = 0;
  for (int b = 0; b < B; b++) for (size_t i = 0; i < N; i++) {
    double r = 0;
    for (int k = 0; k < K; k++) r += wk[k] * ref[((size_t)k * B + b) * N + i];
    err2 = std::max(err2, std::fabs(r - O2[(size_t)b * N + i]));
  }
  CHECK(err2 < 2e-5 * mx);
  // raw mode (no call-rate scaling), pass restricted to a jackknife block, per-variant statistics
  g.make_jackknife_blocks(5);
  PassSpec sr = sc;
  sr.raw = true; sr.only_jk = 2; sr.collect_T = true;
  PassOut pr;
  d.eng->run(sr, V.data(), N, O2.data(), N, &pr);
  double err3 = 0, terr = 0;
  {
    std::vector<double> r3((size_t)B * N, 0.0);
    for (size_t j = g.jk_range[2].first; j < g.jk_range[2].second; j++)
      for (int b = 0; b < B; b++) {
        double t = 0;
        for (size_t i = 0; i < N; i++) t += (double)d.Z[j][i] * V[(size_t)b * N + i];
        terr = std::max(terr, std::fabs(t - pr.T_all[j * B + b]));
        double c = t * g.weight[j] * wk[g.group[j]] / g.S[(size_t)g.group[j]];
        for (size_t i = 0; i < N; i++) r3[(size_t)b * N + i] += c * d.Z[j][i];
      }
    for (size_t i = 0; i < r3.size(); i++) err3 = std::max(err3, std::fabs(r3[i] - O2[i]));
  }
  CHECK(err3 < 2e-5 * mx);
  CHECK(terr < 2e-3);
  // exact (unscaled) diagonal and weighted missing counts
  std::vector<double> dg, um;
  d.eng->diag(dg);
  d.eng->missing_weight(um);
  double derr = 0, uerr = 0;
  for (int k = 0; k < K; k++) for (size_t i = 0; i < N; i += 37) {
    double r = 0, u = 0;
    for (size_t j = 0; j < g.M(); j++) if (g.group[j] == k) { r += g.weight[j] * (double)d.Z[j][i] * d.Z[j][i]; u += g.weight[j] * d.Mi[j][i]; }
    derr = std::max(derr, std::fabs(r - dg[(size_t)k * N + i]) / (1 + r));
    uerr = std::max(uerr, std::fabs(u - um[(size_t)k * N + i]));
  }
  CHECK(derr < 1e-5);
  CHECK(uerr < 1e-4);
  // call-rate scaling stored by the engine equals the naive one
  std::vector<double> s = naive_scale(d);
  double serr = 0;
  for (size_t i = 0; i < N; i++) serr = std::max(serr, std::fabs(s[i] - (double)g.sscale[i]));
  CHECK(g.has_missing && serr < 1e-5);
}

// Missing genotypes: the streamed operator (call-rate scaling + exact diagonal) against the exact GCTA-style
// pairwise-complete GRM  K_ik = sum_{j observed in both} z_ij z_kj / #{j observed in both}.
static void test_missing_pairwise() {
  TestData d;
  make_geno(d, 400, 2500, 123, 0.04);   // 4% missing genotypes
  make_problem(d, 1, 9, 0.0, 1);
  Problem& P = d.P;
  size_t N = P.N, M = d.g.M();
  // exact pairwise-complete GRM and the mean-imputed GRM, both computed naively
  Mat Kpc(N, N), Kmi(N, N), Nb(N, N);
  for (size_t j = 0; j < M; j++)
    for (size_t a = 0; a < N; a++) {
      if (d.Mi[j][a]) continue;
      double za = d.Z[j][a];
      for (size_t b = 0; b < N; b++) if (!d.Mi[j][b]) { Kpc(a, b) += za * d.Z[j][b]; Nb(a, b) += 1; }
    }
  for (size_t a = 0; a < N; a++) for (size_t b = 0; b < N; b++) { Kmi(a, b) = Kpc(a, b) / (double)M; Kpc(a, b) /= Nb(a, b); }
  // streamed operator applied to unit vectors
  KOps Kop(P);
  Mat Ks(N, N);
  const int CH = 50;
  std::vector<double> E((size_t)CH * N), Pr((size_t)CH * N);
  for (size_t i0 = 0; i0 < N; i0 += CH) {
    std::fill(E.begin(), E.end(), 0.0);
    std::vector<int> cols;
    for (int q = 0; q < CH; q++) { E[(size_t)q * N + i0 + q] = 1.0; cols.push_back(q); }
    Kop.forms(E.data(), CH, {}, nullptr, cols, Pr.data());
    for (int q = 0; q < CH; q++) for (size_t i = 0; i < N; i++) Ks(i, i0 + q) = Pr[(size_t)q * N + i];
  }
  double dmax = 0, off_s = 0, off_mi = 0, off_ref = 0, rel_mi_diag = 0;
  for (size_t a = 0; a < N; a++) {
    dmax = std::max(dmax, std::fabs(Ks(a, a) - Kpc(a, a)));
    rel_mi_diag += (Kpc(a, a) - Kmi(a, a)) / Kpc(a, a) / N;
    for (size_t b = 0; b < a; b++) { off_s += std::pow(Ks(a, b) - Kpc(a, b), 2); off_mi += std::pow(Kmi(a, b) - Kpc(a, b), 2); off_ref += Kpc(a, b) * Kpc(a, b); }
  }
  double rs = std::sqrt(off_s / off_ref), rmi = std::sqrt(off_mi / off_ref);
  printf("    vs exact pairwise-complete GRM (4%% missing): diagonal max |diff| %.1e; off-diagonal relative RMS error %.1e (mean imputation: %.1e, diagonal shrunk by %.1f%%)\n",
         dmax, rs, rmi, 100 * rel_mi_diag);
  CHECK(dmax < 2e-5);          // diagonal is exact (FP32 kernel accuracy)
  CHECK(rs < 2e-3);            // off-diagonals: second order in the missing rate
  CHECK(rs < 0.05 * rmi);      // far closer than mean imputation
  CHECK(d.g.diagn[0].size() == N && std::fabs(d.g.diagn[0][7] - Kpc(7, 7)) < 2e-5);
  // REML on the streamed operator == REML on the exact pairwise-complete GRM given as a dense matrix
  ModelSpec spec;
  spec.init(1, 1);
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-6; fo.maxit = 60;
  DenseEvaluator ev1(P, Kop);
  FitResult f1 = reml_fit(spec, ev1, {0.5, 0.5}, fo);
  Problem P2;
  P2.N = N; P2.T = 1; P2.geno = nullptr; P2.eng = nullptr; P2.use_geno = false;
  P2.Y = P.Y; P2.yscale = P.yscale; P2.mask = P.mask; P2.nobs = P.nobs; P2.trait_names = P.trait_names;
  P2.proj = P.proj; P2.proj.mask = &P2.mask;
  DenseGrm dg;
  dg.init(N);
  for (size_t a = 0; a < N; a++) for (size_t b = 0; b < N; b++) dg.at(a, b) = (float)Kpc(a, b);
  P2.dense.push_back(std::move(dg));
  KOps Kop2(P2);
  DenseEvaluator ev2(P2, Kop2);
  FitResult f2 = reml_fit(spec, ev2, {0.5, 0.5}, fo);
  CHECK(f1.converged && f2.converged);
  CHECK_NEAR(f1.theta[0], f2.theta[0], 1e-3);
  CHECK_NEAR(f1.theta[1], f2.theta[1], 1e-3);
  CHECK_NEAR(f1.logl, f2.logl, 0.05);
}

// carrier-list storage of rare variants must give the same products as dense storage
static void test_sparse_equivalence(bool on_disk) {
  TestData a, b, c;
  make_geno(a, 900, 1200, 55, 0.01, false, false, 0, 0.5);
  make_geno(b, 900, 1200, 55, 0.01, false, on_disk, 1, 0.5);
  make_geno(c, 900, 1200, 55, 0.01, false, on_disk, 2, 0.5);
  CHECK(a.g.store.Ms == 0 && b.g.store.Ms > 300 && b.g.store.M > 300 && c.g.store.M == 0);
  CHECK(b.g.store.bytes() < a.g.store.bytes());
  for (TestData* d : {&a, &b, &c}) { set_groups(*d, 2); d->g.make_jackknife_blocks(4); }
  size_t N = a.g.N;
  int B = 19;
  std::vector<double> V((size_t)B * N);
  fill_normal(V.data(), V.size(), 8, 2);
  PassSpec sp;
  sp.n_in = B; sp.n_out = 2 * B;
  sp.mix.resize(2);
  for (int k = 0; k < 2; k++) for (int q = 0; q < B; q++) sp.mix[(size_t)k].push_back({k * B + q, q, 1.0 / a.g.S[(size_t)k]});
  sp.gram_pairs = {{0, 0}, {3, 7}};
  sp.gram_by_jk = true;
  sp.collect_T = true;
  std::vector<std::vector<double>> O(3, std::vector<double>((size_t)2 * B * N)), D(3), U(3);
  PassOut po[3];
  int t = 0;
  for (TestData* d : {&a, &b, &c}) { d->eng->run(sp, V.data(), N, O[(size_t)t].data(), N, &po[t]); d->eng->diag(D[(size_t)t]); d->eng->missing_weight(U[(size_t)t]); t++; }
  double mx = 0;
  for (double v : O[0]) mx = std::max(mx, std::fabs(v));
  for (int k = 1; k < 3; k++) {
    double e = 0, eg = 0, et = 0, ed = 0, eu = 0, gs = 0;
    for (size_t i = 0; i < O[0].size(); i++) e = std::max(e, std::fabs(O[0][i] - O[(size_t)k][i]));
    for (size_t i = 0; i < po[0].gram_jk.size(); i++) { eg = std::max(eg, std::fabs(po[0].gram_jk[i] - po[k].gram_jk[i])); gs = std::max(gs, std::fabs(po[0].gram_jk[i])); }
    for (size_t i = 0; i < po[0].T_all.size(); i++) et = std::max(et, std::fabs(po[0].T_all[i] - po[k].T_all[i]));
    for (size_t i = 0; i < D[0].size(); i++) { ed = std::max(ed, std::fabs(D[0][i] - D[(size_t)k][i]) / (1 + D[0][i])); eu = std::max(eu, std::fabs(U[0][i] - U[(size_t)k][i])); }
    CHECK(e < 3e-5 * mx);
    CHECK(eg < 3e-5 * gs);
    CHECK(et < 5e-3);
    CHECK(ed < 1e-5);
    CHECK(eu < 1e-4);
  }
  // restricted (jackknife-block) pass
  PassSpec sj = sp;
  sj.only_jk = 1; sj.gram_by_jk = false; sj.collect_T = false; sj.gram_pairs.clear();
  a.eng->run(sj, V.data(), N, O[0].data(), N, nullptr);
  b.eng->run(sj, V.data(), N, O[1].data(), N, nullptr);
  double e = 0;
  for (size_t i = 0; i < O[0].size(); i++) e = std::max(e, std::fabs(O[0][i] - O[1][i]));
  CHECK(e < 3e-5 * mx);
  // LD scores read sparse and dense variants through the same accessor
  LdOptions lo;
  lo.window_kb = 30; lo.max_sample = 100000;
  LOG.quiet = true;
  compute_ld_scores(a.g, lo, nullptr);
  compute_ld_scores(b.g, lo, nullptr);
  LOG.quiet = false;
  double el = 0;
  for (size_t j = 0; j < a.g.M(); j++) el = std::max(el, std::fabs(a.g.ldscore[j] - b.g.ldscore[j]));
  CHECK(el < 1e-4);
}

static void test_grm_io() {
  std::vector<SampleId> ids = {{"a", "1"}, {"b", "2"}, {"c", "3"}};
  std::vector<float> lower = {1.0f, 0.1f, 0.9f, -0.2f, 0.05f, 1.1f};
  std::string pfx = strprintf("%s/streml_ut_grm_%d", port::temp_dir().c_str(), port::process_id());
  write_grm_bin(pfx, ids, lower, std::vector<float>(lower.size(), 1234.f));
  std::vector<SampleId> ids2; std::vector<float> l2;
  read_grm_bin(pfx, ids2, l2);
  CHECK(ids2.size() == 3 && ids2[1].iid == "2" && l2 == lower);
  CHECK(file_size(pfx + ".grm.N.bin") == 6 * sizeof(float));
  for (const char* e : {".grm.bin", ".grm.N.bin", ".grm.id"}) port::remove_file(pfx + e);
}

static void test_modelspec() {
  ModelSpec s;
  s.init(3, 2);
  CHECK(s.n_theta() == 18);
  s.rgcon.push_back({0, 1, 0, 0.8});
  s.fix(2, 2, 0, 0.0);
  VecD th((size_t)s.n_theta());
  Xoshiro rng(4);
  for (auto& x : th) x = 0.5 + rng.uniform();
  s.apply_constraints(th);
  CHECK_NEAR(th[(size_t)s.idx(0, 1, 0)], 0.8 * std::sqrt(th[(size_t)s.idx(0, 0, 0)] * th[(size_t)s.idx(0, 1, 1)]), 1e-12);
  CHECK(th[(size_t)s.idx(2, 2, 0)] == 0.0);
  Mat J = s.jacobian(th);
  std::vector<int> fr = s.free_idx();
  CHECK(fr.size() == 16 && J.c == 16);
  // numerical check of the Jacobian
  for (size_t p = 0; p < fr.size(); p++) {
    VecD a = th, b = th;
    double h = 1e-6;
    a[(size_t)fr[p]] += h; b[(size_t)fr[p]] -= h;
    s.apply_constraints(a); s.apply_constraints(b);
    for (int i = 0; i < s.n_theta(); i++) CHECK_NEAR((a[(size_t)i] - b[(size_t)i]) / (2 * h), J((size_t)i, p), 1e-6);
  }
  std::vector<Mat> G; Mat R;
  s.unpack(th, G, R);
  VecD th2 = s.pack(G, R);
  for (size_t i = 0; i < th.size(); i++) CHECK(th[i] == th2[i]);
}

// stochastic evaluators against the exact dense evaluator
static void test_reml_agreement(int T, int K, double pmiss, int ncov, bool trait_cov, bool with_extra) {
  TestData d;
  make_geno(d, 500, 1500, 11 + T);
  if (K > 1) set_groups(d, K);
  make_problem(d, T, 21, pmiss, ncov, trait_cov);
  Problem& P = d.P;
  if (with_extra) {
    // sparse "family" GRM and a GxE factor
    SparseGrm sg;
    sg.n = P.N; sg.name = "fam";
    sg.rowptr.push_back(0);
    for (size_t i = 0; i < P.N; i++) {
      size_t mate = i ^ 1;
      if (mate < P.N && mate < i) { sg.col.push_back((uint32_t)mate); sg.val.push_back(0.5f); }
      sg.col.push_back((uint32_t)i); sg.val.push_back(1.0f);
      if (mate < P.N && mate > i) { sg.col.push_back((uint32_t)mate); sg.val.push_back(0.5f); }
      sg.rowptr.push_back(sg.col.size());
    }
    P.sparse.push_back(sg);
    GxeFactor gf;
    gf.name = "E";
    gf.D.assign(2, std::vector<double>(P.N, 0.0));
    for (size_t i = 0; i < P.N; i++) gf.D[i % 3 == 0 ? 0 : 1][i] = 1.0;
    P.gxe.push_back(gf);
    P.res_diag.assign(P.N, 1.0);
    for (size_t i = 0; i < P.N; i++) P.res_diag[i] = 0.8 + 0.4 * ((i * 7) % 10) / 10.0;
  }
  KOps Kop(P);
  const int C = Kop.C;
  ModelSpec spec;
  spec.init(T, C);
  VecD th0 = default_start(spec, pheno_cov(P));
  DenseEvaluator dense(P, Kop);
  // (1) traces, scores and AI at a fixed parameter point
  Mat J = spec.jacobian(th0);
  EvalOut ed, ep;
  dense.eval(spec, th0, J, ed);
  CHECK(ed.ok);
  PcgOptions po;
  po.n_probes = 60; po.cg_tol = 1e-7; po.seed = 5;
  PcgEvaluator pcg(P, Kop, po);
  pcg.eval(spec, th0, J, ep);
  CHECK(ep.ok);
  CHECK_NEAR(ep.yPy, ed.yPy, 1e-4 * std::fabs(ed.yPy));
  double ai_err = 0, ai_max = 0;
  for (size_t i = 0; i < ed.AI.a.size(); i++) { ai_err = std::max(ai_err, std::fabs(ed.AI.a[i] - ep.AI.a[i])); ai_max = std::max(ai_max, std::fabs(ed.AI.a[i])); }
  CHECK(ai_err < 2e-4 * ai_max);
  VecD tr_exact, tr_est, tr_se;
  dense.exact_traces(spec, th0, tr_exact);
  pcg.trace_estimates(spec, th0, tr_est, &tr_se);
  int bad = 0;
  for (size_t i = 0; i < tr_exact.size(); i++) if (std::fabs(tr_est[i] - tr_exact[i]) > 5 * tr_se[i] + 1e-3 * std::fabs(tr_exact[i]) + 1e-6) bad++;
  CHECK(bad == 0);
  // scores agree within Monte-Carlo error
  for (size_t p = 0; p < ed.score.size(); p++) CHECK_NEAR(ep.score[p], ed.score[p], 5 * std::sqrt(std::max(0.0, ep.mc_cov(p, p))) + 1e-3 * std::fabs(ed.score[p]) + 1e-4);
  // (2) full fits
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-5; fo.maxit = 60;
  FitResult fd = reml_fit(spec, dense, th0, fo);
  CHECK(fd.converged);
  PcgOptions po2;
  po2.n_probes = 60; po2.cg_tol = 1e-6; po2.seed = 9;
  PcgEvaluator pcg2(P, Kop, po2);
  FitResult fp = reml_fit(spec, pcg2, th0, fo);
  CHECK(fp.converged);
  for (size_t i = 0; i < fd.theta.size(); i++) {
    double se = std::sqrt(std::max(fd.cov(i, i), 1e-12));
    CHECK_NEAR(fp.theta[i], fd.theta[i], 0.35 * se + 2e-3);       // Monte-Carlo error is a fraction of the sampling SE
    CHECK_NEAR(std::sqrt(std::max(fp.cov_ai(i, i), 0.0)), se, 0.08 * se + 1e-4);
  }
  // stochastic log-likelihood within Monte-Carlo error of the exact value
  CHECK_NEAR(fp.logl, fd.logl, 0.02 * (double)P.dof());
  // Hutch++ variant
  PcgOptions po3 = po2;
  po3.hutchpp = true;
  PcgEvaluator pcg3(P, Kop, po3);
  FitResult fh = reml_fit(spec, pcg3, th0, fo);
  CHECK(fh.converged);
  // (Hutch++ needs full-support stacked probes, whose cross-trait terms are much noisier than the per-trait-block
  //  probes of the default estimator - hence the looser multi-trait tolerance; it is not the recommended setting)
  for (size_t i = 0; i < fd.theta.size(); i++) CHECK_NEAR(fh.theta[i], fd.theta[i], (T == 1 ? 0.5 : 2.5) * std::sqrt(std::max(fd.cov(i, i), 1e-12)) + 2e-3);
  // (3) Krylov/SLQ path where applicable
  if (SlqEvaluator::applicable(P)) {
    SlqOptions so;
    so.n_probes = 80; so.verbose = false; so.seed = 3;
    SlqEvaluator slq(P, Kop, so);
    slq.prepare(spec, th0);
    FitResult fs = reml_fit(spec, slq, th0, fo);
    CHECK(fs.converged);
    for (size_t i = 0; i < fd.theta.size(); i++) {
      double se = std::sqrt(std::max(fd.cov(i, i), 1e-12));
      CHECK_NEAR(fs.theta[i], fd.theta[i], 0.3 * se + 2e-3);
      CHECK_NEAR(std::sqrt(std::max(fs.cov_ai(i, i), 0.0)), se, 0.08 * se + 1e-4);
    }
    CHECK_NEAR(fs.logl, fd.logl, 0.02 * (double)P.dof());
    // data part of the reduced model is exact: y'Py matches the dense value at the dense optimum
    EvalOut e1, e2;
    Mat J2 = spec.jacobian(fd.theta);
    dense.eval(spec, fd.theta, J2, e1);
    slq.eval(spec, fd.theta, J2, e2);
    CHECK_NEAR(e2.yPy, e1.yPy, 1e-5 * std::fabs(e1.yPy));
    double aerr = 0, amax = 0;
    for (size_t i = 0; i < e1.AI.a.size(); i++) { aerr = std::max(aerr, std::fabs(e1.AI.a[i] - e2.AI.a[i])); amax = std::max(amax, std::fabs(e1.AI.a[i])); }
    CHECK(aerr < 1e-4 * amax);
    // constrained model + LRT (rg = 0 between the first two traits)
    if (T >= 2) {
      ModelSpec s0 = spec;
      s0.fix(0, 1, 0, 0.0);
      FitResult d0 = reml_fit(s0, dense, fd.theta, fo), q0 = reml_fit(s0, slq, fs.theta, fo);
      double lrt_d = 2 * (fd.logl - d0.logl), lrt_s = 2 * (fs.logl - q0.logl);
      CHECK(lrt_d >= -1e-6);
      CHECK_NEAR(lrt_s, lrt_d, 0.15 * lrt_d + 1.0);
      ModelSpec s1 = spec;
      s1.rgcon.push_back({0, 1, 0, 1.0});
      VecD st = fd.theta;
      FitResult d1 = reml_fit(s1, dense, st, fo), q1 = reml_fit(s1, slq, st, fo);
      CHECK_NEAR(2 * (fs.logl - q1.logl), 2 * (fd.logl - d1.logl), 0.15 * std::fabs(2 * (fd.logl - d1.logl)) + 1.0);
      double a = d1.theta[(size_t)spec.idx(0, 0, 0)], b = d1.theta[(size_t)spec.idx(0, 1, 1)];
      CHECK_NEAR(d1.theta[(size_t)spec.idx(0, 1, 0)], std::sqrt(a * b), 1e-9);
    }
  }
}

// the traits `cols` of P as a problem of their own (same genotypes, same covariates)
static void sub_problem(const Problem& P, const std::vector<int>& cols, Problem& S) {
  const int T = (int)cols.size();
  S.N = P.N; S.T = T; S.geno = P.geno; S.eng = P.eng; S.use_geno = P.use_geno;
  S.common_mask = P.common_mask; S.common_proj = P.common_proj;
  S.proj.N = P.N;
  S.Y.assign((size_t)T * P.N, 0.0);
  S.yscale.clear(); S.mask.clear(); S.nobs.clear(); S.trait_names.clear();
  S.proj.T = T; S.proj.rank.clear(); S.proj.Q.clear(); S.proj.logdet_xtx.clear();
  for (int k = 0; k < T; k++) {
    const size_t t = (size_t)cols[(size_t)k];
    memcpy(&S.Y[(size_t)k * P.N], &P.Y[t * P.N], P.N * sizeof(double));
    S.yscale.push_back(P.yscale[t]); S.mask.push_back(P.mask[t]); S.nobs.push_back(P.nobs[t]); S.trait_names.push_back(P.trait_names[t]);
    S.proj.rank.push_back(P.proj.rank[t]); S.proj.Q.push_back(P.proj.Q[t]); S.proj.logdet_xtx.push_back(P.proj.logdet_xtx[t]);
  }
  S.proj.mask = &S.mask;
}
static std::vector<std::vector<std::string>> read_tsv(const std::string& path) {
  std::vector<std::vector<std::string>> rows;
  std::ifstream in(path);
  std::string line;
  std::vector<std::string> tok;
  while (std::getline(in, line)) { split_ws(line, tok); if (!tok.empty()) rows.push_back(tok); }
  return rows;
}
// pairwise REML (every trait, every pair, from one block-Lanczos run) against dense REML fits of the same models
static void test_pairwise() {
  TestData d;
  make_geno(d, 500, 1500, 41);
  const int T = 5;
  make_problem(d, T, 23, 0.0, 1);
  Problem& P = d.P;
  KOps Kop(P);
  CHECK(pairwise_applicable(P));
  const std::string pre = strprintf("%s/streml_ut_pw_%d", port::temp_dir().c_str(), port::process_id());
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-6; fo.maxit = 100;
  for (int mode = 0; mode < 2; mode++) {
    PairwiseOptions po;
    po.exact = mode == 0;
    po.n_probes = 80; po.seed = 3; po.fit_tol = 1e-6;
    const bool q0 = LOG.quiet;
    LOG.quiet = true;
    run_pairwise_reml(P, Kop, po, pre);
    LOG.quiet = q0;
    std::vector<std::vector<std::string>> h = read_tsv(pre + ".h2.tsv"), r = read_tsv(pre + ".rg.tsv");
    CHECK(h.size() == (size_t)T + 1 && r.size() == (size_t)T * (T - 1) / 2 + 1);
    if (h.size() != (size_t)T + 1 || r.size() != (size_t)T * (T - 1) / 2 + 1) return;
    // exact mode agrees with the dense engine up to the FP32 products; the probe version within Monte-Carlo error
    const double rel = mode == 0 ? 0.0 : 0.3;
    for (int t = 0; t < T; t += 2) {
      Problem S;
      sub_problem(P, {t}, S);
      KOps Ks(S);
      DenseEvaluator dense(S, Ks);
      ModelSpec spec;
      spec.init(1, 1);
      FitResult fd = reml_fit(spec, dense, default_start(spec, pheno_cov(S)), fo);
      double h2, se = delta_se([](const VecD& x) { return x[0] / (x[0] + x[1]); }, fd.theta, fd.cov, &h2);
      CHECK(h[(size_t)t + 1][0] == P.trait_names[(size_t)t]);
      CHECK_NEAR(atof(h[(size_t)t + 1][2].c_str()), h2, rel * se + 2e-4);
      CHECK_NEAR(atof(h[(size_t)t + 1][3].c_str()), se, (mode == 0 ? 2e-4 : 0.08 * se));
      if (mode == 0) CHECK_NEAR(atof(h[(size_t)t + 1][7].c_str()), fd.logl, 2e-2);
    }
    const int pairs[3][2] = {{0, 1}, {1, 3}, {2, 4}};
    for (const auto& pr : pairs) {
      const int a = pr[0], b = pr[1];
      Problem S;
      sub_problem(P, {a, b}, S);
      KOps Ks(S);
      DenseEvaluator dense(S, Ks);
      ModelSpec spec;
      spec.init(2, 1);
      FitResult fd = reml_fit(spec, dense, default_start(spec, pheno_cov(S)), fo);
      double rg, se = delta_se([](const VecD& x) { return x[1] / std::sqrt(x[0] * x[2]); }, fd.theta, fd.cov, &rg);
      ModelSpec s0 = spec;
      s0.fix(0, 1, 0, 0.0);
      FitResult f0 = reml_fit(s0, dense, fd.theta, fo);
      const double lrt = 2 * (fd.logl - f0.logl);
      const size_t row = (size_t)b * (b - 1) / 2 + (size_t)a + 1;
      CHECK(r[row][0] == P.trait_names[(size_t)a] && r[row][1] == P.trait_names[(size_t)b]);
      CHECK_NEAR(atof(r[row][2].c_str()), rg, rel * se + 5e-4);
      CHECK_NEAR(atof(r[row][3].c_str()), se, (mode == 0 ? 5e-4 : 0.08 * se));
      CHECK_NEAR(atof(r[row][4].c_str()), lrt, mode == 0 ? 2e-2 : 0.15 * lrt + 1.0);
    }
  }
  port::remove_file(pre + ".h2.tsv");
  port::remove_file(pre + ".rg.tsv");
}

// the same problem with trait t observed only where masks[t] is set (P must hold complete traits and its design matrix)
static void remask(Problem& P, const std::vector<std::vector<uint8_t>>& masks) {
  const size_t N = P.N;
  const int T = P.T;
  for (int t = 0; t < T; t++) for (size_t i = 0; i < N; i++) P.Y[(size_t)t * N + i] *= P.yscale[(size_t)t];
  P.mask = masks;
  P.common_mask = true;
  for (int t = 0; t < T; t++) {
    P.nobs[(size_t)t] = 0;
    for (size_t i = 0; i < N; i++) P.nobs[(size_t)t] += P.mask[(size_t)t][i];
    if (P.mask[(size_t)t] != P.mask[0]) P.common_mask = false;
  }
  P.common_proj = P.common_mask;
  std::vector<std::vector<double>> Xt((size_t)T, P.Xraw);
  std::vector<int> nct((size_t)T, P.ncov_raw);
  P.proj.build(N, P.mask, Xt, nct);
  for (int t = 0; t < T; t++) {
    double* yt = &P.Y[(size_t)t * N];
    P.proj.apply_trait(t, yt);
    const double sc = std::sqrt(dot(yt, yt, N) / ((double)P.nobs[(size_t)t] - P.proj.rank[(size_t)t]));
    P.yscale[(size_t)t] = sc;
    for (size_t i = 0; i < N; i++) yt[i] /= sc;
  }
}
// dense REML of one trait or one pair of P, each trait on its own individuals: h2 (or rG), its SE, logL and the LRT of rG = 0
static void dense_ref(Problem& S, double& est, double& se, double& logl, double& lrt) {
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-6; fo.maxit = 100;
  KOps Ks(S);
  DenseEvaluator dense(S, Ks);
  ModelSpec spec;
  spec.init(S.T, 1);
  FitResult fd = reml_fit(spec, dense, default_start(spec, pheno_cov(S)), fo);
  logl = fd.logl; lrt = NAN;
  if (S.T == 1) { se = delta_se([](const VecD& x) { return x[0] / (x[0] + x[1]); }, fd.theta, fd.cov, &est); return; }
  se = delta_se([](const VecD& x) { return x[1] / std::sqrt(x[0] * x[2]); }, fd.theta, fd.cov, &est);
  ModelSpec s0 = spec;
  s0.fix(0, 1, 0, 0.0);
  FitResult f0 = reml_fit(s0, dense, fd.theta, fo);
  lrt = 2 * (fd.logl - f0.logl);
}
// traits with different missing values: indicator covariates in exact mode (every observation of each trait and pair, as
// the dense engine with per-trait masks), with a matrix of full and of low rank, and one run per set of individuals
static void test_pairwise_missing(size_t N, size_t M, bool by_pattern) {
  TestData d;
  make_geno(d, N, M, 43);
  const int T = 4;
  make_problem(d, T, 29, 0.0, 1);
  Problem& P = d.P;
  Xoshiro rng(91);
  std::vector<std::vector<uint8_t>> masks((size_t)T, std::vector<uint8_t>(N, 1));
  if (by_pattern) {
    for (size_t i = 0; i < N; i++) if (rng.uniform() < 0.3) { masks[2][i] = 0; masks[3][i] = 0; }
  } else {
    for (int t = 1; t < T; t++) for (size_t i = 0; i < N; i++) if (rng.uniform() < 0.06) masks[(size_t)t][i] = 0;
    for (size_t i = 0; i < 5; i++) { masks[1][i] = 0; masks[2][i] = 0; }
  }
  remask(P, masks);
  KOps Kop(P);
  CHECK(pairwise_applicable(P));
  const std::string pre = strprintf("%s/streml_ut_pm_%d", port::temp_dir().c_str(), port::process_id());
  PairwiseOptions po;
  po.seed = 3; po.fit_tol = 1e-6; po.by_pattern = by_pattern; po.exact = by_pattern;
  const bool q0 = LOG.quiet;
  LOG.quiet = true;
  run_pairwise_reml(P, Kop, po, pre);
  std::vector<std::vector<std::string>> h = read_tsv(pre + ".h2.tsv"), r = read_tsv(pre + ".rg.tsv");
  CHECK(h.size() == (size_t)T + 1 && r.size() == (size_t)T * (T - 1) / 2 + 1);
  if (h.size() != (size_t)T + 1 || r.size() != (size_t)T * (T - 1) / 2 + 1) { LOG.quiet = q0; return; }
  for (int t = 0; t < T; t++) {
    Problem S;
    sub_problem(P, {t}, S);
    double est, se, logl, lrt;
    dense_ref(S, est, se, logl, lrt);
    CHECK((size_t)atoll(h[(size_t)t + 1][1].c_str()) == P.nobs[(size_t)t]);
    CHECK_NEAR(atof(h[(size_t)t + 1][2].c_str()), est, 3e-4);
    CHECK_NEAR(atof(h[(size_t)t + 1][3].c_str()), se, 3e-4);
    CHECK_NEAR(atof(h[(size_t)t + 1][7].c_str()), logl, 2e-2);
  }
  for (int b = 1; b < T; b++)
    for (int a = 0; a < b; a++) {
      Problem S;
      sub_problem(P, {a, b}, S);
      size_t both = 0;
      for (size_t i = 0; i < N; i++) both += masks[(size_t)a][i] && masks[(size_t)b][i];
      // one run per set of individuals fits a pair across two sets on the individuals of both
      if (by_pattern && masks[(size_t)a] != masks[(size_t)b]) { S.Xraw = P.Xraw; S.ncov_raw = P.ncov_raw; remask(S, {masks[(size_t)b], masks[(size_t)b]}); }
      double est, se, logl, lrt;
      dense_ref(S, est, se, logl, lrt);
      const size_t row = (size_t)b * (b - 1) / 2 + (size_t)a + 1;
      CHECK(r[row][0] == P.trait_names[(size_t)a] && r[row][1] == P.trait_names[(size_t)b]);
      CHECK_NEAR(atof(r[row][2].c_str()), est, 6e-4);
      CHECK_NEAR(atof(r[row][3].c_str()), se, 6e-4);
      CHECK_NEAR(atof(r[row][4].c_str()), lrt, 2e-2);
      CHECK((size_t)atoll(r[row][13].c_str()) == both);
    }
  LOG.quiet = q0;
  port::remove_file(pre + ".h2.tsv");
  port::remove_file(pre + ".rg.tsv");
}

// variance of trace estimators relative to the exact trace: plain Hutchinson, calibrated (control variate), Hutch++
static void test_trace_estimators() {
  TestData d;
  make_geno(d, 600, 1200, 77);
  make_problem(d, 1, 5, 0.0, 1);
  Problem& P = d.P;
  KOps Kop(P);
  ModelSpec spec;
  spec.init(1, 1);
  VecD th = {0.5, 0.5};
  DenseEvaluator dense(P, Kop);
  VecD ex;
  dense.exact_traces(spec, th, ex);
  double mse[3] = {0, 0, 0};
  const int reps = 24;
  for (int r = 0; r < reps; r++) {
    for (int mode = 0; mode < 3; mode++) {
      PcgOptions po;
      po.n_probes = 12; po.cg_tol = 1e-7; po.seed = 100 + (uint64_t)r;
      po.control_variate = (mode == 1);
      po.hutchpp = (mode == 2);
      PcgEvaluator ev(P, Kop, po);
      VecD tr;
      ev.trace_estimates(spec, th, tr);
      mse[mode] += (tr[0] - ex[0]) * (tr[0] - ex[0]) / reps;
    }
  }
  printf("    RMSE of tr(P K) estimate with 12 solves (exact trace %.2f): Hutchinson %.3f, control-variate %.3f, Hutch++ %.3f\n", ex[0],
         std::sqrt(mse[0]), std::sqrt(mse[1]), std::sqrt(mse[2]));
  CHECK(mse[1] < mse[0]);            // calibration to exact traces must reduce the error
  CHECK(std::sqrt(mse[0]) < 0.05 * ex[0]);
}

static void test_he() {
  TestData d;
  make_geno(d, 600, 2000, 31);
  make_problem(d, 2, 8, 0.0, 1);
  Problem& P = d.P;
  KOps Kop(P);
  HeOptions ho;
  ho.n_probes = 400; ho.jk_blocks = 20; ho.seed = 2;
  LOG.quiet = true;
  FitResult fr = run_he(P, Kop, ho, "", false);
  LOG.quiet = false;
  // dense reference of the same moment equations
  size_t N = P.N;
  Mat Kd(N, N), Nd(N, N);  // exact pairwise-complete GRM
  for (size_t j = 0; j < d.g.M(); j++) for (size_t a = 0; a < N; a++) { if (d.Mi[j][a]) continue; double za = d.Z[j][a]; for (size_t b = 0; b < N; b++) if (!d.Mi[j][b]) { Kd(a, b) += za * d.Z[j][b]; Nd(a, b) += 1; } }
  for (size_t a = 0; a < N; a++) for (size_t b = 0; b < N; b++) Kd(a, b) /= Nd(a, b);
  // project: Kt = M K M
  auto proj_cols = [&](Mat& A) { std::vector<double> col(N); for (size_t c = 0; c < N; c++) { for (size_t i = 0; i < N; i++) col[i] = A(i, c); P.proj.apply_trait(0, col.data()); for (size_t i = 0; i < N; i++) A(i, c) = col[i]; } };
  proj_cols(Kd);
  Kd = transpose(Kd);
  proj_cols(Kd);
  double trK = 0, trK2 = 0;
  for (size_t a = 0; a < N; a++) { trK += Kd(a, a); for (size_t b = 0; b < N; b++) trK2 += Kd(a, b) * Kd(a, b); }
  double dof = (double)N - P.proj.rank[0];
  ModelSpec spec;
  spec.init(2, 1);
  for (int s = 0; s < 2; s++) for (int t = 0; t <= s; t++) {
    double yKy = 0, yy = 0;
    for (size_t a = 0; a < N; a++) { double v = 0; for (size_t b = 0; b < N; b++) v += Kd(a, b) * P.Y[(size_t)t * N + b]; yKy += P.Y[(size_t)s * N + a] * v; yy += P.Y[(size_t)s * N + a] * P.Y[(size_t)t * N + a]; }
    double det = trK2 * dof - trK * trK, gref = (yKy * dof - trK * yy) / det, rref = (trK2 * yy - trK * yKy) / det;
    CHECK_NEAR(fr.theta[(size_t)spec.idx(0, s, t)], gref, 0.02 * std::fabs(gref) + 5e-3);
    CHECK_NEAR(fr.theta[(size_t)spec.idx(1, s, t)], rref, 0.02 * std::fabs(rref) + 5e-3);
  }
  for (int i = 0; i < spec.n_theta(); i++) CHECK(fr.cov((size_t)i, (size_t)i) > 0);
  // per-trait masks: pair-specific equations run and give sane values
  TestData d2;
  make_geno(d2, 600, 2000, 31);
  make_problem(d2, 3, 8, 0.25, 1);
  KOps K2(d2.P);
  LOG.quiet = true;
  FitResult f2 = run_he(d2.P, K2, ho, "", false);
  LOG.quiet = false;
  ModelSpec s3;
  s3.init(3, 1);
  for (int t = 0; t < 3; t++) { double tot = f2.theta[(size_t)s3.idx(0, t, t)] + f2.theta[(size_t)s3.idx(1, t, t)]; CHECK_NEAR(tot, 1.0, 0.05); }
}

static void test_ld_and_pca() {
  TestData d;
  make_geno(d, 500, 600, 13, 0.0);
  LdOptions lo;
  lo.window_kb = 20; lo.max_sample = 100000;
  LOG.quiet = true;
  std::vector<double> lw;
  lo.ldak = true;
  compute_ld_scores(d.g, lo, &lw);
  LOG.quiet = false;
  size_t N = d.g.N, M = d.g.M();
  double err = 0;
  for (size_t j = 0; j < M; j += 17) {
    double s = 0;
    for (size_t l = 0; l < M; l++) {
      if (std::fabs((double)d.g.pos[l] - (double)d.g.pos[j]) > 20000) continue;
      double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
      for (size_t i = 0; i < N; i++) { ma += d.Z[j][i]; mb += d.Z[l][i]; }
      ma /= N; mb /= N;
      for (size_t i = 0; i < N; i++) { double a = d.Z[j][i] - ma, b = d.Z[l][i] - mb; sab += a * b; saa += a * a; sbb += b * b; }
      double r2 = sab * sab / (saa * sbb);
      s += l == j ? 1.0 : r2 - (1 - r2) / (N - 2);
    }
    err = std::max(err, std::fabs(s - d.g.ldscore[j]));
  }
  CHECK(err < 1e-3);
  double wmin = 1e9, wmax = -1e9;
  for (double w : lw) { wmin = std::min(wmin, w); wmax = std::max(wmax, w); }
  CHECK(wmin >= 0 && wmax <= 1.0 + 1e-9 && wmax > 0.2);
  // LDMS groups: balanced LD bins within MAF bins
  LOG.quiet = true;
  assign_ldms_groups(d.g, 2, {0.25});
  LOG.quiet = false;
  CHECK(d.g.n_groups == 4);
  uint64_t tot = 0;
  for (uint64_t m : d.g.Mk) tot += m;
  CHECK(tot == M);
  CHECK(std::llabs((long long)d.g.Mk[0] - (long long)d.g.Mk[1]) <= 2);
  // randomized PCA vs dense eigen-decomposition
  TestData e;
  make_geno(e, 300, 800, 17, 0.0);
  PcaResult pr;
  LOG.quiet = true;
  randomized_pca(e.g, *e.eng, 3, 20, 6, 1, pr);
  LOG.quiet = false;
  Mat Kd(300, 300);
  for (size_t j = 0; j < 800; j++) for (size_t a = 0; a < 300; a++) { double za = e.Z[j][a] / 800.0; for (size_t b = 0; b < 300; b++) Kd(a, b) += za * e.Z[j][b]; }
  VecD ev; Mat V;
  sym_eigen(Kd, ev, V);
  for (int c = 0; c < 3; c++) {
    // Ritz values: bounded above by the exact eigenvalues and close to them; reported value = Rayleigh quotient
    CHECK(pr.evals[(size_t)c] <= ev[299 - (size_t)c] + 1e-6);
    CHECK_NEAR(pr.evals[(size_t)c], ev[299 - (size_t)c], 0.02 * ev[299]);
    double rq = 0, nn = 0;
    for (size_t a = 0; a < 300; a++) { double v = 0; for (size_t b = 0; b < 300; b++) v += Kd(a, b) * pr.U[(size_t)c * 300 + b]; rq += v * pr.U[(size_t)c * 300 + a]; nn += pr.U[(size_t)c * 300 + a] * pr.U[(size_t)c * 300 + a]; }
    CHECK_NEAR(nn, 1.0, 1e-8);
    CHECK_NEAR(rq, pr.evals[(size_t)c], 1e-4);
  }
}

static void test_tables_and_projector() {
  std::string path = strprintf("%s/streml_ut_tab_%d.txt", port::temp_dir().c_str(), port::process_id());
  FILE* f = fopen(path.c_str(), "w");
  fprintf(f, "FID IID y1 y2\nf1 i1 1.5 NA\nf2 i2 -9 2\n\nf3 i3 0.25 3e-1\n");
  fclose(f);
  IdTable t;
  t.load(path, 1);
  port::remove_file(path);
  CHECK(t.ids.size() == 3 && t.ncol == 2 && t.colnames.size() == 2 && t.colnames[1] == "y2");
  CHECK(t.find({"f3", "i3"}) == 2 && t.find({"f3", "zz"}) == -1);
  double v;
  CHECK(!parse_double("NA", v) && parse_double("3e-1", v) && v == 0.3);
  // projector: residuals orthogonal to the design, rank deficiency handled
  size_t N = 50;
  std::vector<std::vector<uint8_t>> mask(1, std::vector<uint8_t>(N, 1));
  for (size_t i = 0; i < 5; i++) mask[0][i] = 0;
  std::vector<std::vector<double>> X(1, std::vector<double>(3 * N));
  Xoshiro rng(3);
  for (size_t i = 0; i < N; i++) { X[0][i] = 1; X[0][N + i] = rng.normal(); X[0][2 * N + i] = 2 * X[0][N + i] + 1; }  // third column dependent
  Projector pj;
  LOG.quiet = true;
  pj.build(N, mask, X, {3});
  LOG.quiet = false;
  CHECK(pj.rank[0] == 2);
  std::vector<double> y(N);
  for (auto& x : y) x = rng.normal();
  pj.apply_trait(0, y.data());
  double s0 = 0, s1 = 0;
  for (size_t i = 0; i < N; i++) { s0 += y[i]; s1 += y[i] * X[0][N + i] * mask[0][i]; }
  CHECK(std::fabs(s0) < 1e-10 && std::fabs(s1) < 1e-10);
  for (size_t i = 0; i < 5; i++) CHECK(y[i] == 0.0);
}


// ------------------------------------------------------------------------------------------------
// tall-matrix helpers: Cholesky-QR fast path, rank-deficient fallback, chunked updates
static void test_tall_ops() {
  const size_t n = 5000;
  const int r = 6;
  std::vector<double> A((size_t)r * n), A0;
  fill_normal(A.data(), A.size(), 17, 3);
  for (size_t i = 0; i < n; i++) A[(size_t)3 * n + i] += 0.9 * A[(size_t)1 * n + i];  // correlated columns
  A0 = A;
  int rank = tall_orthonormalize(A.data(), n, n, r);
  CHECK(rank == r);
  Mat G;
  tall_gram(A.data(), n, n, r, G);
  double orth = 0;
  for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) orth = std::max(orth, std::fabs(G((size_t)i, (size_t)j) - (i == j)));
  CHECK(orth < 1e-12);
  // Gram-Schmidt structure: q_j is orthogonal to a_k for k < j, and a_j lies in span(q_1..q_j)
  Mat X;
  tall_cross(A0.data(), A.data(), n, n, n, r, r, X);  // X(k, j) = a_k . q_j
  double low = 0;
  for (int k = 0; k < r; k++) for (int j = k + 1; j < r; j++) low = std::max(low, std::fabs(X((size_t)k, (size_t)j)));
  CHECK(low < 1e-9);
  for (int k = 0; k < r; k++) {
    double nrm = dot(&A0[(size_t)k * n], &A0[(size_t)k * n], n), proj = 0;
    for (int j = 0; j <= k; j++) proj += X((size_t)k, (size_t)j) * X((size_t)k, (size_t)j);
    CHECK_NEAR(proj, nrm, 1e-9 * nrm);
  }
  // duplicated column: the dependent column is zeroed, the others are still orthonormal
  std::vector<double> D = A0;
  memcpy(&D[(size_t)4 * n], &D[(size_t)2 * n], n * sizeof(double));
  rank = tall_orthonormalize(D.data(), n, n, r);
  CHECK(rank == r - 1);
  CHECK(dot(&D[(size_t)4 * n], &D[(size_t)4 * n], n) < 1e-20);
  tall_gram(D.data(), n, n, r, G);
  for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) CHECK_NEAR(G((size_t)i, (size_t)j), (i == j && i != 4) ? 1.0 : 0.0, 1e-10);
  // C -= A H and A <- A S against naive loops
  Mat H((size_t)r, 2), S((size_t)r, (size_t)r);
  Xoshiro rng(4);
  for (auto& v : H.a) v = rng.normal();
  for (auto& v : S.a) v = rng.normal();
  std::vector<double> Cm(2 * n), Cref;
  fill_normal(Cm.data(), Cm.size(), 18, 1);
  Cref = Cm;
  tall_sub_mul(Cm.data(), n, A0.data(), n, n, r, H, 2);
  double e1 = 0;
  for (int q = 0; q < 2; q++) for (size_t i = 0; i < n; i += 37) { double v = Cref[(size_t)q * n + i]; for (int k = 0; k < r; k++) v -= A0[(size_t)k * n + i] * H((size_t)k, (size_t)q); e1 = std::max(e1, std::fabs(v - Cm[(size_t)q * n + i])); }
  CHECK(e1 < 1e-12);
  std::vector<double> Am = A0;
  tall_mul_small(Am.data(), n, n, r, S, r);
  double e2 = 0;
  for (int j = 0; j < r; j++) for (size_t i = 0; i < n; i += 41) { double v = 0; for (int k = 0; k < r; k++) v += A0[(size_t)k * n + i] * S((size_t)k, (size_t)j); e2 = std::max(e2, std::fabs(v - Am[(size_t)j * n + i])); }
  CHECK(e2 < 1e-12);
}

// the pass engine must give the same answer whatever the number of threads (work items are claimed dynamically and
// the output tiles are protected by try-locks)
static void test_engine_threads() {
  const int nt_max = omp_get_max_threads();
  TestData d;
  make_geno(d, 3000, 2600, 8, 0.01, false, false, 1, 0.4);
  set_groups(d, 2);
  GenoData& g = d.g;
  const size_t N = g.N;
  const int B = 7, K = 2;
  std::vector<double> V((size_t)B * N), O1((size_t)K * B * N), O2((size_t)K * B * N), O3((size_t)K * B * N);
  fill_normal(V.data(), V.size(), 3, 9);
  PassSpec sp;
  sp.n_in = B; sp.n_out = K * B;
  sp.mix.resize((size_t)K);
  for (int k = 0; k < K; k++) for (int b = 0; b < B; b++) sp.mix[(size_t)k].push_back({k * B + b, b, 1.0 / g.S[(size_t)k]});
  sp.gram_pairs = {{0, 0}, {1, 2}, {3, 6}};
  sp.collect_T = true;
  PassOut p1, p2, p3;
  omp_set_num_threads(1);
  { Engine e1(g); e1.run(sp, V.data(), N, O1.data(), N, &p1); }
  omp_set_num_threads(std::max(2, nt_max));
  Engine e2(g);
  e2.run(sp, V.data(), N, O2.data(), N, &p2);
  e2.run(sp, V.data(), N, O3.data(), N, &p3);  // buffers are reused between passes
  omp_set_num_threads(nt_max);
  double mx = 0, e12 = 0, e23 = 0;
  for (size_t i = 0; i < O1.size(); i++) { mx = std::max(mx, std::fabs(O1[i])); e12 = std::max(e12, std::fabs(O1[i] - O2[i])); e23 = std::max(e23, std::fabs(O2[i] - O3[i])); }
  // same thread count: identical up to the order of FP64 additions; different thread counts may use a different
  // tile length for small N, i.e. differently grouped FP32 partial sums
  CHECK(mx > 0);
  CHECK(e12 < 2e-5 * mx);
  CHECK(e23 < 1e-10 * mx);
  for (size_t i = 0; i < p1.gram.size(); i++) { CHECK_NEAR(p1.gram[i], p2.gram[i], 2e-5 * std::fabs(p1.gram[i])); CHECK_NEAR(p2.gram[i], p3.gram[i], 1e-10 * std::fabs(p2.gram[i])); }
  double et = 0, et2 = 0, tm = 0;
  for (size_t i = 0; i < p1.T_all.size(); i++) { tm = std::max(tm, std::fabs(p1.T_all[i])); et = std::max(et, std::fabs(p1.T_all[i] - p2.T_all[i])); et2 = std::max(et2, std::fabs(p2.T_all[i] - p3.T_all[i])); }
  CHECK(et < 2e-5 * tm);
  CHECK(et2 == 0.0);
}

// ------------------------------------------------------------------------------------------------
// summary statistics: (a) written statistics equal explicit regressions; (b) REML from the statistics plus the
// genotypes of the same individuals equals REML from the phenotypes
static void test_sumstats(size_t N, size_t M, int K) {
  TestData d;
  make_geno(d, N, M, 31, 0.0);
  if (K > 1) set_groups(d, K);
  d.g.miss_model = 1;
  make_problem(d, 1, 77, 0.0, 2);
  Problem& P = d.P;
  GenoData& g = d.g;
  const std::string pre = strprintf("%s/streml_ut_ss_%d", port::temp_dir().c_str(), port::process_id());
  write_sumstats(P, pre);
  std::vector<double> z, nn;
  SumstatsInfo si = read_sumstats(pre + ".sumstats.tsv", g, 0.0, z, nn);
  port::remove_file(pre + ".sumstats.tsv");
  CHECK(si.matched == M);
  CHECK(si.flipped == 0);
  CHECK_NEAR(si.n_median, (double)N, 0.5);
  // (a) explicit covariate-adjusted regressions for a few variants
  const int c = P.proj.rank[0];
  const double* y = P.Y.data();
  const double yy = dot(y, y, N);
  for (size_t j = 0; j < M; j += std::max<size_t>(1, M / 25)) {
    std::vector<double> zt(N);
    for (size_t i = 0; i < N; i++) zt[i] = d.Z[j][i];
    P.proj.apply_trait(0, zt.data());
    const double num = dot(zt.data(), y, N), den = dot(zt.data(), zt.data(), N);
    const double sig2 = (yy - num * num / den) / ((double)N - c - 1);
    CHECK_NEAR(z[j], num / std::sqrt(sig2 * den), 2e-4 * std::max(1.0, std::fabs(z[j])));
  }
  // (b) round trip through the exact evaluator
  KOps Kop(P);
  ModelSpec spec;
  spec.init(1, Kop.C);
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-7; fo.maxit = 80;
  VecD th0 = default_start(spec, pheno_cov(P));
  FitResult f1;
  double l1, l1_0;
  VecD thn = th0;
  for (int k = 0; k < Kop.C; k++) thn[(size_t)spec.idx(k, 0, 0)] = 0;
  thn[(size_t)spec.idx(Kop.C, 0, 0)] = 1.0;
  {
    DenseEvaluator ev(P, Kop);
    f1 = reml_fit(spec, ev, th0, fo);
    l1 = ev.logl(spec, f1.theta);
    l1_0 = ev.logl(spec, thn);
  }
  CHECK(f1.converged);
  P.sumstat_z = z;
  P.sumstat_n = nn;
  PseudoOptions po;
  po.cg_max_iter = 2000; po.cg_tol = 1e-7;  // clamped to the FP32 level inside
  sumstats_pseudo_phenotype(P, Kop, po);
  if (M + 10 < N) CHECK(P.ghost > 0.05 * (double)N);   // part of the phenotype is outside the span of the genotypes
  else CHECK(P.ghost < 1e-3 * (double)N);
  DenseEvaluator ev2(P, Kop);
  FitResult f2 = reml_fit(spec, ev2, th0, fo);
  CHECK(f2.converged);
  for (size_t i = 0; i < f1.theta.size(); i++) {
    CHECK_NEAR(f2.theta[i], f1.theta[i], 1e-3);
    CHECK_NEAR(std::sqrt(f2.cov(i, i)), std::sqrt(f1.cov(i, i)), 5e-4);
  }
  // likelihood-ratio statistic against the model without genetic variance
  const double l2 = ev2.logl(spec, f2.theta), l2_0 = ev2.logl(spec, thn);
  CHECK_NEAR(l2 - l2_0, l1 - l1_0, 5e-3 * std::max(1.0, std::fabs(l1 - l1_0)));
  // stochastic engines see the same pseudo-phenotype (score at the dense optimum is ~0 within Monte-Carlo error)
  if (Kop.C == 1) {
    SlqOptions so;
    so.n_probes = 40; so.verbose = false; so.seed = 3;
    SlqEvaluator sl(P, Kop, so);
    sl.prepare(spec, th0);
    FitResult f3 = reml_fit(spec, sl, th0, fo);
    for (size_t i = 0; i < f1.theta.size(); i++) CHECK_NEAR(f3.theta[i], f1.theta[i], 5 * std::sqrt(f1.cov(i, i)) * 0.3 + 2e-3);
  }
}

// REML from association statistics and the LD matrix (no genotypes) against exact REML from the genotypes
static void test_ld_reml(size_t N, size_t M) {
  TestData d;
  make_geno(d, N, M, 31, 0.0);
  d.g.miss_model = 1;
  make_problem(d, 1, 77, 0.0, 2);
  Problem& P = d.P;
  const std::string pre = strprintf("%s/streml_ut_ld_%d", port::temp_dir().c_str(), port::process_id());
  const bool q0 = LOG.quiet;
  LOG.quiet = true;
  write_sumstats(P, pre);
  write_ld_matrix(P, pre);
  PairwiseOptions po;
  po.fit_tol = 1e-7;
  run_ld_reml(pre + ".sumstats.tsv", pre, po, 0.0, pre + "_fit");
  LOG.quiet = q0;
  KOps Kop(P);
  ModelSpec spec;
  spec.init(1, 1);
  FitOptions fo;
  fo.verbose = false; fo.tol = 1e-7; fo.maxit = 80;
  DenseEvaluator ev(P, Kop);
  FitResult f1 = reml_fit(spec, ev, default_start(spec, pheno_cov(P)), fo);
  const double lrt = 2 * (ev.logl(spec, f1.theta) - ev.logl(spec, {0.0, 1.0}));
  std::vector<std::vector<std::string>> h = read_tsv(pre + "_fit.hsq");
  double vg = NAN, ve = NAN, sg = NAN, se = NAN, lr = NAN;
  for (const auto& r : h) {
    if (r.size() >= 3 && r[0] == "V(G)") { vg = atof(r[1].c_str()); sg = atof(r[2].c_str()); }
    if (r.size() >= 3 && r[0] == "V(e)") { ve = atof(r[1].c_str()); se = atof(r[2].c_str()); }
    if (r.size() >= 2 && r[0] == "LRT") lr = atof(r[1].c_str());
  }
  CHECK_NEAR(vg, f1.theta[0], 1e-3);
  CHECK_NEAR(ve, f1.theta[1], 1e-3);
  CHECK_NEAR(sg, std::sqrt(f1.cov(0, 0)), 5e-4);
  CHECK_NEAR(se, std::sqrt(f1.cov(1, 1)), 5e-4);
  CHECK_NEAR(lr, lrt, 5e-3 * std::max(1.0, std::fabs(lrt)));
  for (const char* e : {".sumstats.tsv", ".ld.bin", ".ld.snps", ".ld.info", "_fit.hsq"}) port::remove_file(pre + e);
}

int main(int argc, char** argv) {
  streml::port::binary_stdio();
  std::string filter = argc > 1 ? argv[1] : "";
  LOG.quiet = false;
  struct TC { const char* name; std::function<void()> fn; };
  std::vector<TC> tests = {
      {"linalg", test_linalg},
      {"tall_matrix_ops", test_tall_ops},
      {"band_eigen_rows", test_band_eigen},
      {"tables_projector", test_tables_and_projector},
      {"modelspec_constraints", test_modelspec},
      {"grm_binary_io", test_grm_io},
      {"engine_2bit_ram", [] { test_engine(false, false); }},
      {"engine_dosage8_ram", [] { test_engine(true, false); }},
      {"engine_2bit_out_of_core", [] { test_engine(false, true); }},
      {"engine_sparse_mixed", [] { test_engine(false, false, 1); }},
      {"engine_sparse_all_out_of_core", [] { test_engine(false, true, 2); }},
      {"engine_thread_invariance", test_engine_threads},
      {"sparse_vs_dense_storage", [] { test_sparse_equivalence(false); }},
      {"sparse_vs_dense_out_of_core", [] { test_sparse_equivalence(true); }},
      {"missing_pairwise_complete", test_missing_pairwise},
      {"ld_ldms_pca", test_ld_and_pca},
      {"trace_estimators", test_trace_estimators},
      {"he_regression", test_he},
      {"reml_1trait_1comp", [] { test_reml_agreement(1, 1, 0.0, 1, false, false); }},
      {"reml_1trait_3comp_ldms_like", [] { test_reml_agreement(1, 3, 0.0, 2, false, false); }},
      {"reml_3trait_1comp", [] { test_reml_agreement(3, 1, 0.0, 1, false, false); }},
      {"reml_2trait_missing_traitcov", [] { test_reml_agreement(2, 1, 0.2, 1, true, false); }},
      {"reml_2trait_2comp_missing", [] { test_reml_agreement(2, 2, 0.15, 0, false, false); }},
      {"reml_1trait_gxe_sparse_resdiag", [] { test_reml_agreement(1, 1, 0.0, 1, false, true); }},
      {"pairwise_reml_vs_dense", test_pairwise},
      {"pairwise_missing_indicators", [] { test_pairwise_missing(400, 1200, false); }},
      {"pairwise_missing_low_rank", [] { test_pairwise_missing(500, 150, false); }},
      {"pairwise_missing_by_pattern", [] { test_pairwise_missing(450, 1300, true); }},
      {"sumstats_roundtrip_M_gt_N", [] { test_sumstats(400, 1200, 1); }},
      {"sumstats_roundtrip_M_lt_N", [] { test_sumstats(900, 300, 1); }},
      {"sumstats_roundtrip_2comp", [] { test_sumstats(800, 500, 2); }},
      {"ld_matrix_reml_M_lt_N", [] { test_ld_reml(900, 300); }},
      {"ld_matrix_reml_M_gt_N", [] { test_ld_reml(400, 1200); }},
  };
  printf("streml unit tests (%s)\n", kern::isa_name());
  int ran = 0;
  for (auto& t : tests) {
    if (!filter.empty() && std::string(t.name).find(filter) == std::string::npos) continue;
    int before = g_fail;
    double t0 = wall_time();
    try { t.fn(); } catch (const std::exception& e) { g_fail++; printf("    EXCEPTION: %s\n", e.what()); }
    printf("  [%s] %-32s %.1f s\n", g_fail == before ? " OK " : "FAIL", t.name, wall_time() - t0);
    ran++;
  }
  printf("%d test groups, %d checks, %d failures\n", ran, g_checks, g_fail);
  return g_fail ? 1 : 0;
}
