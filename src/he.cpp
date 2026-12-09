#include "he.hpp"
#include <algorithm>
#include <fstream>

namespace streml {

static bool solve_small(const Mat& A, const VecD& b, VecD& x) {
  // general symmetric (possibly ill-conditioned) solve via pseudo-inverse
  Mat Ai = sym_pinv(A, 1e-12);
  x.assign(b.size(), 0.0);
  for (size_t i = 0; i < b.size(); i++) for (size_t j = 0; j < b.size(); j++) x[i] += Ai(i, j) * b[j];
  return true;
}

FitResult run_he(Problem& P, KOps& K, const HeOptions& o, const std::string& out_prefix, bool write_report) {
  double t0 = wall_time();
  const size_t N = P.N;
  const int T = P.T, Cg = K.Cg;
  if (K.C != Cg || Cg == 0) fail("HE regression currently supports genotype-derived components only (no --dense-grm / --sparse-grm / --env)");
  GenoData& g = *P.geno;
  const bool single = P.common_mask && P.common_proj;
  int B = o.n_probes;
  if (!single) B = std::max(3, std::min(B, o.max_cols / std::max(1, T)));
  const int nclass = single ? 1 : T;
  // Standard errors. Single mask / design and few components: analytic normal-theory sampling covariance of the
  // moment estimator (conditional on genotypes), which needs traces of 4-fold GRM products (one extra pass).
  // Otherwise: delete-one-block jackknife over contiguous variant blocks.
  const bool analytic = o.jackknife && o.se_method != 2 && single && Cg <= 4;
  const bool do_jk = o.jackknife && o.jk_blocks >= 2 && !analytic;
  if (do_jk) g.make_jackknife_blocks(o.jk_blocks);
  const int nj = do_jk ? g.n_jk : 0;
  ModelSpec spec;
  spec.init(T, Cg);
  const int nth = spec.n_theta();
  LOG.info("\nHaseman-Elston regression (randomized, %d probes%s; %d trait(s), %d component(s)%s)", B, single ? "" : " per trait",
           T, Cg, do_jk ? strprintf("; %d jackknife blocks", nj).c_str() : (analytic ? "; analytic SE" : ""));

  // ---- probes (one set per mask/projection class) ----
  const int ncolZ = nclass * B;
  std::vector<double> X((size_t)(ncolZ + T) * N);
  for (int cl = 0; cl < nclass; cl++)
    for (int b = 0; b < B; b++) {
      double* z = &X[(size_t)(cl * B + b) * N];
      fill_rademacher(z, N, o.seed, 20000 + (uint64_t)b);
      P.proj.apply_trait(cl, z);
    }
  memcpy(&X[(size_t)ncolZ * N], P.Y.data(), (size_t)T * N * sizeof(double));
  std::vector<std::pair<int, int>> pairs;
  std::vector<int> ypair((size_t)T * T, -1);
  for (int s = 0; s < T; s++) for (int t = 0; t <= s; t++) { ypair[(size_t)s * T + t] = ypair[(size_t)t * T + s] = (int)pairs.size(); pairs.push_back({ncolZ + s, ncolZ + t}); }
  const int zp0 = (int)pairs.size();
  for (int c = 0; c < ncolZ; c++) pairs.push_back({c, c});
  std::vector<int> prodc((size_t)ncolZ);
  for (int c = 0; c < ncolZ; c++) prodc[(size_t)c] = c;
  std::vector<double> U((size_t)Cg * ncolZ * N);
  Mat bil;
  std::vector<double> bil_jk;
  K.forms(X.data(), ncolZ + T, pairs, &bil, prodc, U.data(), do_jk, do_jk ? &bil_jk : nullptr);
  const size_t np = pairs.size();
  // per-block weight sums
  std::vector<double> Skj((size_t)nj * Cg, 0.0);
  if (do_jk) {
    for (size_t j = 0; j < g.M(); j++) if (g.group[j] >= 0) Skj[(size_t)g.jk[j] * Cg + g.group[j]] += g.weight[j];
    par::sum(Skj.data(), Skj.size());
  }
  auto Ucol = [&](int k, int c) { return &U[((size_t)k * ncolZ + c) * N]; };

  // ---- LHS / RHS assembly ----
  const int D = Cg + 1;
  // full-data systems per trait pair, and jackknife replicates of theta
  VecD theta((size_t)nth, 0.0);
  Mat he_cov((size_t)nth, (size_t)nth);
  std::vector<VecD> theta_jk((size_t)nj, VecD((size_t)nth, 0.0));
  auto store = [&](VecD& th, int s, int t, const VecD& x) { for (int k = 0; k < Cg; k++) th[(size_t)spec.idx(k, s, t)] = x[(size_t)k]; th[(size_t)spec.idx(Cg, s, t)] = x[(size_t)Cg]; };

  if (single) {
    for (int k = 0; k < Cg; k++) for (int b = 0; b < B; b++) P.proj.apply_trait(0, Ucol(k, b));
    Mat A((size_t)D, (size_t)D);
    Mat UU;  // sum_b U_k,b . U_l,b
    UU.assign((size_t)Cg, (size_t)Cg);
    for (int k = 0; k < Cg; k++) for (int l = 0; l <= k; l++) { double s = 0; for (int b = 0; b < B; b++) s += dot(Ucol(k, b), Ucol(l, b), N); UU((size_t)k, (size_t)l) = s; UU((size_t)l, (size_t)k) = s; }
    // exact traces of the projected components
    if (K.diagK.empty()) K.compute_diag();
    VecD tau((size_t)Cg, 0.0), pf((size_t)Cg, 0.0);
    double dof = (double)P.nobs[0] - P.proj.rank[0];
    for (int k = 0; k < Cg; k++) { for (size_t i = 0; i < N; i++) if (P.mask[0][i]) tau[(size_t)k] += K.diagK[(size_t)k][i]; }
    if (P.proj.rank[0] > 0) {
      std::vector<std::pair<int, int>> qp;
      for (int q = 0; q < P.proj.rank[0]; q++) qp.push_back({q, q});
      Mat qb;
      K.forms(P.proj.Q[0].data(), P.proj.rank[0], qp, &qb, {}, nullptr);
      for (int k = 0; k < Cg; k++) for (int q = 0; q < P.proj.rank[0]; q++) tau[(size_t)k] -= qb((size_t)k, (size_t)q);
    }
    for (int k = 0; k < Cg; k++) for (int b = 0; b < B; b++) pf[(size_t)k] += bil((size_t)k, (size_t)(zp0 + b));
    for (int k = 0; k < Cg; k++) {
      for (int l = 0; l < Cg; l++) A((size_t)k, (size_t)l) = UU((size_t)k, (size_t)l) / B;
      A((size_t)k, (size_t)Cg) = A((size_t)Cg, (size_t)k) = tau[(size_t)k];
    }
    A((size_t)Cg, (size_t)Cg) = dof;
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        VecD rhs((size_t)D), x;
        for (int k = 0; k < Cg; k++) rhs[(size_t)k] = bil((size_t)k, (size_t)ypair[(size_t)s * T + t]);
        rhs[(size_t)Cg] = dot(&P.Y[(size_t)s * N], &P.Y[(size_t)t * N], N) + P.ghost;
        solve_small(A, rhs, x);
        store(theta, s, t, x);
      }
    // ---- analytic sampling covariance ----
    if (analytic) {
      // W_{c,k,b} = Kt_c Kt_k z_b (c,k < Cg) from one more pass; index Cg stands for the identity on the projected space
      std::vector<double> Uin((size_t)Cg * B * N), Wv((size_t)Cg * Cg * B * N);
      memcpy(Uin.data(), U.data(), Uin.size() * sizeof(double));
      std::vector<int> pc((size_t)Cg * B);
      for (int q = 0; q < Cg * B; q++) pc[(size_t)q] = q;
      K.forms(Uin.data(), Cg * B, {}, nullptr, pc, Wv.data());  // Wv[(c*(Cg*B) + k*B + b)*N]
      for (size_t q = 0; q < (size_t)Cg * Cg * B; q++) P.proj.apply_trait(0, &Wv[q * N]);
      auto Wp = [&](int c, int k, int b) -> const double* {  // K_c K_k z_b with index Cg = identity
        if (c < Cg && k < Cg) return &Wv[((size_t)c * Cg * B + (size_t)k * B + b) * N];
        if (c == Cg && k < Cg) return Ucol(k, b);
        if (c < Cg && k == Cg) return Ucol(c, b);
        return &X[(size_t)b * N];
      };
      // F[k][c][l][d] = tr(K_k K_c K_l K_d) = mean_b (K_c K_k z_b) . (K_l K_d z_b)
      const int Dn = D;
      std::vector<double> F((size_t)Dn * Dn * Dn * Dn, 0.0);
      for (int k = 0; k < Dn; k++) for (int c = 0; c < Dn; c++) for (int l = 0; l < Dn; l++) for (int d2 = 0; d2 < Dn; d2++) {
        double v = 0;
        for (int b = 0; b < B; b++) v += dot(Wp(c, k, b), Wp(l, d2, b), N);
        F[(((size_t)k * Dn + c) * Dn + l) * Dn + d2] = v / B;
      }
      Mat Ainv = sym_pinv(A, 1e-12);
      auto Th = [&](int c, int a, int b2) { return theta[(size_t)spec.idx(c, a, b2)]; };
      // Cov(b_k(s,t), b_l(u,v)) = sum_{c,d} [Th_c(t,u) Th_d(v,s) + Th_c(t,v) Th_d(u,s)] F[k,c,l,d]
      std::vector<std::pair<int, int>> prs;
      for (int a = 0; a < T; a++) for (int b2 = 0; b2 <= a; b2++) prs.push_back({a, b2});
      const size_t npr = prs.size();
      for (size_t p1 = 0; p1 < npr; p1++)
        for (size_t p2 = 0; p2 <= p1; p2++) {
          int s1 = prs[p1].first, t1 = prs[p1].second, u1 = prs[p2].first, v1 = prs[p2].second;
          Mat Cb((size_t)Dn, (size_t)Dn);
          for (int k = 0; k < Dn; k++) for (int l = 0; l < Dn; l++) {
            double v = 0;
            for (int c = 0; c < Dn; c++) for (int d2 = 0; d2 < Dn; d2++)
              v += (Th(c, t1, u1) * Th(d2, v1, s1) + Th(c, t1, v1) * Th(d2, u1, s1)) * F[(((size_t)k * Dn + c) * Dn + l) * Dn + d2];
            Cb((size_t)k, (size_t)l) = v;
          }
          Mat Ct = matmul(matmul(Ainv, Cb), transpose(Ainv));
          for (int pk = 0; pk < Dn; pk++) for (int ql = 0; ql < Dn; ql++) {
            int i = spec.idx(pk, s1, t1), j = spec.idx(ql, u1, v1);
            he_cov((size_t)i, (size_t)j) = Ct((size_t)pk, (size_t)ql);
            he_cov((size_t)j, (size_t)i) = Ct((size_t)pk, (size_t)ql);
          }
        }
    }
    // ---- jackknife ----
    if (do_jk) {
      std::vector<Mat> cross((size_t)nj), selfm((size_t)nj);
      if (o.lhs_jackknife) {
        std::vector<double> UJ((size_t)Cg * B * N);
        for (int J = 0; J < nj; J++) {
          K.prod_jk(X.data(), B, J, UJ.data());
          for (int k = 0; k < Cg; k++) for (int b = 0; b < B; b++) P.proj.apply_trait(0, &UJ[((size_t)k * B + b) * N]);
          cross[(size_t)J].assign((size_t)Cg, (size_t)Cg);
          selfm[(size_t)J].assign((size_t)Cg, (size_t)Cg);
          for (int k = 0; k < Cg; k++)
            for (int l = 0; l < Cg; l++) {
              double c1 = 0, c2 = 0;
              for (int b = 0; b < B; b++) { c1 += dot(Ucol(k, b), &UJ[((size_t)l * B + b) * N], N); if (l <= k) c2 += dot(&UJ[((size_t)k * B + b) * N], &UJ[((size_t)l * B + b) * N], N); }
              cross[(size_t)J]((size_t)k, (size_t)l) = c1;
              if (l <= k) { selfm[(size_t)J]((size_t)k, (size_t)l) = c2; selfm[(size_t)J]((size_t)l, (size_t)k) = c2; }
            }
        }
      }
      for (int J = 0; J < nj; J++) {
        Mat AJ = A;
        VecD den((size_t)Cg);
        for (int k = 0; k < Cg; k++) den[(size_t)k] = g.S[(size_t)k] - Skj[(size_t)J * Cg + k];
        bool okJ = true;
        for (int k = 0; k < Cg; k++) if (!(den[(size_t)k] > 0)) okJ = false;
        if (!okJ) { theta_jk[(size_t)J] = theta; continue; }
        for (int k = 0; k < Cg; k++) {
          double pfJ = 0;
          for (int b = 0; b < B; b++) pfJ += bil_jk[((size_t)J * Cg + k) * np + (size_t)(zp0 + b)];
          double ratio = pf[(size_t)k] > 0 ? (g.S[(size_t)k] * pf[(size_t)k] - pfJ) / (den[(size_t)k] * pf[(size_t)k]) : 1.0;
          AJ((size_t)k, (size_t)Cg) = AJ((size_t)Cg, (size_t)k) = tau[(size_t)k] * ratio;
          if (o.lhs_jackknife)
            for (int l = 0; l < Cg; l++)
              AJ((size_t)k, (size_t)l) = (g.S[(size_t)k] * g.S[(size_t)l] * UU((size_t)k, (size_t)l) - g.S[(size_t)k] * cross[(size_t)J]((size_t)k, (size_t)l) -
                                          g.S[(size_t)l] * cross[(size_t)J]((size_t)l, (size_t)k) + selfm[(size_t)J]((size_t)k, (size_t)l)) /
                                         (B * den[(size_t)k] * den[(size_t)l]);
        }
        for (int s = 0; s < T; s++)
          for (int t = 0; t <= s; t++) {
            VecD rhs((size_t)D), x;
            size_t p = (size_t)ypair[(size_t)s * T + t];
            for (int k = 0; k < Cg; k++) rhs[(size_t)k] = (g.S[(size_t)k] * bil((size_t)k, p) - bil_jk[((size_t)J * Cg + k) * np + p]) / den[(size_t)k];
            rhs[(size_t)Cg] = dot(&P.Y[(size_t)s * N], &P.Y[(size_t)t * N], N) + P.ghost;
            solve_small(AJ, rhs, x);
            store(theta_jk[(size_t)J], s, t, x);
          }
      }
    }
  } else {
    // ---- per-trait masks / projections: pair-specific moment equations ----
    // cache M_s applied to U^{(t)} is too large to store for all (s,t); compute pair terms on the fly
    std::vector<double> tmpU((size_t)Cg * B * N), tmpZ((size_t)B * N);
    std::vector<Mat> Apair((size_t)T * T);
    auto half = [&](int s, int t, Mat& A) {  // probes of trait t projected by M_s
      for (int b = 0; b < B; b++) {
        memcpy(&tmpZ[(size_t)b * N], &X[(size_t)(t * B + b) * N], N * sizeof(double));
        if (s != t) P.proj.apply_trait(s, &tmpZ[(size_t)b * N]);
        for (int k = 0; k < Cg; k++) { memcpy(&tmpU[((size_t)k * B + b) * N], Ucol(k, t * B + b), N * sizeof(double)); P.proj.apply_trait(s, &tmpU[((size_t)k * B + b) * N]); }
      }
      A.assign((size_t)D, (size_t)D);
      for (int k = 0; k < Cg; k++) {
        for (int l = 0; l <= k; l++) { double v = 0; for (int b = 0; b < B; b++) v += dot(&tmpU[((size_t)k * B + b) * N], &tmpU[((size_t)l * B + b) * N], N); A((size_t)k, (size_t)l) = A((size_t)l, (size_t)k) = v / B; }
        double v = 0;
        for (int b = 0; b < B; b++) v += dot(&tmpU[((size_t)k * B + b) * N], &tmpZ[(size_t)b * N], N);
        A((size_t)k, (size_t)Cg) = A((size_t)Cg, (size_t)k) = v / B;
      }
      double v = 0;
      for (int b = 0; b < B; b++) v += dot(&tmpZ[(size_t)b * N], &tmpZ[(size_t)b * N], N);
      A((size_t)Cg, (size_t)Cg) = v / B;
    };
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        Mat A1, A2;
        half(s, t, A1);
        if (s != t) { half(t, s, A2); for (size_t q = 0; q < A1.a.size(); q++) A1.a[q] = 0.5 * (A1.a[q] + A2.a[q]); }
        Apair[(size_t)s * T + t] = A1;
        VecD rhs((size_t)D), x;
        size_t p = (size_t)ypair[(size_t)s * T + t];
        for (int k = 0; k < Cg; k++) rhs[(size_t)k] = bil((size_t)k, p);
        rhs[(size_t)Cg] = dot(&P.Y[(size_t)s * N], &P.Y[(size_t)t * N], N) + P.ghost;
        if (A1((size_t)Cg, (size_t)Cg) < 5.0) { x.assign((size_t)D, 0.0); LOG.warn("HE: traits %d and %d have (almost) no overlapping individuals; covariances set to 0", s + 1, t + 1); }
        else solve_small(A1, rhs, x);
        store(theta, s, t, x);
        for (int J = 0; J < nj; J++) {
          VecD rj((size_t)D), xj;
          bool okJ = true;
          for (int k = 0; k < Cg; k++) {
            double den = g.S[(size_t)k] - Skj[(size_t)J * Cg + k];
            if (!(den > 0)) { okJ = false; break; }
            rj[(size_t)k] = (g.S[(size_t)k] * bil((size_t)k, p) - bil_jk[((size_t)J * Cg + k) * np + p]) / den;
          }
          rj[(size_t)Cg] = rhs[(size_t)Cg];
          if (!okJ || A1((size_t)Cg, (size_t)Cg) < 5.0) xj = x; else solve_small(A1, rj, xj);
          store(theta_jk[(size_t)J], s, t, xj);
        }
      }
  }

  FitResult fr;
  fr.theta = theta;
  fr.converged = true;
  fr.cov.assign((size_t)nth, (size_t)nth);
  if (do_jk) {
    VecD mean((size_t)nth, 0.0);
    for (int J = 0; J < nj; J++) for (int i = 0; i < nth; i++) mean[(size_t)i] += theta_jk[(size_t)J][(size_t)i] / nj;
    double f = (double)(nj - 1) / nj;
    for (int i = 0; i < nth; i++) for (int j = 0; j < nth; j++) { double s = 0; for (int J = 0; J < nj; J++) s += (theta_jk[(size_t)J][(size_t)i] - mean[(size_t)i]) * (theta_jk[(size_t)J][(size_t)j] - mean[(size_t)j]); fr.cov((size_t)i, (size_t)j) = f * s; }
  }
  if (analytic) fr.cov = he_cov;
  fr.cov_ai = fr.cov;
  LOG.info("HE regression finished in %.1f s", wall_time() - t0);
  if (write_report) {
    std::string method = strprintf("Haseman-Elston regression%s", analytic ? "; analytic (normal-theory) SE" : (do_jk ? (single && o.lhs_jackknife ? "; block-jackknife SE" : "; block-jackknife SE (RHS only)") : "; no SE"));
    write_reml_report(out_prefix + ".he", P, spec, fr, {}, method);
    // PSD bending of genetic covariance matrices (multi-trait)
    if (T > 1 && o.bend && LOG.is_root) {
      std::vector<Mat> G; Mat R;
      spec.unpack(theta, G, R);
      FILE* f = fopen((out_prefix + ".he.bent.txt").c_str(), "w");
      if (f) {
        for (int c = 0; c <= Cg; c++) {
          Mat Mx = c < Cg ? G[(size_t)c] : R;
          for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Mx((size_t)s, (size_t)t) *= P.yscale[(size_t)s] * P.yscale[(size_t)t];
          int clipped = bend_psd(Mx, 1e-4);
          std::string nm = c < Cg ? "genetic component " + P.comp_names()[(size_t)c] : std::string("residual");
          fprintf(f, "# PSD-bent covariance matrix, %s (%d eigenvalue(s) clipped)\n", nm.c_str(), clipped);
          for (int s = 0; s < T; s++) { for (int t = 0; t < T; t++) fprintf(f, "%s%.6f", t ? "\t" : "", Mx((size_t)s, (size_t)t)); fprintf(f, "\n"); }
          fprintf(f, "# PSD-bent correlation matrix, %s\n", nm.c_str());
          for (int s = 0; s < T; s++) { for (int t = 0; t < T; t++) fprintf(f, "%s%.6f", t ? "\t" : "", Mx((size_t)s, (size_t)t) / std::sqrt(Mx((size_t)s, (size_t)s) * Mx((size_t)t, (size_t)t))); fprintf(f, "\n"); }
          if (clipped) LOG.info("  %s covariance matrix was not PSD: %d eigenvalue(s) bent", nm.c_str(), clipped);
        }
        fclose(f);
        LOG.info("PSD-bent covariance / correlation matrices saved to %s.he.bent.txt", out_prefix.c_str());
      }
    }
  }
  return fr;
}

// ------------------------------------------------------------------------------------------------------------
// In-sample LD score regression baseline
struct WlsFit { double a = 0, b = 0, a_se = 0, b_se = 0; std::vector<double> a_jk, b_jk; };
static WlsFit wls_jk(const VecD& x, const VecD& y, const VecD& w, int nblk, bool intercept, double fixed_a) {
  size_t M = x.size();
  nblk = (int)std::min<size_t>((size_t)nblk, M);
  std::vector<double> sw((size_t)nblk, 0), swx((size_t)nblk, 0), swy((size_t)nblk, 0), swxx((size_t)nblk, 0), swxy((size_t)nblk, 0);
  for (size_t j = 0; j < M; j++) {
    size_t b = j * (size_t)nblk / M;
    double yy = intercept ? y[j] : y[j] - fixed_a;
    sw[b] += w[j]; swx[b] += w[j] * x[j]; swy[b] += w[j] * yy; swxx[b] += w[j] * x[j] * x[j]; swxy[b] += w[j] * x[j] * yy;
  }
  auto solve = [&](double W, double X, double Y, double XX, double XY, double& a, double& b) {
    if (intercept) { double den = W * XX - X * X; b = (W * XY - X * Y) / den; a = (Y - b * X) / W; }
    else { b = XY / XX; a = fixed_a; }
  };
  double W = 0, X = 0, Y = 0, XX = 0, XY = 0;
  for (int b = 0; b < nblk; b++) { W += sw[(size_t)b]; X += swx[(size_t)b]; Y += swy[(size_t)b]; XX += swxx[(size_t)b]; XY += swxy[(size_t)b]; }
  WlsFit f;
  solve(W, X, Y, XX, XY, f.a, f.b);
  f.a_jk.resize((size_t)nblk); f.b_jk.resize((size_t)nblk);
  double ma = 0, mb = 0;
  for (int b = 0; b < nblk; b++) {
    solve(W - sw[(size_t)b], X - swx[(size_t)b], Y - swy[(size_t)b], XX - swxx[(size_t)b], XY - swxy[(size_t)b], f.a_jk[(size_t)b], f.b_jk[(size_t)b]);
    ma += f.a_jk[(size_t)b] / nblk; mb += f.b_jk[(size_t)b] / nblk;
  }
  double va = 0, vb = 0;
  for (int b = 0; b < nblk; b++) { va += (f.a_jk[(size_t)b] - ma) * (f.a_jk[(size_t)b] - ma); vb += (f.b_jk[(size_t)b] - mb) * (f.b_jk[(size_t)b] - mb); }
  f.a_se = std::sqrt(va * (nblk - 1) / nblk); f.b_se = std::sqrt(vb * (nblk - 1) / nblk);
  return f;
}

void run_ldsc(Problem& P, KOps& K, const LdscOptions& o, const std::string& out_prefix) {
  double t0 = wall_time();
  if (K.Cg == 0) fail("LD score regression requires genotype data");
  GenoData& g = *P.geno;
  const size_t N = P.N;
  const int T = P.T;
  const bool ext = !P.sumstat_z.empty();  // association statistics supplied by the user (--sumstats)
  if (ext && T != 1) fail("LD score regression on summary statistics supports one trait");
  PassOut po;
  if (!ext) {
    PassSpec sp;
    sp.n_in = T;
    sp.collect_T = true;
    sp.raw = true;  // plain marginal statistics: missing genotypes simply drop out of each variant's sum
    P.eng->run(sp, P.Y.data(), N, nullptr, N, &po);
  }
  // gather per-variant statistics (rank order = genome order)
  std::vector<VecD> z((size_t)T);
  VecD ld, nrel;  // nrel: per-variant sample size relative to the trait's N (external statistics only)
  for (size_t j = 0; j < g.M(); j++) if (g.group[j] >= 0) ld.push_back(g.ldscore[j]);
  par::gather(ld);
  double n_ext = 0;
  if (ext) {
    VecD nv;
    for (size_t j = 0; j < g.M(); j++) if (g.group[j] >= 0) { z[0].push_back(P.sumstat_z[j]); nv.push_back(P.sumstat_n[j]); }
    par::gather(z[0]);
    par::gather(nv);
    double sn = 0; size_t cn = 0;
    for (double v : nv) if (v == v) { sn += v; cn++; }
    if (cn == 0) fail("LD score regression on summary statistics needs the GWAS sample size (an N column or --sumstats-n)");
    n_ext = sn / (double)cn;
    nrel.resize(nv.size());
    for (size_t j = 0; j < nv.size(); j++) nrel[j] = nv[j] == nv[j] ? nv[j] / n_ext : 1.0;
  }
  for (int t = 0; t < T && !ext; t++) {
    double nt = (double)P.nobs[(size_t)t];
    for (size_t j = 0; j < g.M(); j++) if (g.group[j] >= 0) z[(size_t)t].push_back(po.T_all[j * (size_t)T + t] / std::sqrt(nt * std::max(1e-6, 1.0 - (double)g.miss[j])));
    par::gather(z[(size_t)t]);
  }
  if (!LOG.is_root) return;
  const size_t M = ld.size();
  if (ext) LOG.info("\nLD score regression (LD scores from the loaded genotypes as reference panel, association statistics from --sumstats, mean N = %.0f; %zu variants)", n_ext, M);
  else LOG.info("\nLD score regression (in-sample LD scores and in-sample association statistics; %zu variants)", M);
  std::string path = out_prefix + ".ldsc";
  FILE* f = fopen(path.c_str(), "w");
  if (!f) fail("cannot write %s", path.c_str());
  fprintf(f, "Trait1\tTrait2\tEstimate\tSE\tIntercept\tIntercept_SE\tParameter\n");
  VecD h2((size_t)T), ic((size_t)T);
  std::vector<std::vector<double>> h2_jk((size_t)T);
  VecD x = ld, y(M), w(M);
  if (ext) for (size_t j = 0; j < M; j++) x[j] = ld[j] * nrel[j];  // chi2_j = 1 + N_j h2 l_j / M
  for (int t = 0; t < T; t++) {
    double nt = ext ? n_ext : (double)P.nobs[(size_t)t];
    double mchi = 0, mld = 0;
    for (size_t j = 0; j < M; j++) { y[j] = z[(size_t)t][j] * z[(size_t)t][j]; mchi += y[j] / M; mld += ld[j] / M; }
    double h = std::min(1.0, std::max(0.0, (double)M * (mchi - 1.0) / (nt * mld)));
    WlsFit fit;
    for (int iter = 0; iter < 2; iter++) {
      for (size_t j = 0; j < M; j++) { double l = std::max(ld[j], 1.0), e = 1.0 + nt * h * l / (double)M; w[j] = 1.0 / (l * 2.0 * e * e); }
      fit = wls_jk(x, y, w, o.jk_blocks, o.free_intercept, 1.0);
      h = std::min(1.0, std::max(0.0, fit.b * (double)M / nt));
    }
    h2[(size_t)t] = fit.b * (double)M / nt;
    ic[(size_t)t] = fit.a;
    h2_jk[(size_t)t] = fit.b_jk;
    for (double& v : h2_jk[(size_t)t]) v *= (double)M / nt;
    double se = fit.b_se * (double)M / nt;
    fprintf(f, "%s\t%s\t%.6f\t%.6f\t%.4f\t%.4f\th2\n", P.trait_names[(size_t)t].c_str(), P.trait_names[(size_t)t].c_str(), h2[(size_t)t], se, fit.a, fit.a_se);
    LOG.info("  %-12s h2 = %.4f (SE %.4f), intercept = %.4f (SE %.4f), mean chi2 = %.3f", P.trait_names[(size_t)t].c_str(), h2[(size_t)t], se, fit.a, fit.a_se, mchi);
  }
  for (int s = 1; s < T; s++)
    for (int t = 0; t < s; t++) {
      double ns = (double)P.nobs[(size_t)s], nt = (double)P.nobs[(size_t)t], nbar = std::sqrt(ns * nt);
      double mzz = 0, mld = 0;
      for (size_t j = 0; j < M; j++) { y[j] = z[(size_t)s][j] * z[(size_t)t][j]; mzz += y[j] / M; mld += ld[j] / M; }
      double gc = (double)M * mzz / (nbar * mld), icpt = 0;
      double hs = std::min(1.0, std::max(0.0, h2[(size_t)s])), ht = std::min(1.0, std::max(0.0, h2[(size_t)t]));
      WlsFit fit;
      for (int iter = 0; iter < 2; iter++) {
        for (size_t j = 0; j < M; j++) {
          double l = std::max(ld[j], 1.0);
          double a = 1.0 + ns * hs * l / (double)M, b = 1.0 + nt * ht * l / (double)M, c = nbar * gc * l / (double)M + icpt;
          w[j] = 1.0 / (l * (a * b + c * c));
        }
        fit = wls_jk(x, y, w, o.jk_blocks, o.free_intercept, 0.0);
        gc = fit.b * (double)M / nbar; icpt = fit.a;
      }
      double se = fit.b_se * (double)M / nbar;
      fprintf(f, "%s\t%s\t%.6f\t%.6f\t%.4f\t%.4f\tgcov\n", P.trait_names[(size_t)s].c_str(), P.trait_names[(size_t)t].c_str(), gc, se, fit.a, fit.a_se);
      double rg = NAN, rg_se = NAN;
      if (h2[(size_t)s] > 0 && h2[(size_t)t] > 0) {
        rg = gc / std::sqrt(h2[(size_t)s] * h2[(size_t)t]);
        size_t nb = std::min(fit.b_jk.size(), std::min(h2_jk[(size_t)s].size(), h2_jk[(size_t)t].size()));
        VecD r(nb);
        double m = 0;
        size_t cnt = 0;
        for (size_t b = 0; b < nb; b++) { double d = h2_jk[(size_t)s][b] * h2_jk[(size_t)t][b]; r[b] = d > 0 ? fit.b_jk[b] * (double)M / nbar / std::sqrt(d) : NAN; if (r[b] == r[b]) { m += r[b]; cnt++; } }
        if (cnt > 1) { m /= cnt; double v = 0; for (size_t b = 0; b < nb; b++) if (r[b] == r[b]) v += (r[b] - m) * (r[b] - m); rg_se = std::sqrt(v * (cnt - 1) / cnt); }
      }
      fprintf(f, "%s\t%s\t%.6f\t%.6f\tNA\tNA\trg\n", P.trait_names[(size_t)s].c_str(), P.trait_names[(size_t)t].c_str(), rg, rg_se);
      LOG.info("  %s x %s: gcov = %.4f (SE %.4f), rg = %.4f (SE %.4f), intercept = %.4f", P.trait_names[(size_t)s].c_str(), P.trait_names[(size_t)t].c_str(), gc, se, rg, rg_se, fit.a);
    }
  fclose(f);
  LOG.info("LD score regression results saved to %s (%.1f s)", path.c_str(), wall_time() - t0);
}

}  // namespace streml
