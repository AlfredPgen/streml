#include "reml_eval.hpp"
#include <algorithm>
#include <omp.h>

namespace streml {

// Shared helper: calibration ("control variate") weights for B probes.
// q: B x ncv matrix of per-probe quadratic forms with exactly known expectations 'target'.
// Returns weights a (sum 1) such that sum_b a_b q_b = target (regression / GREG estimator), plus the centred,
// scaled covariates and (Q'Q)^-1 used later to residualise per-probe traces for Monte-Carlo error estimates.
void calibrate_probes(const Mat& q, const VecD& target, VecD& a, Mat& Qc, Mat& QtQinv) {
  size_t B = q.r, n = q.c;
  a.assign(B, 1.0 / (double)B);
  Qc.assign(B, n);
  QtQinv.assign(n, n);
  if (n == 0 || B < n + 2) { Qc.assign(B, 0); QtQinv.assign(0, 0); return; }
  VecD mean(n, 0.0), sc(n, 1.0), rhs(n, 0.0);
  for (size_t k = 0; k < n; k++) {
    for (size_t b = 0; b < B; b++) mean[k] += q(b, k) / (double)B;
    sc[k] = std::fabs(target[k]) > 0 ? std::fabs(target[k]) : 1.0;
    for (size_t b = 0; b < B; b++) Qc(b, k) = (q(b, k) - mean[k]) / sc[k];
    rhs[k] = (target[k] - mean[k]) / sc[k];
  }
  Mat QtQ(n, n);
  for (size_t k = 0; k < n; k++) for (size_t l = 0; l < n; l++) { double s = 0; for (size_t b = 0; b < B; b++) s += Qc(b, k) * Qc(b, l); QtQ(k, l) = s; }
  double trc = 0;
  for (size_t k = 0; k < n; k++) trc += QtQ(k, k);
  for (size_t k = 0; k < n; k++) QtQ(k, k) += 1e-10 * trc / (double)n + 1e-300;
  QtQinv = QtQ;
  if (!sym_inverse(QtQinv)) { Qc.assign(B, 0); QtQinv.assign(0, 0); return; }
  VecD coef(n, 0.0);
  for (size_t k = 0; k < n; k++) for (size_t l = 0; l < n; l++) coef[k] += QtQinv(k, l) * rhs[l];
  VecD adj(B, 0.0);
  double mn = 0;
  for (size_t b = 0; b < B; b++) { for (size_t k = 0; k < n; k++) adj[b] += Qc(b, k) * coef[k]; mn = std::min(mn, adj[b]); }
  // keep all weights positive (shrinks the adjustment in the rare case of extreme probes)
  double shrink = 1.0;
  if (mn < -0.9 / (double)B) shrink = (0.9 / (double)B) / (-mn);
  for (size_t b = 0; b < B; b++) a[b] = 1.0 / (double)B + shrink * adj[b];
}
// residual covariance of the weighted mean of per-probe vectors t (B x n) after regressing on the CV covariates
Mat mc_cov_of_mean(const Mat& t, const Mat& Qc, const Mat& QtQinv) {
  size_t B = t.r, n = t.c, ncv = Qc.c;
  Mat cov(n, n);
  if (B < ncv + 3) return cov;
  Mat e(B, n);
  for (size_t k = 0; k < n; k++) {
    double m = 0;
    for (size_t b = 0; b < B; b++) m += t(b, k) / (double)B;
    VecD qt(ncv, 0.0), beta(ncv, 0.0);
    for (size_t c = 0; c < ncv; c++) for (size_t b = 0; b < B; b++) qt[c] += Qc(b, c) * (t(b, k) - m);
    for (size_t c = 0; c < ncv; c++) for (size_t d = 0; d < ncv; d++) beta[c] += QtQinv(c, d) * qt[d];
    for (size_t b = 0; b < B; b++) { double f = m; for (size_t c = 0; c < ncv; c++) f += Qc(b, c) * beta[c]; e(b, k) = t(b, k) - f; }
  }
  double denom = (double)B * (double)(B - 1 - ncv);
  for (size_t k = 0; k < n; k++) for (size_t l = 0; l < n; l++) { double s = 0; for (size_t b = 0; b < B; b++) s += e(b, k) * e(b, l); cov(k, l) = s / denom; }
  return cov;
}

PcgEvaluator::PcgEvaluator(Problem& P_, KOps& K_, const PcgOptions& o_) : P(P_), K(K_), o(o_) {
  N = P.N; T = P.T; C = K.C; NT = N * (size_t)T; B = o.n_probes;
  if (B < 3) fail("at least 3 probes are required");
  tol_cur = o.cg_tol;
  setup();
}

// Probe design.
//  Hutchinson mode: B base Rademacher vectors z_b. For every trait t the stacked probe u_{b,t} = e_t (x) M_t z_b has a
//  single non-zero trait block, so that every block trace tr(P_[s,t] K_c) is estimated by the low-variance
//  "same vector on both sides" form  (P u_{b,t})_s' K_c (M_t z_b).  (Independent vectors per trait block would add the
//  full diagonal of P K to the Monte-Carlo variance of the cross-trait terms.)  nP = B*T stacked solves.
//  Hutch++ mode: B stacked probes with independent Rademacher blocks (sketching needs full-support vectors).
void PcgEvaluator::setup() {
  if (K.diagK.empty()) K.compute_diag();
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
  nZ = (P.common_mask && P.common_proj) ? 1 : T;
  if (o.hutchpp) {
    nP = B;
    Zp.assign((size_t)nP * NT, 0.0);
    for (int b = 0; b < B; b++) {
      for (int t = 0; t < T; t++) fill_rademacher(&Zp[(size_t)b * NT + (size_t)t * N], N, o.seed, 1000 + (uint64_t)b * T + t);
      P.proj.apply(&Zp[(size_t)b * NT]);
    }
    cv_weights.assign((size_t)B, 1.0 / B);
    cvQ.assign((size_t)B, 0);
    cvQtQinv.assign(0, 0);
    return;
  }
  nP = B * T;
  Zp.assign((size_t)nP * NT, 0.0);
  Zc.assign((size_t)B * nZ * N, 0.0);
  for (int b = 0; b < B; b++) {
    std::vector<double> z0(N);
    fill_rademacher(z0.data(), N, o.seed, 1000 + (uint64_t)b);
    for (int t = 0; t < T; t++) {
      double* dst = &Zp[(size_t)(b * T + t) * NT + (size_t)t * N];
      memcpy(dst, z0.data(), N * sizeof(double));
      P.proj.apply_trait(t, dst);
      if (t < nZ) memcpy(&Zc[(size_t)(b * nZ + t) * N], dst, N * sizeof(double));
    }
  }
  cv_weights.assign((size_t)B, 1.0 / B);
  cvQ.assign((size_t)B, 0);
  cvQtQinv.assign(0, 0);
  if (!o.control_variate || B < 4) return;
  // per-probe quadratic forms  z_bt' K_c z_bt  and  z_bt' D z_bt  with exactly known expectations
  std::vector<std::pair<int, int>> pairs;
  for (int c = 0; c < B * nZ; c++) pairs.push_back({c, c});
  Mat bil;
  K.forms(Zc.data(), B * nZ, pairs, &bil, {}, nullptr);
  Mat targ((size_t)C + 1, (size_t)nZ);
  for (int t = 0; t < nZ; t++) {
    const std::vector<uint8_t>& mk = P.mask[(size_t)t];
    for (int c = 0; c < C; c++) { double v = 0; for (size_t i = 0; i < N; i++) if (mk[i]) v += K.diagK[(size_t)c][i]; targ((size_t)c, (size_t)t) = v; }
    double v = 0;
    for (size_t i = 0; i < N; i++) if (mk[i]) v += rd ? rd[i] : 1.0;
    targ((size_t)C, (size_t)t) = v;
    int r = P.proj.rank[(size_t)t];
    if (r > 0) {
      std::vector<std::pair<int, int>> qp;
      for (int k = 0; k < r; k++) qp.push_back({k, k});
      Mat qb;
      K.forms(P.proj.Q[(size_t)t].data(), r, qp, &qb, {}, nullptr);
      for (int c = 0; c < C; c++) for (int k = 0; k < r; k++) targ((size_t)c, (size_t)t) -= qb((size_t)c, (size_t)k);
      for (int k = 0; k < r; k++) { const double* q = &P.proj.Q[(size_t)t][(size_t)k * N]; double w = 0; for (size_t i = 0; i < N; i++) w += (rd ? rd[i] : 1.0) * q[i] * q[i]; targ((size_t)C, (size_t)t) -= w; }
    }
  }
  int level = -1;
  if (B >= 3 * (C + 1) * nZ) level = 0;
  else if (B >= 3 * (C + 1)) level = 1;
  else if (B >= 4) level = 2;
  if (level < 0) return;
  size_t ncv = level == 0 ? (size_t)(C + 1) * nZ : (level == 1 ? (size_t)C + 1 : 1);
  Mat q((size_t)B, ncv);
  VecD target(ncv, 0.0);
  for (int c = 0; c <= C; c++)
    for (int t = 0; t < nZ; t++) {
      size_t k = level == 0 ? (size_t)c * nZ + t : (level == 1 ? (size_t)c : 0);
      target[k] += targ((size_t)c, (size_t)t);
      for (int b = 0; b < B; b++) {
        double v;
        if (c < C) v = bil((size_t)c, (size_t)(b * nZ + t));
        else { const double* z = &Zc[(size_t)(b * nZ + t) * N]; v = 0; for (size_t i = 0; i < N; i++) v += (rd ? rd[i] : 1.0) * z[i] * z[i]; }
        q((size_t)b, k) += v;
      }
    }
  calibrate_probes(q, target, cv_weights, cvQ, cvQtQinv);
  if (o.verbose) {
    double mn = 1e300, mx = -1e300;
    for (double a : cv_weights) { mn = std::min(mn, a * B); mx = std::max(mx, a * B); }
    LOG.info("  control variates: %zu exact trace constraints, probe weights x B in [%.3f, %.3f]", ncv, mn, mx);
  }
}

void PcgEvaluator::build_precond(const std::vector<Mat>& G, const Mat& R) {
  jinv.resize(N * (size_t)T * T);
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
#pragma omp parallel
  {
    Mat Bm((size_t)T, (size_t)T);
#pragma omp for schedule(static)
    for (size_t i = 0; i < N; i++) {
      double* out = &jinv[i * (size_t)T * T];
      if (T == 1) {
        double v = R(0, 0) * (rd ? rd[i] : 1.0);
        for (int c = 0; c < C; c++) v += G[(size_t)c](0, 0) * K.diagK[(size_t)c][i];
        out[0] = (P.mask[0][i] && v > 0) ? 1.0 / v : 0.0;
        continue;
      }
      for (int s = 0; s < T; s++)
        for (int t = 0; t < T; t++) {
          double v = R((size_t)s, (size_t)t) * (rd ? rd[i] : 1.0);
          for (int c = 0; c < C; c++) v += G[(size_t)c]((size_t)s, (size_t)t) * K.diagK[(size_t)c][i];
          bool obs = P.mask[(size_t)s][i] && P.mask[(size_t)t][i];
          Bm((size_t)s, (size_t)t) = obs ? v : (s == t ? 1.0 : 0.0);
        }
      Mat Bi = Bm;
      if (!sym_inverse(Bi)) { Bi.assign((size_t)T, (size_t)T); for (int s = 0; s < T; s++) Bi((size_t)s, (size_t)s) = Bm((size_t)s, (size_t)s) > 0 ? 1.0 / Bm((size_t)s, (size_t)s) : 1.0; }
      for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) out[s * T + t] = (P.mask[(size_t)s][i] && P.mask[(size_t)t][i]) ? Bi((size_t)s, (size_t)t) : 0.0;
    }
  }
}
void PcgEvaluator::apply_precond(const double* r, double* z) const {
  if (T == 1) {
#pragma omp parallel for schedule(static) if (N > 50000)
    for (size_t i = 0; i < N; i++) z[i] = jinv[i] * r[i];
  } else {
#pragma omp parallel for schedule(static) if (N > 2048)
    for (size_t i = 0; i < N; i++) {
      const double* ji = &jinv[i * (size_t)T * T];
      for (int s = 0; s < T; s++) { double v = 0; for (int t = 0; t < T; t++) v += ji[s * T + t] * r[(size_t)t * N + i]; z[(size_t)s * N + i] = v; }
    }
  }
  P.proj.apply(z);
}
void PcgEvaluator::applyA(const std::vector<Mat>& G, const Mat& R, const double* X, double* Y, int nrhs) {
  K.applyV(G, R, X, Y, nrhs);
#pragma omp parallel for schedule(dynamic, 1) if (nrhs >= omp_get_max_threads())
  for (int r = 0; r < nrhs; r++) P.proj.apply(Y + (size_t)r * NT);
}

int PcgEvaluator::pcg(const std::vector<Mat>& G, const Mat& R, const double* Bm, double* X, int nrhs, bool warm, bool& ok) {
  if (nrhs == 0) return 0;
  std::vector<double> Rr((size_t)nrhs * NT), Zr((size_t)nrhs * NT), Pd((size_t)nrhs * NT), Pact, APact;
  VecD bn((size_t)nrhs), rz((size_t)nrhs);
  std::vector<int> act;
  if (warm) {
    applyA(G, R, X, Rr.data(), nrhs);
#pragma omp parallel for schedule(static)
    for (size_t k = 0; k < (size_t)nrhs * NT; k++) Rr[k] = Bm[k] - Rr[k];
  } else {
    memset(X, 0, (size_t)nrhs * NT * sizeof(double));
    memcpy(Rr.data(), Bm, (size_t)nrhs * NT * sizeof(double));
  }
  for (int r = 0; r < nrhs; r++) {
    const double* b = Bm + (size_t)r * NT;
    double* rr = &Rr[(size_t)r * NT];
    bn[(size_t)r] = std::sqrt(dot(b, b, NT));
    if (bn[(size_t)r] == 0) { memset(X + (size_t)r * NT, 0, NT * sizeof(double)); continue; }
    double rn = std::sqrt(dot(rr, rr, NT));
    if (rn <= tol_cur * bn[(size_t)r]) continue;
    apply_precond(rr, &Zr[(size_t)r * NT]);
    memcpy(&Pd[(size_t)r * NT], &Zr[(size_t)r * NT], NT * sizeof(double));
    rz[(size_t)r] = dot(rr, &Zr[(size_t)r * NT], NT);
    act.push_back(r);
  }
  int it = 0;
  while (!act.empty() && it < o.cg_maxit) {
    int na = (int)act.size();
    Pact.resize((size_t)na * NT);
    APact.resize((size_t)na * NT);
    for (int k = 0; k < na; k++) memcpy(&Pact[(size_t)k * NT], &Pd[(size_t)act[(size_t)k] * NT], NT * sizeof(double));
    applyA(G, R, Pact.data(), APact.data(), na);
    total_cg_cols += (uint64_t)na * T;
    // vector updates: one right-hand side per thread when there are enough of them, otherwise threaded inside
    std::vector<uint8_t> keep((size_t)na, 0);
    int bad = 0;
    const bool outer = na >= omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) if (outer)
    for (int k = 0; k < na; k++) {
      int r = act[(size_t)k];
      double* p = &Pd[(size_t)r * NT];
      double* ap = &APact[(size_t)k * NT];
      double* rr = &Rr[(size_t)r * NT];
      double* x = X + (size_t)r * NT;
      double pap = dot(p, ap, NT);
      if (!(pap > 0) || !std::isfinite(pap)) {
#pragma omp atomic write
        bad = 1;
        continue;
      }
      double alpha = rz[(size_t)r] / pap;
      axpy(alpha, p, x, NT);
      axpy(-alpha, ap, rr, NT);
      double rn = std::sqrt(dot(rr, rr, NT));
      if (rn <= tol_cur * bn[(size_t)r]) continue;
      double* z = &Zr[(size_t)r * NT];
      apply_precond(rr, z);
      double rzn = dot(rr, z, NT), beta = rzn / rz[(size_t)r];
      rz[(size_t)r] = rzn;
#pragma omp parallel for schedule(static) if (NT > 50000)
      for (size_t i = 0; i < NT; i++) p[i] = z[i] + beta * p[i];
      keep[(size_t)k] = 1;
    }
    if (bad) { ok = false; return it; }
    std::vector<int> next;
    for (int k = 0; k < na; k++) if (keep[(size_t)k]) next.push_back(act[(size_t)k]);
    act.swap(next);
    it++;
  }
  total_cg_iters += (uint64_t)it;
  if (!act.empty()) LOG.warn("PCG: %zu of %d systems did not reach tolerance %.1e in %d iterations", act.size(), nrhs, tol_cur, o.cg_maxit);
  return it;
}

void PcgEvaluator::dv_forms(const ModelSpec& spec, const double* X, int ncol, const std::vector<std::pair<int, int>>& sv, Mat& vals,
                            const std::vector<int>& prod_cols, double* prod, const std::vector<std::pair<int, int>>* extra, Mat* extra_bil) {
  std::vector<std::pair<int, int>> pairs;
  pairs.reserve(sv.size() * (size_t)T * T + (extra ? extra->size() : 0));
  for (const auto& uv : sv) for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) pairs.push_back({uv.first + s, uv.second + t});
  const size_t n_main = pairs.size();
  if (extra) pairs.insert(pairs.end(), extra->begin(), extra->end());
  Mat bil;
  K.forms(X, ncol, pairs, &bil, prod_cols, prod);
  if (extra && extra_bil) {
    extra_bil->assign((size_t)C, extra->size());
    for (int c = 0; c < C; c++) for (size_t e = 0; e < extra->size(); e++) (*extra_bil)((size_t)c, e) = bil((size_t)c, n_main + e);
  }
  vals.assign(sv.size(), (size_t)spec.n_theta());
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
  for (size_t k = 0; k < sv.size(); k++) {
    for (int c = 0; c < C; c++)
      for (int s = 0; s < T; s++)
        for (int t = 0; t <= s; t++) {
          double v = bil((size_t)c, k * T * T + (size_t)s * T + t);
          if (s != t) v += bil((size_t)c, k * T * T + (size_t)t * T + s);
          vals(k, (size_t)spec.idx(c, s, t)) = v;
        }
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        const double* us = X + (size_t)(sv[k].first + s) * N;
        const double* ut = X + (size_t)(sv[k].first + t) * N;
        const double* vs = X + (size_t)(sv[k].second + s) * N;
        const double* vt = X + (size_t)(sv[k].second + t) * N;
        double v = 0;
#pragma omp parallel for reduction(+ : v) schedule(static) if (N > 50000)
        for (size_t i = 0; i < N; i++) {
          double w = rd ? rd[i] : 1.0;
          v += w * us[i] * vt[i];
          if (s != t) v += w * ut[i] * vs[i];
        }
        vals(k, (size_t)spec.idx(C, s, t)) = v;
      }
  }
}

static VecD g_last_tr, g_last_tr_se;

void PcgEvaluator::eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) {
  std::vector<Mat> G; Mat R;
  spec.unpack(theta, G, R);
  build_precond(G, R);
  const int nth = spec.n_theta();
  const size_t nf = J.c;
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
  bool ok = true;
  int iters = 0;
  const int ns = o.hutchpp ? std::max(1, B / 3) : 0;
  const int ng = o.hutchpp ? B - 2 * ns : B;

  // ---------------- stage A: P y and probe solves ----------------
  const int nA = 1 + (o.hutchpp ? ns : nP);
  std::vector<double> rhsA((size_t)nA * NT), XA((size_t)nA * NT, 0.0);
  memcpy(rhsA.data(), P.Y.data(), NT * sizeof(double));
  if (!o.hutchpp) memcpy(&rhsA[NT], Zp.data(), (size_t)nP * NT * sizeof(double));
  else {
    Mat R0((size_t)T, (size_t)T);
    K.applyV(G, R0, Zp.data(), &rhsA[NT], ns);
    for (int j = 0; j < ns; j++) P.proj.apply(&rhsA[(size_t)(1 + j) * NT]);
  }
  bool warmA = o.warm_start && warm_y.size() == NT && (o.hutchpp ? warm_s.size() == (size_t)ns * NT : warm_z.size() == (size_t)nP * NT);
  if (warmA) {
    memcpy(XA.data(), warm_y.data(), NT * sizeof(double));
    memcpy(&XA[NT], o.hutchpp ? warm_s.data() : warm_z.data(), (size_t)(nA - 1) * NT * sizeof(double));
  }
  iters += pcg(G, R, rhsA.data(), XA.data(), nA, warmA, ok);
  if (!ok) { out.ok = false; out.note = "CG breakdown: V is not positive definite at the current parameters"; return; }
  if (o.warm_start) {
    warm_y.assign(XA.begin(), XA.begin() + (long)NT);
    if (o.hutchpp) warm_s.assign(XA.begin() + (long)NT, XA.end());
    else warm_z.assign(XA.begin() + (long)NT, XA.end());
  }
  out.yPy = dot(P.Y.data(), XA.data(), NT);

  // ---------------- forms: quadratic forms of Py, traces (Hutchinson), products K_c Py ----------------
  std::vector<double> KW((size_t)std::max(C, 1) * T * N);
  std::vector<int> prodc((size_t)T);
  for (int t = 0; t < T; t++) prodc[(size_t)t] = t;
  Mat vals, xbil;  // xbil(c, (r*T + s)) = (P u_r)_s' K_c z_r   for stacked probe r = (b,t)
  std::vector<double> blk;
  int zoff = 0;
  if (!o.hutchpp) {
    // block = [ P y (T) | P u_r for all r (nP*T) | compact probe vectors (B*nZ) ]
    int ncol = T * (1 + nP) + B * nZ;
    zoff = T * (1 + nP);
    blk.resize((size_t)ncol * N);
    memcpy(blk.data(), XA.data(), (size_t)(1 + nP) * NT * sizeof(double));
    memcpy(&blk[(size_t)zoff * N], Zc.data(), (size_t)B * nZ * N * sizeof(double));
    std::vector<std::pair<int, int>> sv, extra;
    sv.push_back({0, 0});
    for (int r = 0; r < nP; r++) {
      int b = r / T, t = r % T, zc = zoff + b * nZ + (nZ == 1 ? 0 : t);
      for (int sidx = 0; sidx < T; sidx++) extra.push_back({T * (1 + r) + sidx, zc});
    }
    dv_forms(spec, blk.data(), ncol, sv, vals, prodc, KW.data(), &extra, &xbil);
  } else {
    std::vector<std::pair<int, int>> sv;
    sv.push_back({0, 0});
    dv_forms(spec, XA.data(), T, sv, vals, prodc, KW.data());
  }
  VecD quad((size_t)nth);
  for (int i = 0; i < nth; i++) quad[(size_t)i] = vals(0, (size_t)i);

  // ---------------- AI right-hand sides ----------------
  std::vector<double> Dm(nf * NT, 0.0);
  const double* Wv = XA.data();
  for (int c = 0; c <= C; c++)
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        int i = spec.idx(c, s, t);
        for (size_t p = 0; p < nf; p++) {
          double jv = J((size_t)i, p);
          if (jv == 0) continue;
          double* ds = &Dm[p * NT + (size_t)s * N];
          double* dt = &Dm[p * NT + (size_t)t * N];
          if (c < C) {
            axpy(jv, &KW[((size_t)c * T + t) * N], ds, N);
            if (s != t) axpy(jv, &KW[((size_t)c * T + s) * N], dt, N);
          } else {
            const double* wt = Wv + (size_t)t * N;
            const double* ws = Wv + (size_t)s * N;
            for (size_t k = 0; k < N; k++) ds[k] += jv * (rd ? rd[k] : 1.0) * wt[k];
            if (s != t) for (size_t k = 0; k < N; k++) dt[k] += jv * (rd ? rd[k] : 1.0) * ws[k];
          }
        }
      }
  for (size_t p = 0; p < nf; p++) P.proj.apply(&Dm[p * NT]);

  // ---------------- stage B: AI solves (+ Hutch++ second stage) ----------------
  const int nB = (int)nf + (o.hutchpp ? ns + ng : 0);
  std::vector<double> rhsB((size_t)nB * NT), XB((size_t)nB * NT, 0.0);
  memcpy(rhsB.data(), Dm.data(), nf * NT * sizeof(double));
  if (o.hutchpp) {
    double* Q = &rhsB[nf * NT];
    memcpy(Q, &XA[NT], (size_t)ns * NT * sizeof(double));
    tall_orthonormalize(Q, NT, NT, ns);
    double* Gp = &rhsB[(nf + (size_t)ns) * NT];
    for (int k = 0; k < ng; k++) {
      double* g = Gp + (size_t)k * NT;
      memcpy(g, &Zp[(size_t)(ns + k) * NT], NT * sizeof(double));
      for (int j = 0; j < ns; j++) { double c = dot(Q + (size_t)j * NT, g, NT); axpy(-c, Q + (size_t)j * NT, g, NT); }
    }
  }
  bool warmB = o.warm_start && warm_ai_n == nB && warm_ai.size() == (size_t)nB * NT;
  if (warmB) memcpy(XB.data(), warm_ai.data(), (size_t)nB * NT * sizeof(double));
  iters += pcg(G, R, rhsB.data(), XB.data(), nB, warmB, ok);
  if (!ok) { out.ok = false; out.note = "CG breakdown in AI solves"; return; }
  if (o.warm_start) { warm_ai = XB; warm_ai_n = nB; }
  out.AI.assign(nf, nf);
  for (size_t p = 0; p < nf; p++)
    for (size_t q = 0; q <= p; q++) {
      double v = 0.25 * (dot(&Dm[p * NT], &XB[q * NT], NT) + dot(&Dm[q * NT], &XB[p * NT], NT));
      out.AI(p, q) = v; out.AI(q, p) = v;
    }

  // ---------------- traces ----------------
  VecD tr((size_t)nth, 0.0);
  Mat perprobe;  // rows = probes, cols = theta
  if (!o.hutchpp) {
    perprobe.assign((size_t)B, (size_t)nth);
    // F(c, b, t, s) = (P u_{b,t})_s' K_c z_{b,t}  estimates tr(P_[s,t] K_c);  residual component uses D instead of K_c
    auto F = [&](int c, int b, int t, int sidx) -> double {
      int r = b * T + t;
      if (c < C) return xbil((size_t)c, (size_t)(r * T + sidx));
      const double* x = &blk[(size_t)(T * (1 + r) + sidx) * N];
      const double* z = &blk[(size_t)(zoff + b * nZ + (nZ == 1 ? 0 : t)) * N];
      double v = 0;
      if (rd) for (size_t i = 0; i < N; i++) v += rd[i] * x[i] * z[i];
      else v = dot(x, z, N);
      return v;
    };
    for (int c = 0; c <= C; c++)
      for (int sidx = 0; sidx < T; sidx++)
        for (int t = 0; t <= sidx; t++) {
          int i = spec.idx(c, sidx, t);
          for (int b = 0; b < B; b++) {
            double v = sidx == t ? F(c, b, t, t) : F(c, b, t, sidx) + F(c, b, sidx, t);
            perprobe((size_t)b, (size_t)i) = v;
            tr[(size_t)i] += cv_weights[(size_t)b] * v;
          }
        }
  } else {
    int ncol = 2 * (ns + ng) * T;
    std::vector<double> blk((size_t)ncol * N);
    memcpy(blk.data(), &XB[nf * NT], (size_t)ns * NT * sizeof(double));                             // P Q
    memcpy(&blk[(size_t)ns * NT], &rhsB[nf * NT], (size_t)ns * NT * sizeof(double));                // Q
    memcpy(&blk[(size_t)2 * ns * NT], &XB[(nf + (size_t)ns) * NT], (size_t)ng * NT * sizeof(double));         // P g'
    memcpy(&blk[(size_t)(2 * ns + ng) * NT], &rhsB[(nf + (size_t)ns) * NT], (size_t)ng * NT * sizeof(double));  // g'
    std::vector<std::pair<int, int>> sv;
    for (int j = 0; j < ns; j++) sv.push_back({j * T, ns * T + j * T});
    for (int k = 0; k < ng; k++) sv.push_back({2 * ns * T + k * T, (2 * ns + ng) * T + k * T});
    Mat v2;
    dv_forms(spec, blk.data(), ncol, sv, v2, {}, nullptr);
    perprobe.assign((size_t)ng, (size_t)nth);
    for (int i = 0; i < nth; i++) {
      double s = 0;
      for (int j = 0; j < ns; j++) s += v2((size_t)j, (size_t)i);
      for (int k = 0; k < ng; k++) { s += v2((size_t)(ns + k), (size_t)i) / ng; perprobe((size_t)k, (size_t)i) = v2((size_t)(ns + k), (size_t)i); }
      tr[(size_t)i] = s;
    }
  }
  out.score.assign(nf, 0.0);
  for (size_t p = 0; p < nf; p++) for (int i = 0; i < nth; i++) out.score[p] += J((size_t)i, p) * (-0.5) * (tr[(size_t)i] - quad[(size_t)i]);
  // Monte-Carlo covariance of the score (phi space)
  {
    Mat tp(perprobe.r, nf);
    for (size_t b = 0; b < perprobe.r; b++) for (size_t p = 0; p < nf; p++) { double s = 0; for (int i = 0; i < nth; i++) s += J((size_t)i, p) * perprobe(b, (size_t)i); tp(b, p) = s; }
    Mat emptyQ(perprobe.r, 0), emptyI(0, 0);
    Mat cv = (!o.hutchpp && cvQ.c > 0) ? mc_cov_of_mean(tp, cvQ, cvQtQinv) : mc_cov_of_mean(tp, emptyQ, emptyI);
    out.mc_cov.assign(nf, nf);
    for (size_t p = 0; p < nf; p++) for (size_t q = 0; q < nf; q++) out.mc_cov(p, q) = 0.25 * cv(p, q);
    // theta-space trace SEs for diagnostics
    g_last_tr = tr;
    Mat cvt = (!o.hutchpp && cvQ.c > 0) ? mc_cov_of_mean(perprobe, cvQ, cvQtQinv) : mc_cov_of_mean(perprobe, emptyQ, emptyI);
    g_last_tr_se.assign((size_t)nth, 0.0);
    for (int i = 0; i < nth; i++) g_last_tr_se[(size_t)i] = std::sqrt(std::max(0.0, cvt((size_t)i, (size_t)i)));
  }
  out.cg_iters = iters;
  add_ghost_terms(P, spec, theta, J, out);
}

void PcgEvaluator::trace_estimates(const ModelSpec& spec, const VecD& theta, VecD& tr, VecD* tr_se) {
  ModelSpec free_spec;
  free_spec.init(spec.T, spec.C);
  Mat J = free_spec.jacobian(theta);
  EvalOut eo;
  eval(free_spec, theta, J, eo);
  if (!eo.ok) fail("trace_estimates: %s", eo.note.c_str());
  tr = g_last_tr;
  if (tr_se) *tr_se = g_last_tr_se;
}

double PcgEvaluator::logl(const ModelSpec& spec, const VecD& theta) {
  std::vector<Mat> G; Mat R;
  spec.unpack(theta, G, R);
  build_precond(G, R);
  bool ok = true;
  std::vector<double> x(NT, 0.0);
  bool warm = o.warm_start && warm_y.size() == NT;
  if (warm) x = warm_y;
  pcg(G, R, P.Y.data(), x.data(), 1, warm, ok);
  if (!ok) return NAN;
  double yPy = dot(P.Y.data(), x.data(), NT);
  // stochastic Lanczos quadrature for log det of M V M on range(M); starting vectors are the stacked probes
  int m = o.lanczos_steps;
  const int nL = nP;
  std::vector<double> Vp((size_t)nL * NT, 0.0), Vc = Zp, Wk((size_t)nL * NT);
  VecD n2((size_t)nL);
  std::vector<VecD> al((size_t)nL), be((size_t)nL);
  std::vector<uint8_t> done((size_t)nL, 0);
  for (int b = 0; b < nL; b++) {
    double* v = &Vc[(size_t)b * NT];
    n2[(size_t)b] = dot(v, v, NT);
    double inv = n2[(size_t)b] > 0 ? 1.0 / std::sqrt(n2[(size_t)b]) : 0.0;
    if (inv == 0.0) done[(size_t)b] = 1;
    for (size_t i = 0; i < NT; i++) v[i] *= inv;
  }
  for (int j = 0; j < m; j++) {
    applyA(G, R, Vc.data(), Wk.data(), nL);
    bool any = false;
    for (int b = 0; b < nL; b++) {
      if (done[(size_t)b]) continue;
      double* w = &Wk[(size_t)b * NT];
      double* vc = &Vc[(size_t)b * NT];
      double* vp = &Vp[(size_t)b * NT];
      if (j > 0) axpy(-be[(size_t)b].back(), vp, w, NT);
      double a = dot(vc, w, NT);
      axpy(-a, vc, w, NT);
      // Re-project: the projected operator has an isolated zero eigenvalue on the fixed-effect directions and the
      // three-term recurrence would otherwise amplify rounding noise along them exponentially.
      P.proj.apply(w);
      al[(size_t)b].push_back(a);
      double bt = std::sqrt(dot(w, w, NT));
      if (j + 1 == m || bt < 1e-9 * std::fabs(a)) { done[(size_t)b] = 1; continue; }
      be[(size_t)b].push_back(bt);
      memcpy(vp, vc, NT * sizeof(double));
      double inv = 1.0 / bt;
#pragma omp parallel for schedule(static) if (NT > 50000)
      for (size_t i = 0; i < NT; i++) vc[i] = w[i] * inv;
      any = true;
    }
    if (!any) break;
  }
  double logdet = 0;
  for (int b = 0; b < nL; b++) {
    if (al[(size_t)b].empty()) continue;
    VecD ev, fc;
    tridiag_eigen(al[(size_t)b], be[(size_t)b], ev, fc);
    double q = 0;
    for (size_t k = 0; k < ev.size(); k++) { if (!(ev[k] > 0)) return NAN; q += fc[k] * fc[k] * std::log(ev[k]); }
    // Hutchinson mode: probe r = (base b, trait t) carries the calibrated weight of its base probe
    double wgt = o.hutchpp ? 1.0 / B : cv_weights[(size_t)(b / T)];
    logdet += wgt * n2[(size_t)b] * q;
  }
  return -0.5 * (logdet + yPy + ghost_ypy(P, spec, theta)) + logl_constant(P);
}

}  // namespace streml
