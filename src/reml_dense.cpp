#include "reml_eval.hpp"
#include <algorithm>

namespace streml {

double logl_constant(const Problem& P) {
  double c = 0;
  for (int t = 0; t < P.T; t++) {
    c -= 0.5 * P.proj.logdet_xtx[(size_t)t];
    c -= (double)(P.nobs[(size_t)t] - (size_t)P.proj.rank[(size_t)t]) * std::log(P.yscale[(size_t)t]);
  }
  return c;
}

DenseEvaluator::DenseEvaluator(Problem& P_, KOps& K_) : P(P_), K(K_) {
  N = P.N; T = P.T; C = K.C;
  if (N > 30000) fail("exact dense REML is limited to N <= 30000 (N = %zu); use --engine krylov or pcg", N);
  // dense component matrices via products with identity blocks
  Kc.assign((size_t)C, Mat(N, N));
  const int CH = 64;
  std::vector<double> E((size_t)CH * N), Pr((size_t)C * CH * N);
  for (size_t i0 = 0; i0 < N; i0 += CH) {
    int m = (int)std::min<size_t>(CH, N - i0);
    std::fill(E.begin(), E.end(), 0.0);
    for (int q = 0; q < m; q++) E[(size_t)q * N + i0 + q] = 1.0;
    std::vector<int> cols((size_t)m);
    for (int q = 0; q < m; q++) cols[(size_t)q] = q;
    K.forms(E.data(), m, {}, nullptr, cols, Pr.data());
    for (int c = 0; c < C; c++)
      for (int q = 0; q < m; q++) {
        const double* src = &Pr[((size_t)c * m + q) * N];
        for (size_t i = 0; i < N; i++) Kc[(size_t)c](i, i0 + q) = src[i];
      }
  }
  for (int c = 0; c < C; c++) for (size_t i = 0; i < N; i++) for (size_t j = 0; j < i; j++) { double s = 0.5 * (Kc[(size_t)c](i, j) + Kc[(size_t)c](j, i)); Kc[(size_t)c](i, j) = s; Kc[(size_t)c](j, i) = s; }
  pos.assign((size_t)T * N, -1);
  for (int t = 0; t < T; t++) for (size_t i = 0; i < N; i++) if (P.mask[(size_t)t][i]) { pos[(size_t)t * N + i] = (long)row_t.size(); row_t.push_back((size_t)t); row_i.push_back(i); }
  ntot = row_t.size();
  size_t p = 0;
  for (int t = 0; t < T; t++) p += (size_t)P.proj.rank[(size_t)t];
  Xq.assign(ntot, p);
  size_t col = 0;
  for (int t = 0; t < T; t++)
    for (int k = 0; k < P.proj.rank[(size_t)t]; k++, col++)
      for (size_t i = 0; i < N; i++) if (P.mask[(size_t)t][i]) Xq((size_t)pos[(size_t)t * N + i], col) = P.proj.Q[(size_t)t][(size_t)k * N + i];
  yv.resize(ntot);
  for (size_t r = 0; r < ntot; r++) yv[r] = P.Y[row_t[r] * N + row_i[r]];
}

bool DenseEvaluator::build(const ModelSpec& spec, const VecD& theta, Mat& Pm, VecD& w, double& logdet, double& yPy) {
  std::vector<Mat> G; Mat R;
  spec.unpack(theta, G, R);
  Pm.assign(ntot, ntot);
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
#pragma omp parallel for schedule(dynamic, 16)
  for (size_t a = 0; a < ntot; a++) {
    size_t s = row_t[a], i = row_i[a];
    for (size_t b = 0; b <= a; b++) {
      size_t t = row_t[b], j = row_i[b];
      double v = 0;
      for (int c = 0; c < C; c++) v += G[(size_t)c](s, t) * Kc[(size_t)c](i, j);
      if (i == j) v += R(s, t) * (rd ? rd[i] : 1.0);
      Pm(a, b) = v;
    }
  }
  for (size_t a = 0; a < ntot; a++) for (size_t b = 0; b < a; b++) Pm(b, a) = Pm(a, b);
  double ld1 = 0;
  if (!sym_inverse(Pm, &ld1)) return false;
  size_t p = Xq.c;
  double ld2 = 0;
  if (p > 0) {
    Mat VX(ntot, p);  // V^-1 X
#pragma omp parallel for schedule(static)
    for (size_t a = 0; a < ntot; a++) {
      const double* pr = Pm.row(a);
      for (size_t k = 0; k < p; k++) { double s = 0; for (size_t b = 0; b < ntot; b++) s += pr[b] * Xq(b, k); VX(a, k) = s; }
    }
    Mat XVX(p, p);
    for (size_t k = 0; k < p; k++) for (size_t l = 0; l < p; l++) { double s = 0; for (size_t a = 0; a < ntot; a++) s += Xq(a, k) * VX(a, l); XVX(k, l) = s; }
    if (!sym_inverse(XVX, &ld2)) return false;
    Mat VXA = matmul(VX, XVX);
#pragma omp parallel for schedule(static)
    for (size_t a = 0; a < ntot; a++) {
      double* pr = Pm.row(a);
      for (size_t b = 0; b < ntot; b++) { double s = 0; for (size_t k = 0; k < p; k++) s += VXA(a, k) * VX(b, k); pr[b] -= s; }
    }
  }
  logdet = ld1 + ld2;
  w.assign(ntot, 0.0);
#pragma omp parallel for schedule(static)
  for (size_t a = 0; a < ntot; a++) { w[a] = dot(Pm.row(a), yv.data(), ntot); }
  yPy = 0;
  for (size_t a = 0; a < ntot; a++) yPy += yv[a] * w[a];
  return true;
}

void DenseEvaluator::exact_traces(const ModelSpec& spec, const VecD& theta, VecD& tr) {
  Mat Pm; VecD w; double ld, ypy;
  if (!build(spec, theta, Pm, w, ld, ypy)) fail("exact_traces: V not positive definite");
  traces_from_P(spec, Pm, tr);
}
void DenseEvaluator::traces_from_P(const ModelSpec& spec, const Mat& Pm, VecD& tr) {
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
  tr.assign((size_t)spec.n_theta(), 0.0);
  for (int c = 0; c <= C; c++)
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        double v = 0;
#pragma omp parallel for reduction(+ : v) schedule(static)
        for (size_t i = 0; i < N; i++) {
          long a = pos[(size_t)s * N + i];
          if (a < 0) continue;
          if (c == C) { long b = pos[(size_t)t * N + i]; if (b >= 0) v += Pm((size_t)a, (size_t)b) * (rd ? rd[i] : 1.0); continue; }
          const double* pr = Pm.row((size_t)a);
          const double* kr = Kc[(size_t)c].row(i);
          const long* pt = &pos[(size_t)t * N];
          double vv = 0;
          for (size_t j = 0; j < N; j++) { long b = pt[j]; if (b >= 0) vv += pr[b] * kr[j]; }
          v += vv;
        }
        tr[(size_t)spec.idx(c, s, t)] = (s != t ? 2.0 : 1.0) * v;
      }
}

void DenseEvaluator::eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) {
  Mat Pm; VecD w; double ld, ypy;
  if (!build(spec, theta, Pm, w, ld, ypy)) { out.ok = false; out.note = "V is not positive definite"; return; }
  out.yPy = ypy;
  const int nth = spec.n_theta();
  const size_t nf = J.c;
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
  VecD tr;
  traces_from_P(spec, Pm, tr);
  // unpack w to N x T
  std::vector<double> Wm((size_t)T * N, 0.0);
  for (size_t a = 0; a < ntot; a++) Wm[row_t[a] * N + row_i[a]] = w[a];
  // K_c W_t
  std::vector<std::vector<double>> KW((size_t)(C + 1) * T, std::vector<double>(N, 0.0));
  for (int c = 0; c <= C; c++)
    for (int t = 0; t < T; t++) {
      std::vector<double>& kw = KW[(size_t)c * T + t];
      const double* wt = &Wm[(size_t)t * N];
      if (c == C) { for (size_t i = 0; i < N; i++) kw[i] = (rd ? rd[i] : 1.0) * wt[i]; continue; }
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < N; i++) kw[i] = dot(Kc[(size_t)c].row(i), wt, N);
    }
  VecD score_t((size_t)nth, 0.0);
  std::vector<VecD> D((size_t)nth);
  std::vector<uint8_t> used((size_t)nth, 0);
  for (int i = 0; i < nth; i++) for (size_t p = 0; p < nf; p++) if (J((size_t)i, p) != 0) used[(size_t)i] = 1;
  for (int c = 0; c <= C; c++)
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        int i = spec.idx(c, s, t);
        const double* ws = &Wm[(size_t)s * N];
        double q = dot(ws, KW[(size_t)c * T + t].data(), N) * (s != t ? 2.0 : 1.0);
        score_t[(size_t)i] = -0.5 * (tr[(size_t)i] - q);
        if (!used[(size_t)i]) continue;
        VecD d(ntot, 0.0);
        for (size_t k = 0; k < N; k++) {
          long a = pos[(size_t)s * N + k];
          if (a >= 0) d[(size_t)a] += KW[(size_t)c * T + t][k];
          if (s != t) { long b = pos[(size_t)t * N + k]; if (b >= 0) d[(size_t)b] += KW[(size_t)c * T + s][k]; }
        }
        D[(size_t)i] = d;
      }
  // phi-space directions
  std::vector<VecD> Dp(nf, VecD(ntot, 0.0)), PD(nf, VecD(ntot, 0.0));
  for (size_t p = 0; p < nf; p++)
    for (int i = 0; i < nth; i++) { double jv = J((size_t)i, p); if (jv != 0) for (size_t a = 0; a < ntot; a++) Dp[p][a] += jv * D[(size_t)i][a]; }
  for (size_t p = 0; p < nf; p++) {
#pragma omp parallel for schedule(static)
    for (size_t a = 0; a < ntot; a++) PD[p][a] = dot(Pm.row(a), Dp[p].data(), ntot);
  }
  out.AI.assign(nf, nf);
  for (size_t p = 0; p < nf; p++) for (size_t q = 0; q <= p; q++) { double v = 0.5 * dot(Dp[p].data(), PD[q].data(), ntot); out.AI(p, q) = v; out.AI(q, p) = v; }
  out.score.assign(nf, 0.0);
  for (size_t p = 0; p < nf; p++) for (int i = 0; i < nth; i++) out.score[p] += J((size_t)i, p) * score_t[(size_t)i];
  add_ghost_terms(P, spec, theta, J, out);
}

double DenseEvaluator::logl(const ModelSpec& spec, const VecD& theta) {
  Mat Pm; VecD w; double ld, ypy;
  if (!build(spec, theta, Pm, w, ld, ypy)) return NAN;
  return -0.5 * (ld + ypy + ghost_ypy(P, spec, theta)) + logl_constant(P);
}

}  // namespace streml
