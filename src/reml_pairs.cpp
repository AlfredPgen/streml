// streml - REML for many traits on one relationship matrix: the heritability of every trait and the genetic correlation of
// every pair of traits from ONE block-Lanczos run.
//
// The block run starts from all T traits (plus scalar runs from B probes) and turns the projected GRM into a banded matrix
// H in the basis it builds. Its eigenvalues t_j and the coordinates c_j of the traits in its eigenvectors are a quadrature
// rule for every bilinear form y_s' f(K) y_t, so that for any subset of traits
//   logL(G, R) = -1/2 [ sum_n w_n log|k_n G + R| + sum_j c_j' (t_j G + R)^-1 c_j ] + const,
// with (k_n, w_n) the log-determinant rule of the probes. A univariate model reads one column of c, a bivariate model
// two: all T heritabilities and all T(T-1)/2 genetic correlations are fitted without another pass over the genotypes.
// When the block run exhausts the space (small N) the rule is the full spectrum and the fits are exact REML.
#include "reml_eval.hpp"
#include "kernels.hpp"
#include "sumstats.hpp"
#include <algorithm>
#include <fstream>
#include <sys/types.h>
#include <atomic>
#include <functional>
#include <memory>
#include <omp.h>

namespace streml {

void calibrate_probes(const Mat& q, const VecD& target, VecD& a, Mat& Qc, Mat& QtQinv);
Mat mc_cov_of_mean(const Mat& t, const Mat& Qc, const Mat& QtQinv);

namespace {

struct Rules {
  VecD ld_node, ld_w;
  std::vector<int> ld_probe;
  VecD probe_a;
  Mat cvQ, cvQtQinv;
  int B = 0;
  bool exact = false;
  VecD d_node;
  std::vector<double> c;  // c[t * nd + j]: coordinate of trait t at data node j
  size_t nd = 0;
  std::vector<double> e;  // e[a * nd + j]: coordinate of the indicator of individual a at data node j (exact mode)
  size_t ne = 0;
};

// One or two traits on the reduced model, in closed form (no allocation per node).
class SmallEval : public Evaluator {
 public:
  SmallEval(const Rules& R_, int s, int t, double lconst) : R(R_), lc(lconst) {
    c1 = &R.c[(size_t)s * R.nd];
    c2 = t >= 0 ? &R.c[(size_t)t * R.nd] : nullptr;
  }
  std::string name() const override { return R.exact ? "exact REML (full spectrum)" : "Krylov/SLQ AI"; }
  void eval(const ModelSpec& spec, const VecD& th, const Mat& J, EvalOut& out) override {
    const int nth = spec.n_theta();
    const size_t nf = J.c;
    const bool two = c2 != nullptr;
    if (spec.C != 1 || spec.T != (two ? 2 : 1)) fail("reduced model: wrong model shape");
    double tr[6] = {0, 0, 0, 0, 0, 0}, quad[6] = {0, 0, 0, 0, 0, 0}, AIt[36], yPy = 0;
    for (double& v : AIt) v = 0;
    const int nb = R.exact ? 0 : R.B;
    std::vector<double> pp((size_t)std::max(nb, 1) * 6, 0.0);
    const size_t nl = R.ld_node.size(), nd = R.nd;
    if (!two) {
      const double g = th[0], r = th[1];
      for (size_t n = 0; n < nl; n++) {
        const double k = R.ld_node[n], w = R.ld_w[n], a = k * g + r;
        if (!(a > 0)) { out.ok = false; out.note = "variance not positive at a quadrature node"; return; }
        const double iv = 1.0 / a;
        tr[0] += w * k * iv; tr[1] += w * iv;
        if (nb) { const int b = R.ld_probe[n]; const double wu = w / R.probe_a[(size_t)b]; pp[(size_t)b * 6] += wu * k * iv; pp[(size_t)b * 6 + 1] += wu * iv; }
      }
      double q0 = 0, q1 = 0, a00 = 0, a01 = 0, a11 = 0, vmin = 1e300;
#pragma omp simd reduction(+ : yPy, q0, q1, a00, a01, a11) reduction(min : vmin)
      for (size_t n = 0; n < nd; n++) {
        const double k = R.d_node[n], c = c1[n], v = k * g + r, iv = 1.0 / v, u = c * iv, m = 0.5 * u * u * iv;
        vmin = std::min(vmin, v);
        yPy += c * u; q0 += k * u * u; q1 += u * u;
        a00 += k * k * m; a01 += k * m; a11 += m;
      }
      if (!(vmin > 0)) { out.ok = false; out.note = "variance not positive at a data node"; return; }
      quad[0] = q0; quad[1] = q1;
      AIt[0] = a00; AIt[1] = a01; AIt[nth] = a01; AIt[nth + 1] = a11;
    } else {
      // theta = (G11, G21, G22, R11, R21, R22)
      const double g11 = th[0], g21 = th[1], g22 = th[2], r11 = th[3], r21 = th[4], r22 = th[5];
      for (size_t n = 0; n < nl; n++) {
        const double k = R.ld_node[n], w = R.ld_w[n];
        const double a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, det = a * d - b * b;
        if (!(det > 0 && a > 0)) { out.ok = false; out.note = "covariance not positive definite at a quadrature node"; return; }
        const double idet = 1.0 / det, v0 = d * idet, v1 = -2.0 * b * idet, v2 = a * idet;
        tr[0] += w * k * v0; tr[1] += w * k * v1; tr[2] += w * k * v2;
        tr[3] += w * v0; tr[4] += w * v1; tr[5] += w * v2;
        if (nb) {
          const double wu = w / R.probe_a[(size_t)R.ld_probe[n]];
          double* p = &pp[(size_t)R.ld_probe[n] * 6];
          p[0] += wu * k * v0; p[1] += wu * k * v1; p[2] += wu * k * v2; p[3] += wu * v0; p[4] += wu * v1; p[5] += wu * v2;
        }
      }
      double q[6] = {0, 0, 0, 0, 0, 0}, m2[6] = {0, 0, 0, 0, 0, 0}, m1[6] = {0, 0, 0, 0, 0, 0}, m0[6] = {0, 0, 0, 0, 0, 0};
      double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
      double x0 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0, x5 = 0, y0 = 0, y1 = 0, y2 = 0, y3 = 0, y4 = 0, y5 = 0, z0 = 0, z1 = 0, z2 = 0, z3 = 0, z4 = 0, z5 = 0;
      double vmin = 1e300;
#pragma omp simd reduction(+ : yPy, s0, s1, s2, s3, s4, s5, x0, x1, x2, x3, x4, x5, y0, y1, y2, y3, y4, y5, z0, z1, z2, z3, z4, z5) reduction(min : vmin)
      for (size_t n = 0; n < nd; n++) {
        const double k = R.d_node[n], ca = c1[n], cb = c2[n];
        const double a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, det = a * d - b * b, idet = 1.0 / det;
        vmin = std::min(vmin, std::min(det, a));
        const double i11 = d * idet, i12 = -b * idet, i22 = a * idet;
        const double u1 = i11 * ca + i12 * cb, u2 = i12 * ca + i22 * cb;
        yPy += ca * u1 + cb * u2;
        const double e0 = u1 * u1, e1 = 2.0 * u1 * u2, e2 = u2 * u2;
        s0 += k * e0; s1 += k * e1; s2 += k * e2; s3 += e0; s4 += e1; s5 += e2;
        // m_ef = 1/2 d_e' V^-1 d_f with d_0 = (u1, 0), d_1 = (u2, u1), d_2 = (0, u2); order 00 01 02 11 12 22
        const double w1 = i11 * u2 + i12 * u1, w2 = i12 * u2 + i22 * u1;
        const double f0 = 0.5 * e0 * i11, f1 = 0.5 * u1 * w1, f2 = 0.5 * u1 * u2 * i12, f3 = 0.5 * (u2 * w1 + u1 * w2), f4 = 0.5 * u2 * w2, f5 = 0.5 * e2 * i22;
        const double kk = k * k;
        x0 += kk * f0; x1 += kk * f1; x2 += kk * f2; x3 += kk * f3; x4 += kk * f4; x5 += kk * f5;
        y0 += k * f0; y1 += k * f1; y2 += k * f2; y3 += k * f3; y4 += k * f4; y5 += k * f5;
        z0 += f0; z1 += f1; z2 += f2; z3 += f3; z4 += f4; z5 += f5;
      }
      if (!(vmin > 0)) { out.ok = false; out.note = "covariance not positive definite at a data node"; return; }
      q[0] = s0; q[1] = s1; q[2] = s2; q[3] = s3; q[4] = s4; q[5] = s5;
      m2[0] = x0; m2[1] = x1; m2[2] = x2; m2[3] = x3; m2[4] = x4; m2[5] = x5;
      m1[0] = y0; m1[1] = y1; m1[2] = y2; m1[3] = y3; m1[4] = y4; m1[5] = y5;
      m0[0] = z0; m0[1] = z1; m0[2] = z2; m0[3] = z3; m0[4] = z4; m0[5] = z5;
      for (int i = 0; i < 6; i++) quad[i] = q[i];
      static const int tri[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
      for (int e = 0; e < 3; e++)
        for (int f = 0; f < 3; f++) {
          const int x = tri[e][f];
          AIt[e * 6 + f] = m2[x];
          AIt[e * 6 + 3 + f] = m1[x];
          AIt[(3 + e) * 6 + f] = m1[x];
          AIt[(3 + e) * 6 + 3 + f] = m0[x];
        }
    }
    out.yPy = yPy;
    out.score.assign(nf, 0.0);
    out.AI.assign(nf, nf);
    for (size_t p = 0; p < nf; p++) {
      for (int i = 0; i < nth; i++) out.score[p] += J((size_t)i, p) * (-0.5) * (tr[i] - quad[i]);
      for (size_t q2 = 0; q2 < nf; q2++) {
        double s = 0;
        for (int i = 0; i < nth; i++) { const double ji = J((size_t)i, p); if (ji == 0) continue; for (int j = 0; j < nth; j++) s += ji * AIt[i * nth + j] * J((size_t)j, q2); }
        out.AI(p, q2) = s;
      }
    }
    out.mc_cov.assign(nf, nf);
    if (nb) {
      Mat tp((size_t)nb, nf);
      for (int b = 0; b < nb; b++) for (size_t p = 0; p < nf; p++) { double s = 0; for (int i = 0; i < nth; i++) s += J((size_t)i, p) * pp[(size_t)b * 6 + i]; tp((size_t)b, p) = s; }
      Mat emptyQ((size_t)nb, 0), emptyI(0, 0);
      Mat cv = R.cvQ.c > 0 ? mc_cov_of_mean(tp, R.cvQ, R.cvQtQinv) : mc_cov_of_mean(tp, emptyQ, emptyI);
      for (size_t p = 0; p < nf; p++) for (size_t q2 = 0; q2 < nf; q2++) out.mc_cov(p, q2) = 0.25 * cv(p, q2);
    }
  }
  double logl(const ModelSpec& spec, const VecD& th) override {
    const bool two = c2 != nullptr;
    double ld = 0, yPy = 0;
    const size_t nl = R.ld_node.size(), nd = R.nd;
    if (!two) {
      const double g = th[0], r = th[1];
      for (size_t n = 0; n < nl; n++) { const double a = R.ld_node[n] * g + r; if (!(a > 0)) return NAN; ld += R.ld_w[n] * std::log(a); }
      for (size_t n = 0; n < nd; n++) yPy += c1[n] * c1[n] / (R.d_node[n] * g + r);
    } else {
      const double g11 = th[0], g21 = th[1], g22 = th[2], r11 = th[3], r21 = th[4], r22 = th[5];
      for (size_t n = 0; n < nl; n++) {
        const double k = R.ld_node[n], a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, det = a * d - b * b;
        if (!(det > 0 && a > 0)) return NAN;
        ld += R.ld_w[n] * std::log(det);
      }
      for (size_t n = 0; n < nd; n++) {
        const double k = R.d_node[n], a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, ca = c1[n], cb = c2[n];
        yPy += (d * ca * ca - 2.0 * b * ca * cb + a * cb * cb) / (a * d - b * b);
      }
    }
    return -0.5 * (ld + yPy) + lc;
  }

 private:
  const Rules& R;
  const double* c1;
  const double* c2;
  double lc;
};

inline double sdot(const double* a, const double* b, size_t n) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (size_t i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
inline void saxpy(double al, const double* x, double* y, size_t n) {
#pragma omp simd
  for (size_t i = 0; i < n; i++) y[i] += al * x[i];
}

// Pivoted Cholesky of a positive semi-definite matrix. Columns are taken in the order of the largest remaining diagonal
// relative to scale until none exceeds tol: piv lists them, L(i, k) is the factor by original row.
int pivoted_cholesky(const Mat& A, const VecD& scale, double tol, size_t maxrank, Mat& L, std::vector<int>& piv, double* logdet) {
  const size_t n = A.r;
  maxrank = std::min(maxrank, n);
  VecD d(n);
  for (size_t i = 0; i < n; i++) d[i] = A(i, i);
  std::vector<uint8_t> used(n, 0);
  L.assign(n, maxrank);
  piv.clear();
  double ld = 0;
  for (size_t k = 0; k < maxrank; k++) {
    size_t best = n;
    double bv = tol;
    for (size_t i = 0; i < n; i++) if (!used[i]) { const double v = d[i] / scale[i]; if (v > bv) { bv = v; best = i; } }
    if (best == n) break;
    const double lkk = std::sqrt(d[best]);
    used[best] = 1;
    piv.push_back((int)best);
    ld += 2.0 * std::log(lkk);
    L(best, k) = lkk;
    const double* lb = L.row(best);
#pragma omp parallel for schedule(static) if (n * k > 200000 && !omp_in_parallel())
    for (size_t i = 0; i < n; i++) {
      if (used[i]) continue;
      double* li = L.row(i);
      const double v = (A(i, best) - sdot(li, lb, k)) / lkk;
      li[k] = v;
      d[i] -= v * v;
    }
  }
  if (logdet) *logdet = ld;
  return (int)piv.size();
}

// One or two traits on the reduced model when some of their values are missing. The model is written for everyone, with
// one indicator covariate per missing value: that is the REML likelihood of the observed values alone, and for two traits
// it keeps every observation of either. With W the indicators in the eigenvector basis and S = W' V^-1 W,
//   P = V^-1 - V^-1 W S^-1 W' V^-1,   log|V_obs| + log|X_obs' V_obs^-1 X_obs| = log|V| + log|X' V^-1 X| + log|S|.
// S is a matrix of weighted products of indicator coordinates: an evaluation costs (missing values)^2 x nodes.
class MissEval : public Evaluator {
 public:
  MissEval(const Rules& R_, int s, int t, const std::vector<int>& ds, const std::vector<int>& dt, double lgw_, double lconst)
      : R(R_), q(t >= 0 ? 2 : 1), lgw(lgw_), lc(lconst) {
    c[0] = &R.c[(size_t)s * R.nd];
    c[1] = q == 2 ? &R.c[(size_t)t * R.nd] : nullptr;
    for (int a : ds) E.push_back(&R.e[(size_t)a * R.nd]);
    m0 = E.size();
    if (q == 2) for (int a : dt) E.push_back(&R.e[(size_t)a * R.nd]);
    m = E.size();
  }
  std::string name() const override { return "exact REML (full spectrum, missing values as indicator covariates)"; }
  void eval(const ModelSpec& spec, const VecD& th, const Mat& J, EvalOut& out) override {
    const int nth = spec.n_theta(), nbm = q == 2 ? 3 : 1;
    const size_t nf = J.c, nd = R.nd, nl = R.ld_node.size();
    if (spec.C != 1 || spec.T != q) fail("reduced model: wrong model shape");
    double ypy = 0, ldS = 0;
    if (!solve(th, ypy, ldS, out.note)) { out.ok = false; return; }
    double tr[6] = {0, 0, 0, 0, 0, 0}, quad[6] = {0, 0, 0, 0, 0, 0}, AIt[36], M2[9], M1[9], M0[9];
    for (double& v : AIt) v = 0;
    for (int i = 0; i < 9; i++) M2[i] = M1[i] = M0[i] = 0;
    if (q == 1) {
      const double g = th[0], r = th[1];
      for (size_t n = 0; n < nl; n++) { const double k = R.ld_node[n], w = R.ld_w[n], iv = 1.0 / (k * g + r); tr[0] += w * k * iv; tr[1] += w * iv; }
    } else {
      const double g11 = th[0], g21 = th[1], g22 = th[2], r11 = th[3], r21 = th[4], r22 = th[5];
      for (size_t n = 0; n < nl; n++) {
        const double k = R.ld_node[n], w = R.ld_w[n];
        const double a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, idet = 1.0 / (a * d - b * b);
        const double v0 = d * idet, v1 = -2.0 * b * idet, v2 = a * idet;
        tr[0] += w * k * v0; tr[1] += w * k * v1; tr[2] += w * k * v2;
        tr[3] += w * v0; tr[4] += w * v1; tr[5] += w * v2;
      }
    }
    // Omega_j = W_j S^-1 W_j' from X = L^-1 W' (rows of X: one per indicator), first and second trait apart
    o11.assign(nd, 0.0);
    if (q == 2) { o12.assign(nd, 0.0); o22.assign(nd, 0.0); }
    const size_t CH = chunk();
    X0.resize(m0 ? m * CH : 0);
    X1.resize(q == 2 ? (m - m0) * CH : 0);
    for (size_t j0 = 0; j0 < nd; j0 += CH) {
      const size_t len = std::min(CH, nd - j0);
      if (m0) {
        double* oo = o11.data() + j0;
        for (size_t a = 0; a < m; a++) {
          double* xa = &X0[a * CH];
          if (a < m0) memcpy(xa, E[a] + j0, len * sizeof(double)); else memset(xa, 0, len * sizeof(double));
          const double* la = &S[a * m];
          for (size_t b = 0; b < a; b++) saxpy(-la[b], &X0[b * CH], xa, len);
          const double inv = 1.0 / la[a];
#pragma omp simd
          for (size_t j = 0; j < len; j++) { xa[j] *= inv; oo[j] += xa[j] * xa[j]; }
        }
      }
      if (q == 2 && m > m0) {
        double* oo = o22.data() + j0;
        double* ox = o12.data() + j0;
        for (size_t a = m0; a < m; a++) {
          double* xa = &X1[(a - m0) * CH];
          memcpy(xa, E[a] + j0, len * sizeof(double));
          const double* la = &S[a * m];
          for (size_t b = m0; b < a; b++) saxpy(-la[b], &X1[(b - m0) * CH], xa, len);
          const double inv = 1.0 / la[a];
#pragma omp simd
          for (size_t j = 0; j < len; j++) { xa[j] *= inv; oo[j] += xa[j] * xa[j]; }
          if (m0) { const double* ya = &X0[a * CH]; for (size_t j = 0; j < len; j++) ox[j] += xa[j] * ya[j]; }
        }
      }
    }
    // per node: trace of the indicator part, quadratic forms and the first part of the AI matrix; g = V^-1 B_e u is kept
    const double* lam = R.d_node.data();
    ge.resize((size_t)nbm * q * 2 * nd);
    auto G = [&](int e, int x, int l) { return &ge[(((size_t)e * q + x) * 2 + l) * nd]; };
    if (q == 1) {
      double* g0 = G(0, 0, 0);
      double* g1 = G(0, 0, 1);
      for (size_t j = 0; j < nd; j++) {
        const double k = lam[j], ph = p11[j], u = u0[j], psi = ph * ph * o11[j], gg = ph * u, in = 0.5 * u * gg;
        tr[0] -= k * psi; tr[1] -= psi;
        quad[0] += k * u * u; quad[1] += u * u;
        M2[0] += k * k * in; M1[0] += k * in; M0[0] += in;
        g0[j] = gg; g1[j] = k * gg;
      }
    } else {
      for (size_t j = 0; j < nd; j++) {
        const double k = lam[j], a = p11[j], b = p12[j], d = p22[j], ua = u0[j], ub = u1[j];
        const double x11 = o11[j], x12 = o12[j], x22 = o22[j];
        const double m11 = a * x11 + b * x12, m12 = a * x12 + b * x22, m21 = b * x11 + d * x12, m22 = b * x12 + d * x22;
        const double s11 = m11 * a + m12 * b, s12 = m11 * b + m12 * d, s22 = m21 * b + m22 * d;
        tr[0] -= k * s11; tr[1] -= 2.0 * k * s12; tr[2] -= k * s22;
        tr[3] -= s11; tr[4] -= 2.0 * s12; tr[5] -= s22;
        quad[0] += k * ua * ua; quad[1] += 2.0 * k * ua * ub; quad[2] += k * ub * ub;
        quad[3] += ua * ua; quad[4] += 2.0 * ua * ub; quad[5] += ub * ub;
        // B_0 u = (ua, 0), B_1 u = (ub, ua), B_2 u = (0, ub)
        const double bu[3][2] = {{ua, 0.0}, {ub, ua}, {0.0, ub}};
        double gv[3][2];
        for (int e = 0; e < 3; e++) { gv[e][0] = a * bu[e][0] + b * bu[e][1]; gv[e][1] = b * bu[e][0] + d * bu[e][1]; }
        for (int e = 0; e < 3; e++) {
          for (int f = 0; f < 3; f++) { const double in = 0.5 * (bu[e][0] * gv[f][0] + bu[e][1] * gv[f][1]); M2[e * 3 + f] += k * k * in; M1[e * 3 + f] += k * in; M0[e * 3 + f] += in; }
          G(e, 0, 0)[j] = gv[e][0]; G(e, 1, 0)[j] = gv[e][1]; G(e, 0, 1)[j] = k * gv[e][0]; G(e, 1, 1)[j] = k * gv[e][1];
        }
      }
    }
    // h_k = W' V^-1 dV_k u and z_k = L^-1 h_k: the indicator part of the AI matrix is -1/2 z_k' z_l
    H.assign((size_t)nth * m, 0.0);
    for (size_t a = 0; a < m; a++) {
      const int x = a < m0 ? 0 : 1;
      for (int e = 0; e < nbm; e++) { H[(size_t)e * m + a] = sdot(E[a], G(e, x, 1), nd); H[(size_t)(nbm + e) * m + a] = sdot(E[a], G(e, x, 0), nd); }
    }
    for (int k = 0; k < nth; k++) {
      double* h = &H[(size_t)k * m];
      for (size_t a = 0; a < m; a++) { const double* la = &S[a * m]; h[a] = (h[a] - sdot(la, h, a)) / la[a]; }
    }
    for (int e = 0; e < nbm; e++)
      for (int f = 0; f < nbm; f++) {
        const int x = q == 2 ? e * 3 + f : 0;
        AIt[e * nth + f] = M2[x] - 0.5 * sdot(&H[(size_t)e * m], &H[(size_t)f * m], m);
        AIt[e * nth + nbm + f] = M1[x] - 0.5 * sdot(&H[(size_t)e * m], &H[(size_t)(nbm + f) * m], m);
        AIt[(nbm + e) * nth + f] = M1[x] - 0.5 * sdot(&H[(size_t)(nbm + e) * m], &H[(size_t)f * m], m);
        AIt[(nbm + e) * nth + nbm + f] = M0[x] - 0.5 * sdot(&H[(size_t)(nbm + e) * m], &H[(size_t)(nbm + f) * m], m);
      }
    out.yPy = ypy;
    out.score.assign(nf, 0.0);
    out.AI.assign(nf, nf);
    for (size_t p = 0; p < nf; p++) {
      for (int i = 0; i < nth; i++) out.score[p] += J((size_t)i, p) * (-0.5) * (tr[i] - quad[i]);
      for (size_t q2 = 0; q2 < nf; q2++) {
        double s = 0;
        for (int i = 0; i < nth; i++) { const double ji = J((size_t)i, p); if (ji == 0) continue; for (int j = 0; j < nth; j++) s += ji * AIt[i * nth + j] * J((size_t)j, q2); }
        out.AI(p, q2) = s;
      }
    }
    out.mc_cov.assign(nf, nf);
  }
  double logl(const ModelSpec&, const VecD& th) override {
    double ypy = 0, ldS = 0, ld = 0;
    std::string note;
    if (!solve(th, ypy, ldS, note)) return NAN;
    const size_t nl = R.ld_node.size();
    if (q == 1) for (size_t n = 0; n < nl; n++) ld += R.ld_w[n] * std::log(R.ld_node[n] * th[0] + th[1]);
    else for (size_t n = 0; n < nl; n++) { const double k = R.ld_node[n], a = k * th[0] + th[3], b = k * th[1] + th[4], d = k * th[2] + th[5]; ld += R.ld_w[n] * std::log(a * d - b * b); }
    return -0.5 * (ld + ldS - lgw + ypy) + lc;
  }

 private:
  // V^-1 at every node, S and its Cholesky factor (in S), the coefficients of the indicators, r = c - W alpha and u = V^-1 r
  bool solve(const VecD& th, double& ypy, double& ldS, std::string& note) {
    const size_t nd = R.nd, nl = R.ld_node.size();
    const double* lam = R.d_node.data();
    p11.resize(nd); z0.resize(nd); r0.resize(nd); u0.resize(nd); tmp.resize(nd);
    if (q == 2) { p12.resize(nd); p22.resize(nd); z1.resize(nd); r1.resize(nd); u1.resize(nd); tmp2.resize(nd); }
    double vmin = 1e300;
    if (q == 1) {
      const double g = th[0], r = th[1];
      for (size_t n = 0; n < nl; n++) vmin = std::min(vmin, R.ld_node[n] * g + r);
      for (size_t j = 0; j < nd; j++) { const double v = lam[j] * g + r; vmin = std::min(vmin, v); p11[j] = 1.0 / v; z0[j] = p11[j] * c[0][j]; }
    } else {
      const double g11 = th[0], g21 = th[1], g22 = th[2], r11 = th[3], r21 = th[4], r22 = th[5];
      for (size_t n = 0; n < nl; n++) { const double k = R.ld_node[n], a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22; vmin = std::min(vmin, std::min(a * d - b * b, a)); }
      for (size_t j = 0; j < nd; j++) {
        const double k = lam[j], a = k * g11 + r11, b = k * g21 + r21, d = k * g22 + r22, det = a * d - b * b, idet = 1.0 / det;
        vmin = std::min(vmin, std::min(det, a));
        p11[j] = d * idet; p12[j] = -b * idet; p22[j] = a * idet;
        z0[j] = p11[j] * c[0][j] + p12[j] * c[1][j];
        z1[j] = p12[j] * c[0][j] + p22[j] * c[1][j];
      }
    }
    if (!(vmin > 0)) { note = "covariance not positive definite at a node"; return false; }
    S.assign(m * m, 0.0);
    al.resize(m);
    for (size_t a = 0; a < m; a++) al[a] = 0;
    const size_t CH = chunk();
    for (size_t j0 = 0; j0 < nd; j0 += CH) {
      const size_t len = std::min(CH, nd - j0);
      for (size_t a = 0; a < m; a++) {
        const double* ea = E[a] + j0;
        const bool first = a < m0;
        const double* w = (first ? p11.data() : p22.data()) + j0;
        double* t1 = tmp.data();
#pragma omp simd
        for (size_t j = 0; j < len; j++) t1[j] = ea[j] * w[j];
        al[a] += sdot(ea, (first ? z0.data() : z1.data()) + j0, len);
        double* sa = &S[a * m];
        for (size_t b = first ? 0 : m0; b <= a; b++) sa[b] += sdot(t1, E[b] + j0, len);
        if (!first && m0) {
          double* t2 = tmp2.data();
          const double* w2 = p12.data() + j0;
#pragma omp simd
          for (size_t j = 0; j < len; j++) t2[j] = ea[j] * w2[j];
          for (size_t b = 0; b < m0; b++) sa[b] += sdot(t2, E[b] + j0, len);
        }
      }
    }
    ldS = 0;
    for (size_t a = 0; a < m; a++) {
      double* la = &S[a * m];
      const double d0 = la[a];
      for (size_t b = 0; b < a; b++) la[b] = (la[b] - sdot(la, &S[b * m], b)) / S[b * m + b];
      const double v = d0 - sdot(la, la, a);
      if (!(v > 1e-11 * d0)) { note = "the indicator covariates of the missing values are not independent"; return false; }
      la[a] = std::sqrt(v);
      ldS += 2.0 * std::log(la[a]);
    }
    for (size_t a = 0; a < m; a++) { const double* la = &S[a * m]; al[a] = (al[a] - sdot(la, al.data(), a)) / la[a]; }
    for (size_t a = m; a-- > 0;) { double v = al[a]; for (size_t b = a + 1; b < m; b++) v -= S[b * m + a] * al[b]; al[a] = v / S[a * m + a]; }
    memcpy(r0.data(), c[0], nd * sizeof(double));
    for (size_t a = 0; a < m0; a++) saxpy(-al[a], E[a], r0.data(), nd);
    ypy = 0;
    if (q == 1) {
      for (size_t j = 0; j < nd; j++) { u0[j] = p11[j] * r0[j]; ypy += r0[j] * u0[j]; }
    } else {
      memcpy(r1.data(), c[1], nd * sizeof(double));
      for (size_t a = m0; a < m; a++) saxpy(-al[a], E[a], r1.data(), nd);
      for (size_t j = 0; j < nd; j++) { u0[j] = p11[j] * r0[j] + p12[j] * r1[j]; u1[j] = p12[j] * r0[j] + p22[j] * r1[j]; ypy += r0[j] * u0[j] + r1[j] * u1[j]; }
    }
    return true;
  }
  // nodes per block: the indicator coordinates of one block take about half a megabyte
  size_t chunk() const { return std::max<size_t>(64, std::min<size_t>(R.nd, 65536 / std::max<size_t>(m, 1))); }
  const Rules& R;
  int q;
  double lgw, lc;
  const double* c[2];
  std::vector<const double*> E;
  size_t m0 = 0, m = 0;
  std::vector<double> p11, p12, p22, z0, z1, r0, r1, u0, u1, tmp, tmp2, S, al, o11, o12, o22, X0, X1, ge, H;
};

// Cross products of the stored blocks first..last (FP32, N x bsz[i] each) with the columns of X (FP64, N x nd):
// H[(off_i + a) * nd + q] = Q_i[a]' X[q], through the FP32 kernels of the pass engine on tiles of 512 rows, all blocks
// inside one parallel loop, summed over tiles in FP64. The last, shorter tile goes through zero-padded copies.
void basis_cross(const std::vector<std::vector<float>>& blk, const std::vector<int>& bsz, size_t first, size_t last, size_t N, const double* X, int nd,
                 std::vector<double>& H) {
  const size_t nblk = last - first + 1, TL = 512, nt = (N + TL - 1) / TL;
  std::vector<size_t> off(nblk + 1, 0);
  int bmax = 1;
  for (size_t i = 0; i < nblk; i++) { off[i + 1] = off[i] + (size_t)bsz[first + i]; bmax = std::max(bmax, bsz[first + i]); }
  const size_t ntot = off[nblk];
  H.assign(ntot * (size_t)nd, 0.0);
#pragma omp parallel
  {
    std::vector<double> loc(ntot * (size_t)nd, 0.0);
    ABuf<float> xf(TL * (size_t)nd), tt(ntot * (size_t)nd), pad(TL * (size_t)bmax);
#pragma omp for schedule(static) nowait
    for (size_t t = 0; t < nt; t++) {
      const size_t i0 = t * TL, n = std::min(TL, N - i0), np = (n + 63) / 64 * 64;
      for (int q = 0; q < nd; q++) {
        const double* px = X + (size_t)q * N + i0;
        float* d = xf.p + (size_t)q * TL;
        for (size_t i = 0; i < n; i++) d[i] = (float)px[i];
        for (size_t i = n; i < np; i++) d[i] = 0.f;
      }
      for (size_t i = 0; i < nblk; i++) {
        const float* Q = blk[first + i].data() + i0;
        if (n != TL) { for (int a = 0; a < bsz[first + i]; a++) memcpy(pad.p + (size_t)a * TL, Q + (size_t)a * N, n * sizeof(float)); Q = pad.p; }
        kern::dots(Q, n == TL ? N : TL, bsz[first + i], xf.p, TL, nd, np, tt.p + off[i] * (size_t)nd);
      }
      for (size_t k = 0; k < loc.size(); k++) loc[k] += (double)tt.p[k];
    }
#pragma omp critical(streml_borth)
    for (size_t k = 0; k < loc.size(); k++) H[k] += loc[k];
  }
}

// One round of classical Gram-Schmidt of the working block X (FP64, N x nd) against the stored blocks first..last:
// h[i - first] = Q_i' X for every block (basis_cross), then X -= sum_i Q_i h_i, again through the FP32 kernels.
void basis_orth(const std::vector<std::vector<float>>& blk, const std::vector<int>& bsz, size_t first, size_t last, size_t N, double* X, int nd,
                std::vector<Mat>& h) {
  const size_t nblk = last - first + 1, TL = 512, nt = (N + TL - 1) / TL;
  std::vector<size_t> off(nblk + 1, 0);
  int bmax = 1;
  for (size_t i = 0; i < nblk; i++) { off[i + 1] = off[i] + (size_t)bsz[first + i]; bmax = std::max(bmax, bsz[first + i]); }
  const size_t ntot = off[nblk];
  std::vector<double> H;
  basis_cross(blk, bsz, first, last, N, X, nd, H);
  h.assign(nblk, Mat());
  // coefficients by output column for the second half: cf[off_i * nd + q * b_i + a] = h_i(a, q)
  ABuf<float> cf(ntot * (size_t)nd);
  for (size_t i = 0; i < nblk; i++) {
    const int b = bsz[first + i];
    h[i].assign((size_t)b, (size_t)nd);
    memcpy(h[i].a.data(), &H[off[i] * (size_t)nd], (size_t)b * nd * sizeof(double));
    float* c = cf.p + off[i] * (size_t)nd;
    for (int q = 0; q < nd; q++) for (int a = 0; a < b; a++) c[(size_t)q * b + a] = (float)h[i]((size_t)a, (size_t)q);
  }
#pragma omp parallel
  {
    ABuf<float> of(TL * (size_t)nd), pad(TL * (size_t)bmax);
#pragma omp for schedule(static)
    for (size_t t = 0; t < nt; t++) {
      const size_t i0 = t * TL, n = std::min(TL, N - i0), np = (n + 63) / 64 * 64;
      memset(of.p, 0, TL * (size_t)nd * sizeof(float));
      for (size_t i = 0; i < nblk; i++) {
        const float* Q = blk[first + i].data() + i0;
        if (n != TL) { for (int a = 0; a < bsz[first + i]; a++) memcpy(pad.p + (size_t)a * TL, Q + (size_t)a * N, n * sizeof(float)); Q = pad.p; }
        kern::axpys(Q, n == TL ? N : TL, 0, bsz[first + i], cf.p + off[i] * (size_t)nd, (size_t)bsz[first + i], nd, of.p, TL, np);
      }
      for (int q = 0; q < nd; q++) { double* px = X + (size_t)q * N + i0; const float* u = of.p + (size_t)q * TL; for (size_t i = 0; i < n; i++) px[i] -= (double)u[i]; }
    }
  }
}

double liab_factor(double K, double Pc) {
  const double z = norm_pdf(norm_ppf(1.0 - K));
  return K * (1 - K) * K * (1 - K) / (z * z * Pc * (1 - Pc));
}

struct UniFit { double vg = NAN, ve = NAN, h2 = NAN, se = NAN, logl = NAN, lrt = NAN, p = NAN, sc = 1; bool ok = false, conv = false; };
struct PairFit { double rg = NAN, se = NAN, lrt = NAN, p = NAN, cg = NAN, ce = NAN, re = NAN, rp = NAN, h1 = NAN, h2 = NAN; size_t nb = 0; bool ok = false, conv = false; };

}  // namespace

namespace {
// The symmetric operator a Lanczos run works on and the space it acts in.
struct KrylovOp {
  size_t n = 0;      // length of the vectors
  size_t dof = 0;    // dimension of the space (after projection)
  double trace = 0;  // trace of the operator on that space (exact: calibrates the probe weights)
  std::function<void(const double*, int, double*)> apply;  // Y = A X for ncol columns, projected
  std::function<void(double*)> project;                    // x <- its projection onto the space
};
struct LanczosStats { int steps = 0, block = 0; double t_pass = 0, t_orth = 0, t_check = 0; bool converged = false; };
// Unit vectors of individuals whose coordinates in the eigenvectors are wanted (exact mode); Qx is the orthonormal basis of
// the covariates (N x cx), which gives their Gram matrix after the projection.
struct Indicators {
  std::vector<uint32_t> rows;
  const double* Qx = nullptr;
  int cx = 0;
  size_t N = 0;
  double gram(int a, int b) const {
    const size_t ia = rows[(size_t)a], ib = rows[(size_t)b];
    double v = a == b ? 1.0 : 0.0;
    for (int k = 0; k < cx; k++) v -= Qx[(size_t)k * N + ia] * Qx[(size_t)k * N + ib];
    return v;
  }
};

// Block Lanczos from the T columns of Y plus scalar runs from the probes. Fills R with the quadrature rules; fit_all
// (theta, start) fits the models whose estimates decide convergence and returns the number of failures.
void lanczos_rules(const KrylovOp& op, const double* Y, int T, const PairwiseOptions& o, Rules& R,
                   const std::function<int(VecD&, const VecD*)>& fit_all, VecD& th_cur, LanczosStats& st, const Indicators* ind = nullptr) {
  const size_t N = op.n, dof = op.dof;
  // exact mode runs the block to exhaustion and needs no probes; it costs dof column-products
  const bool want_exact = o.exact;
  const int B = want_exact ? 0 : o.n_probes;
  if (!want_exact && B < 2) fail("at least 2 probes are required");
  // exact mode needs the whole basis: the memory cap applies to the probe mode only
  const double cap_gb = want_exact ? 0.0 : o.basis_gb;
  // ---- probes
  std::vector<double> Vc((size_t)B * N), Vp((size_t)B * N, 0.0);
  VecD probe_n2((size_t)B, 0.0), probe_a((size_t)B, B ? 1.0 / B : 0.0);
  Mat cvQ, cvQtQinv;
  for (int b = 0; b < B; b++) {
    double* v = &Vc[(size_t)b * N];
    fill_rademacher(v, N, o.seed, 5000 + (uint64_t)b);
    op.project(v);
    probe_n2[(size_t)b] = dot(v, v, N);
    const double inv = 1.0 / std::sqrt(probe_n2[(size_t)b]);
    for (size_t i = 0; i < N; i++) v[i] *= inv;
  }
  std::vector<VecD> al((size_t)B), be((size_t)B);
  std::vector<uint8_t> pdone((size_t)B, 0);

  // ---- first block: the traits (plus random directions in exact mode, so that the block is wide enough to be efficient).
  // With many traits exact mode starts from 64 random directions instead: a narrow block keeps the band matrix narrow,
  // and the traits get their coordinates from the finished basis, which spans the whole space.
  const bool traits_start = !(want_exact && T > 128);
  const int ntr = traits_start ? T : 0;
  int nfirst = ntr;
  if (want_exact) nfirst = std::max(ntr, (int)std::min<size_t>(64, dof));
  std::vector<double> cur((size_t)nfirst * N);
  if (ntr) memcpy(cur.data(), Y, (size_t)ntr * N * sizeof(double));
  for (int q = ntr; q < nfirst; q++) { fill_normal(&cur[(size_t)q * N], N, o.seed, 7000 + (uint64_t)q); op.project(&cur[(size_t)q * N]); }
  tall_orthonormalize(cur.data(), N, N, nfirst);
  int nd = 0;
  for (int q = 0; q < nfirst; q++) {
    const double* c = &cur[(size_t)q * N];
    if (dot(c, c, N) > 0.5) { if (nd != q) memcpy(&cur[(size_t)nd * N], c, N * sizeof(double)); nd++; }
  }
  if (nd == 0) fail("Lanczos: every starting vector is zero after the projection");
  Mat Cy0;
  if (traits_start) tall_cross(cur.data(), Y, N, N, N, nd, T, Cy0);
  if (traits_start && nd < T) LOG.info("  dependent       %d of %d traits are linear combinations of the others after the fixed effects", T - nd, T);
  const int nd0 = nd;

  // ---- basis blocks in FP32 (the products themselves are FP32-accurate), block-tridiagonal H
  std::vector<std::vector<float>> blk;
  std::vector<int> bsz, boff;
  std::vector<Mat> Ad, Cu;  // Ad[j] = Q_j' A Q_j, Cu[j] = Q_{j-1}' A Q_j
  size_t first_kept = 0;
  bool window_note = false;
  auto store_block = [&](const double* x, int n) {
    blk.emplace_back((size_t)n * N);
    float* d = blk.back().data();
#pragma omp parallel for schedule(static)
    for (int q = 0; q < n; q++) for (size_t i = 0; i < N; i++) d[(size_t)q * N + i] = (float)x[(size_t)q * N + i];
    boff.push_back(bsz.empty() ? 0 : boff.back() + bsz.back());
    bsz.push_back(n);
    if (cap_gb > 0) {
      double bytes = 0;
      for (size_t j = first_kept; j < blk.size(); j++) bytes += (double)blk[j].size() * 4;
      while (blk.size() - first_kept > 2 && bytes > cap_gb * 1073741824.0) {
        bytes -= (double)blk[first_kept].size() * 4;
        std::vector<float>().swap(blk[first_kept]);
        first_kept++;
        if (!window_note) { window_note = true; LOG.info("  basis           reached %.2f GB: older blocks are released, new ones are orthogonalised against the latest %zu only", cap_gb, blk.size() - first_kept); }
      }
    }
  };
  store_block(cur.data(), nd);
  int nbasis = nd;
  bool data_done = false, exhausted = false;

  R.B = B;
  // band of the Galerkin matrix on the first ng basis vectors -> data nodes, trait coordinates and (exact mode) the spectrum
  auto make_rules = [&](int nblocks, int ng, bool full_spectrum) {
    int bw = 0;
    for (int j = 0; j < nblocks; j++) bw = std::max(bw, bsz[(size_t)j] + (j + 1 < nblocks ? bsz[(size_t)j + 1] : 0) - 1);
    bw = std::max(0, std::min(bw, ng - 1));
    std::vector<double> lb((size_t)ng * ((size_t)bw + 1), 0.0);
    double amax = 0;
    for (int j = 0; j < nblocks; j++) {
      const int o0 = boff[(size_t)j], b = bsz[(size_t)j];
      for (int q = 0; q < b; q++) {
        for (int i = q; i < b; i++) { const double v = 0.5 * (Ad[(size_t)j]((size_t)i, (size_t)q) + Ad[(size_t)j]((size_t)q, (size_t)i)); lb[(size_t)(o0 + q) * ((size_t)bw + 1) + (size_t)(i - q)] = v; amax = std::max(amax, std::fabs(v)); }
        if (j + 1 < nblocks) {
          const int b2 = bsz[(size_t)j + 1];
          for (int i = 0; i < b2; i++) { const double v = Cu[(size_t)j + 1]((size_t)q, (size_t)i); lb[(size_t)(o0 + q) * ((size_t)bw + 1) + (size_t)(b - q + i)] = v; amax = std::max(amax, std::fabs(v)); }
        }
      }
    }
    // the coupling blocks are triangular up to FP32 rounding of the products: keep the band outside which the entries
    // together are below 3e-6 of the matrix in Frobenius norm
    VecD ssd((size_t)bw + 1, 0.0);
    double sstot = 0;
    for (int c = 0; c < ng; c++) for (int d = 0; d <= bw; d++) { const double v = lb[(size_t)c * ((size_t)bw + 1) + (size_t)d]; ssd[(size_t)d] += v * v; }
    for (int d = 0; d <= bw; d++) sstot += ssd[(size_t)d];
    int bwe = bw;
    double tail = 0;
    while (bwe > 0 && tail + ssd[(size_t)bwe] < 9e-12 * sstot) { tail += ssd[(size_t)bwe]; bwe--; }
    (void)amax;
    if (bwe < bw) {
      std::vector<double> l2((size_t)ng * ((size_t)bwe + 1));
      for (int c = 0; c < ng; c++) memcpy(&l2[(size_t)c * ((size_t)bwe + 1)], &lb[(size_t)c * ((size_t)bw + 1)], ((size_t)bwe + 1) * sizeof(double));
      lb.swap(l2);
      bw = bwe;
    }
    const int ne = (full_spectrum && ind) ? (int)ind->rows.size() : 0, nc = T + ne;
    Mat C((size_t)ng, (size_t)nc);
    Mat ghost;
    if (traits_start) {
      for (size_t i = 0; i < Cy0.r && i < (size_t)ng; i++) memcpy(C.row(i), Cy0.row(i), (size_t)T * sizeof(double));
    } else {
      // coordinates of all traits in the whole basis, a few hundred traits at a time
      for (int t0 = 0; t0 < T; t0 += 256) {
        const int n2 = std::min(256, T - t0);
        std::vector<double> Hc;
        basis_cross(blk, bsz, 0, (size_t)nblocks - 1, N, Y + (size_t)t0 * N, n2, Hc);
        for (int i = 0; i < ng; i++) memcpy(C.row((size_t)i) + t0, &Hc[(size_t)i * (size_t)n2], (size_t)n2 * sizeof(double));
      }
    }
    // the coordinates of the indicator of an individual are that individual's row of the basis
    if (ne) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int j = 0; j < nblocks; j++)
        for (int q = 0; q < bsz[(size_t)j]; q++) {
          const float* col = blk[(size_t)j].data() + (size_t)q * N;
          double* row = C.row((size_t)(boff[(size_t)j] + q)) + T;
          for (int k = 0; k < ne; k++) row[k] = (double)col[ind->rows[(size_t)k]];
        }
    }
    // what the basis does not reach of the traits and indicators (it closed early on a matrix of low rank) lies where the
    // matrix is zero: the Gram matrix of those remainders becomes extra nodes at zero through its Cholesky factor
    if ((size_t)ng < dof && (!traits_start || ne)) {
      Mat F((size_t)nc, (size_t)nc), yy;
      tall_gram(Y, N, N, T, yy);
      for (int a = 0; a < T; a++) for (int b2 = 0; b2 < T; b2++) F((size_t)a, (size_t)b2) = yy((size_t)a, (size_t)b2);
      for (int k = 0; k < ne; k++) {
        const size_t i = ind->rows[(size_t)k];
        for (int a = 0; a < T; a++) { const double v = Y[(size_t)a * N + i]; F((size_t)a, (size_t)(T + k)) = v; F((size_t)(T + k), (size_t)a) = v; }
        for (int l = 0; l <= k; l++) { const double v = ind->gram(k, l); F((size_t)(T + k), (size_t)(T + l)) = v; F((size_t)(T + l), (size_t)(T + k)) = v; }
      }
      VecD scale((size_t)nc);
      for (int a = 0; a < nc; a++) scale[(size_t)a] = std::max(F((size_t)a, (size_t)a), 1e-300);
#pragma omp parallel for schedule(dynamic, 8)
      for (int a = 0; a < nc; a++) {
        double* fa = F.row((size_t)a);
        for (int i = 0; i < ng; i++) { const double* ci = C.row((size_t)i); const double v = ci[a]; if (v == 0) continue; for (int b2 = 0; b2 <= a; b2++) fa[b2] -= v * ci[b2]; }
      }
      for (int a = 0; a < nc; a++) for (int b2 = 0; b2 < a; b2++) F((size_t)b2, (size_t)a) = F((size_t)a, (size_t)b2);
      Mat L;
      std::vector<int> piv;
      const int rkg = pivoted_cholesky(F, scale, 1e-6, std::min<size_t>((size_t)nc, dof - (size_t)ng), L, piv, nullptr);
      ghost.assign((size_t)rkg, (size_t)nc);
      for (int q = 0; q < rkg; q++) for (int a = 0; a < nc; a++) ghost((size_t)q, (size_t)a) = L((size_t)a, (size_t)q);
    }
    band_eigen_rows(lb, (size_t)ng, (size_t)bw, C, R.d_node);
    const VecD ritz = R.d_node;
    R.nd = (size_t)ng + ghost.r;
    R.d_node.resize(R.nd, 0.0);
    R.c.resize((size_t)T * R.nd);
    for (int t = 0; t < T; t++) {
      for (size_t j = 0; j < (size_t)ng; j++) R.c[(size_t)t * R.nd + j] = C(j, (size_t)t);
      for (size_t q = 0; q < ghost.r; q++) R.c[(size_t)t * R.nd + (size_t)ng + q] = ghost(q, (size_t)t);
    }
    R.ne = (size_t)ne;
    R.e.resize((size_t)ne * R.nd);
#pragma omp parallel for schedule(static)
    for (int k = 0; k < ne; k++) {
      double* ek = &R.e[(size_t)k * R.nd];
      for (size_t j = 0; j < (size_t)ng; j++) ek[j] = C(j, (size_t)(T + k));
      for (size_t q = 0; q < ghost.r; q++) ek[(size_t)ng + q] = ghost(q, (size_t)(T + k));
    }
    R.ld_node.clear(); R.ld_w.clear(); R.ld_probe.clear();
    R.exact = full_spectrum;
    if (full_spectrum) {
      R.ld_node = ritz;
      R.ld_w.assign((size_t)ng, 1.0);
      R.ld_probe.assign((size_t)ng, 0);
      // a space that closed below the full dimension (operator of lower rank): the eigenvalues not reached are zero
      if ((size_t)ng < dof) { R.ld_node.push_back(0.0); R.ld_w.push_back((double)(dof - (size_t)ng)); R.ld_probe.push_back(0); }
    } else {
      for (int b = 0; b < B; b++) {
        VecD be2 = be[(size_t)b], ev, fc;
        be2.resize(al[(size_t)b].size() - 1);
        tridiag_eigen(al[(size_t)b], be2, ev, fc);
        for (size_t k = 0; k < ev.size(); k++) { R.ld_node.push_back(ev[k]); R.ld_w.push_back(probe_a[(size_t)b] * probe_n2[(size_t)b] * fc[k] * fc[k]); R.ld_probe.push_back(b); }
      }
      R.probe_a = probe_a; R.cvQ = cvQ; R.cvQtQinv = cvQtQinv;
    }
    return bw;
  };
  if (want_exact) LOG.info("  method          exact REML: block Lanczos until the basis spans the space (block of %d, no probes)", nd);
  else LOG.info("  method          block Lanczos on the projected relationship matrix, %d trait direction(s) and %d probes per pass", nd, B);
  std::vector<double> In, Out;
  VecD th_prev;
  bool have_prev = false, converged = false;
  int step = 0, steps_done = 0, checks = 0, last_check_step = 0;
  double t_check = 0, t_orth = 0, t_pass = 0, pass_since_check = 0, last_check_cost = 0, scale0 = 0;
  int last_check_n = 0;
  // exact mode needs as many steps as it takes to span the space
  const int max_steps = want_exact ? std::max(o.max_steps, (int)(dof / (size_t)std::max(nd0, 1)) + 16) : o.max_steps;
  for (step = 1; step <= max_steps; step++) {
    const int ndc = data_done ? 0 : nd, ncol = ndc + B;
    if (ncol == 0) break;
    In.resize((size_t)ncol * N);
    Out.resize((size_t)ncol * N);
    if (ndc) memcpy(In.data(), cur.data(), (size_t)ndc * N * sizeof(double));
    if (B) memcpy(&In[(size_t)ndc * N], Vc.data(), (size_t)B * N * sizeof(double));
    const double tp0 = wall_time();
    op.apply(In.data(), ncol, Out.data());
    const double dtp = wall_time() - tp0;
    t_pass += dtp; pass_since_check += dtp;
    int galerkin_blocks = (int)bsz.size() - (data_done ? 0 : 1), galerkin_n = data_done ? nbasis : nbasis - nd;
    if (ndc) {
      const double to0 = wall_time();
      const int j = (int)bsz.size() - 1;
      Mat hd((size_t)ndc, (size_t)ndc), hu;
      if (j > 0) hu.assign((size_t)bsz[(size_t)j - 1], (size_t)ndc);
      for (int q = 0; q < ndc; q++) scale0 = std::max(scale0, std::sqrt(dot(&Out[(size_t)q * N], &Out[(size_t)q * N], N)));
      // two rounds of Gram-Schmidt against every block kept; the coefficients of the last two blocks give H
      for (int pass = 0; pass < 2; pass++) {
        std::vector<Mat> h;
        basis_orth(blk, bsz, first_kept, (size_t)j, N, Out.data(), ndc, h);
        const Mat& hj = h[(size_t)j - first_kept];
        for (size_t k = 0; k < hj.a.size(); k++) hd.a[k] += hj.a[k];
        if (j > 0) { const Mat& hp = h[(size_t)j - 1 - first_kept]; for (size_t k = 0; k < hp.a.size(); k++) hu.a[k] += hp.a[k]; }
      }
      Ad.push_back(hd);
      Cu.push_back(hu);
      galerkin_blocks = j + 1;
      galerkin_n = nbasis;
#pragma omp parallel for schedule(dynamic, 1)
      for (int q = 0; q < ndc; q++) op.project(&Out[(size_t)q * N]);
      std::vector<double> norms0((size_t)ndc);
      for (int q = 0; q < ndc; q++) norms0[(size_t)q] = std::sqrt(dot(&Out[(size_t)q * N], &Out[(size_t)q * N], N));
      double nmax = 0;
      for (int q = 0; q < ndc; q++) nmax = std::max(nmax, norms0[(size_t)q]);
      const int room = (int)std::min<size_t>((size_t)ndc, dof > (size_t)nbasis ? dof - (size_t)nbasis : 0);
      int added = 0;
      // what remains once the basis spans the space is FP32 rounding (about 1e-6 of the product): not a new direction
      const double floor0 = 1e-5 * scale0;
      if (room > 0 && nmax > floor0) {
        tall_orthonormalize(Out.data(), N, N, ndc);
        for (int q = 0; q < ndc && added < room; q++) {
          const double* c = &Out[(size_t)q * N];
          if (norms0[(size_t)q] > floor0 && dot(c, c, N) > 0.5) { memcpy(&cur[(size_t)added * N], c, N * sizeof(double)); added++; }
        }
      }
      if (added == 0) { data_done = true; exhausted = true; }
      else { nd = added; store_block(cur.data(), nd); nbasis += added; }
      t_orth += wall_time() - to0;
    }
    // ---- probes: three-term recurrences
    int any_probe_i = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : any_probe_i) if (B >= omp_get_max_threads())
    for (int b = 0; b < B; b++) {
      if (pdone[(size_t)b]) continue;
      double* w = &Out[(size_t)(ndc + b) * N];
      double* vc = &Vc[(size_t)b * N];
      double* vp = &Vp[(size_t)b * N];
      if (!be[(size_t)b].empty()) axpy(-be[(size_t)b].back(), vp, w, N);
      const double a = dot(vc, w, N);
      axpy(-a, vc, w, N);
      op.project(w);
      al[(size_t)b].push_back(a);
      const double bt = std::sqrt(dot(w, w, N));
      if (bt < 1e-9 * std::max(std::fabs(a), 1e-300)) { pdone[(size_t)b] = 1; continue; }
      be[(size_t)b].push_back(bt);
      memcpy(vp, vc, N * sizeof(double));
      const double inv = 1.0 / bt;
      for (size_t i = 0; i < N; i++) vc[i] = w[i] * inv;
      any_probe_i |= 1;
    }
    steps_done = step;
    if (step == 1 && B >= 8 && o.control_variate) {
      Mat q((size_t)B, 2);
      for (int b = 0; b < B; b++) { q((size_t)b, 0) = probe_n2[(size_t)b]; q((size_t)b, 1) = probe_n2[(size_t)b] * al[(size_t)b][0]; }
      VecD target = {(double)dof, op.trace};
      calibrate_probes(q, target, probe_a, cvQ, cvQtQinv);
    }
    const bool full = exhausted;
    const bool last = full || step == max_steps || (data_done && !any_probe_i);
    if (want_exact && !last) {
      if (step % 8 == 0) LOG.info("  step %-10d dimension %d of %zu", step, nbasis, dof);
      continue;
    }
    // a check costs about n^2 (band + T): it is run when the passes since the last one outweigh it (always at the end)
    bool check = last;
    if (!check && step >= o.min_steps && step - last_check_step >= 2) {
      const double predicted = last_check_n > 0 ? last_check_cost * ((double)galerkin_n / last_check_n) * ((double)galerkin_n / last_check_n) : 0.0;
      check = pass_since_check >= 2.0 * predicted || step - last_check_step >= 8;
    }
    if (!check) continue;
    const double tc0 = wall_time();
    const int bw = make_rules(galerkin_blocks, galerkin_n, full);
    const int nfail = fit_all(th_cur, have_prev ? &th_prev : nullptr);
    double dmax = NAN;
    if (have_prev) { dmax = 0; for (size_t i = 0; i < th_cur.size(); i++) if (std::isfinite(th_cur[i]) && std::isfinite(th_prev[i])) dmax = std::max(dmax, std::fabs(th_cur[i] - th_prev[i])); }
    last_check_cost = wall_time() - tc0;
    last_check_n = galerkin_n; last_check_step = step; pass_since_check = 0; checks++;
    t_check += last_check_cost;
    LOG.info("  step %-10d dimension %d (band %d), %s%s, %.1f s", step, galerkin_n, bw,
             have_prev ? strprintf("largest change of a variance estimate %.2e", dmax).c_str() : "first estimates", nfail ? strprintf(", %d trait(s) failed", nfail).c_str() : "", last_check_cost);
    if (full) { converged = true; break; }
    if (have_prev && dmax < o.tol) { converged = true; break; }
    th_prev = th_cur; have_prev = true;
    if (last) break;
  }
  if (want_exact && !R.exact) fail("exact mode: the recursion did not reach the end of the space within %d steps (dimension %d of %zu)", max_steps, nbasis, dof);
  if (R.exact && (size_t)nbasis < dof) LOG.info("  spectrum        complete at dimension %d of %zu (the matrix has no further non-zero eigenvalue): exact REML", nbasis, dof);
  else if (R.exact) LOG.info("  spectrum        complete at dimension %d (the whole space): exact REML", nbasis);
  else if (!converged) LOG.warn("the estimates still moved by more than %.1e after %d Lanczos steps (raise --krylov-max-steps); results use the last iterate", o.tol, steps_done);
  double basis_bytes = 0;
  for (size_t j = first_kept; j < blk.size(); j++) basis_bytes += (double)blk[j].size() * 4;
  LOG.info("  passes          %d; %.1f s in passes, %.1f s orthogonalising, %.1f s in %d convergence check(s); basis %s", steps_done, t_pass, t_orth, t_check, checks, fmt_bytes(basis_bytes).c_str());
  st.steps = steps_done; st.t_pass = t_pass; st.t_orth = t_orth; st.t_check = t_check; st.converged = converged; st.block = nd0;
}


}  // namespace

bool pairwise_applicable(const Problem& P, std::string* why) {
  auto no = [&](const char* w) { if (why) *why = w; return false; };
  if (P.n_comp() != 1) return no("it requires exactly one random-effect component (single GRM)");
  if (!P.res_diag.empty()) return no("heterogeneous residual weights are in use");
  if (P.from_sumstats) return no("summary-statistics mode holds a single trait");
  if (P.common_mask && !P.common_proj) return no("traits have different fixed-effect designs");
  if (!P.common_mask && P.Xraw.empty()) return no("traits with different missing values need the common design matrix");
  return true;
}

namespace {
// One Lanczos run: a sample, the traits fitted on it and what is reported from it.
struct RunSpec {
  std::string label;
  std::vector<int> tr;        // traits, ascending
  std::vector<uint8_t> mk;    // sample of the run when it is not that of its first trait
  std::vector<uint8_t> side;  // cross run: the set each trait belongs to
  bool own_proj = false, dummies = false, cross = false, report_uni = true;
};
}  // namespace

void run_pairwise_reml(Problem& P, KOps& K, const PairwiseOptions& o, const std::string& out) {
  const double t_start = wall_time();
  const size_t N = P.N;
  const int T = P.T;
  std::string why;
  if (!pairwise_applicable(P, &why)) fail("pairwise REML is not applicable: %s", why.c_str());
  if (K.diagK.empty()) K.compute_diag();
  const bool geno_rank = P.use_geno && P.geno && P.dense.empty();
  size_t mm = 0;
  if (geno_rank) for (size_t j = 0; j < P.geno->M(); j++) mm += P.geno->group[j] >= 0;
  const long long npair = (long long)T * (T - 1) / 2;
  std::vector<UniFit> uni((size_t)T);
  std::vector<PairFit> pr((size_t)npair);
  double t_pass = 0, t_orth = 0, t_check = 0, t_uni = 0, t_pair = 0;
  int n_exact = 0, n_probe = 0, B_used = 0;

  // ---- traits by the set of individuals they are observed in
  std::vector<std::vector<int>> groups;
  {
    std::vector<uint64_t> hs((size_t)T);
    for (int t = 0; t < T; t++) { uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < N; i++) h = (h ^ P.mask[(size_t)t][i]) * 1099511628211ull; hs[(size_t)t] = h; }
    for (int t = 0; t < T; t++) {
      bool found = false;
      for (auto& g : groups) if (hs[(size_t)g[0]] == hs[(size_t)t] && P.mask[(size_t)g[0]] == P.mask[(size_t)t]) { g.push_back(t); found = true; break; }
      if (!found) groups.push_back({t});
    }
  }
  const int G = (int)groups.size();

  auto run_one = [&](const RunSpec& rs) {
    const int nt = (int)rs.tr.size();
    // ---- the sample of the run and its fixed-effect projection
    std::vector<std::vector<uint8_t>> mks;
    Projector pown;
    const Projector* pj = &P.proj;
    int pt = rs.tr[0];
    const std::vector<uint8_t>* mkp = &P.mask[(size_t)pt];
    if (rs.own_proj) {
      mks.assign(1, rs.mk);
      std::vector<std::vector<double>> xs(1, P.Xraw);
      pown.build(N, mks, xs, {P.ncov_raw});
      pj = &pown; pt = 0; mkp = &mks[0];
    }
    const std::vector<uint8_t>& mk = *mkp;
    const int rk = pj->rank[(size_t)pt];
    double trA = 0;
    size_t nrun = 0;
    for (size_t i = 0; i < N; i++) if (mk[i]) { trA += K.diagK[0][i]; nrun++; }
    if ((double)nrun - rk < 10) { LOG.info("  not fitted      fewer than 10 residual degrees of freedom"); return; }
    if (rk > 0) {
      std::vector<std::pair<int, int>> qp;
      for (int k = 0; k < rk; k++) qp.push_back({k, k});
      Mat qb;
      K.forms(pj->Q[(size_t)pt].data(), rk, qp, &qb, {}, nullptr);
      for (int k = 0; k < rk; k++) trA -= qb(0, (size_t)k);
    }
    const size_t dof = nrun - (size_t)rk;
    // exact mode keeps a basis of the whole range of the matrix: its dimension is bounded by the individuals and by the variants
    const size_t reach = geno_rank ? std::min(dof, mm + 64) : dof;
    PairwiseOptions oa = o;
    if (rs.dummies) oa.exact = true;
    if (oa.exact && reach > 30000) fail("--exact needs the whole spectrum and is limited to 30000 dimensions (here %zu): use fewer individuals or a region", reach);
    // many traits on few individuals: the block of traits would span the space within a few passes anyway, with a band
    // matrix as wide as the block; exact mode with its narrow block is then both cheaper and free of probes
    if (!oa.exact && (size_t)nt * 8 > dof && reach <= 30000) oa.exact = true;
    const bool auto_exact = oa.exact && !o.exact && !rs.dummies;
    if (oa.exact && (double)reach * (double)N * 4 > 4e9) LOG.info("  memory          the basis of exact mode takes about %s", fmt_bytes((double)reach * (double)N * 4).c_str());
    const int B = oa.exact ? 0 : oa.n_probes;
    if (oa.exact) n_exact++; else { n_probe++; B_used = B; }

    // ---- the traits of the run: projected on its sample and scaled to unit variance there
    const bool whole = !rs.own_proj && nt == T;
    std::vector<double> Yown;
    VecD ysc((size_t)nt);
    std::vector<uint8_t> bad((size_t)nt, 0);
    for (int t = 0; t < nt; t++) ysc[(size_t)t] = P.yscale[(size_t)rs.tr[(size_t)t]];
    if (!whole) {
      Yown.resize((size_t)nt * N);
#pragma omp parallel for schedule(dynamic, 1)
      for (int t = 0; t < nt; t++) {
        double* y = &Yown[(size_t)t * N];
        memcpy(y, &P.Y[(size_t)rs.tr[(size_t)t] * N], N * sizeof(double));
        if (!rs.own_proj) continue;
        pj->apply_trait(pt, y);
        if (rs.dummies) continue;
        const double ss = sdot(y, y, N);
        if (!(ss > 1e-12 * (double)dof)) { bad[(size_t)t] = 1; memset(y, 0, N * sizeof(double)); continue; }
        const double sc = std::sqrt(ss / (double)dof);
        for (size_t i = 0; i < N; i++) y[i] /= sc;
        ysc[(size_t)t] *= sc;
      }
    }
    const double* Y = whole ? P.Y.data() : Yown.data();

    // ---- missing values as indicator covariates (exact mode on everyone)
    Indicators ind;
    std::vector<std::vector<int>> cand((size_t)nt), dm((size_t)nt);
    VecD dlg((size_t)nt, 0.0);
    if (rs.dummies) {
      std::vector<int> ida(N, -1);
      for (int t = 0; t < nt; t++) {
        const std::vector<uint8_t>& mt = P.mask[(size_t)rs.tr[(size_t)t]];
        for (size_t i = 0; i < N; i++) if (!mt[i] && ida[i] < 0) ida[i] = 0;
      }
      for (size_t i = 0; i < N; i++) if (ida[i] == 0) { ida[i] = (int)ind.rows.size(); ind.rows.push_back((uint32_t)i); }
      for (int t = 0; t < nt; t++) {
        const std::vector<uint8_t>& mt = P.mask[(size_t)rs.tr[(size_t)t]];
        for (size_t i = 0; i < N; i++) if (!mt[i]) cand[(size_t)t].push_back(ida[i]);
      }
      ind.Qx = rk ? pj->Q[(size_t)pt].data() : nullptr;
      ind.cx = rk;
      ind.N = N;
    }
    bool dm_ready = !rs.dummies;
    // the indicators of a trait that are independent given the covariates, and the log-determinant of their Gram matrix
    auto prepare_dummies = [&]() {
      if (dm_ready) return;
      dm_ready = true;
#pragma omp parallel for schedule(dynamic, 1)
      for (int t = 0; t < nt; t++) {
        const std::vector<int>& cd = cand[(size_t)t];
        const size_t m = cd.size();
        if (!m) continue;
        Mat G0(m, m);
        for (size_t a = 0; a < m; a++) for (size_t b = 0; b <= a; b++) { const double v = ind.gram(cd[a], cd[b]); G0(a, b) = v; G0(b, a) = v; }
        VecD one(m, 1.0);
        Mat L;
        std::vector<int> piv;
        pivoted_cholesky(G0, one, 1e-9, m, L, piv, &dlg[(size_t)t]);
        std::sort(piv.begin(), piv.end());
        for (int a : piv) dm[(size_t)t].push_back(cd[(size_t)a]);
      }
    };

    KrylovOp op;
    op.n = N; op.dof = dof; op.trace = trA;
    op.apply = [&](const double* X, int ncol, double* Yo) {
      std::vector<int> cols((size_t)ncol);
      for (int c = 0; c < ncol; c++) cols[(size_t)c] = c;
      K.forms(X, ncol, {}, nullptr, cols, Yo);
#pragma omp parallel for schedule(dynamic, 1) if (ncol >= omp_get_max_threads())
      for (int c = 0; c < ncol; c++) pj->apply_trait(pt, Yo + (size_t)c * N);
    };
    op.project = [&](double* x) { pj->apply_trait(pt, x); };
    Rules R;
    auto lconst = [&](int t) {
      if (rs.dummies) return -0.5 * P.proj.logdet_xtx[(size_t)rs.tr[(size_t)t]] - ((double)dof - (double)dm[(size_t)t].size()) * std::log(ysc[(size_t)t]);
      return -0.5 * pj->logdet_xtx[(size_t)pt] - (double)dof * std::log(ysc[(size_t)t]);
    };
    auto eval1 = [&](int t) -> std::unique_ptr<Evaluator> {
      if (!dm[(size_t)t].empty()) return std::unique_ptr<Evaluator>(new MissEval(R, t, -1, dm[(size_t)t], dm[(size_t)t], dlg[(size_t)t], lconst(t)));
      return std::unique_ptr<Evaluator>(new SmallEval(R, t, -1, lconst(t)));
    };
    auto eval2 = [&](int a, int b) -> std::unique_ptr<Evaluator> {
      if (!dm[(size_t)a].empty() || !dm[(size_t)b].empty())
        return std::unique_ptr<Evaluator>(new MissEval(R, a, b, dm[(size_t)a], dm[(size_t)b], dlg[(size_t)a] + dlg[(size_t)b], lconst(a) + lconst(b)));
      return std::unique_ptr<Evaluator>(new SmallEval(R, a, b, lconst(a) + lconst(b)));
    };
    FitOptions fq;
    fq.verbose = false; fq.want_logl = false; fq.maxit = o.fit_maxit; fq.tol = std::min(1e-6, o.tol * 0.1); fq.constrain = o.constrain;
    ModelSpec s1;
    s1.init(1, 1);
    // every trait alone; theta_all holds (Vg, Ve) per trait on the scaled-trait scale
    auto fit_all_uni = [&](VecD& theta_all, const VecD* start) {
      prepare_dummies();
      theta_all.assign((size_t)nt * 2, NAN);
      std::atomic<int> nfail(0);
#pragma omp parallel for schedule(dynamic, 4)
      for (int t = 0; t < nt; t++) {
        if (bad[(size_t)t]) continue;
        try {
          std::unique_ptr<Evaluator> ev = eval1(t);
          VecD th0 = {0.5, 0.5};
          if (start && std::isfinite((*start)[(size_t)t * 2]) && (*start)[(size_t)t * 2 + 1] > 0) { th0[0] = std::max((*start)[(size_t)t * 2], 1e-4); th0[1] = (*start)[(size_t)t * 2 + 1]; }
          FitResult fr = reml_fit(s1, *ev, th0, fq);
          theta_all[(size_t)t * 2] = fr.theta[0];
          theta_all[(size_t)t * 2 + 1] = fr.theta[1];
        } catch (const std::exception&) { nfail++; }
      }
      return nfail.load();
    };

    if (rs.dummies) {
      size_t nlo = N, nhi = 0, nv = 0;
      for (int t = 0; t < nt; t++) { const size_t n = P.nobs[(size_t)rs.tr[(size_t)t]]; nlo = std::min(nlo, n); nhi = std::max(nhi, n); nv += N - n; }
      LOG.info("Many-trait REML\n  model           %d traits: %d heritabilities, %lld genetic correlations\n  sample          %zu individuals with at least one trait, %zu residual degrees of freedom", nt, nt, (long long)nt * (nt - 1) / 2, nrun, dof);
      LOG.info("  missing values  %zu in %zu individuals (n per trait %zu to %zu), one indicator covariate each:", nv, ind.rows.size(), nlo, nhi);
      LOG.info("                  a heritability uses everyone with the trait, a genetic correlation every observation of both traits");
    } else if (whole) {
      LOG.info("Many-trait REML\n  model           %d traits: %d heritabilities, %lld genetic correlations\n  sample          %zu individuals, %zu residual degrees of freedom", T, T, npair, nrun, dof);
    } else {
      LOG.info("  sample          %d traits, %zu individuals, %zu residual degrees of freedom", nt, nrun, dof);
    }
    VecD th_cur;
    LanczosStats st;
    if (auto_exact) LOG.info("  exact mode      chosen for %d traits on %zu degrees of freedom: the traits alone would span the space in a few passes", nt, dof);
    lanczos_rules(op, Y, nt, oa, R, fit_all_uni, th_cur, st, rs.dummies ? &ind : nullptr);
    t_pass += st.t_pass; t_orth += st.t_orth; t_check += st.t_check;
    prepare_dummies();

    // ---- every trait alone
    const double tu0 = wall_time();
    FitOptions ff;
    ff.verbose = false; ff.want_logl = true; ff.maxit = o.fit_maxit; ff.tol = o.fit_tol; ff.constrain = o.constrain;
    std::vector<UniFit> lu((size_t)nt);
#pragma omp parallel for schedule(dynamic, 4)
    for (int t = 0; t < nt; t++) {
      UniFit& u = lu[(size_t)t];
      if (bad[(size_t)t]) continue;
      try {
        std::unique_ptr<Evaluator> ev = eval1(t);
        VecD th0 = {0.5, 0.5};
        if (std::isfinite(th_cur[(size_t)t * 2]) && th_cur[(size_t)t * 2 + 1] > 0) { th0[0] = std::max(th_cur[(size_t)t * 2], 1e-4); th0[1] = th_cur[(size_t)t * 2 + 1]; }
        FitResult fr = reml_fit(s1, *ev, th0, ff);
        u.vg = fr.theta[0]; u.ve = fr.theta[1]; u.conv = fr.converged; u.logl = fr.logl;
        u.se = delta_se([](const VecD& x) { return x[0] / (x[0] + x[1]); }, fr.theta, fr.cov, &u.h2);
        if (o.lrt) {
          ModelSpec s0 = s1;
          s0.fix(0, 0, 0, 0.0);
          VecD st0 = {0.0, fr.theta[0] + fr.theta[1]};
          FitResult f0 = reml_fit(s0, *ev, st0, ff);
          if (std::isfinite(f0.logl) && std::isfinite(fr.logl)) { u.lrt = std::max(0.0, 2 * (fr.logl - f0.logl)); u.p = 0.5 * chi2_sf(u.lrt, 1.0); }
        }
        u.sc = ysc[(size_t)t];
        u.ok = true;
      } catch (const std::exception&) { u.ok = false; }
    }
    if (rs.report_uni) for (int t = 0; t < nt; t++) uni[(size_t)rs.tr[(size_t)t]] = lu[(size_t)t];
    t_uni += wall_time() - tu0;

    // ---- the pairs of the run
    const double tb0 = wall_time();
    std::vector<std::pair<int, int>> pl;
    for (int b = 1; b < nt; b++) for (int a = 0; a < b; a++) if (!rs.cross || rs.side[(size_t)a] != rs.side[(size_t)b]) pl.push_back({a, b});
    const long long npl = (long long)pl.size();
    if (rs.dummies && npl) {
      // cost of one evaluation of a pair: (missing values of the two traits)^2 x nodes products
      double w = 0;
      for (const auto& ab : pl) { const double m = (double)(dm[(size_t)ab.first].size() + dm[(size_t)ab.second].size()); w += m * m; }
      const double flops = 1.5 * w * (double)R.nd * 30.0;
      if (flops > 2e11) LOG.info("  pair cost       %lld bivariate fits, to which the missing values add about %.0f Gflop", npl, flops / 1e9);
    }
    ModelSpec s2;
    s2.init(2, 1);
    std::atomic<long long> ndone(0);
    const long long tick = std::max<long long>(1, npl / 10);
#pragma omp parallel for schedule(dynamic, 8)
    for (long long e = 0; e < npl; e++) {
      // first trait of the pair = the one listed first; the table has the pairs in the order of the lower triangle
      const int a = pl[(size_t)e].first, b = pl[(size_t)e].second, ga = rs.tr[(size_t)a], gb = rs.tr[(size_t)b];
      PairFit& f = pr[(size_t)((long long)gb * (gb - 1) / 2 + ga)];
      const UniFit& ua = lu[(size_t)a];
      const UniFit& ub = lu[(size_t)b];
      try {
        if (!ua.ok || !ub.ok) throw Error("univariate fit failed");
        f.nb = nrun;
        if (rs.dummies) {
          // everyone outside the union of the two sets of missing values has both traits
          const std::vector<int>& x = cand[(size_t)a];
          const std::vector<int>& y = cand[(size_t)b];
          size_t i = 0, j = 0, un = 0;
          while (i < x.size() || j < y.size()) { if (j == y.size() || (i < x.size() && x[i] < y[j])) i++; else if (i == x.size() || y[j] < x[i]) j++; else { i++; j++; } un++; }
          f.nb = nrun - un;
        }
        std::unique_ptr<Evaluator> ev = eval2(a, b);
        double pc = 0;
        for (size_t j = 0; j < R.nd; j++) pc += R.c[(size_t)a * R.nd + j] * R.c[(size_t)b * R.nd + j];
        pc /= (double)dof;
        const double g1 = std::max(ua.vg, 1e-3), g2 = std::max(ub.vg, 1e-3);
        double g12 = 0.5 * pc * std::sqrt(g1 * g2 / ((ua.vg + ua.ve) * (ub.vg + ub.ve)));
        double r12 = pc - g12;
        const double rlim = 0.95 * std::sqrt(ua.ve * ub.ve);
        r12 = std::max(-rlim, std::min(rlim, r12));
        // nobody has both traits: the residual covariance is not identified and stays at zero
        ModelSpec s2x = s2;
        const bool no_overlap = f.nb == 0;
        if (no_overlap) { s2x.fix(1, 1, 0, 0.0); r12 = 0; }
        VecD th0 = {g1, g12, g2, ua.ve, r12, ub.ve};
        FitResult fr = reml_fit(s2x, *ev, th0, ff);
        f.conv = fr.converged;
        const VecD& th = fr.theta;
        const double sab = ysc[(size_t)a] * ysc[(size_t)b];
        f.h1 = th[0] / (th[0] + th[3]); f.h2 = th[2] / (th[2] + th[5]);
        f.cg = th[1] * sab;
        if (!no_overlap) {
          f.ce = th[4] * sab;
          f.re = th[4] / std::sqrt(th[3] * th[5]);
          f.rp = (th[1] + th[4]) / std::sqrt((th[0] + th[3]) * (th[2] + th[5]));
        }
        // a genetic correlation needs two positive genetic variances
        if (th[0] > 1e-5 && th[2] > 1e-5) {
          f.se = delta_se([](const VecD& x) { return (x[0] > 0 && x[2] > 0) ? x[1] / std::sqrt(x[0] * x[2]) : 0.0; }, th, fr.cov, &f.rg);
          if (o.lrt) {
            ModelSpec s0 = s2x;
            s0.fix(0, 1, 0, 0.0);
            VecD st0 = th;
            FitResult f0 = reml_fit(s0, *ev, st0, ff);
            if (std::isfinite(f0.logl) && std::isfinite(fr.logl)) { f.lrt = std::max(0.0, 2 * (fr.logl - f0.logl)); f.p = chi2_sf(f.lrt, 1.0); }
          }
        }
        f.ok = true;
      } catch (const std::exception&) { f.ok = false; }
      const long long k = ++ndone;
      if (npl >= 2000 && k % tick == 0) {
#pragma omp critical(streml_pairlog)
        LOG.info("  pairs           %lld of %lld fitted", k, npl);
      }
    }
    t_pair += wall_time() - tb0;
  };

  // ---- the runs: one when all traits share their individuals or when the exact route can take the missing values, else
  // one per set of individuals and one per pair of sets on the individuals of both
  std::vector<RunSpec> runs;
  std::vector<int> all((size_t)T);
  for (int t = 0; t < T; t++) all[(size_t)t] = t;
  if (G == 1) {
    RunSpec r;
    r.tr = all;
    runs.push_back(r);
  } else if (!o.by_pattern && (geno_rank ? std::min(N, mm + 64) : N) <= 30000) {
    RunSpec r;
    r.tr = all; r.own_proj = true; r.dummies = true;
    r.mk.assign(N, 1);
    runs.push_back(r);
  } else {
    const long long nr = (long long)G + (long long)G * (G - 1) / 2;
    if (nr > o.max_runs)
      fail("the %d traits are observed in %d different sets of individuals. Above 30000 dimensions there is no exact route, and the Lanczos route takes one run per set and one "
           "per pair of sets: %lld runs (limit %d, --max-pattern-runs). Analyse traits with the same missing values together, or add --complete-cases to keep only the individuals with every trait",
           T, G, nr, o.max_runs);
    LOG.info("Many-trait REML\n  model           %d traits observed in %d different sets of individuals", T, G);
    LOG.info("  runs            %lld: one per set (heritabilities, genetic correlations within it), one per pair of sets on the individuals of both", nr);
    for (int g = 0; g < G; g++) {
      RunSpec r;
      r.tr = groups[(size_t)g];
      r.label = strprintf("set %d (%s%s)", g + 1, P.trait_names[(size_t)r.tr[0]].c_str(), r.tr.size() > 1 ? ", ..." : "");
      runs.push_back(r);
    }
    for (int g = 0; g < G; g++)
      for (int h = g + 1; h < G; h++) {
        RunSpec r;
        r.own_proj = true; r.cross = true; r.report_uni = false;
        r.mk.assign(N, 0);
        size_t n = 0;
        const std::vector<uint8_t>& ma = P.mask[(size_t)groups[(size_t)g][0]];
        const std::vector<uint8_t>& mb = P.mask[(size_t)groups[(size_t)h][0]];
        for (size_t i = 0; i < N; i++) { r.mk[i] = ma[i] && mb[i]; n += r.mk[i]; }
        r.label = strprintf("sets %d and %d, %zu individuals in both", g + 1, h + 1, n);
        if (n < 50) { LOG.info("  not fitted      sets %d and %d share %zu individuals: no genetic correlations across them", g + 1, h + 1, n); continue; }
        std::vector<std::pair<int, uint8_t>> ts;
        for (int t : groups[(size_t)g]) ts.push_back({t, 0});
        for (int t : groups[(size_t)h]) ts.push_back({t, 1});
        std::sort(ts.begin(), ts.end());
        for (const auto& x : ts) { r.tr.push_back(x.first); r.side.push_back(x.second); }
        runs.push_back(r);
      }
  }
  for (size_t i = 0; i < runs.size(); i++) {
    if (runs.size() > 1) LOG.info("\nRun %zu of %zu (%s)", i + 1, runs.size(), runs[i].label.c_str());
    run_one(runs[i]);
  }

  // ---- tables
  std::string rg_path = out + ".rg.tsv";
  if (LOG.is_root) {
    const bool any_liab = !P.binary.empty() && !P.prevalence.empty();
    FILE* f = fopen((out + ".h2.tsv").c_str(), "w");
    if (!f) fail("cannot write %s.h2.tsv", out.c_str());
    fprintf(f, "trait\tn\th2\tse\tvg\tve\tvp\tlogl\tlrt\tp\tconverged");
    bool liab = false;
    for (int t = 0; t < T && any_liab; t++) if (P.binary[(size_t)t] && P.prevalence[(size_t)t] > 0) liab = true;
    if (liab) fprintf(f, "\th2_liability\tse_liability");
    fprintf(f, "\n");
    for (int t = 0; t < T; t++) {
      const UniFit& u = uni[(size_t)t];
      const double sc = u.sc * u.sc;
      if (!u.ok) { fprintf(f, "%s\t%zu\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t0%s\n", P.trait_names[(size_t)t].c_str(), P.nobs[(size_t)t], liab ? "\tNA\tNA" : ""); continue; }
      fprintf(f, "%s\t%zu\t%.6f\t%.6f\t%.6g\t%.6g\t%.6g\t%.3f", P.trait_names[(size_t)t].c_str(), P.nobs[(size_t)t], u.h2, u.se, u.vg * sc, u.ve * sc, (u.vg + u.ve) * sc, u.logl);
      if (std::isfinite(u.lrt)) fprintf(f, "\t%.3f\t%.4e", u.lrt, u.p); else fprintf(f, "\tNA\tNA");
      fprintf(f, "\t%d", u.conv ? 1 : 0);
      if (liab) {
        if (P.binary[(size_t)t] && P.prevalence[(size_t)t] > 0) { const double fac = liab_factor(P.prevalence[(size_t)t], P.case_frac[(size_t)t]); fprintf(f, "\t%.6f\t%.6f", u.h2 * fac, u.se * fac); }
        else fprintf(f, "\tNA\tNA");
      }
      fprintf(f, "\n");
    }
    fclose(f);
    // a large table is written compressed
    rg_path = out + (npair >= 200000 && gz_output() ? ".rg.tsv.gz" : ".rg.tsv");
    TextOut g;
    if (!g.open(rg_path)) fail("cannot write %s", rg_path.c_str());
    g.printf("trait1\ttrait2\trg\tse\tlrt\tp\tcov_g\tcov_e\tre\trp\th2_1\th2_2\tconverged\tn_both\n");
    for (long long e = 0; e < npair; e++) {
      int s = (int)std::floor((1.0 + std::sqrt(1.0 + 8.0 * (double)e)) / 2.0);
      while ((long long)s * (s - 1) / 2 > e) s--;
      while ((long long)(s + 1) * s / 2 <= e) s++;
      const int t = (int)(e - (long long)s * (s - 1) / 2);
      const PairFit& p = pr[(size_t)e];
      g.printf("%s\t%s", P.trait_names[(size_t)t].c_str(), P.trait_names[(size_t)s].c_str());
      if (!p.ok) { g.printf("\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\tNA\t0\tNA\n"); continue; }
      if (std::isfinite(p.rg)) g.printf("\t%.6f\t%.6f", p.rg, p.se); else g.printf("\tNA\tNA");
      if (std::isfinite(p.lrt)) g.printf("\t%.3f\t%.4e", p.lrt, p.p); else g.printf("\tNA\tNA");
      g.printf("\t%.6g", p.cg);
      if (std::isfinite(p.re)) g.printf("\t%.6g\t%.6f\t%.6f", p.ce, p.re, p.rp); else g.printf("\tNA\tNA\tNA");
      g.printf("\t%.6f\t%.6f\t%d\t%zu\n", p.h1, p.h2, p.conv ? 1 : 0, p.nb);
    }
    g.close();
  }
  // ---- summary
  size_t ok_u = 0, sig_u = 0, ok_p = 0, na_rg = 0, sig_p = 0, nc = 0;
  VecD hs, ses, rses;
  for (const UniFit& u : uni) if (u.ok) { ok_u++; hs.push_back(u.h2); ses.push_back(u.se); if (u.p < 0.05) sig_u++; if (!u.conv) nc++; }
  for (const PairFit& p : pr) if (p.ok) { ok_p++; if (!std::isfinite(p.rg)) na_rg++; else rses.push_back(p.se); if (p.p < 0.05) sig_p++; if (!p.conv) nc++; }
  auto med = [](VecD v) -> double { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  LOG.info("\nResults (%s)", n_probe == 0 ? "exact REML, full spectrum" : strprintf("Krylov/SLQ, %d probes%s", B_used, n_exact ? "; exact REML where the sample allowed it" : "").c_str());
  if (T <= 10) {
    LOG.info("  %-16s %9s %9s %10s %10s", "trait", "h2", "SE", "LRT", "P");
    for (int t = 0; t < T; t++) { const UniFit& u = uni[(size_t)t]; if (u.ok) LOG.info("  %-16s %9.5f %9.5f %10.3f %10.3e", P.trait_names[(size_t)t].c_str(), u.h2, u.se, u.lrt, u.p); else LOG.info("  %-16s %9s", P.trait_names[(size_t)t].c_str(), "failed"); }
  }
  if (!hs.empty()) {
    VecD h2s = hs;
    std::sort(h2s.begin(), h2s.end());
    LOG.info("  heritability    %zu of %d traits fitted; h2 median %.4f (range %.4f to %.4f), median SE %.4f; %zu with P < 0.05", ok_u, T, med(hs), h2s.front(), h2s.back(), med(ses), sig_u);
  }
  LOG.info("  genetic corr.   %zu of %lld pairs fitted; %zu without rg (a genetic variance at zero); median SE %.4f; %zu with P < 0.05", ok_p, npair, na_rg, med(rses), sig_p);
  if (nc) LOG.warn("%zu fits did not converge (column 'converged' = 0 in the tables)", nc);
  LOG.info("  time            Lanczos %.1f s, %d univariate fits %.2f s, %lld bivariate fits %.2f s; total %.1f s", t_pass + t_orth + t_check, T, t_uni, npair, t_pair, wall_time() - t_start);
  LOG.info("  tables          %s.h2.tsv, %s", out.c_str(), rg_path.c_str());
}

// ----------------------------------------------------------------------------------------------------------------
// The in-sample LD matrix of the loaded variants, adjusted for the model's covariates: G_jk = z_j' M z_k, written as
// correlations (FP32, p x p) with the diagonal of G in the variant list, so that G can be rebuilt exactly.
void write_ld_matrix(Problem& P, const std::string& out) {
  if (!P.geno || !P.eng) fail("--write-ld-matrix requires genotype data");
  if (par::size() > 1) fail("--write-ld-matrix is not supported under MPI");
  const double t0 = wall_time();
  GenoData& g = *P.geno;
  const size_t N = P.N, M = g.M();
  std::vector<size_t> use;
  for (size_t j = 0; j < M; j++) if (g.group[j] >= 0) use.push_back(j);
  const size_t p = use.size();
  if (p == 0) fail("--write-ld-matrix: no variant in the model");
  if (p > 30000) fail("--write-ld-matrix writes a dense %zu x %zu matrix and is limited to 30000 variants: select a region (--chrom, --keep-variants)", p, p);
  for (size_t j : use) if (g.weight[j] != 1.0) fail("--write-ld-matrix needs the standard model (alpha -1, no variant weights)");
  std::vector<float> G(p * p);
  VecD dg(p, 0.0);
  const int CH = 64;
  std::vector<double> E(M * (size_t)CH), V(N * (size_t)CH), Vz(N * (size_t)CH, 0.0);
  for (size_t a0 = 0; a0 < p; a0 += (size_t)CH) {
    const int nc = (int)std::min<size_t>((size_t)CH, p - a0);
    // the genotype columns of this chunk as vectors (second half-pass from unit coefficients), then projected
    std::fill(E.begin(), E.begin() + (long)(M * (size_t)nc), 0.0);
    for (int c = 0; c < nc; c++) E[use[a0 + (size_t)c] * (size_t)nc + (size_t)c] = 1.0;
    PassSpec s2;
    s2.raw = true; s2.n_in = nc; s2.n_out = nc; s2.ext_T = E.data();
    s2.mix.assign((size_t)g.n_groups, std::vector<MixEntry>());
    for (int k = 0; k < g.n_groups; k++) for (int c = 0; c < nc; c++) s2.mix[(size_t)k].push_back({c, c, 1.0});
    P.eng->run(s2, Vz.data(), N, V.data(), N, nullptr);
    for (int c = 0; c < nc; c++) P.proj.apply_trait(0, &V[(size_t)c * N]);
    PassSpec s1;
    s1.raw = true; s1.n_in = nc; s1.collect_T = true;
    PassOut po;
    P.eng->run(s1, V.data(), N, nullptr, N, &po);
    for (size_t k = 0; k < p; k++) for (int c = 0; c < nc; c++) G[k * p + a0 + (size_t)c] = (float)po.T_all[use[k] * (size_t)nc + (size_t)c];
    for (int c = 0; c < nc; c++) dg[a0 + (size_t)c] = po.T_all[use[a0 + (size_t)c] * (size_t)nc + (size_t)c];
  }
  // correlations in place, symmetric: the upper triangle is computed from both halves and mirrored
  for (size_t a = 0; a < p; a++)
    for (size_t b = a; b < p; b++) {
      const double d = std::sqrt(dg[a] * dg[b]);
      const float r = a == b ? 1.f : (d > 0 ? (float)(0.5 * ((double)G[a * p + b] + (double)G[b * p + a]) / d) : 0.f);
      G[a * p + b] = r;
      G[b * p + a] = r;
    }
  FILE* f = fopen((out + ".ld.bin").c_str(), "wb");
  if (!f || fwrite(G.data(), sizeof(float), G.size(), f) != G.size()) fail("cannot write %s.ld.bin", out.c_str());
  fclose(f);
  f = fopen((out + ".ld.snps").c_str(), "w");
  if (!f) fail("cannot write %s.ld.snps", out.c_str());
  fprintf(f, "CHR\tSNP\tBP\tA1\tA2\tFREQ\tSS\n");
  for (size_t k = 0; k < p; k++) {
    const size_t j = use[k];
    fprintf(f, "%s\t%s\t%u\t%s\t%s\t%.6g\t%.9g\n", g.chr[j].c_str(), g.id[j].c_str(), g.pos[j], g.a1[j].c_str(), g.a2[j].c_str(), (double)g.freq[j], dg[k]);
  }
  fclose(f);
  f = fopen((out + ".ld.info").c_str(), "w");
  if (!f) fail("cannot write %s.ld.info", out.c_str());
  fprintf(f, "n\t%zu\ncovariates\t%d\nvariants\t%zu\n", P.nobs[0], P.proj.rank[0], p);
  fclose(f);
  LOG.info("LD matrix of %zu variants (%zu individuals, %d covariate column(s) projected out) written to %s.ld.bin / .ld.snps / .ld.info in %.1f s", p, P.nobs[0], P.proj.rank[0], out.c_str(), wall_time() - t0);
}

// REML from summary statistics and the LD matrix of the same individuals, without genotypes.
// With y the unit-variance phenotype after the covariates and Z the standardised genotypes of the p variants, the
// likelihood needs y'f(K)y and log|gK + rI| for K = Z Z'/p. Both follow from the p x p matrix D = Z'MZ/p (the LD
// matrix) and u = Z'My/sqrt(p) (the z-scores):
//   y'f(K)y = f(0) y'y + u' [(f(D) - f(0)) D^-1] u,     log|gK + rI| = log|gD + rI| + (n - c - p) log r.
// A block-Lanczos run on D from u to exhaustion gives the eigenvalues t_i of D and the coordinates c_i of u, hence the
// rule {node t_i, coordinate c_i / sqrt(t_i)} plus a node at zero with the rest of y'y: the reduced model of the
// genotype analysis, here with the full spectrum, so the fit is exact REML.
void run_ld_reml(const std::string& ss_path, const std::string& ld_prefix, const PairwiseOptions& o, double n_override, const std::string& out) {
  const double t0 = wall_time();
  // ---- variants of the matrix
  GenoData gd;
  std::vector<double> ss;
  {
    std::ifstream in(ld_prefix + ".ld.snps");
    if (!in) fail("cannot open %s.ld.snps", ld_prefix.c_str());
    std::string line;
    std::vector<std::string> tok;
    if (!std::getline(in, line)) fail("%s.ld.snps is empty", ld_prefix.c_str());
    split_ws(line, tok);
    int c_snp = -1, c_a1 = -1, c_a2 = -1, c_ss = -1;
    for (size_t c = 0; c < tok.size(); c++) {
      if (tok[c] == "SNP") c_snp = (int)c;
      else if (tok[c] == "A1") c_a1 = (int)c;
      else if (tok[c] == "A2") c_a2 = (int)c;
      else if (tok[c] == "SS") c_ss = (int)c;
    }
    if (c_snp < 0 || c_a1 < 0 || c_a2 < 0) fail("%s.ld.snps needs a header with SNP, A1 and A2 (SS is optional)", ld_prefix.c_str());
    const size_t need = (size_t)std::max({c_snp, c_a1, c_a2, c_ss}) + 1;
    while (std::getline(in, line)) {
      split_ws(line, tok);
      if (tok.empty()) continue;
      if (tok.size() < need) fail("%s.ld.snps: a row has too few columns", ld_prefix.c_str());
      gd.id.push_back(tok[(size_t)c_snp]); gd.a1.push_back(tok[(size_t)c_a1]); gd.a2.push_back(tok[(size_t)c_a2]);
      double v = NAN;
      if (c_ss >= 0 && (!parse_double(tok[(size_t)c_ss], v) || !(v > 0))) fail("%s.ld.snps: SS must be positive", ld_prefix.c_str());
      ss.push_back(v);
    }
  }
  const size_t p = gd.id.size();
  if (p == 0) fail("%s.ld.snps lists no variant", ld_prefix.c_str());
  gd.vloc.assign(p, 0);
  if (file_size(ld_prefix + ".ld.bin") != p * p * sizeof(float)) fail("%s.ld.bin must hold %zu x %zu FP32 values (the variants of %s.ld.snps)", ld_prefix.c_str(), p, p, ld_prefix.c_str());
  double n_info = 0;
  int c_info = -1;
  {
    std::ifstream in(ld_prefix + ".ld.info");
    std::string key;
    double v;
    while (in >> key >> v) { if (key == "n") n_info = v; else if (key == "covariates") c_info = (int)v; }
  }
  // ---- statistics
  std::vector<double> z, nn;
  SumstatsInfo si = read_sumstats(ss_path, gd, n_override, z, nn);
  std::vector<size_t> use;
  for (size_t j = 0; j < p; j++) if (z[j] == z[j]) use.push_back(j);
  const size_t m = use.size();
  const double Nn = n_info > 0 ? n_info : si.n_median;
  if (!(Nn > 3)) fail("the sample size is unknown: %s has no N column and there is no %s.ld.info (give --sumstats-n)", ss_path.c_str(), ld_prefix.c_str());
  const int c = c_info >= 0 ? c_info : 1;
  const double dof = Nn - c;
  LOG.info("\nREML from summary statistics and LD matrix: %zu variants with statistics (of %zu in the matrix), n = %.0f, %d covariate column(s)", m, p, Nn, c);
  if (n_info > 0 && si.n_median > 0 && std::fabs(si.n_median / n_info - 1.0) > 0.05)
    fail("the statistics come from N ~ %.0f but the LD matrix from %.0f individuals: this analysis needs the LD of the GWAS sample itself", si.n_median, n_info);
  // ---- D and u
  DenseGrm D;
  D.init(m);
  VecD den(m), u(m);
  double tr = 0, sum_chi = 0;
  for (size_t a = 0; a < m; a++) {
    den[a] = ss[use[a]] == ss[use[a]] ? ss[use[a]] : dof;
    const double zj = z[use[a]], nj = nn[use[a]] == nn[use[a]] ? nn[use[a]] : Nn;
    if (!(nj - c - 1 > 0)) fail("variant %s: sample size too small", gd.id[use[a]].c_str());
    u[a] = zj * std::sqrt(den[a] * dof * (nj / Nn) / (nj - c - 1 + zj * zj)) / std::sqrt((double)m);
    tr += den[a] / (double)m;
    sum_chi += zj * zj;
  }
  {
    FILE* f = fopen((ld_prefix + ".ld.bin").c_str(), "rb");
    if (!f) fail("cannot open %s.ld.bin", ld_prefix.c_str());
    std::vector<float> row(p);
    for (size_t a = 0; a < m; a++) {
      if (fseeko(f, (off_t)((uint64_t)use[a] * p * sizeof(float)), SEEK_SET) != 0 || fread(row.data(), sizeof(float), p, f) != p) fail("read error on %s.ld.bin", ld_prefix.c_str());
      for (size_t b = 0; b < m; b++) D.at(a, b) = (float)((double)row[use[b]] * std::sqrt(den[a] * den[b]) / (double)m);
    }
    fclose(f);
  }
  LOG.info("  mean chi2 = %.3f; LD matrix %s in memory", sum_chi / (double)m, fmt_bytes((double)m * (double)m * 4).c_str());
  // ---- spectrum of D and coordinates of u
  KrylovOp op;
  op.n = m; op.dof = m; op.trace = tr;
  op.apply = [&](const double* X, int ncol, double* Y) { D.mul(X, m, ncol, Y, m); };
  op.project = [](double*) {};
  PairwiseOptions eo = o;
  eo.exact = true;
  eo.max_steps = (int)(m / 32) + 64;
  Rules RD;
  VecD th;
  LanczosStats st;
  lanczos_rules(op, u.data(), 1, eo, RD, [](VecD& t, const VecD*) { t.assign(2, NAN); return 0; }, th, st);
  if (!RD.exact) fail("the Lanczos run on the LD matrix did not reach the whole spectrum");
  // ---- the rule in the space of individuals
  Rules R;
  R.exact = true;
  double tmax = 0, inside = 0;
  for (double t : RD.d_node) tmax = std::max(tmax, t);
  // eigenvalues that are zero up to the FP32 rounding of the matrix do not count; the rank cannot exceed the degrees of
  // freedom of the sample, so anything beyond that is rounding too (the eigenvalues come in ascending order)
  size_t rank = 0, skip = 0;
  for (size_t i = 0; i < RD.nd; i++) if (RD.d_node[i] > 3e-6 * tmax) rank++;
  if ((double)rank > dof) { skip = rank - (size_t)dof; if ((double)skip > 0.02 * dof + 8) fail("the LD matrix has rank %zu, above the %.0f degrees of freedom of the sample: it is not the LD of the GWAS individuals", rank, dof); }
  rank = 0;
  for (size_t i = 0; i < RD.nd; i++) {
    const double t = RD.d_node[i], ci = RD.c[i];
    if (!(t > 3e-6 * tmax)) continue;
    if (skip) { skip--; continue; }
    R.d_node.push_back(t); R.c.push_back(ci / std::sqrt(t));
    R.ld_node.push_back(t); R.ld_w.push_back(1.0);
    inside += ci * ci / t;
    rank++;
  }
  double ghost = dof - inside;
  if (ghost < -1e-3 * dof) LOG.warn("the statistics explain more than the phenotypic variance given this LD matrix (ratio %.4f): statistics and LD are not from the same individuals and covariates", inside / dof);
  ghost = std::max(ghost, 0.0);
  R.d_node.push_back(0.0); R.c.push_back(std::sqrt(ghost));
  R.ld_node.push_back(0.0); R.ld_w.push_back(dof - (double)rank);
  R.ld_probe.assign(R.ld_node.size(), 0);
  R.nd = R.d_node.size();
  LOG.info("  rank of the LD matrix %zu; share of the phenotypic sum of squares in the span of these variants %.4f", rank, inside / dof);
  // ---- fit
  SmallEval ev(R, 0, -1, 0.0);
  ModelSpec s1;
  s1.init(1, 1);
  FitOptions ff;
  ff.verbose = false; ff.want_logl = true; ff.maxit = o.fit_maxit; ff.tol = o.fit_tol; ff.constrain = o.constrain;
  FitResult fr = reml_fit(s1, ev, {0.5, 0.5}, ff);
  double h2 = NAN, lrt = NAN, pv = NAN, l0 = NAN;
  const double se = delta_se([](const VecD& x) { return x[0] / (x[0] + x[1]); }, fr.theta, fr.cov, &h2);
  if (o.lrt) {
    ModelSpec s0 = s1;
    s0.fix(0, 0, 0, 0.0);
    FitResult f0 = reml_fit(s0, ev, {0.0, fr.theta[0] + fr.theta[1]}, ff);
    l0 = f0.logl;
    if (std::isfinite(f0.logl) && std::isfinite(fr.logl)) { lrt = std::max(0.0, 2 * (fr.logl - f0.logl)); pv = 0.5 * chi2_sf(lrt, 1.0); }
  }
  auto sd = [&](int i) { const double v = fr.cov((size_t)i, (size_t)i); return v > 0 ? std::sqrt(v) : 0.0; };
  double vp = NAN;
  const double vp_se = delta_se([](const VecD& x) { return x[0] + x[1]; }, fr.theta, fr.cov, &vp);
  FILE* f = fopen((out + ".hsq").c_str(), "w");
  if (!f) fail("cannot write %s.hsq", out.c_str());
  fprintf(f, "Source\tVariance\tSE\nV(G)\t%.6f\t%.6f\nV(e)\t%.6f\t%.6f\nVp\t%.6f\t%.6f\nV(G)/Vp\t%.6f\t%.6f\nlogL\t%.3f\n", fr.theta[0], sd(0), fr.theta[1], sd(1), vp, vp_se, h2, se, fr.logl);
  if (std::isfinite(lrt)) fprintf(f, "logL0\t%.3f\nLRT\t%.3f\ndf\t1\nPval\t%.4e\n", l0, lrt, pv);
  fprintf(f, "n\t%.0f\n", Nn);
  fclose(f);
  LOG.info("\nResults (summary statistics and LD matrix, exact REML%s)", fr.converged ? "" : "; NOT CONVERGED");
  LOG.info("  %-15s %12s %12s", "quantity", "estimate", "SE");
  LOG.info("  %-15s %12.6f %12.6f", "vg", fr.theta[0], sd(0));
  LOG.info("  %-15s %12.6f %12.6f", "ve", fr.theta[1], sd(1));
  LOG.info("  %-15s %12.6f %12.6f", "vp", vp, vp_se);
  LOG.info("  %-15s %12.6f %12.6f", "h2", h2, se);
  if (std::isfinite(lrt)) LOG.info("  %-15s LRT %.3f, df 1, P %.4e", "test of h2 = 0", lrt, pv);
  LOG.info("  %-15s variances of a trait with unit variance after the covariates; logL up to a constant", "scale");
  LOG.info("  file            %s.hsq (%.1f s, of which %.1f s in %d products with the LD matrix)", out.c_str(), wall_time() - t0, st.t_pass, st.steps);
}

}  // namespace streml
