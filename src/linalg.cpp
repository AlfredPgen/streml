#include "linalg.hpp"
#include <algorithm>
#include <numeric>

namespace streml {

Mat matmul(const Mat& A, const Mat& B) {
  if (A.c != B.r) fail("matmul: dimension mismatch");
  Mat C(A.r, B.c);
  for (size_t i = 0; i < A.r; i++)
    for (size_t k = 0; k < A.c; k++) {
      double a = A(i, k);
      if (a == 0) continue;
      const double* b = B.row(k);
      double* c = C.row(i);
      for (size_t j = 0; j < B.c; j++) c[j] += a * b[j];
    }
  return C;
}
Mat transpose(const Mat& A) {
  Mat T(A.c, A.r);
  for (size_t i = 0; i < A.r; i++) for (size_t j = 0; j < A.c; j++) T(j, i) = A(i, j);
  return T;
}
VecD matvec(const Mat& A, const VecD& x) {
  VecD y(A.r, 0.0);
  for (size_t i = 0; i < A.r; i++) { double s = 0; const double* a = A.row(i); for (size_t j = 0; j < A.c; j++) s += a[j] * x[j]; y[i] = s; }
  return y;
}

bool cholesky(Mat& A) {
  size_t n = A.r;
  for (size_t j = 0; j < n; j++) {
    double* aj = A.row(j);
    double d = aj[j];
#pragma omp simd reduction(- : d)
    for (size_t k = 0; k < j; k++) d -= aj[k] * aj[k];
    if (!(d > 0) || !std::isfinite(d)) return false;
    d = std::sqrt(d);
    aj[j] = d;
    double inv = 1.0 / d;
#pragma omp parallel for schedule(static) if (n - j > 256)
    for (size_t i = j + 1; i < n; i++) {
      double* ai = A.row(i);
      double s = ai[j];
#pragma omp simd reduction(- : s)
      for (size_t k = 0; k < j; k++) s -= ai[k] * aj[k];
      ai[j] = s * inv;
    }
  }
  return true;
}
void chol_solve(const Mat& L, double* b) {
  size_t n = L.r;
  for (size_t i = 0; i < n; i++) {
    const double* li = L.row(i);
    double s = b[i];
    for (size_t k = 0; k < i; k++) s -= li[k] * b[k];
    b[i] = s / li[i];
  }
  for (size_t ii = n; ii-- > 0;) {
    double s = b[ii];
    for (size_t k = ii + 1; k < n; k++) s -= L(k, ii) * b[k];
    b[ii] = s / L(ii, ii);
  }
}
bool sym_inverse(Mat& A, double* logdet) {
  size_t n = A.r;
  if (!cholesky(A)) return false;
  if (logdet) { double s = 0; for (size_t i = 0; i < n; i++) s += std::log(A(i, i)); *logdet = 2 * s; }
  // Linv (lower triangular) by a row recurrence, parallel over column chunks:
  //   Linv[i][c] = (delta_ic - sum_{k<i} L[i][k] Linv[k][c]) / L[i][i]
  Mat Li(n, n);
  const size_t CHK = 64;
#pragma omp parallel for schedule(dynamic, 1) if (n > 256)
  for (size_t c0 = 0; c0 < n; c0 += CHK) {
    size_t c1 = std::min(n, c0 + CHK);
    for (size_t i = c0; i < n; i++) {
      const double* li = A.row(i);
      double* out = Li.row(i);
      size_t ce = std::min(c1, i + 1);
      for (size_t c = c0; c < ce; c++) out[c] = (c == i) ? 1.0 : 0.0;
      for (size_t k = c0; k < i; k++) {
        const double lik = li[k];
        if (lik == 0) continue;
        const double* rk = Li.row(k);
        size_t ke = std::min(ce, k + 1);
#pragma omp simd
        for (size_t c = c0; c < ke; c++) out[c] -= lik * rk[c];
      }
      const double inv = 1.0 / li[i];
      for (size_t c = c0; c < ce; c++) out[c] *= inv;
    }
  }
  // A^{-1} = Linv^T Linv : (i,j) = sum_{k>=max(i,j)} Linv[k][i] Linv[k][j]; accumulate rank-1 row updates per column chunk
  for (size_t i = 0; i < n; i++) memset(A.row(i), 0, n * sizeof(double));
#pragma omp parallel for schedule(dynamic, 1) if (n > 256)
  for (size_t c0 = 0; c0 < n; c0 += CHK) {
    size_t c1 = std::min(n, c0 + CHK);
    for (size_t k = c0; k < n; k++) {
      const double* rk = Li.row(k);
      size_t ce = std::min(c1, k + 1);
      for (size_t i = c0; i < ce; i++) {
        const double v = rk[i];
        if (v == 0) continue;
        double* ai = A.row(i);
        // j ranges over i..k
#pragma omp simd
        for (size_t j = i; j <= k; j++) ai[j] += v * rk[j];
      }
    }
  }
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < i; j++) A(i, j) = A(j, i);
  return true;
}
bool sym_solve(const Mat& A, const VecD& b, VecD& x) {
  Mat L = A;
  if (!cholesky(L)) return false;
  x = b;
  chol_solve(L, x.data());
  return true;
}

static void tred2(size_t n, Mat& V, VecD& d, VecD& e) {
  for (size_t j = 0; j < n; j++) d[j] = V(n - 1, j);
  for (size_t i = n - 1; i > 0; i--) {
    double scale = 0, h = 0;
    for (size_t k = 0; k < i; k++) scale += std::fabs(d[k]);
    if (scale == 0.0) {
      e[i] = d[i - 1];
      for (size_t j = 0; j < i; j++) { d[j] = V(i - 1, j); V(i, j) = 0; V(j, i) = 0; }
    } else {
      for (size_t k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
      double f = d[i - 1], g = std::sqrt(h);
      if (f > 0) g = -g;
      e[i] = scale * g; h -= f * g; d[i - 1] = f - g;
      for (size_t j = 0; j < i; j++) e[j] = 0;
      for (size_t j = 0; j < i; j++) {
        f = d[j]; V(j, i) = f; g = e[j] + V(j, j) * f;
        for (size_t k = j + 1; k < i; k++) { g += V(k, j) * d[k]; e[k] += V(k, j) * f; }
        e[j] = g;
      }
      f = 0;
      for (size_t j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
      double hh = f / (h + h);
      for (size_t j = 0; j < i; j++) e[j] -= hh * d[j];
      for (size_t j = 0; j < i; j++) {
        f = d[j]; g = e[j];
        for (size_t k = j; k < i; k++) V(k, j) -= (f * e[k] + g * d[k]);
        d[j] = V(i - 1, j); V(i, j) = 0;
      }
    }
    d[i] = h;
  }
  for (size_t i = 0; i + 1 < n; i++) {
    V(n - 1, i) = V(i, i); V(i, i) = 1.0;
    double h = d[i + 1];
    if (h != 0.0) {
      for (size_t k = 0; k <= i; k++) d[k] = V(k, i + 1) / h;
      for (size_t j = 0; j <= i; j++) {
        double g = 0;
        for (size_t k = 0; k <= i; k++) g += V(k, i + 1) * V(k, j);
        for (size_t k = 0; k <= i; k++) V(k, j) -= g * d[k];
      }
    }
    for (size_t k = 0; k <= i; k++) V(k, i + 1) = 0;
  }
  for (size_t j = 0; j < n; j++) { d[j] = V(n - 1, j); V(n - 1, j) = 0; }
  V(n - 1, n - 1) = 1.0; e[0] = 0;
}
// implicit QL on tridiagonal (d, e with e[0] unused on input convention of tred2); V accumulates rotations
static void tql2(size_t n, Mat& V, VecD& d, VecD& e, size_t vrows) {
  for (size_t i = 1; i < n; i++) e[i - 1] = e[i];
  e[n - 1] = 0;
  double f = 0, tst1 = 0;
  const double eps = 2.220446049250313e-16;
  for (size_t l = 0; l < n; l++) {
    tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
    size_t m = l;
    while (m < n) { if (std::fabs(e[m]) <= eps * tst1) break; m++; }
    if (m >= n) m = n - 1;
    if (m > l) {
      int iter = 0;
      do {
        if (++iter > 300) break;
        double g = d[l], p = (d[l + 1] - g) / (2.0 * e[l]), r = std::hypot(p, 1.0);
        if (p < 0) r = -r;
        d[l] = e[l] / (p + r); d[l + 1] = e[l] * (p + r);
        double dl1 = d[l + 1], h = g - d[l];
        for (size_t i = l + 2; i < n; i++) d[i] -= h;
        f += h;
        p = d[m];
        double c = 1, c2 = c, c3 = c, el1 = e[l + 1], s = 0, s2 = 0;
        for (size_t ii = m; ii-- > l;) {
          size_t i = ii;
          c3 = c2; c2 = c; s2 = s;
          g = c * e[i]; h = c * p; r = std::hypot(p, e[i]);
          e[i + 1] = s * r; s = e[i] / r; c = p / r; p = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);
          for (size_t k = 0; k < vrows; k++) {
            h = V(k, i + 1);
            V(k, i + 1) = s * V(k, i) + c * h;
            V(k, i) = c * V(k, i) - s * h;
          }
        }
        p = -s * s2 * c3 * el1 * e[l] / dl1;
        e[l] = s * p; d[l] = c * p;
      } while (std::fabs(e[l]) > eps * tst1);
    }
    d[l] = d[l] + f; e[l] = 0;
  }
}
static void sort_eig(size_t n, VecD& d, Mat& V, size_t vrows) {
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
  VecD d2(n);
  Mat V2(vrows, n);
  for (size_t j = 0; j < n; j++) { d2[j] = d[idx[j]]; for (size_t k = 0; k < vrows; k++) V2(k, j) = V(k, idx[j]); }
  d.swap(d2);
  V.a.swap(V2.a);
}
void sym_eigen(const Mat& A, VecD& evals, Mat& V) {
  size_t n = A.r;
  if (A.c != n) fail("sym_eigen: matrix not square");
  evals.assign(n, 0.0);
  V = A;
  if (n == 0) return;
  if (n == 1) { evals[0] = A(0, 0); V(0, 0) = 1; return; }
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < i; j++) { double s = 0.5 * (V(i, j) + V(j, i)); V(i, j) = s; V(j, i) = s; }
  VecD e(n, 0.0);
  tred2(n, V, evals, e);
  tql2(n, V, evals, e, n);
  sort_eig(n, evals, V, n);
}
void tridiag_eigen(const VecD& d, const VecD& e, VecD& evals, VecD& first_comp) {
  size_t n = d.size();
  evals = d;
  first_comp.assign(n, 0.0);
  if (n == 0) return;
  if (n == 1) { first_comp[0] = 1; return; }
  // only the first row of the eigenvector matrix is tracked
  Mat V(1, n);
  V(0, 0) = 1.0;
  VecD ee(n, 0.0);
  for (size_t i = 1; i < n; i++) ee[i] = e[i - 1];
  tql2(n, V, evals, ee, 1);
  sort_eig(n, evals, V, 1);
  for (size_t j = 0; j < n; j++) first_comp[j] = V(0, j);
}
// Schwarz reduction of the band to tridiagonal form by plane rotations, each also applied to two rows of C, followed by
// implicit QL on the tridiagonal matrix with the rotations again applied to rows of C.
void band_eigen_rows(const std::vector<double>& lb, size_t n, size_t bw, Mat& C, VecD& evals) {
  if (C.r != n) fail("band_eigen_rows: C must have n rows");
  const size_t r = C.c;
  evals.assign(n, 0.0);
  if (n == 0) return;
  bw = std::min(bw, n - 1);
  VecD d(n), e(n, 0.0);
  // the rotations never read C: they are queued and applied to it in batches, in parallel over blocks of columns
  struct Rot { size_t p; double c, s; };
  std::vector<Rot> rots;
  const size_t RQ = 8192, CB = 96;
  rots.reserve(RQ);
  auto flush = [&]() {
    if (rots.empty() || r == 0) { rots.clear(); return; }
    const size_t nb = (r + CB - 1) / CB;
#pragma omp parallel for schedule(dynamic, 1) if (nb >= 4 && rots.size() >= 256)
    for (size_t b = 0; b < nb; b++) {
      const size_t t0 = b * CB, len = std::min(CB, r - t0);
      for (const Rot& x : rots) {
        double* cp = C.row(x.p) + t0;
        double* cq = C.row(x.p + 1) + t0;
        const double c = x.c, s = x.s;
#pragma omp simd
        for (size_t t = 0; t < len; t++) { const double a = cp[t], bb = cq[t]; cp[t] = c * a + s * bb; cq[t] = c * bb - s * a; }
      }
    }
    rots.clear();
  };
  if (bw <= 1) {
    for (size_t j = 0; j < n; j++) { d[j] = lb[j * (bw + 1)]; if (bw == 1 && j + 1 < n) e[j] = lb[j * 2 + 1]; }
  } else {
    // both triangles, one extra diagonal on each side for the bulge: R[i * W + (j - i + w)] = A(i, j)
    const size_t w = bw + 1, W = 2 * w + 1;
    std::vector<double> R(n * W, 0.0);
    for (size_t j = 0; j < n; j++)
      for (size_t dd = 0; dd <= bw && j + dd < n; dd++) {
        const double v = lb[j * (bw + 1) + dd];
        R[(j + dd) * W + (w - dd)] = v;
        R[j * W + (w + dd)] = v;
      }
    auto rotate = [&](size_t p, double c, double s) {
      const size_t q = p + 1;
      const size_t jlo = q >= w ? q - w : 0, jhi = std::min(n - 1, p + w);
      double* rp = &R[p * W];
      double* rq = &R[q * W];
      // rows p and q over the columns both of them store
      {
        double* xp = rp + (jlo + w - p);
        double* xq = rq + (jlo + w - q);
        const size_t len = jhi - jlo + 1;
#pragma omp simd
        for (size_t t = 0; t < len; t++) { const double a = xp[t], b = xq[t]; xp[t] = c * a + s * b; xq[t] = c * b - s * a; }
      }
      // columns p and q: two neighbouring entries of every row in reach
      for (size_t i = jlo; i <= jhi; i++) {
        double* x = &R[i * W + (p + w - i)];
        const double a = x[0], b = x[1];
        x[0] = c * a + s * b;
        x[1] = c * b - s * a;
      }
      rots.push_back({p, c, s});
      if (rots.size() >= RQ) flush();
    };
    auto at = [&](size_t i, size_t j) -> double& { return R[i * W + (j + w - i)]; };
    for (size_t k = 0; k + 2 < n; k++) {
      for (size_t l = std::min(bw, n - 1 - k); l >= 2; l--) {
        size_t p = k + l - 1, col = k;
        // remove A(p + 1, col), then chase the entry this creates one band width further down until it leaves the matrix
        for (;;) {
          const double x = at(p, col), y = at(p + 1, col);
          if (y != 0.0) {
            const double h = std::hypot(x, y);
            rotate(p, x / h, y / h);
            at(p + 1, col) = 0.0;
            at(col, p + 1) = 0.0;
          }
          if (p + 1 + bw >= n) break;
          col = p;
          p = p + bw;
        }
      }
    }
    for (size_t i = 0; i < n; i++) { d[i] = R[i * W + w]; if (i + 1 < n) e[i] = R[(i + 1) * W + (w - 1)]; }
  }
  // implicit QL (the recurrences of tql2) with e[i] = A(i + 1, i); rotations act on rows i and i + 1 of C
  double f = 0, tst1 = 0;
  const double eps = 2.220446049250313e-16;
  for (size_t l = 0; l < n; l++) {
    tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
    size_t m = l;
    while (m < n) { if (std::fabs(e[m]) <= eps * tst1) break; m++; }
    if (m >= n) m = n - 1;
    if (m > l) {
      int iter = 0;
      do {
        if (++iter > 300) break;
        double g = d[l], p = (d[l + 1] - g) / (2.0 * e[l]), rr = std::hypot(p, 1.0);
        if (p < 0) rr = -rr;
        d[l] = e[l] / (p + rr); d[l + 1] = e[l] * (p + rr);
        double dl1 = d[l + 1], h = g - d[l];
        for (size_t i = l + 2; i < n; i++) d[i] -= h;
        f += h;
        p = d[m];
        double c = 1, c2 = c, c3 = c, el1 = e[l + 1], s = 0, s2 = 0;
        for (size_t ii = m; ii-- > l;) {
          const size_t i = ii;
          c3 = c2; c2 = c; s2 = s;
          g = c * e[i]; h = c * p; rr = std::hypot(p, e[i]);
          e[i + 1] = s * rr; s = e[i] / rr; c = p / rr; p = c * d[i] - s * g;
          d[i + 1] = h + s * (c * g + s * d[i]);
          rots.push_back({i, c, -s});
          if (rots.size() >= RQ) flush();
        }
        p = -s * s2 * c3 * el1 * e[l] / dl1;
        e[l] = s * p; d[l] = c * p;
      } while (std::fabs(e[l]) > eps * tst1);
    }
    d[l] = d[l] + f; e[l] = 0;
  }
  flush();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
  Mat C2(n, r);
  for (size_t k = 0; k < n; k++) { evals[k] = d[idx[k]]; if (r) memcpy(C2.row(k), C.row(idx[k]), r * sizeof(double)); }
  C.a.swap(C2.a);
}
Mat sym_pinv(const Mat& A, double rel_tol) {
  size_t n = A.r;
  VecD ev; Mat V;
  sym_eigen(A, ev, V);
  double mx = 0;
  for (double x : ev) mx = std::max(mx, std::fabs(x));
  Mat R(n, n);
  for (size_t k = 0; k < n; k++) {
    if (std::fabs(ev[k]) <= rel_tol * mx) continue;
    double inv = 1.0 / ev[k];
    for (size_t i = 0; i < n; i++) { double vi = V(i, k) * inv; for (size_t j = 0; j < n; j++) R(i, j) += vi * V(j, k); }
  }
  return R;
}
int bend_psd(Mat& A, double eps) {
  size_t n = A.r;
  VecD ev; Mat V;
  sym_eigen(A, ev, V);
  double mxd = 0;
  for (size_t i = 0; i < n; i++) mxd = std::max(mxd, std::fabs(A(i, i)));
  double floor_v = eps * (mxd > 0 ? mxd : 1.0);
  int clipped = 0;
  for (size_t k = 0; k < n; k++) if (ev[k] < floor_v) { ev[k] = floor_v; clipped++; }
  if (!clipped) return 0;
  Mat R(n, n);
  for (size_t k = 0; k < n; k++)
    for (size_t i = 0; i < n; i++) { double vi = V(i, k) * ev[k]; for (size_t j = 0; j < n; j++) R(i, j) += vi * V(j, k); }
  A = R;
  return clipped;
}
double sym_min_eig(const Mat& A) {
  VecD ev; Mat V;
  sym_eigen(A, ev, V);
  return ev.empty() ? 0.0 : ev[0];
}

double dot(const double* a, const double* b, size_t n) {
  double s = 0;
  // a fork/join costs more than a serial pass over ~1e5 doubles when idle threads sleep
#pragma omp parallel for simd reduction(+ : s) schedule(static) if (n > 100000)
  for (size_t i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
void axpy(double alpha, const double* x, double* y, size_t n) {
#pragma omp parallel for schedule(static) if (n > 100000)
  for (size_t i = 0; i < n; i++) y[i] += alpha * x[i];
}
void tall_cross(const double* A, const double* B, size_t n, size_t lda, size_t ldb, int ra, int rb, Mat& G) {
  G.assign((size_t)ra, (size_t)rb);
  const size_t CH = 2048;
  size_t nch = (n + CH - 1) / CH;
#pragma omp parallel
  {
    std::vector<double> loc((size_t)ra * rb, 0.0);
#pragma omp for schedule(static) nowait
    for (size_t c = 0; c < nch; c++) {
      size_t i0 = c * CH, i1 = std::min(n, i0 + CH);
      for (int a = 0; a < ra; a++) {
        const double* pa = A + (size_t)a * lda;
        for (int b = 0; b < rb; b++) {
          const double* pb = B + (size_t)b * ldb;
          double s = 0;
#pragma omp simd reduction(+ : s)
          for (size_t i = i0; i < i1; i++) s += pa[i] * pb[i];
          loc[(size_t)a * rb + b] += s;
        }
      }
    }
#pragma omp critical
    for (size_t k = 0; k < loc.size(); k++) G.a[k] += loc[k];
  }
}
// C[:, q] -= sum_k A[:, k] * H(k, q), in cache-sized row chunks with unit-stride inner loops
void tall_sub_mul(double* C, size_t ldc, const double* A, size_t lda, size_t n, int ra, const Mat& H, int rc) {
  const size_t CH = 1024;
  const size_t nch = (n + CH - 1) / CH;
#pragma omp parallel for schedule(static)
  for (size_t c = 0; c < nch; c++) {
    const size_t i0 = c * CH, i1 = std::min(n, i0 + CH);
    for (int q = 0; q < rc; q++) {
      double* pc = C + (size_t)q * ldc;
      for (int k = 0; k < ra; k++) {
        const double h = H((size_t)k, (size_t)q);
        if (h == 0) continue;
        const double* pa = A + (size_t)k * lda;
#pragma omp simd
        for (size_t i = i0; i < i1; i++) pc[i] -= h * pa[i];
      }
    }
  }
}
void tall_gram(const double* A, size_t n, size_t ld, int r, Mat& G) {
  tall_cross(A, A, n, ld, ld, r, r, G);
  for (int i = 0; i < r; i++) for (int j = 0; j < i; j++) { double s = 0.5 * (G(i, j) + G(j, i)); G(i, j) = s; G(j, i) = s; }
}
void tall_mul_small(double* A, size_t n, size_t ld, int r, const Mat& S, int rout) {
  if (rout > r) fail("tall_mul_small: rout > r unsupported");
  const size_t CH = 512;
  const size_t nch = (n + CH - 1) / CH;
#pragma omp parallel
  {
    std::vector<double> tmp((size_t)r * CH);
#pragma omp for schedule(static)
    for (size_t c = 0; c < nch; c++) {
      const size_t i0 = c * CH, m = std::min(n, i0 + CH) - i0;
      for (int k = 0; k < r; k++) memcpy(&tmp[(size_t)k * CH], A + (size_t)k * ld + i0, m * sizeof(double));
      for (int j = 0; j < r; j++) {
        double* dst = A + (size_t)j * ld + i0;
        for (size_t i = 0; i < m; i++) dst[i] = 0;
        if (j >= rout) continue;
        for (int k = 0; k < r; k++) {
          const double sv = S((size_t)k, (size_t)j);
          if (sv == 0) continue;
          const double* src = &tmp[(size_t)k * CH];
#pragma omp simd
          for (size_t i = 0; i < m; i++) dst[i] += sv * src[i];
        }
      }
    }
  }
}
int tall_orthonormalize(double* A, size_t n, size_t ld, int r) {
  // Fast path: Cholesky-QR applied twice (two Gram matrices + two block updates = 4 parallel sweeps, whatever r is).
  // It yields the same Q as Gram-Schmidt and is used only when no column loses more than 5 digits against the
  // preceding ones; otherwise (and for dependent or zero columns) the column-by-column path below decides what to drop.
  if (r >= 2 && n >= 2048) {
    Mat G;
    tall_gram(A, n, ld, r, G);
    auto chol_upper_inv = [r](const Mat& Gm, Mat& Rinv, double tol) {
      // G = R'R (R upper); returns false when a pivot falls below tol * G_jj; Rinv = R^-1 (upper)
      Mat R((size_t)r, (size_t)r);
      for (int j = 0; j < r; j++) {
        double d = Gm((size_t)j, (size_t)j);
        for (int k = 0; k < j; k++) d -= R((size_t)k, (size_t)j) * R((size_t)k, (size_t)j);
        if (!(Gm((size_t)j, (size_t)j) > 0) || !(d > tol * Gm((size_t)j, (size_t)j))) return false;
        R((size_t)j, (size_t)j) = std::sqrt(d);
        for (int c = j + 1; c < r; c++) {
          double v = Gm((size_t)j, (size_t)c);
          for (int k = 0; k < j; k++) v -= R((size_t)k, (size_t)j) * R((size_t)k, (size_t)c);
          R((size_t)j, (size_t)c) = v / R((size_t)j, (size_t)j);
        }
      }
      Rinv.assign((size_t)r, (size_t)r);
      for (int c = 0; c < r; c++) {
        Rinv((size_t)c, (size_t)c) = 1.0 / R((size_t)c, (size_t)c);
        for (int i = c - 1; i >= 0; i--) {
          double v = 0;
          for (int k = i + 1; k <= c; k++) v += R((size_t)i, (size_t)k) * Rinv((size_t)k, (size_t)c);
          Rinv((size_t)i, (size_t)c) = -v / R((size_t)i, (size_t)i);
        }
      }
      return true;
    };
    Mat Ri;
    if (chol_upper_inv(G, Ri, 1e-10)) {
      tall_mul_small(A, n, ld, r, Ri, r);
      tall_gram(A, n, ld, r, G);
      if (chol_upper_inv(G, Ri, 0.25)) {
        tall_mul_small(A, n, ld, r, Ri, r);
        return r;
      }
      // (cannot happen for well-conditioned input; the Gram-Schmidt path below repairs A in any case)
    }
  }
  // Two rounds of modified Gram-Schmidt (robust; r is small relative to n)
  int rank = 0;
  for (int j = 0; j < r; j++) {
    double* aj = A + (size_t)j * ld;
    double n0 = std::sqrt(dot(aj, aj, n));
    for (int pass = 0; pass < 2; pass++)
      for (int k = 0; k < j; k++) {
        const double* ak = A + (size_t)k * ld;
        double nk = dot(ak, ak, n);
        if (nk == 0) continue;
        double p = dot(ak, aj, n);
        axpy(-p, ak, aj, n);
      }
    double n1 = std::sqrt(dot(aj, aj, n));
    if (!(n1 > 1e-10 * (n0 > 0 ? n0 : 1.0)) || n0 == 0) {
#pragma omp parallel for schedule(static) if (n > 100000)
      for (size_t i = 0; i < n; i++) aj[i] = 0;
    } else {
      double inv = 1.0 / n1;
#pragma omp parallel for schedule(static) if (n > 100000)
      for (size_t i = 0; i < n; i++) aj[i] *= inv;
      rank++;
    }
  }
  return rank;
}

double norm_pdf(double x) { return 0.3989422804014327 * std::exp(-0.5 * x * x); }
double norm_cdf(double x) { return 0.5 * std::erfc(-x * 0.7071067811865476); }
double norm_ppf(double p) {  // Acklam's rational approximation + one Halley refinement
  if (p <= 0) return -INFINITY;
  if (p >= 1) return INFINITY;
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
  double q, r, x;
  if (p < 0.02425) {
    q = std::sqrt(-2 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - 0.02425) {
    q = p - 0.5; r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    q = std::sqrt(-2 * std::log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  double e = norm_cdf(x) - p, u = e * 2.5066282746310002 * std::exp(0.5 * x * x);
  return x - u / (1 + 0.5 * x * u);
}
// regularised upper incomplete gamma Q(a, x)
static double gamma_q(double a, double x) {
  if (x <= 0) return 1.0;
  double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; n++) { ap += 1; del *= x / ap; sum += del; if (std::fabs(del) < std::fabs(sum) * 1e-16) break; }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
  for (int i = 1; i < 1000; i++) {
    double an = -i * (i - a);
    b += 2; d = an * d + b; if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-16) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}
double chi2_sf(double x, double df) {
  if (x <= 0) return 1.0;
  if (df == 1.0) return std::erfc(std::sqrt(0.5 * x));
  return gamma_q(0.5 * df, 0.5 * x);
}

}  // namespace streml
