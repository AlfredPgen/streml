// streml - small dense linear algebra (self-contained; no BLAS/LAPACK dependency)
#pragma once
#include "util.hpp"

namespace streml {

struct Mat {  // row-major dense double matrix
  size_t r = 0, c = 0;
  std::vector<double> a;
  Mat() {}
  Mat(size_t r_, size_t c_, double v = 0.0) : r(r_), c(c_), a(r_ * c_, v) {}
  void assign(size_t r_, size_t c_, double v = 0.0) { r = r_; c = c_; a.assign(r_ * c_, v); }
  inline double& operator()(size_t i, size_t j) { return a[i * c + j]; }
  inline double operator()(size_t i, size_t j) const { return a[i * c + j]; }
  double* row(size_t i) { return &a[i * c]; }
  const double* row(size_t i) const { return &a[i * c]; }
  static Mat identity(size_t n) { Mat m(n, n); for (size_t i = 0; i < n; i++) m(i, i) = 1; return m; }
};

Mat matmul(const Mat& A, const Mat& B);
Mat transpose(const Mat& A);
VecD matvec(const Mat& A, const VecD& x);

// Cholesky A = L L^T in place (lower triangle; upper left untouched). Returns false if not PD.
bool cholesky(Mat& A);
void chol_solve(const Mat& L, double* b);                  // solves (L L^T) x = b in place
bool sym_inverse(Mat& A, double* logdet = nullptr);        // in-place inverse of SPD matrix (full symmetric result)
bool sym_solve(const Mat& A, const VecD& b, VecD& x);      // SPD solve; false if not PD
// Symmetric pseudo-inverse via eigen-decomposition (for possibly singular / indefinite matrices)
Mat sym_pinv(const Mat& A, double rel_tol = 1e-10);
// Symmetric eigen-decomposition (Householder tridiagonalisation + implicit QL). Eigenvalues ascending,
// eigenvectors in the columns of V.
void sym_eigen(const Mat& A, VecD& evals, Mat& V);
// Symmetric tridiagonal: diag d (n), off-diag e (n-1). Returns eigenvalues and first components of eigenvectors.
void tridiag_eigen(const VecD& d, const VecD& e, VecD& evals, VecD& first_comp);
// Symmetric band matrix with half-bandwidth bw, given by its lower band lb[j * (bw + 1) + d] = A(j + d, j).
// Returns the eigenvalues (ascending) and replaces the n x r matrix C by U' C (row k belongs to eigenvalue k),
// without forming the eigenvectors: O(n^2 (bw + r)) operations.
void band_eigen_rows(const std::vector<double>& lb, size_t n, size_t bw, Mat& C, VecD& evals);
// Nearest-PSD "bending": clip eigenvalues at eps*max(diag); returns the number of clipped eigenvalues.
int bend_psd(Mat& A, double eps = 1e-6);
double sym_min_eig(const Mat& A);

// ---- tall-skinny helpers on column-major (n x r, leading dimension ld) arrays, threaded ----
// C[:, q] -= sum_k A[:, k] * H(k, q)   (C: n x rc, A: n x ra, H: ra x rc)
void tall_sub_mul(double* C, size_t ldc, const double* A, size_t lda, size_t n, int ra, const Mat& H, int rc);
void tall_gram(const double* A, size_t n, size_t ld, int r, Mat& G);                       // G = A^T A
void tall_cross(const double* A, const double* B, size_t n, size_t lda, size_t ldb, int ra, int rb, Mat& G);  // A^T B
void tall_mul_small(double* A, size_t n, size_t ld, int r, const Mat& S, int rout);        // A <- A * S (r x rout)
// Orthonormalise columns (CholeskyQR2 with a Gram-Schmidt fallback). Returns numerical rank; columns
// beyond the rank are zeroed.
int tall_orthonormalize(double* A, size_t n, size_t ld, int r);
double dot(const double* a, const double* b, size_t n);
void axpy(double alpha, const double* x, double* y, size_t n);

// ---- special functions ----
double norm_pdf(double x);
double norm_cdf(double x);
double norm_ppf(double p);
double chi2_sf(double x, double df);
// p-value for LRT of a variance component on the boundary: 0.5*chi2_1 mixture
inline double lrt_pval_mix(double lrt) { return lrt <= 0 ? 0.5 : 0.5 * chi2_sf(lrt, 1.0); }

}  // namespace streml
