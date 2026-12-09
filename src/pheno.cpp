#include "pheno.hpp"
#include <fstream>

namespace streml {

bool IdTable::load(const std::string& path, size_t min_value_cols) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  size_t ln = 0;
  ncol = 0;
  while (std::getline(in, line)) {
    ln++;
    split_ws(line, tok);
    if (tok.empty()) continue;
    if (ids.empty() && colnames.empty() && (tok[0] == "FID" || tok[0] == "#FID" || tok[0] == "#IID" || tok[0] == "IID")) {
      size_t skip = (tok[0] == "#IID" || tok[0] == "IID") ? 1 : 2;
      if (skip == 1) fail("%s: header must start with FID IID", path.c_str());
      colnames.assign(tok.begin() + (long)skip, tok.end());
      continue;
    }
    if (tok.size() < 2 + min_value_cols) fail("%s line %zu: expected at least %zu columns", path.c_str(), ln, 2 + min_value_cols);
    if (ncol == 0) ncol = tok.size() - 2;
    else if (tok.size() - 2 != ncol) fail("%s line %zu: inconsistent number of columns", path.c_str(), ln);
    SampleId s{tok[0], tok[1]};
    std::string k = id_key(s);
    if (index.count(k)) continue;  // first occurrence wins
    index[k] = ids.size();
    ids.push_back(s);
    rows.emplace_back(tok.begin() + 2, tok.end());
  }
  if (!colnames.empty() && colnames.size() != ncol && ncol > 0) colnames.clear();
  return true;
}

void Projector::apply_trait(int t, double* x) const {
  // x <- M_t x = mask, then remove the span of the (orthonormal, masked) covariate basis Q_t.
  // One parallel region; row chunks keep the c columns of Q in unit-stride streams.
  const uint8_t* mk = (*mask)[t].data();
  const int c = rank[t];
  const double* q = Q[t].data();
  const size_t CH = 4096, nch = (N + CH - 1) / CH;
  std::vector<double> coef((size_t)c, 0.0);
#pragma omp parallel if (N > 16384)
  {
    std::vector<double> loc((size_t)c, 0.0);
#pragma omp for schedule(static) nowait
    for (size_t ch = 0; ch < nch; ch++) {
      const size_t i0 = ch * CH, i1 = std::min(N, i0 + CH);
      for (size_t i = i0; i < i1; i++) if (!mk[i]) x[i] = 0;
      for (int k = 0; k < c; k++) {
        const double* qk = q + (size_t)k * N;
        double sm = 0;
#pragma omp simd reduction(+ : sm)
        for (size_t i = i0; i < i1; i++) sm += qk[i] * x[i];
        loc[(size_t)k] += sm;
      }
    }
#pragma omp critical(streml_proj)
    for (int k = 0; k < c; k++) coef[(size_t)k] += loc[(size_t)k];
#pragma omp barrier
#pragma omp for schedule(static)
    for (size_t ch = 0; ch < nch; ch++) {
      const size_t i0 = ch * CH, i1 = std::min(N, i0 + CH);
      for (int k = 0; k < c; k++) {
        const double* qk = q + (size_t)k * N;
        const double ck = coef[(size_t)k];
#pragma omp simd
        for (size_t i = i0; i < i1; i++) x[i] -= ck * qk[i];
      }
    }
  }
}
void Projector::apply(double* x) const {
  for (int t = 0; t < T; t++) apply_trait(t, x + (size_t)t * N);
}
void Projector::build(size_t N_, const std::vector<std::vector<uint8_t>>& masks, const std::vector<std::vector<double>>& X_per_trait,
                      const std::vector<int>& ncol_per_trait) {
  N = N_;
  T = (int)masks.size();
  mask = &masks;
  rank.assign((size_t)T, 0);
  Q.assign((size_t)T, std::vector<double>());
  logdet_xtx.assign((size_t)T, 0.0);
  for (int t = 0; t < T; t++) {
    int c = ncol_per_trait[t];
    if (c == 0) continue;
    std::vector<double> X = X_per_trait[t];
    for (int k = 0; k < c; k++) for (size_t i = 0; i < N; i++) if (!masks[t][i]) X[(size_t)k * N + i] = 0;
    // drop linearly dependent columns: orthonormalise, keep non-zero columns
    std::vector<double> Xo = X;
    tall_orthonormalize(Xo.data(), N, N, c);
    std::vector<int> keep;
    for (int k = 0; k < c; k++) {
      double nn = dot(Xo.data() + (size_t)k * N, Xo.data() + (size_t)k * N, N);
      if (nn > 0.5) keep.push_back(k);
    }
    int r = (int)keep.size();
    rank[t] = r;
    Q[t].resize((size_t)r * N);
    std::vector<double> Xk((size_t)r * N);
    for (int a = 0; a < r; a++) {
      memcpy(&Q[t][(size_t)a * N], &Xo[(size_t)keep[a] * N], N * sizeof(double));
      memcpy(&Xk[(size_t)a * N], &X[(size_t)keep[a] * N], N * sizeof(double));
    }
    if (r > 0) {
      Mat G;
      tall_gram(Xk.data(), N, N, r, G);
      if (cholesky(G)) { double s = 0; for (int a = 0; a < r; a++) s += std::log(G((size_t)a, (size_t)a)); logdet_xtx[t] = 2 * s; }
    }
    if (r < c) LOG.info("  trait %d: %d of %d fixed-effect columns are linearly dependent and were dropped", t + 1, c - r, c);
  }
}

}  // namespace streml
