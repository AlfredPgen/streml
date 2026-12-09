#include "kops.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <fstream>

namespace streml {

void SparseGrm::mul(const double* x, double* y) const {
#pragma omp parallel for schedule(static) if (n > 4096)
  for (size_t i = 0; i < n; i++) {
    double s = 0;
    for (size_t k = rowptr[i]; k < rowptr[i + 1]; k++) s += (double)val[k] * x[col[k]];
    y[i] = s;
  }
}
double SparseGrm::diag(size_t i) const {
  for (size_t k = rowptr[i]; k < rowptr[i + 1]; k++) if (col[k] == i) return val[k];
  return 0.0;
}
void DenseGrm::mul(const double* X, size_t ldx, int ncol, double* Y, size_t ldy) const {
  ABuf<float> xf(ld * (size_t)ncol);
#pragma omp parallel for schedule(static)
  for (int b = 0; b < ncol; b++) for (size_t i = 0; i < n; i++) xf.p[(size_t)b * ld + i] = (float)X[(size_t)b * ldx + i];
  const size_t CH = 64;
#pragma omp parallel
  {
    ABuf<float> t(CH * (size_t)ncol);
#pragma omp for schedule(static)
    for (size_t i0 = 0; i0 < n; i0 += CH) {
      int m = (int)std::min(CH, n - i0);
      kern::dots(a.p + i0 * ld, ld, m, xf.p, ld, ncol, ld, t.p);
      for (int q = 0; q < m; q++) for (int b = 0; b < ncol; b++) Y[(size_t)b * ldy + i0 + q] = (double)t.p[(size_t)q * ncol + b];
    }
  }
}

void write_grm_bin(const std::string& prefix, const std::vector<SampleId>& ids, const std::vector<float>& lower, const std::vector<float>& lowerN) {
  size_t n = ids.size();
  if (lower.size() != n * (n + 1) / 2) fail("write_grm_bin: size mismatch");
  FILE* f = fopen((prefix + ".grm.bin").c_str(), "wb");
  if (!f) fail("cannot write %s.grm.bin", prefix.c_str());
  fwrite(lower.data(), sizeof(float), lower.size(), f);
  fclose(f);
  f = fopen((prefix + ".grm.N.bin").c_str(), "wb");
  if (!f) fail("cannot write %s.grm.N.bin", prefix.c_str());
  if (lowerN.size() != lower.size()) fail("write_grm_bin: size mismatch");
  fwrite(lowerN.data(), sizeof(float), lowerN.size(), f);
  fclose(f);
  f = fopen((prefix + ".grm.id").c_str(), "w");
  if (!f) fail("cannot write %s.grm.id", prefix.c_str());
  for (const SampleId& s : ids) fprintf(f, "%s\t%s\n", s.fid.c_str(), s.iid.c_str());
  fclose(f);
}
void read_grm_ids(const std::string& prefix, std::vector<SampleId>& ids) {
  std::ifstream in(prefix + ".grm.id");
  if (!in) fail("cannot open %s.grm.id", prefix.c_str());
  std::string line;
  std::vector<std::string> tok;
  ids.clear();
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.size() < 2) continue;
    ids.push_back({tok[0], tok[1]});
  }
}
void read_grm_bin(const std::string& prefix, std::vector<SampleId>& ids, std::vector<float>& lower) {
  read_grm_ids(prefix, ids);
  size_t n = ids.size(), cnt = n * (n + 1) / 2;
  std::string path = prefix + ".grm.bin";
  if (file_size(path) != cnt * sizeof(float)) fail("%s: size does not match %zu individuals in the .grm.id file", path.c_str(), n);
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) fail("cannot open %s", path.c_str());
  lower.resize(cnt);
  if (fread(lower.data(), sizeof(float), cnt, f) != cnt) fail("read error on %s", path.c_str());
  fclose(f);
}

std::vector<std::string> Problem::comp_names() const {
  std::vector<std::string> nm;
  int ng = n_geno();
  int total = n_comp();
  for (int k = 0; k < ng; k++) {
    if (total == 1) nm.push_back("G");
    else if (!geno->group_names.empty() && (int)geno->group_names.size() == ng && ng > 1) nm.push_back(geno->group_names[k]);
    else nm.push_back(strprintf("G%d", k + 1));
  }
  for (const GxeFactor& e : gxe) nm.push_back("GxE_" + e.name);
  for (const SparseGrm& s : sparse) nm.push_back(s.name.empty() ? "sparse" : s.name);
  for (const DenseGrm& d : dense) nm.push_back(d.name.empty() ? "grm" : d.name);
  return nm;
}

KOps::KOps(Problem& p) : P(p) {
  N = p.N;
  T = p.T;
  Cg = p.n_geno();
  Ce = (int)p.gxe.size();
  Cs = (int)p.sparse.size();
  Cd = (int)p.dense.size();
  C = Cg + Ce + Cs + Cd;
  Ltot = 0;
  for (const GxeFactor& e : p.gxe) Ltot += (int)e.D.size();
  if (Ce > 0 && Cg == 0) fail("GxE components require genotype data");
  S_all = 0;
  if (Cg > 0) for (int k = 0; k < Cg; k++) S_all += p.geno->S[k];
}

void KOps::compute_diag() {
  diagK.assign((size_t)C, std::vector<double>(N, 0.0));
  std::vector<double> kall;
  if (Cg > 0) {
    // exact diagonals K_k,ii = sum_j d_j z_ij^2 / (weighted number of variants observed for i)
    P.eng->prepare_missing();
    kall.assign(N, 0.0);
    for (int k = 0; k < Cg; k++) {
      diagK[k] = P.geno->diagn[(size_t)k];
      for (size_t i = 0; i < N; i++) kall[i] += P.geno->S[k] * diagK[k][i] / S_all;
    }
  }
  for (int e = 0; e < Ce; e++) {
    std::vector<double>& dg = diagK[(size_t)Cg + e];
    for (const std::vector<double>& D : P.gxe[e].D) for (size_t i = 0; i < N; i++) dg[i] += D[i] * D[i] * kall[i];
  }
  for (int s = 0; s < Cs; s++) for (size_t i = 0; i < N; i++) diagK[(size_t)Cg + Ce + s][i] = P.sparse[s].diag(i);
  for (int d = 0; d < Cd; d++) for (size_t i = 0; i < N; i++) diagK[(size_t)Cg + Ce + Cs + d][i] = P.dense[d].at(i, i);
}

// diagonal corrections of the call-rate-scaled operators (zero when no genotype is missing)
void KOps::missing_terms() {
  if (dall_ready_ || Cg == 0) return;
  P.eng->prepare_missing();
  dall_ready_ = true;
  if (!P.geno->has_missing) return;
  dall_.assign(N, 0.0);
  for (int k = 0; k < Cg; k++) for (size_t i = 0; i < N; i++) dall_[i] += P.geno->S[k] * P.geno->dcorr[(size_t)k][i] / S_all;
  dgxe_.assign((size_t)Ce, std::vector<double>(N, 0.0));
  for (int e = 0; e < Ce; e++)
    for (const std::vector<double>& D : P.gxe[e].D) for (size_t i = 0; i < N; i++) dgxe_[(size_t)e][i] += D[i] * D[i] * dall_[i];
}

void KOps::applyV(const std::vector<Mat>& G, const Mat& R, const double* X, double* Y, int nrhs) {
  n_applyV++;
  const int nc = nrhs * T;  // columns
  cols_applyV += nc;
  // ---- genotype (+GxE) part through one engine pass ----
  if (Cg > 0) {
    PassSpec sp;
    const int nslot = 1 + Ltot;
    sp.n_in = nc * nslot;
    sp.n_out = nc * nslot;
    sp.mix.assign((size_t)Cg, std::vector<MixEntry>());
    for (int k = 0; k < Cg; k++) {
      double invS = 1.0 / P.geno->S[k];
      for (int r = 0; r < nrhs; r++)
        for (int s = 0; s < T; s++)
          for (int t = 0; t < T; t++) {
            double g = G[k]((size_t)s, (size_t)t);
            if (g != 0) sp.mix[k].push_back({r * T + s, r * T + t, g * invS});
          }
      int slot = 1;
      for (int e = 0; e < Ce; e++) {
        const Mat& Ge = G[(size_t)Cg + e];
        for (size_t l = 0; l < P.gxe[e].D.size(); l++, slot++)
          for (int r = 0; r < nrhs; r++)
            for (int s = 0; s < T; s++)
              for (int t = 0; t < T; t++) {
                double g = Ge((size_t)s, (size_t)t);
                if (g != 0) sp.mix[k].push_back({slot * nc + r * T + s, slot * nc + r * T + t, g / S_all});
              }
      }
    }
    if (Ltot == 0) {
      P.eng->run(sp, X, N, Y, N, nullptr);
    } else {
      buf_in_.resize((size_t)sp.n_in * N);
      buf_out_.resize((size_t)sp.n_out * N);
      memcpy(buf_in_.data(), X, (size_t)nc * N * sizeof(double));
      int slot = 1;
      for (int e = 0; e < Ce; e++)
        for (size_t l = 0; l < P.gxe[e].D.size(); l++, slot++) {
          const double* D = P.gxe[e].D[l].data();
#pragma omp parallel for schedule(static)
          for (int c = 0; c < nc; c++) {
            const double* x = X + (size_t)c * N;
            double* d = buf_in_.data() + ((size_t)slot * nc + c) * N;
            for (size_t i = 0; i < N; i++) d[i] = D[i] * x[i];
          }
        }
      P.eng->run(sp, buf_in_.data(), N, buf_out_.data(), N, nullptr);
      memcpy(Y, buf_out_.data(), (size_t)nc * N * sizeof(double));
      slot = 1;
      for (int e = 0; e < Ce; e++)
        for (size_t l = 0; l < P.gxe[e].D.size(); l++, slot++) {
          const double* D = P.gxe[e].D[l].data();
#pragma omp parallel for schedule(static)
          for (int c = 0; c < nc; c++) {
            const double* o = buf_out_.data() + ((size_t)slot * nc + c) * N;
            double* y = Y + (size_t)c * N;
            for (size_t i = 0; i < N; i++) y[i] += D[i] * o[i];
          }
        }
    }
    missing_terms();
    if (P.geno->has_missing) {
#pragma omp parallel for schedule(static) collapse(2)
      for (int r = 0; r < nrhs; r++)
        for (int s = 0; s < T; s++) {
          double* y = Y + (size_t)(r * T + s) * N;
          for (int t = 0; t < T; t++) {
            const double* x = X + (size_t)(r * T + t) * N;
            for (int k = 0; k < Cg + Ce; k++) {
              double gv = G[(size_t)k]((size_t)s, (size_t)t);
              if (gv == 0) continue;
              const double* dl = k < Cg ? P.geno->dcorr[(size_t)k].data() : dgxe_[(size_t)(k - Cg)].data();
              for (size_t i = 0; i < N; i++) y[i] += gv * dl[i] * x[i];
            }
          }
        }
    }
  } else {
    memset(Y, 0, (size_t)nc * N * sizeof(double));
  }
  // ---- sparse / dense GRM components ----
  if (Cs + Cd > 0) {
    std::vector<double> Z((size_t)nc * N);
    for (int q = 0; q < Cs + Cd; q++) {
      const Mat& Gc = G[(size_t)Cg + Ce + q];
      if (q < Cs) { for (int c = 0; c < nc; c++) P.sparse[q].mul(X + (size_t)c * N, Z.data() + (size_t)c * N); }
      else P.dense[q - Cs].mul(X, N, nc, Z.data(), N);
      for (int r = 0; r < nrhs; r++)
        for (int s = 0; s < T; s++)
          for (int t = 0; t < T; t++) {
            double g = Gc((size_t)s, (size_t)t);
            if (g != 0) axpy(g, Z.data() + (size_t)(r * T + t) * N, Y + (size_t)(r * T + s) * N, N);
          }
    }
  }
  // ---- residual + mask ----
  const double* rd = P.res_diag.empty() ? nullptr : P.res_diag.data();
#pragma omp parallel for schedule(static) collapse(2)
  for (int r = 0; r < nrhs; r++)
    for (int s = 0; s < T; s++) {
      double* y = Y + (size_t)(r * T + s) * N;
      for (int t = 0; t < T; t++) {
        double rr = R((size_t)s, (size_t)t);
        if (rr == 0) continue;
        const double* x = X + (size_t)(r * T + t) * N;
        if (rd) for (size_t i = 0; i < N; i++) y[i] += rr * rd[i] * x[i];
        else for (size_t i = 0; i < N; i++) y[i] += rr * x[i];
      }
      const uint8_t* mk = P.mask[s].data();
      for (size_t i = 0; i < N; i++) if (!mk[i]) y[i] = 0;
    }
}

void KOps::forms(const double* X, int ncol, const std::vector<std::pair<int, int>>& pairs, Mat* bil,
                 const std::vector<int>& prod_cols, double* prod, bool by_jk, std::vector<double>* bil_jk) {
  n_forms++;
  const size_t np = pairs.size();
  const int nprod = (int)prod_cols.size();
  if (bil) bil->assign((size_t)C, np, 0.0);
  if (Cg > 0) {
    PassSpec sp;
    const int nslot = 1 + Ltot;
    sp.n_in = ncol * nslot;
    for (int s = 0; s < nslot; s++)
      for (size_t p = 0; p < np; p++) sp.gram_pairs.push_back({s * ncol + pairs[p].first, s * ncol + pairs[p].second});
    sp.gram_by_jk = by_jk;
    // outputs: [k * nprod + q] for geno groups, then [(Cg + level) * nprod + q] for GxE levels
    const bool want_prod = nprod > 0 && prod;
    if (want_prod) {
      sp.n_out = (Cg + Ltot) * nprod;
      sp.mix.assign((size_t)Cg, std::vector<MixEntry>());
      for (int k = 0; k < Cg; k++) {
        for (int q = 0; q < nprod; q++) sp.mix[k].push_back({k * nprod + q, prod_cols[q], 1.0 / P.geno->S[k]});
        for (int l = 0; l < Ltot; l++)
          for (int q = 0; q < nprod; q++) sp.mix[k].push_back({(Cg + l) * nprod + q, (1 + l) * ncol + prod_cols[q], 1.0 / S_all});
      }
    }
    const double* in = X;
    if (Ltot > 0) {
      buf_in_.resize((size_t)sp.n_in * N);
      memcpy(buf_in_.data(), X, (size_t)ncol * N * sizeof(double));
      int slot = 1;
      for (int e = 0; e < Ce; e++)
        for (size_t l = 0; l < P.gxe[e].D.size(); l++, slot++) {
          const double* D = P.gxe[e].D[l].data();
#pragma omp parallel for schedule(static)
          for (int c = 0; c < ncol; c++) {
            const double* x = X + (size_t)c * N;
            double* d = buf_in_.data() + ((size_t)slot * ncol + c) * N;
            for (size_t i = 0; i < N; i++) d[i] = D[i] * x[i];
          }
        }
      in = buf_in_.data();
    }
    PassOut po;
    double* outp = nullptr;
    if (want_prod) {
      if (Ltot == 0) outp = prod;  // geno groups are the first Cg components
      else { buf_out_.resize((size_t)sp.n_out * N); outp = buf_out_.data(); }
    }
    P.eng->run(sp, in, N, outp, N, &po);
    const size_t npe = (size_t)nslot * np;
    if (bil && np) {
      for (int k = 0; k < Cg; k++) {
        for (size_t p = 0; p < np; p++) (*bil)((size_t)k, p) = po.gram[(size_t)k * npe + p] / P.geno->S[k];
        int slot = 1;
        for (int e = 0; e < Ce; e++)
          for (size_t l = 0; l < P.gxe[e].D.size(); l++, slot++)
            for (size_t p = 0; p < np; p++) (*bil)((size_t)Cg + e, p) += po.gram[(size_t)k * npe + (size_t)slot * np + p] / S_all;
      }
    }
    missing_terms();
    if (P.geno->has_missing) {
      for (int k = 0; k < Cg + Ce; k++) {
        const double* dl = k < Cg ? P.geno->dcorr[(size_t)k].data() : dgxe_[(size_t)(k - Cg)].data();
        if (bil)
          for (size_t p = 0; p < np; p++) {
            const double* xa = X + (size_t)pairs[p].first * N;
            const double* xb = X + (size_t)pairs[p].second * N;
            double v = 0;
#pragma omp parallel for simd reduction(+ : v) schedule(static) if (N > 50000)
            for (size_t i = 0; i < N; i++) v += dl[i] * xa[i] * xb[i];
            (*bil)((size_t)k, p) += v;
          }
        if (want_prod && Ltot == 0)
          for (int q = 0; q < nprod; q++) {
            const double* x = X + (size_t)prod_cols[q] * N;
            double* y = prod + ((size_t)k * nprod + q) * N;
#pragma omp parallel for schedule(static) if (N > 50000)
            for (size_t i = 0; i < N; i++) y[i] += dl[i] * x[i];
          }
      }
    }
    if (by_jk && bil_jk && np) {
      // genotype-group forms only: bil_jk[(jk*Cg + k)*np + p]  (un-normalised)
      int nj = P.geno->n_jk;
      bil_jk->assign((size_t)nj * Cg * np, 0.0);
      for (int j = 0; j < nj; j++)
        for (int k = 0; k < Cg; k++)
          for (size_t p = 0; p < np; p++) (*bil_jk)[((size_t)j * Cg + k) * np + p] = po.gram_jk[((size_t)j * Cg + k) * npe + p];
    }
    if (want_prod && Ltot > 0) {
      memcpy(prod, buf_out_.data(), (size_t)Cg * nprod * N * sizeof(double));
      if (P.geno->has_missing)
        for (int k = 0; k < Cg; k++)
          for (int q = 0; q < nprod; q++) {
            const double* x = X + (size_t)prod_cols[q] * N;
            double* y = prod + ((size_t)k * nprod + q) * N;
            const double* dl = P.geno->dcorr[(size_t)k].data();
            for (size_t i = 0; i < N; i++) y[i] += dl[i] * x[i];
          }
      int l0 = 0;
      for (int e = 0; e < Ce; e++) {
        double* dst = prod + (size_t)(Cg + e) * nprod * N;
        memset(dst, 0, (size_t)nprod * N * sizeof(double));
        for (size_t l = 0; l < P.gxe[e].D.size(); l++, l0++) {
          const double* D = P.gxe[e].D[l].data();
          for (int q = 0; q < nprod; q++) {
            const double* o = buf_out_.data() + ((size_t)(Cg + l0) * nprod + q) * N;
            double* y = dst + (size_t)q * N;
#pragma omp parallel for schedule(static) if (N > 50000)
            for (size_t i = 0; i < N; i++) y[i] += D[i] * o[i];
          }
        }
        if (P.geno->has_missing)
          for (int q = 0; q < nprod; q++) {
            const double* x = X + (size_t)prod_cols[q] * N;
            double* y = dst + (size_t)q * N;
            for (size_t i = 0; i < N; i++) y[i] += dgxe_[(size_t)e][i] * x[i];
          }
      }
    }
  }
  // ---- sparse / dense components: explicit products ----
  if (Cs + Cd > 0) {
    std::vector<int> need;  // columns b for which K x_b is required
    std::vector<int> pos((size_t)ncol, -1);
    for (size_t p = 0; p < np; p++) if (bil && pos[pairs[p].second] < 0) { pos[pairs[p].second] = (int)need.size(); need.push_back(pairs[p].second); }
    for (int q = 0; q < nprod; q++) if (prod && pos[prod_cols[q]] < 0) { pos[prod_cols[q]] = (int)need.size(); need.push_back(prod_cols[q]); }
    int nn = (int)need.size();
    if (nn > 0) {
      std::vector<double> Xs((size_t)nn * N), Z((size_t)nn * N);
      for (int a = 0; a < nn; a++) memcpy(&Xs[(size_t)a * N], X + (size_t)need[a] * N, N * sizeof(double));
      for (int q = 0; q < Cs + Cd; q++) {
        int c = Cg + Ce + q;
        if (q < Cs) { for (int a = 0; a < nn; a++) P.sparse[q].mul(&Xs[(size_t)a * N], &Z[(size_t)a * N]); }
        else P.dense[q - Cs].mul(Xs.data(), N, nn, Z.data(), N);
        if (bil) for (size_t p = 0; p < np; p++) (*bil)((size_t)c, p) = dot(X + (size_t)pairs[p].first * N, &Z[(size_t)pos[pairs[p].second] * N], N);
        if (prod) for (int k = 0; k < nprod; k++) memcpy(prod + ((size_t)c * nprod + k) * N, &Z[(size_t)pos[prod_cols[k]] * N], N * sizeof(double));
      }
    }
  }
}

void KOps::prod_jk(const double* X, int ncol, int jk, double* prod) {
  // un-normalised products Z_{J,k} D Z_{J,k}^T x for each genotype group k: prod[(k*ncol + c)*N]
  PassSpec sp;
  sp.n_in = ncol;
  sp.n_out = Cg * ncol;
  sp.only_jk = jk;
  sp.mix.assign((size_t)Cg, std::vector<MixEntry>());
  for (int k = 0; k < Cg; k++) for (int c = 0; c < ncol; c++) sp.mix[k].push_back({k * ncol + c, c, 1.0});
  P.eng->run(sp, X, N, prod, N, nullptr);
}

}  // namespace streml
