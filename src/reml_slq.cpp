#include "reml_eval.hpp"
#include <algorithm>
#include <omp.h>

namespace streml {

void calibrate_probes(const Mat& q, const VecD& target, VecD& a, Mat& Qc, Mat& QtQinv);

namespace {
// minimal binary (de)serialisation for the Lanczos checkpoint
struct BinOut {
  FILE* f;
  explicit BinOut(const std::string& p) { f = fopen(p.c_str(), "wb"); }
  ~BinOut() { if (f) fclose(f); }
  void u64(uint64_t v) { if (f) fwrite(&v, 8, 1, f); }
  void dbl(double v) { if (f) fwrite(&v, 8, 1, f); }
  void vec(const std::vector<double>& v) { u64(v.size()); if (f && !v.empty()) fwrite(v.data(), 8, v.size(), f); }
};
struct BinIn {
  FILE* f;
  bool ok = true;
  explicit BinIn(const std::string& p) { f = fopen(p.c_str(), "rb"); ok = f != nullptr; }
  ~BinIn() { if (f) fclose(f); }
  uint64_t u64() { uint64_t v = 0; if (!f || fread(&v, 8, 1, f) != 1) ok = false; return v; }
  double dbl() { double v = 0; if (!f || fread(&v, 8, 1, f) != 1) ok = false; return v; }
  void vec(std::vector<double>& v) { uint64_t n = u64(); if (!ok || n > ((uint64_t)1 << 40)) { ok = false; return; } v.resize(n); if (n && fread(v.data(), 8, n, f) != n) ok = false; }
};
}  // namespace
Mat mc_cov_of_mean(const Mat& t, const Mat& Qc, const Mat& QtQinv);

SlqEvaluator::SlqEvaluator(Problem& P_, KOps& K_, const SlqOptions& o_) : P(P_), K(K_), o(o_) {
  N = P.N; T = P.T; B = o.n_probes;
  std::string why;
  if (!applicable(P, &why)) fail("Krylov/SLQ REML is not applicable: %s", why.c_str());
  if (B < 2) fail("at least 2 probes are required");
}
bool SlqEvaluator::applicable(const Problem& P, std::string* why) {
  auto no = [&](const char* w) { if (why) *why = w; return false; };
  if (P.n_comp() != 1) return no("it requires exactly one random-effect component (single GRM)");
  if (!P.common_mask) return no("traits have different missingness patterns");
  if (!P.common_proj) return no("traits have different fixed-effect designs");
  if (!P.res_diag.empty()) return no("heterogeneous residual weights are in use");
  return true;
}

void SlqEvaluator::make_rules(const std::vector<VecD>& al, const std::vector<VecD>& be, const Mat& H, const Mat& Cy, int nb) {
  ld_node.clear(); ld_w.clear(); ld_probe.clear();
  for (int b = 0; b < B; b++) {
    VecD ev, fc;
    tridiag_eigen(al[(size_t)b], be[(size_t)b], ev, fc);
    for (size_t k = 0; k < ev.size(); k++) {
      ld_node.push_back(ev[k]);
      ld_w.push_back(probe_a[(size_t)b] * probe_n2[(size_t)b] * fc[k] * fc[k]);
      ld_probe.push_back(b);
    }
  }
  Mat Hs((size_t)nb, (size_t)nb);
  for (int i = 0; i < nb; i++) for (int j = 0; j < nb; j++) Hs((size_t)i, (size_t)j) = 0.5 * (H((size_t)i, (size_t)j) + H((size_t)j, (size_t)i));
  VecD ev; Mat U;
  sym_eigen(Hs, ev, U);
  d_node = ev;
  d_c.assign((size_t)nb, (size_t)T);
  for (int k = 0; k < nb; k++)
    for (int t = 0; t < T; t++) {
      double s = 0;
      for (int i = 0; i < nb; i++) s += U((size_t)i, (size_t)k) * Cy((size_t)i, (size_t)t);
      d_c((size_t)k, (size_t)t) = s;
    }
}

void SlqEvaluator::prepare(const ModelSpec& spec, const VecD& theta0) {
  double t0 = wall_time();
  if (K.diagK.empty()) K.compute_diag();
  const std::vector<uint8_t>& mk = P.mask[0];
  const int rk = P.proj.rank[0];
  auto applyA = [&](const double* X, int ncol, double* Yo) {
    std::vector<int> cols((size_t)ncol);
    for (int c = 0; c < ncol; c++) cols[(size_t)c] = c;
    K.forms(X, ncol, {}, nullptr, cols, Yo);
#pragma omp parallel for schedule(dynamic, 1) if (ncol >= omp_get_max_threads())
    for (int c = 0; c < ncol; c++) P.proj.apply_trait(0, Yo + (size_t)c * N);
  };
  double t_check = 0;
  // ---- probes ----
  std::vector<double> Vc((size_t)B * N), Vp((size_t)B * N, 0.0);
  probe_n2.assign((size_t)B, 0.0);
  probe_a.assign((size_t)B, 1.0 / B);
  for (int b = 0; b < B; b++) {
    double* v = &Vc[(size_t)b * N];
    fill_rademacher(v, N, o.seed, 5000 + (uint64_t)b);
    P.proj.apply_trait(0, v);
    probe_n2[(size_t)b] = dot(v, v, N);
    double inv = 1.0 / std::sqrt(probe_n2[(size_t)b]);
    for (size_t i = 0; i < N; i++) v[i] *= inv;
  }
  // exact trace of the projected GRM (control-variate target)
  double trA = 0, dof1 = 0;
  for (size_t i = 0; i < N; i++) if (mk[i]) { trA += K.diagK[0][i]; dof1 += 1; }
  dof1 -= rk;
  if (rk > 0) {
    std::vector<std::pair<int, int>> qp;
    for (int k = 0; k < rk; k++) qp.push_back({k, k});
    Mat qb;
    K.forms(P.proj.Q[0].data(), rk, qp, &qb, {}, nullptr);
    for (int k = 0; k < rk; k++) trA -= qb(0, (size_t)k);
  }
  // ---- data block ----
  std::vector<double> Qb;  // growing basis, N x nbasis
  int nbasis = 0;
  {
    std::vector<double> Y0 = P.Y;
    int r = tall_orthonormalize(Y0.data(), N, N, T);
    for (int t = 0; t < T; t++) {
      const double* c = &Y0[(size_t)t * N];
      if (dot(c, c, N) > 0.5) { Qb.insert(Qb.end(), c, c + N); nbasis++; }
    }
    (void)r;
  }
  int cur_off = 0, cur_bs = nbasis;
  Mat Cy0;
  tall_cross(Qb.data(), P.Y.data(), N, N, N, nbasis, T, Cy0);  // first-block coordinates of Y
  size_t hcap = (size_t)std::max(16, nbasis * 8);
  Mat H(hcap, hcap);
  std::vector<VecD> al((size_t)B), be((size_t)B);
  std::vector<uint8_t> pdone((size_t)B, 0);
  bool data_done = (nbasis == 0);
  ModelSpec fs;
  fs.init(T, 1);
  VecD th_prev = theta0, th_cur;
  bool have_prev = false, converged = false;
  double ll_prev = NAN;
  std::vector<double> In, Out;
  if (o.verbose) LOG.info("Krylov/SLQ: block Lanczos on the projected GRM with %d data vector(s) + %d probes", nbasis, B);
  int step = 0, step0 = 1;
  const std::string ckfile = o.checkpoint.empty() ? "" : o.checkpoint + ".slq";
  const uint64_t ck_magic = 0x53545251534C5131ULL;
  if (o.resume && !ckfile.empty() && file_exists(ckfile)) {
    BinIn in(ckfile);
    bool good = in.u64() == ck_magic && in.u64() == N && in.u64() == (uint64_t)T && in.u64() == (uint64_t)B && in.u64() == o.seed;
    if (good && in.ok) {
      int st = (int)in.u64(), nb = (int)in.u64(), co = (int)in.u64(), cb = (int)in.u64();
      bool dd = in.u64() != 0, hp = in.u64() != 0;
      double llp = in.dbl();
      std::vector<double> qb, vc, vp, hflat, thp, pa, pd;
      in.vec(qb); in.vec(vc); in.vec(vp); in.vec(hflat); in.vec(thp); in.vec(pa); in.vec(pd);
      std::vector<VecD> al2((size_t)B), be2((size_t)B);
      for (int b = 0; b < B; b++) { in.vec(al2[(size_t)b]); in.vec(be2[(size_t)b]); }
      if (in.ok && qb.size() == (size_t)nb * N && vc.size() == (size_t)B * N && hflat.size() == (size_t)nb * nb && pd.size() == (size_t)B) {
        Qb.swap(qb); Vc.swap(vc); Vp.swap(vp);
        nbasis = nb; cur_off = co; cur_bs = cb; data_done = dd; have_prev = hp; ll_prev = llp; th_prev = thp; probe_a = pa;
        al = al2; be = be2;
        for (int b = 0; b < B; b++) pdone[(size_t)b] = pd[(size_t)b] != 0;
        size_t hc = std::max(H.r, (size_t)nb * 2);
        H.assign(hc, hc);
        for (int i = 0; i < nb; i++) for (int j = 0; j < nb; j++) H((size_t)i, (size_t)j) = hflat[(size_t)i * nb + j];
        if (o.control_variate && B >= 8) {
          Mat q((size_t)B, 2);
          for (int b = 0; b < B; b++) { q((size_t)b, 0) = probe_n2[(size_t)b]; q((size_t)b, 1) = probe_n2[(size_t)b] * al[(size_t)b][0]; }
          VecD target = {dof1, trA};
          calibrate_probes(q, target, probe_a, cvQ, cvQtQinv);
        }
        step0 = st + 1;
        steps_done = st;
        LOG.info("  resumed Lanczos state from %s (step %d, Krylov dim %d)", ckfile.c_str(), st, nb);
      }
    }
  }
  for (step = step0; step <= o.max_steps; step++) {
    int nd = data_done ? 0 : cur_bs;
    int ncol = nd + B;
    In.resize((size_t)ncol * N);
    Out.resize((size_t)ncol * N);
    if (nd) memcpy(In.data(), &Qb[(size_t)cur_off * N], (size_t)nd * N * sizeof(double));
    memcpy(&In[(size_t)nd * N], Vc.data(), (size_t)B * N * sizeof(double));
    applyA(In.data(), ncol, Out.data());
    // ---- data block: full orthogonalisation, projected matrix H ----
    int galerkin_n = nbasis;
    if (nd) {
      Mat h;
      tall_cross(Qb.data(), Out.data(), N, N, N, nbasis, nd, h);
      if ((size_t)nbasis > H.r) {
        size_t nc = H.r * 2;
        while (nc < (size_t)nbasis) nc *= 2;
        Mat H2(nc, nc);
        for (size_t i = 0; i < H.r; i++) for (size_t j = 0; j < H.c; j++) H2(i, j) = H(i, j);
        H = H2;
      }
      for (int i = 0; i < nbasis; i++) for (int q = 0; q < nd; q++) { H((size_t)i, (size_t)(cur_off + q)) = h((size_t)i, (size_t)q); H((size_t)(cur_off + q), (size_t)i) = h((size_t)i, (size_t)q); }
      for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) tall_cross(Qb.data(), Out.data(), N, N, N, nbasis, nd, h);
        tall_sub_mul(Out.data(), N, Qb.data(), N, N, nbasis, h, nd);
      }
      for (int q = 0; q < nd; q++) P.proj.apply_trait(0, &Out[(size_t)q * N]);
      // orthonormalise the new block, dropping converged / dependent directions
      std::vector<double> norms0((size_t)nd);
      for (int q = 0; q < nd; q++) norms0[(size_t)q] = std::sqrt(dot(&Out[(size_t)q * N], &Out[(size_t)q * N], N));
      tall_orthonormalize(Out.data(), N, N, nd);
      int added = 0;
      for (int q = 0; q < nd; q++) {
        const double* c = &Out[(size_t)q * N];
        if (norms0[(size_t)q] > 1e-7 && dot(c, c, N) > 0.5) { Qb.insert(Qb.end(), c, c + N); added++; }
      }
      cur_off = nbasis;
      cur_bs = added;
      nbasis += added;
      if (added == 0) data_done = true;
    }
    // ---- probes: scalar Lanczos (three-term recurrence) ----
    int any_probe_i = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : any_probe_i) if (B >= omp_get_max_threads())
    for (int b = 0; b < B; b++) {
      if (pdone[(size_t)b]) continue;
      double* w = &Out[(size_t)(nd + b) * N];
      double* vc = &Vc[(size_t)b * N];
      double* vp = &Vp[(size_t)b * N];
      if (!be[(size_t)b].empty()) axpy(-be[(size_t)b].back(), vp, w, N);
      double a = dot(vc, w, N);
      axpy(-a, vc, w, N);
      P.proj.apply_trait(0, w);  // keep the recurrence inside range(M) (see PcgEvaluator::logl)
      al[(size_t)b].push_back(a);
      double bt = std::sqrt(dot(w, w, N));
      if (bt < 1e-9 * std::max(std::fabs(a), 1e-300)) { pdone[(size_t)b] = 1; continue; }
      be[(size_t)b].push_back(bt);
      memcpy(vp, vc, N * sizeof(double));
      double inv = 1.0 / bt;
#pragma omp parallel for schedule(static) if (N > 50000)
      for (size_t i = 0; i < N; i++) vc[i] = w[i] * inv;
      any_probe_i |= 1;
    }
    const bool any_probe = any_probe_i != 0;
    steps_done = step;
    if (step == 1 && o.control_variate && B >= 8) {
      Mat q((size_t)B, 2);
      for (int b = 0; b < B; b++) { q((size_t)b, 0) = probe_n2[(size_t)b]; q((size_t)b, 1) = probe_n2[(size_t)b] * al[(size_t)b][0]; }
      VecD target = {dof1, trA};
      calibrate_probes(q, target, probe_a, cvQ, cvQtQinv);
    }
    bool exhausted = (data_done && !any_probe);
    bool check = exhausted || step == o.max_steps || (step >= o.min_steps && (step - o.min_steps) % o.check_every == 0);
    if (!check) continue;
    const double tc0 = wall_time();
    // quadrature rules from the current Krylov spaces (beta lists trimmed to alpha length - 1)
    std::vector<VecD> be2 = be;
    for (int b = 0; b < B; b++) be2[(size_t)b].resize(al[(size_t)b].size() - 1);
    Mat Cy((size_t)galerkin_n, (size_t)T);
    for (size_t i = 0; i < Cy0.r && i < (size_t)galerkin_n; i++) for (int t = 0; t < T; t++) Cy(i, (size_t)t) = Cy0(i, (size_t)t);
    make_rules(al, be2, H, Cy, galerkin_n);
    FitOptions fo;
    fo.verbose = false; fo.want_logl = false; fo.maxit = 100; fo.tol = std::min(1e-6, o.tol * 0.1);
    FitResult fr = reml_fit(fs, *this, have_prev ? th_prev : theta0, fo);
    th_cur = fr.theta;
    double ll = logl(fs, th_cur);
    double dmax = NAN;
    if (have_prev) { dmax = 0; for (size_t i = 0; i < th_cur.size(); i++) dmax = std::max(dmax, std::fabs(th_cur[i] - th_prev[i])); }
    if (o.verbose) LOG.info("  Lanczos step %3d: Krylov dim %d, reduced-model logL %.4f%s", step, galerkin_n, ll, have_prev ? strprintf(", max change in estimates %.2e", dmax).c_str() : "");
    t_check += wall_time() - tc0;
    if (have_prev && fr.converged && dmax < o.tol && std::fabs(ll - ll_prev) < std::max(1e-3, 1e-7 * std::fabs(ll))) { converged = true; break; }
    th_prev = th_cur; ll_prev = ll; have_prev = true;
    if (exhausted) { converged = true; break; }
    if (!ckfile.empty() && LOG.is_root) {
      {
        BinOut out(ckfile + ".tmp");
        out.u64(ck_magic); out.u64(N); out.u64((uint64_t)T); out.u64((uint64_t)B); out.u64(o.seed);
        out.u64((uint64_t)step); out.u64((uint64_t)nbasis); out.u64((uint64_t)cur_off); out.u64((uint64_t)cur_bs);
        out.u64(data_done ? 1 : 0); out.u64(have_prev ? 1 : 0); out.dbl(ll_prev);
        std::vector<double> hflat((size_t)nbasis * nbasis), pd((size_t)B);
        for (int i = 0; i < nbasis; i++) for (int j = 0; j < nbasis; j++) hflat[(size_t)i * nbasis + j] = ((size_t)i < H.r && (size_t)j < H.c) ? H((size_t)i, (size_t)j) : 0.0;
        for (int b = 0; b < B; b++) pd[(size_t)b] = pdone[(size_t)b];
        out.vec(Qb); out.vec(Vc); out.vec(Vp); out.vec(hflat); out.vec(th_prev); out.vec(probe_a); out.vec(pd);
        for (int b = 0; b < B; b++) { out.vec(al[(size_t)b]); out.vec(be[(size_t)b]); }
      }
      port::replace_file(ckfile + ".tmp", ckfile);
    }
  }
  if (!converged) LOG.warn("Krylov/SLQ: quadrature did not stabilise within %d Lanczos steps (increase --krylov-max-steps); results use the last iterate", o.max_steps);
  if (o.verbose) LOG.info("  Krylov/SLQ preparation: %d passes, %.1f s (%.2f s of it in convergence checks on the reduced model)", steps_done, wall_time() - t0, t_check);
}

// The reduced model: logL(G,R) = -1/2 [ sum_n w_n log|k_n G + R| + sum_j c_j' (t_j G + R)^-1 c_j ] + const
void SlqEvaluator::eval(const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) {
  if (spec.C != 1) fail("SLQ evaluator: model must have one random component");
  std::vector<Mat> Gv; Mat R;
  spec.unpack(theta, Gv, R);
  const Mat& G = Gv[0];
  const int nth = spec.n_theta(), ntri = spec.ntri();
  const size_t nf = J.c;
  VecD tr((size_t)nth, 0.0), quad((size_t)nth, 0.0);
  Mat perprobe((size_t)B, (size_t)nth);
  Mat Vn((size_t)T, (size_t)T);
  // log-det nodes
  for (size_t n = 0; n < ld_node.size(); n++) {
    double k = ld_node[n], w = ld_w[n];
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Vn((size_t)s, (size_t)t) = k * G((size_t)s, (size_t)t) + R((size_t)s, (size_t)t);
    if (!sym_inverse(Vn)) { out.ok = false; out.note = "covariance not positive definite at a quadrature node"; return; }
    double wu = w / probe_a[(size_t)ld_probe[n]];
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        double v = (s != t ? 2.0 : 1.0) * Vn((size_t)s, (size_t)t);
        int ig = spec.idx(0, s, t), ir = spec.idx(1, s, t);
        tr[(size_t)ig] += w * k * v; tr[(size_t)ir] += w * v;
        perprobe((size_t)ld_probe[n], (size_t)ig) += wu * k * v;
        perprobe((size_t)ld_probe[n], (size_t)ir) += wu * v;
      }
  }
  // data nodes
  Mat AIt((size_t)nth, (size_t)nth);
  VecD u((size_t)T);
  double yPy = 0;
  std::vector<int> ps((size_t)ntri), pt((size_t)ntri);
  for (int s = 0; s < T; s++) for (int t = 0; t <= s; t++) { ps[(size_t)(s * (s + 1) / 2 + t)] = s; pt[(size_t)(s * (s + 1) / 2 + t)] = t; }
  // which theta are needed for the AI matrix
  std::vector<uint8_t> used((size_t)nth, 0);
  for (int i = 0; i < nth; i++) for (size_t p = 0; p < nf; p++) if (J((size_t)i, p) != 0) used[(size_t)i] = 1;
  std::vector<double> dvec((size_t)ntri * T), vd((size_t)ntri * T);
  for (size_t n = 0; n < d_node.size(); n++) {
    double k = d_node[n];
    const double* c = d_c.row(n);
    double cn = 0;
    for (int t = 0; t < T; t++) cn += c[t] * c[t];
    if (cn < 1e-28) continue;
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Vn((size_t)s, (size_t)t) = k * G((size_t)s, (size_t)t) + R((size_t)s, (size_t)t);
    if (!sym_inverse(Vn)) { out.ok = false; out.note = "covariance not positive definite at a data node"; return; }
    for (int s = 0; s < T; s++) { double v = 0; for (int t = 0; t < T; t++) v += Vn((size_t)s, (size_t)t) * c[t]; u[(size_t)s] = v; }
    for (int t = 0; t < T; t++) yPy += c[t] * u[(size_t)t];
    // d_e = E_e u (direction for the symmetric basis element e=(s,t)), vd_e = Vinv d_e
    for (int e = 0; e < ntri; e++) {
      int s = ps[(size_t)e], t = pt[(size_t)e];
      double* d = &dvec[(size_t)e * T];
      for (int q = 0; q < T; q++) d[q] = 0;
      d[s] += u[(size_t)t];
      if (s != t) d[t] += u[(size_t)s];
      quad[(size_t)spec.idx(0, s, t)] += k * (s != t ? 2.0 : 1.0) * u[(size_t)s] * u[(size_t)t];
      quad[(size_t)spec.idx(1, s, t)] += (s != t ? 2.0 : 1.0) * u[(size_t)s] * u[(size_t)t];
      double* v = &vd[(size_t)e * T];
      for (int q = 0; q < T; q++) v[q] = Vn((size_t)q, (size_t)s) * d[s] + (s != t ? Vn((size_t)q, (size_t)t) * d[t] : 0.0);
    }
    for (int e = 0; e < ntri; e++) {
      int ig = e, ir = ntri + e;
      if (!used[(size_t)ig] && !used[(size_t)ir]) continue;
      const double* d = &dvec[(size_t)e * T];
      for (int f = 0; f <= e; f++) {
        int jg = f, jr = ntri + f;
        if (!used[(size_t)jg] && !used[(size_t)jr]) continue;
        const double* v = &vd[(size_t)f * T];
        double m = 0;
        for (int q = 0; q < T; q++) m += d[q] * v[q];
        m *= 0.5;
        AIt((size_t)ig, (size_t)jg) += k * k * m;
        AIt((size_t)ig, (size_t)jr) += k * m;
        AIt((size_t)ir, (size_t)jg) += k * m;
        AIt((size_t)ir, (size_t)jr) += m;
      }
    }
  }
  // symmetrise (only f<=e was accumulated within each G/R block pairing)
  for (int e = 0; e < ntri; e++)
    for (int f = 0; f < e; f++)
      for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) AIt((size_t)(b * ntri + f), (size_t)(a * ntri + e)) = AIt((size_t)(a * ntri + e), (size_t)(b * ntri + f));
  out.yPy = yPy;
  out.score.assign(nf, 0.0);
  out.AI.assign(nf, nf);
  for (size_t p = 0; p < nf; p++) {
    for (int i = 0; i < nth; i++) out.score[p] += J((size_t)i, p) * (-0.5) * (tr[(size_t)i] - quad[(size_t)i]);
    for (size_t q = 0; q < nf; q++) {
      double s = 0;
      for (int i = 0; i < nth; i++) { double ji = J((size_t)i, p); if (ji == 0) continue; for (int j = 0; j < nth; j++) { double jj = J((size_t)j, q); if (jj != 0) s += ji * AIt((size_t)i, (size_t)j) * jj; } }
      out.AI(p, q) = s;
    }
  }
  // Monte-Carlo covariance of the score from between-probe variation of the trace terms
  Mat tp((size_t)B, nf);
  for (int b = 0; b < B; b++) for (size_t p = 0; p < nf; p++) { double s = 0; for (int i = 0; i < nth; i++) s += J((size_t)i, p) * perprobe((size_t)b, (size_t)i); tp((size_t)b, p) = s; }
  Mat emptyQ((size_t)B, 0), emptyI(0, 0);
  Mat cv = cvQ.c > 0 ? mc_cov_of_mean(tp, cvQ, cvQtQinv) : mc_cov_of_mean(tp, emptyQ, emptyI);
  out.mc_cov.assign(nf, nf);
  for (size_t p = 0; p < nf; p++) for (size_t q = 0; q < nf; q++) out.mc_cov(p, q) = 0.25 * cv(p, q);
  add_ghost_terms(P, spec, theta, J, out);
}

double SlqEvaluator::logl(const ModelSpec& spec, const VecD& theta) {
  std::vector<Mat> Gv; Mat R;
  spec.unpack(theta, Gv, R);
  const Mat& G = Gv[0];
  Mat Vn((size_t)T, (size_t)T);
  double logdet = 0, yPy = 0;
  for (size_t n = 0; n < ld_node.size(); n++) {
    double k = ld_node[n], ld = 0;
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Vn((size_t)s, (size_t)t) = k * G((size_t)s, (size_t)t) + R((size_t)s, (size_t)t);
    if (!sym_inverse(Vn, &ld)) return NAN;
    logdet += ld_w[n] * ld;
  }
  VecD u((size_t)T);
  for (size_t n = 0; n < d_node.size(); n++) {
    double k = d_node[n];
    const double* c = d_c.row(n);
    double cn = 0;
    for (int t = 0; t < T; t++) cn += c[t] * c[t];
    if (cn < 1e-28) continue;
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Vn((size_t)s, (size_t)t) = k * G((size_t)s, (size_t)t) + R((size_t)s, (size_t)t);
    if (!sym_inverse(Vn)) return NAN;
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) yPy += c[s] * Vn((size_t)s, (size_t)t) * c[t];
  }
  return -0.5 * (logdet + yPy + ghost_ypy(P, spec, theta)) + logl_constant(P);
}

}  // namespace streml
