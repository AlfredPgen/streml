#include "reml_core.hpp"
#include <algorithm>
#include <fstream>

namespace streml {

std::vector<int> ModelSpec::free_idx() const {
  std::vector<int> f;
  for (int i = 0; i < n_theta(); i++) if (!fixed[(size_t)i] && !is_rgcon(i)) f.push_back(i);
  return f;
}
void ModelSpec::apply_constraints(VecD& theta) const {
  for (int i = 0; i < n_theta(); i++) if (fixed[(size_t)i]) theta[(size_t)i] = fixed_val[(size_t)i];
  for (const RgCon& r : rgcon) {
    double a = theta[(size_t)idx(r.c, r.s, r.s)], b = theta[(size_t)idx(r.c, r.t, r.t)];
    theta[(size_t)idx(r.c, r.s, r.t)] = (a > 0 && b > 0) ? r.r * std::sqrt(a * b) : 0.0;
  }
}
Mat ModelSpec::jacobian(const VecD& theta) const {
  std::vector<int> fr = free_idx();
  Mat J((size_t)n_theta(), fr.size());
  std::vector<int> pos((size_t)n_theta(), -1);
  for (size_t p = 0; p < fr.size(); p++) { pos[(size_t)fr[p]] = (int)p; J((size_t)fr[p], p) = 1.0; }
  for (const RgCon& r : rgcon) {
    int ia = idx(r.c, r.s, r.s), ib = idx(r.c, r.t, r.t), ic = idx(r.c, r.s, r.t);
    double a = theta[(size_t)ia], b = theta[(size_t)ib];
    if (!(a > 0 && b > 0) || r.r == 0) continue;
    if (pos[(size_t)ia] >= 0) J((size_t)ic, (size_t)pos[(size_t)ia]) = 0.5 * r.r * std::sqrt(b / a);
    if (pos[(size_t)ib] >= 0) J((size_t)ic, (size_t)pos[(size_t)ib]) = 0.5 * r.r * std::sqrt(a / b);
  }
  return J;
}
void ModelSpec::unpack(const VecD& theta, std::vector<Mat>& G, Mat& R) const {
  G.assign((size_t)C, Mat((size_t)T, (size_t)T));
  R.assign((size_t)T, (size_t)T);
  for (int c = 0; c <= C; c++)
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        double v = theta[(size_t)idx(c, s, t)];
        Mat& M = c < C ? G[(size_t)c] : R;
        M((size_t)s, (size_t)t) = v;
        M((size_t)t, (size_t)s) = v;
      }
}
VecD ModelSpec::pack(const std::vector<Mat>& G, const Mat& R) const {
  VecD th((size_t)n_theta());
  for (int c = 0; c <= C; c++)
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) th[(size_t)idx(c, s, t)] = (c < C ? G[(size_t)c] : R)((size_t)s, (size_t)t);
  return th;
}

double ghost_ypy(const Problem& P, const ModelSpec& spec, const VecD& theta) {
  if (!(P.ghost > 0)) return 0.0;
  if (spec.T != 1) fail("summary-statistics mode supports a single trait");
  const double ve = theta[(size_t)spec.idx(spec.C, 0, 0)];
  return P.ghost / ve;
}
void add_ghost_terms(const Problem& P, const ModelSpec& spec, const VecD& theta, const Mat& J, EvalOut& out) {
  if (!(P.ghost > 0) || !out.ok) return;
  if (spec.T != 1) fail("summary-statistics mode supports a single trait");
  const int ie = spec.idx(spec.C, 0, 0);
  const double ve = theta[(size_t)ie], g = P.ghost;
  out.yPy += g / ve;
  const size_t nf = J.c;
  for (size_t p = 0; p < nf; p++) {
    const double jp = J((size_t)ie, p);
    if (jp == 0) continue;
    out.score[p] += jp * 0.5 * g / (ve * ve);
    for (size_t q = 0; q < nf; q++) { const double jq = J((size_t)ie, q); if (jq != 0) out.AI(p, q) += jp * jq * 0.5 * g / (ve * ve * ve); }
  }
}

VecD default_start(const ModelSpec& spec, const Mat& pc) {
  // half of the phenotypic (co)variance to the residual, the other half split equally among components;
  // genetic covariances start at half the phenotypic correlation scale to stay well inside the PSD cone
  VecD th((size_t)spec.n_theta(), 0.0);
  for (int c = 0; c <= spec.C; c++)
    for (int s = 0; s < spec.T; s++)
      for (int t = 0; t <= s; t++) {
        double v = pc((size_t)s, (size_t)t);
        double share = c == spec.C ? 0.5 : 0.5 / std::max(1, spec.C);
        th[(size_t)spec.idx(c, s, t)] = (s == t) ? share * v : 0.5 * share * v;
      }
  spec.apply_constraints(th);
  return th;
}

double delta_se(const std::function<double(const VecD&)>& f, const VecD& theta, const Mat& cov, double* value) {
  size_t n = theta.size();
  double f0 = f(theta);
  if (value) *value = f0;
  VecD g(n, 0.0), th = theta;
  for (size_t i = 0; i < n; i++) {
    double h = 1e-6 * std::max(std::fabs(theta[i]), 1e-3);
    th[i] = theta[i] + h; double fp = f(th);
    th[i] = theta[i] - h; double fm = f(th);
    th[i] = theta[i];
    g[i] = (fp - fm) / (2 * h);
    if (!std::isfinite(g[i])) g[i] = 0;
  }
  double v = 0;
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) v += g[i] * cov(i, j) * g[j];
  return v > 0 ? std::sqrt(v) : 0.0;
}

static bool solve_step(const Mat& AI, const VecD& score, VecD& step, Mat& AIinv) {
  size_t n = score.size();
  AIinv = AI;
  bool pd = sym_inverse(AIinv);
  if (!pd) AIinv = sym_pinv(AI, 1e-10);
  step.assign(n, 0.0);
  for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) step[i] += AIinv(i, j) * score[j];
  return pd;
}

FitResult reml_fit(const ModelSpec& spec_in, Evaluator& ev, const VecD& theta0, const FitOptions& fo) {
  ModelSpec spec = spec_in;
  const int T = spec.T, C = spec.C, nth = spec.n_theta();
  FitResult res;
  VecD theta = theta0;
  spec.apply_constraints(theta);
  std::vector<int> nbound((size_t)nth, 0);
  const double eps = 1e-6;
  int start_it = 0;
  if (fo.resume && !fo.checkpoint.empty() && file_exists(fo.checkpoint)) {
    std::ifstream in(fo.checkpoint);
    std::string tag;
    int n = 0, it = 0;
    if (in >> tag >> it >> n && tag == "streml_ckpt" && n == nth) {
      VecD th((size_t)n);
      bool good = true;
      for (int i = 0; i < n; i++) if (!(in >> th[(size_t)i])) good = false;
      for (int i = 0; i < n && good; i++) { int fx = 0; if (!(in >> fx)) { good = false; break; } if (fx && !spec.fixed[(size_t)i]) { spec.fixed[(size_t)i] = 1; spec.fixed_val[(size_t)i] = th[(size_t)i]; } }
      if (good) {
        theta = th; start_it = it;
        ev.load_state(fo.checkpoint + ".state");
        LOG.info("%sResumed from checkpoint %s (iteration %d)", fo.label.c_str(), fo.checkpoint.c_str(), it);
      }
    }
  }
  Mat AIinv, last_AI, last_mc, lastJ;
  bool have_eval = false;
  if (fo.verbose) {
    std::string hdr = fo.label + "Iter  ";
    LOG.info("%s%s REML iterations (max %d, tol %.1e)", fo.label.c_str(), ev.name().c_str(), fo.maxit, fo.tol);
  }
  for (int it = start_it; it < fo.maxit; it++) {
    Mat J = spec.jacobian(theta);
    size_t nf = J.c;
    res.n_free = (int)nf;
    EvalOut eo;
    if (nf == 0) { res.converged = true; break; }
    ev.eval(spec, theta, J, eo);
    res.total_cg += eo.cg_iters;
    if (!eo.ok) fail("REML evaluation failed at iteration %d: %s", it + 1, eo.note.c_str());
    VecD step;
    solve_step(eo.AI, eo.score, step, AIinv);
    last_AI = eo.AI; last_mc = eo.mc_cov; lastJ = J; have_eval = true;
    // cap the step length (in units of phenotypic variance; traits are scaled to unit variance)
    double mx = 0;
    for (double s : step) mx = std::max(mx, std::fabs(s));
    if (mx > 0.75) for (double& s : step) s *= 0.75 / mx;
    std::vector<int> fr = spec.free_idx();
    VecD cand;
    double scale = 1.0;
    bool bent = false;
    for (int half = 0; half < 30; half++) {
      cand = theta;
      for (size_t p = 0; p < nf; p++) cand[(size_t)fr[p]] += scale * step[p];
      spec.apply_constraints(cand);
      std::vector<Mat> G; Mat R;
      spec.unpack(cand, G, R);
      bool r_ok = true;
      if (T == 1) r_ok = R(0, 0) > eps;
      else { Mat L = R; r_ok = cholesky(L) && sym_min_eig(R) > eps; }
      if (r_ok) break;
      scale *= 0.5;
    }
    // boundary handling for the random components
    if (fo.constrain) {
      std::vector<Mat> G; Mat R;
      spec.unpack(cand, G, R);
      for (int c = 0; c < C; c++) {
        if (T == 1) {
          int i = spec.idx(c, 0, 0);
          if (spec.fixed[(size_t)i]) continue;
          if (cand[(size_t)i] < eps) {
            cand[(size_t)i] = eps; nbound[(size_t)i]++; bent = true;
            if (nbound[(size_t)i] >= 3) { spec.fixed[(size_t)i] = 1; spec.fixed_val[(size_t)i] = eps; if (fo.verbose) LOG.info("%s  component %d constrained at the boundary (variance ~ 0)", fo.label.c_str(), c + 1); }
          } else nbound[(size_t)i] = 0;
        } else {
          bool anyfree = false;
          for (int s = 0; s < T; s++) for (int t = 0; t <= s; t++) if (!spec.fixed[(size_t)spec.idx(c, s, t)]) anyfree = true;
          if (!anyfree) continue;
          if (sym_min_eig(G[(size_t)c]) < 0) {
            Mat B = G[(size_t)c];
            bend_psd(B, eps);
            for (int s = 0; s < T; s++) for (int t = 0; t <= s; t++) { int i = spec.idx(c, s, t); if (!spec.fixed[(size_t)i]) cand[(size_t)i] = B((size_t)s, (size_t)t); }
            bent = true;
          }
        }
      }
      spec.apply_constraints(cand);
    }
    double dmax = 0;
    for (int i = 0; i < nth; i++) dmax = std::max(dmax, std::fabs(cand[(size_t)i] - theta[(size_t)i]));
    theta = cand;
    res.iters = it + 1;
    ev.hint_step(dmax);
    if (fo.verbose) {
      std::string s;
      int shown = 0;
      for (int c = 0; c <= C && shown < 12; c++) for (int t = 0; t < T && shown < 12; t++, shown++) s += strprintf(" %.5f", theta[(size_t)spec.idx(c, t, t)]);
      LOG.info("%s  it %2d  max|d|=%.2e  step=%.3g%s  cg=%d  diag:%s%s", fo.label.c_str(), it + 1, dmax, scale, bent ? " (bounded)" : "", eo.cg_iters, s.c_str(),
               (C + 1) * T > 12 ? " ..." : "");
    }
    if (!fo.checkpoint.empty() && LOG.is_root) {
      std::ofstream o(fo.checkpoint + ".tmp");
      o << "streml_ckpt " << (it + 1) << " " << nth << "\n";
      o.precision(17);
      for (int i = 0; i < nth; i++) o << theta[(size_t)i] << (i + 1 < nth ? " " : "\n");
      for (int i = 0; i < nth; i++) o << (int)spec.fixed[(size_t)i] << (i + 1 < nth ? " " : "\n");
      o.close();
      port::replace_file(fo.checkpoint + ".tmp", fo.checkpoint);
      ev.save_state(fo.checkpoint + ".state");
    }
    // a variance just moved back to the boundary: the other parameters took a step computed without the bound, so the
    // iteration goes on until that variance is held fixed and they are fitted again
    if (dmax < fo.tol && it > start_it && !(bent && T == 1)) { res.converged = true; break; }
  }
  if (fo.verbose && !res.converged && res.n_free > 0) LOG.warn("%sREML did not converge in %d iterations", fo.label.c_str(), fo.maxit);
  res.theta = theta;
  res.cov.assign((size_t)nth, (size_t)nth);
  res.cov_ai.assign((size_t)nth, (size_t)nth);
  if (have_eval) {
    // covariance from the last evaluation (free set of that iteration)
    size_t nf = lastJ.c;
    Mat Vp = AIinv;  // AI^-1
    Mat Vmc(nf, nf);
    if (last_mc.r == nf && nf > 0) Vmc = matmul(matmul(AIinv, last_mc), AIinv);
    for (int i = 0; i < nth; i++)
      for (int j = 0; j < nth; j++) {
        double a = 0, b = 0;
        for (size_t p = 0; p < nf; p++) {
          double jp = lastJ((size_t)i, p);
          if (jp == 0) continue;
          for (size_t q = 0; q < nf; q++) { double jq = lastJ((size_t)j, q); if (jq != 0) { a += jp * Vp(p, q) * jq; b += jp * Vmc(p, q) * jq; } }
        }
        res.cov_ai((size_t)i, (size_t)j) = a;
        res.cov((size_t)i, (size_t)j) = a + b;
      }
  }
  for (int i = 0; i < nth; i++) if (spec.fixed[(size_t)i] && !spec_in.fixed[(size_t)i]) res.n_bound++;
  if (fo.want_logl) res.logl = ev.logl(spec, theta);
  return res;
}

// ---------------------------------------------------------------------------------------------
static double liab_factor(double K, double Pc) {
  double z = norm_pdf(norm_ppf(1.0 - K));
  return K * (1 - K) * K * (1 - K) / (z * z * Pc * (1 - Pc));
}

void write_reml_report(const std::string& out_prefix, const Problem& P, const ModelSpec& spec, const FitResult& fit,
                       const std::vector<LrtResult>& lrts, const std::string& method) {
  if (!LOG.is_root) return;
  const int T = spec.T, C = spec.C, nth = spec.n_theta();
  std::vector<std::string> cn = P.comp_names();
  // back-transform to the original trait scale
  VecD sc((size_t)nth), th((size_t)nth);
  for (int c = 0; c <= C; c++) for (int s = 0; s < T; s++) for (int t = 0; t <= s; t++) sc[(size_t)spec.idx(c, s, t)] = P.yscale[(size_t)s] * P.yscale[(size_t)t];
  Mat cov((size_t)nth, (size_t)nth);
  for (int i = 0; i < nth; i++) { th[(size_t)i] = fit.theta[(size_t)i] * sc[(size_t)i]; for (int j = 0; j < nth; j++) cov((size_t)i, (size_t)j) = fit.cov((size_t)i, (size_t)j) * sc[(size_t)i] * sc[(size_t)j]; }
  auto se_of = [&](int i) { double v = cov((size_t)i, (size_t)i); return v > 0 ? std::sqrt(v) : 0.0; };
  auto trtag = [&](int s) { return T == 1 ? std::string("") : strprintf("_tr%d", s + 1); };
  auto trtag2 = [&](int s, int t) { return T > 9 ? strprintf("_tr%d_%d", t + 1, s + 1) : strprintf("_tr%d%d", t + 1, s + 1); };
  auto gname = [&](int c) { return C == 1 ? std::string("G") : strprintf("G%d", c + 1); };

  std::string path = out_prefix + ".hsq";
  FILE* f = fopen(path.c_str(), "w");
  if (!f) fail("cannot write %s", path.c_str());
  std::vector<std::string> lines;
  auto emit = [&](const std::string& name, double v, double se) {
    std::string l = strprintf("%s\t%.6f\t%.6f", name.c_str(), v, se);
    fprintf(f, "%s\n", l.c_str());
    lines.push_back(l);
  };
  fprintf(f, "Source\tVariance\tSE\n");
  for (int c = 0; c < C; c++) {
    for (int t = 0; t < T; t++) emit(strprintf("V(%s)%s", gname(c).c_str(), trtag(t).c_str()), th[(size_t)spec.idx(c, t, t)], se_of(spec.idx(c, t, t)));
    for (int s = 1; s < T; s++) for (int t = 0; t < s; t++) emit(strprintf("C(%s)%s", gname(c).c_str(), trtag2(s, t).c_str()), th[(size_t)spec.idx(c, s, t)], se_of(spec.idx(c, s, t)));
  }
  for (int t = 0; t < T; t++) emit(strprintf("V(e)%s", trtag(t).c_str()), th[(size_t)spec.idx(C, t, t)], se_of(spec.idx(C, t, t)));
  for (int s = 1; s < T; s++) for (int t = 0; t < s; t++) emit(strprintf("C(e)%s", trtag2(s, t).c_str()), th[(size_t)spec.idx(C, s, t)], se_of(spec.idx(C, s, t)));
  for (int t = 0; t < T; t++) {
    double v, se = delta_se([&](const VecD& x) { double s = 0; for (int c = 0; c <= C; c++) s += x[(size_t)spec.idx(c, t, t)]; return s; }, th, cov, &v);
    emit(strprintf("Vp%s", trtag(t).c_str()), v, se);
  }
  std::vector<double> h2sum((size_t)T), h2sum_se((size_t)T);
  for (int c = 0; c < C; c++)
    for (int t = 0; t < T; t++) {
      double v, se = delta_se([&](const VecD& x) { double s = 0; for (int k = 0; k <= C; k++) s += x[(size_t)spec.idx(k, t, t)]; return x[(size_t)spec.idx(c, t, t)] / s; }, th, cov, &v);
      emit(strprintf("V(%s)/Vp%s", gname(c).c_str(), trtag(t).c_str()), v, se);
    }
  for (int t = 0; t < T; t++) {
    double v, se = delta_se([&](const VecD& x) { double s = 0, g = 0; for (int k = 0; k <= C; k++) s += x[(size_t)spec.idx(k, t, t)]; for (int k = 0; k < C; k++) g += x[(size_t)spec.idx(k, t, t)]; return g / s; }, th, cov, &v);
    h2sum[(size_t)t] = v; h2sum_se[(size_t)t] = se;
    if (C > 1) emit(strprintf("Sum of V(G)/Vp%s", trtag(t).c_str()), v, se);
  }
  for (int t = 0; t < T; t++) {
    if (!P.binary.empty() && P.binary[(size_t)t] && !P.prevalence.empty() && P.prevalence[(size_t)t] > 0) {
      double fac = liab_factor(P.prevalence[(size_t)t], P.case_frac[(size_t)t]);
      fprintf(f, "The estimate of variance explained on the observed scale is transformed to that on the underlying scale:\n");
      fprintf(f, "(Proportion of cases in the sample = %g; User-specified disease prevalence = %g)\n", P.case_frac[(size_t)t], P.prevalence[(size_t)t]);
      if (C == 1) emit(strprintf("V(G)/Vp_L%s", trtag(t).c_str()), h2sum[(size_t)t] * fac, h2sum_se[(size_t)t] * fac);
      else {
        for (int c = 0; c < C; c++) {
          double v, se = delta_se([&](const VecD& x) { double s = 0; for (int k = 0; k <= C; k++) s += x[(size_t)spec.idx(k, t, t)]; return x[(size_t)spec.idx(c, t, t)] / s; }, th, cov, &v);
          emit(strprintf("V(%s)/Vp_L%s", gname(c).c_str(), trtag(t).c_str()), v * fac, se * fac);
        }
        emit(strprintf("Sum of V(G)/Vp_L%s", trtag(t).c_str()), h2sum[(size_t)t] * fac, h2sum_se[(size_t)t] * fac);
      }
    }
  }
  for (int c = 0; c < C; c++)
    for (int s = 1; s < T; s++)
      for (int t = 0; t < s; t++) {
        double v, se = delta_se([&](const VecD& x) {
          double a = x[(size_t)spec.idx(c, s, s)], b = x[(size_t)spec.idx(c, t, t)];
          return (a > 0 && b > 0) ? x[(size_t)spec.idx(c, s, t)] / std::sqrt(a * b) : 0.0; }, th, cov, &v);
        std::string nm = (C == 1 && T == 2) ? "rG" : strprintf("rG%s%s", C == 1 ? "" : strprintf("(%s)", gname(c).c_str()).c_str(), trtag2(s, t).c_str());
        emit(nm, v, se);
      }
  if (std::isfinite(fit.logl)) fprintf(f, "logL\t%.3f\n", fit.logl);
  for (const LrtResult& l : lrts) {
    if (!l.done) continue;
    if (lrts.size() == 1 && l.label.empty()) {
      fprintf(f, "logL0\t%.3f\nLRT\t%.3f\ndf\t%d\nPval\t%.4e\n", l.logl0, l.lrt, l.df, l.pval);
    } else {
      fprintf(f, "logL0(%s)\t%.3f\nLRT(%s)\t%.3f\ndf(%s)\t%d\nPval(%s)\t%.4e\n", l.label.c_str(), l.logl0, l.label.c_str(), l.lrt, l.label.c_str(), l.df, l.label.c_str(), l.pval);
    }
  }
  if (T == 1) fprintf(f, "n\t%zu\n", P.nobs[0]);
  else for (int t = 0; t < T; t++) fprintf(f, "n%s\t%zu\n", trtag(t).c_str(), P.nobs[(size_t)t]);
  fclose(f);

  // the log has streml's own names (vg, ve, vp, h2, rg, cov_g, cov_e); the .hsq file keeps the GCTA layout
  auto own = [&](const std::string& n) {
    auto tail = [&](size_t from) { return n.substr(from); };
    if (n.compare(0, 16, "Sum of V(G)/Vp_L") == 0) return "h2_liability_total" + tail(16);
    if (n.compare(0, 14, "Sum of V(G)/Vp") == 0) return "h2_total" + tail(14);
    if (n.compare(0, 2, "Vp") == 0) return "vp" + tail(2);
    if (n.compare(0, 2, "rG") == 0) {
      std::string r = "rg" + tail(2);
      for (char& ch : r) if (ch == '(') ch = '_';
      r.erase(std::remove(r.begin(), r.end(), ')'), r.end());
      return r;
    }
    const size_t close = n.find(')');
    if (close == std::string::npos || n.size() < 4 || n[1] != '(') return n;
    const std::string comp = n.substr(2, close - 2), rest = tail(close + 1), ctag = (comp == "G" || comp == "e") ? "" : "_" + comp;
    if (n[0] == 'C') return (comp == "e" ? std::string("cov_e") : "cov_g" + ctag) + rest;
    if (comp == "e") return "ve" + rest;
    if (rest.compare(0, 5, "/Vp_L") == 0) return "h2_liability" + ctag + rest.substr(5);
    if (rest.compare(0, 3, "/Vp") == 0) return "h2" + ctag + rest.substr(3);
    return "vg" + ctag + rest;
  };
  LOG.info("\nResults (%s%s)", method.c_str(), fit.converged ? "" : "; NOT CONVERGED");
  LOG.info("  %-22s %12s %12s", "quantity", "estimate", "SE");
  for (const std::string& l : lines) {
    const size_t t1 = l.find('\t'), t2 = l.find('\t', t1 + 1);
    LOG.info("  %-22s %12s %12s", own(l.substr(0, t1)).c_str(), l.substr(t1 + 1, t2 - t1 - 1).c_str(), l.substr(t2 + 1).c_str());
  }
  if (std::isfinite(fit.logl)) LOG.info("  %-22s %12.3f", "logL", fit.logl);
  for (const LrtResult& l : lrts) if (l.done) LOG.info("  %-22s LRT %.3f, df %d, logL0 %.3f, P %.4e", l.label.empty() ? "test" : ("test " + l.label).c_str(), l.lrt, l.df, l.logl0, l.pval);
  if (C == 1 && T == 1) LOG.info("  %-22s %s", "component", cn[0].c_str());
  else for (int c = 0; c < C; c++) LOG.info("  %-22s %s", strprintf("component G%d", c + 1).c_str(), cn[(size_t)c].c_str());
  LOG.info("  %-22s %s", "file", path.c_str());

  if (T > 1) {
    std::string mp = out_prefix + ".mt.txt";
    FILE* g = fopen(mp.c_str(), "w");
    if (!g) fail("cannot write %s", mp.c_str());
    auto mat_out = [&](const std::string& title, const std::function<double(const VecD&, int, int)>& fn) {
      fprintf(g, "# %s (estimate)\n", title.c_str());
      Mat E((size_t)T, (size_t)T), S((size_t)T, (size_t)T);
      for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) { double v; S((size_t)s, (size_t)t) = delta_se([&](const VecD& x) { return fn(x, s, t); }, th, cov, &v); E((size_t)s, (size_t)t) = v; }
      for (int s = 0; s < T; s++) { for (int t = 0; t < T; t++) fprintf(g, "%s%.6f", t ? "\t" : "", E((size_t)s, (size_t)t)); fprintf(g, "\n"); }
      fprintf(g, "# %s (SE)\n", title.c_str());
      for (int s = 0; s < T; s++) { for (int t = 0; t < T; t++) fprintf(g, "%s%.6f", t ? "\t" : "", S((size_t)s, (size_t)t)); fprintf(g, "\n"); }
    };
    fprintf(g, "# traits:");
    for (int t = 0; t < T; t++) fprintf(g, " %s", P.trait_names[(size_t)t].c_str());
    fprintf(g, "\n");
    for (int c = 0; c < C; c++) {
      mat_out(strprintf("Genetic covariance matrix, component %s", cn[(size_t)c].c_str()), [&](const VecD& x, int s, int t) { return x[(size_t)spec.idx(c, s, t)]; });
      mat_out(strprintf("Genetic correlation matrix, component %s", cn[(size_t)c].c_str()), [&](const VecD& x, int s, int t) {
        if (s == t) return 1.0;
        double a = x[(size_t)spec.idx(c, s, s)], b = x[(size_t)spec.idx(c, t, t)];
        return (a > 0 && b > 0) ? x[(size_t)spec.idx(c, s, t)] / std::sqrt(a * b) : 0.0; });
    }
    if (C > 1) {
      mat_out("Total genetic covariance matrix", [&](const VecD& x, int s, int t) { double v = 0; for (int c = 0; c < C; c++) v += x[(size_t)spec.idx(c, s, t)]; return v; });
      mat_out("Total genetic correlation matrix", [&](const VecD& x, int s, int t) {
        if (s == t) return 1.0;
        double a = 0, b = 0, v = 0;
        for (int c = 0; c < C; c++) { a += x[(size_t)spec.idx(c, s, s)]; b += x[(size_t)spec.idx(c, t, t)]; v += x[(size_t)spec.idx(c, s, t)]; }
        return (a > 0 && b > 0) ? v / std::sqrt(a * b) : 0.0; });
    }
    mat_out("Residual covariance matrix", [&](const VecD& x, int s, int t) { return x[(size_t)spec.idx(C, s, t)]; });
    mat_out("Residual correlation matrix", [&](const VecD& x, int s, int t) {
      if (s == t) return 1.0;
      double a = x[(size_t)spec.idx(C, s, s)], b = x[(size_t)spec.idx(C, t, t)];
      return (a > 0 && b > 0) ? x[(size_t)spec.idx(C, s, t)] / std::sqrt(a * b) : 0.0; });
    fclose(g);
    LOG.info("Multi-trait matrices (estimates and SEs) saved to %s", mp.c_str());
  }
}

}  // namespace streml
