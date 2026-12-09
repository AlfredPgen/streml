// streml-sim: genotype / phenotype simulator used by the tests and benchmarks.
// Genotypes: haplotypes thresholded from a latent uniform that is re-drawn along the genome (LD blocks with
// heterogeneous LD), optional population structure (Balding-Nichols) and sib pairs.
// Phenotypes: multi-trait polygenic model with known genetic / residual covariance, MAF-dependent architecture
// (alpha), covariates, GxE, binary traits via liability threshold, per-trait missingness.
#include "linalg.hpp"
#include "util.hpp"
#include <algorithm>
#include <map>
#include <omp.h>

using namespace streml;

static std::map<std::string, std::vector<std::string>> parse(int argc, char** argv) {
  std::map<std::string, std::vector<std::string>> m;
  std::string cur;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a.size() > 2 && a[0] == '-' && a[1] == '-') { cur = a.substr(2); m[cur]; }
    else if (!cur.empty()) m[cur].push_back(a);
  }
  return m;
}
static double numopt(std::map<std::string, std::vector<std::string>>& m, const std::string& k, double def) {
  auto it = m.find(k);
  if (it == m.end() || it->second.empty()) return def;
  return atof(it->second[0].c_str());
}
static std::vector<double> listopt(std::map<std::string, std::vector<std::string>>& m, const std::string& k, size_t n, double def) {
  std::vector<double> v(n, def);
  auto it = m.find(k);
  if (it == m.end() || it->second.empty()) return v;
  for (size_t i = 0; i < n; i++) v[i] = atof(it->second[std::min(i, it->second.size() - 1)].c_str());
  return v;
}

int main(int argc, char** argv) {
  streml::port::binary_stdio();
  try {
    auto o = parse(argc, argv);
    if (argc < 2 || o.count("help")) {
      printf("streml-sim --out P --n N --m M [--chr 4] [--seed 1] [--maf-min 0.01] [--maf-max 0.5] [--rare-frac 0 --rare-min 0.002 --rare-max 0.01]\n"
             "  [--miss 0] [--npop 1 --fst 0.01 --pop-effect 0] [--sib-frac 0] [--bp-step 2000] [--ld-block 40]\n"
             "  [--traits T --h2 a b .. --rg r --re r --causal 0.5 --alpha -1 --ld-dep 0] [--covar c] [--pheno-miss f ..]\n"
             "  [--prevalence k ..] [--gxe h2gxe] [--threads n]\n");
      return 0;
    }
    const std::string out = o.count("out") && !o["out"].empty() ? o["out"][0] : "sim";
    const size_t N = (size_t)numopt(o, "n", 2000), M = (size_t)numopt(o, "m", 5000);
    const int nchr = (int)numopt(o, "chr", 4);
    const uint64_t seed = (uint64_t)numopt(o, "seed", 1);
    const double maf_min = numopt(o, "maf-min", 0.01), maf_max = numopt(o, "maf-max", 0.5), rare_frac = numopt(o, "rare-frac", 0.0);
    const double rare_min = numopt(o, "rare-min", 0.002), rare_max = numopt(o, "rare-max", 0.01);
    const double miss = numopt(o, "miss", 0.0), fst = numopt(o, "fst", 0.01), pop_effect = numopt(o, "pop-effect", 0.0);
    const int npop = (int)numopt(o, "npop", 1);
    const double sib_frac = numopt(o, "sib-frac", 0.0);
    const int bp_step = (int)numopt(o, "bp-step", 2000), ld_block = (int)numopt(o, "ld-block", 40);
    const int T = (int)numopt(o, "traits", 1);
    std::vector<double> h2 = listopt(o, "h2", (size_t)T, 0.5);
    const double rg = numopt(o, "rg", 0.5), re = numopt(o, "re", 0.2), causal = numopt(o, "causal", 0.5), alpha = numopt(o, "alpha", -1.0);
    const double ld_dep = numopt(o, "ld-dep", 0.0);  // causal variants enriched (>0) / depleted (<0) in high-LD blocks
    const int ncov = (int)numopt(o, "covar", 0);
    std::vector<double> pmiss = listopt(o, "pheno-miss", (size_t)T, 0.0), prev = listopt(o, "prevalence", (size_t)T, 0.0);
    const double h2gxe = numopt(o, "gxe", 0.0);
    // --exact-model: effects are drawn with their model variance and NOT rescaled, so that data follow the random-effects
    // model exactly and estimates can be compared with the target parameters (calibration of standard errors)
    const bool exact_model = o.count("exact-model") > 0;
    int threads = (int)numopt(o, "threads", 0);
    if (threads > 0) omp_set_num_threads(threads);

    Xoshiro rng(seed);
    // ---- population labels, families ----
    std::vector<int> pop(N, 0);
    size_t nsib_fam = (size_t)(sib_frac * N / 2);
    std::vector<long> fam_of(N, -1);  // family index for sibs
    for (size_t f = 0; f < nsib_fam; f++) { fam_of[2 * f] = (long)f; fam_of[2 * f + 1] = (long)f; }
    for (size_t i = 0; i < N; i++) pop[i] = fam_of[i] >= 0 ? (int)(fam_of[i] % npop) : (int)(rng.next() % (uint64_t)npop);
    // ---- variant metadata ----
    std::vector<double> p0(M);                 // ancestral frequency
    std::vector<std::vector<float>> pk((size_t)npop, std::vector<float>(M));
    std::vector<float> rho(M);                 // probability of keeping the latent uniform at this step
    std::vector<int> chr(M), pos(M);
    {
      size_t per = (M + nchr - 1) / nchr;
      float cur_rho = 0;
      int left = 0;
      static const float rhos[5] = {0.0f, 0.5f, 0.8f, 0.95f, 0.99f};
      for (size_t j = 0; j < M; j++) {
        chr[j] = (int)(j / per) + 1;
        pos[j] = (int)((j % per) + 1) * bp_step;
        if (left == 0 || j % per == 0) { cur_rho = rhos[rng.next() % 5]; left = 1 + (int)(rng.uniform() * 2 * ld_block); rho[j] = -1.f; }  // block start: everyone resamples
        else rho[j] = cur_rho;
        left--;
        double f = (rng.uniform() < rare_frac) ? rare_min + (rare_max - rare_min) * rng.uniform() : maf_min + (maf_max - maf_min) * rng.uniform();
        if (rng.uniform() < 0.5) f = 1 - f;
        p0[j] = f;
        for (int k = 0; k < npop; k++) {
          double pkj = f;
          if (npop > 1 && fst > 0) { double a = f * (1 - fst) / fst, b = (1 - f) * (1 - fst) / fst; pkj = rng.beta(a, b); pkj = std::min(0.999, std::max(0.001, pkj)); }
          pk[(size_t)k][j] = (float)pkj;
        }
      }
    }
    // ---- effects ----
    const int nG = 1 + (h2gxe > 0 ? 2 : 0);  // main effect + two environment-specific effect sets
    std::vector<std::vector<float>> beta((size_t)T * nG, std::vector<float>(M, 0.f));
    {
      Mat Rg((size_t)T, (size_t)T);
      for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Rg((size_t)s, (size_t)t) = s == t ? 1.0 : rg;
      if (!cholesky(Rg)) fail("genetic correlation matrix is not positive definite");
      std::vector<double> zz((size_t)T);
      for (size_t j = 0; j < M; j++) {
        double pc = causal;
        if (ld_dep != 0) pc = std::min(1.0, std::max(0.0, causal * (1.0 + ld_dep * (rho[j] > 0.9f ? 1.0 : (rho[j] < 0.6f ? -1.0 : 0.0)))));
        if (rng.uniform() >= pc) continue;
        double hj = 2 * p0[j] * (1 - p0[j]), sd = std::pow(hj, 0.5 * (1.0 + alpha));
        for (int e = 0; e < nG; e++) {
          for (int t = 0; t < T; t++) zz[(size_t)t] = rng.normal();
          for (int t = 0; t < T; t++) { double v = 0; for (int q = 0; q <= t; q++) v += Rg((size_t)t, (size_t)q) * zz[(size_t)q]; beta[(size_t)e * T + t][j] = (float)(v * sd); }
        }
      }
    }
    if (exact_model) {
      double S = 0;
      for (size_t j = 0; j < M; j++) if (beta[0][j] != 0.f) S += std::pow(2 * p0[j] * (1 - p0[j]), 1.0 + alpha);
      for (int e = 0; e < nG; e++) for (int t = 0; t < T; t++) { double sc = std::sqrt((e == 0 ? h2[(size_t)t] : h2gxe) / S); for (size_t j = 0; j < M; j++) beta[(size_t)e * T + t][j] *= (float)sc; }
    }
    // ---- genotype generation in chunks ----
    FILE* fb = fopen((out + ".bed").c_str(), "wb");
    if (!fb) fail("cannot write %s.bed", out.c_str());
    const uint8_t magic[3] = {0x6c, 0x1b, 0x01};
    fwrite(magic, 1, 3, fb);
    const size_t bpv = (N + 3) / 4, CH = 512;
    std::vector<uint8_t> buf(CH * bpv);
    // haplotype state: for unrelated individuals 2 haplotypes; for sib families 4 parental haplotypes per family
    struct HS { float u; };
    std::vector<HS> hs(2 * N + 4 * nsib_fam);
    std::vector<Xoshiro> rs(N + nsib_fam);
    for (size_t i = 0; i < rs.size(); i++) rs[i].reseed(seed * 1000003ULL + i);
    std::vector<uint8_t> sibsel(4 * nsib_fam, 0);  // which parental haplotype each child gamete copies
    std::vector<double> gv((size_t)T * nG * N, 0.0);
    std::vector<int> env(N, 0);
    for (size_t i = 0; i < N; i++) env[i] = (int)(rng.next() & 1);
    static const uint8_t bedcode[4] = {3, 2, 0, 1};  // count of A1 (0,1,2) / missing(3) -> bed 2-bit code
    for (size_t j0 = 0; j0 < M; j0 += CH) {
      size_t m = std::min(CH, M - j0);
      memset(buf.data(), 0, m * bpv);
      // unrelated individuals
#pragma omp parallel for schedule(dynamic, 64)
      for (size_t i = 2 * nsib_fam; i < N; i++) {
        Xoshiro& r = rs[i];
        HS* h = &hs[2 * i];
        const float* pp = pk[(size_t)pop[i]].data();


        for (size_t q = 0; q < m; q++) {
          size_t j = j0 + q;
          uint64_t x = r.next();
          float keep = rho[j];
          int c = 0;
          for (int a = 0; a < 2; a++) {
            float dec = (float)((x >> (16 * a)) & 0xFFFF) * (1.0f / 65536.0f);
            if (dec >= keep) h[a].u = (float)r.uniform();
            c += h[a].u < pp[j];
          }
          const int ctrue = c;  // phenotypes depend on the true genotype; missingness is only a measurement failure
          if (miss > 0 && (float)((x >> 40) & 0xFFFF) * (1.0f / 65536.0f) < miss) c = 3;
#pragma omp atomic
          buf[q * bpv + (i >> 2)] |= (uint8_t)(bedcode[c] << (2 * (i & 3)));
          c = ctrue;
          {
            double pj = p0[j], z = (c - 2 * pj) / std::sqrt(2 * pj * (1 - pj));
            for (int t = 0; t < T; t++) {
              float b = beta[(size_t)t][j];
              if (b != 0.f) gv[(size_t)t * N + i] += z * b;
              if (nG > 1) { float b2 = beta[(size_t)(1 + env[i]) * T + t][j]; if (b2 != 0.f) gv[(size_t)((1 + env[i]) * T + t) * N + i] += z * b2; }
            }
          }
        }
      }
      // sib pairs
#pragma omp parallel for schedule(dynamic, 16)
      for (size_t f = 0; f < nsib_fam; f++) {
        Xoshiro& r = rs[N + f];
        HS* h = &hs[2 * N + 4 * f];
        const float* pp = pk[(size_t)pop[2 * f]].data();
        uint8_t* sel = &sibsel[4 * f];
        for (size_t q = 0; q < m; q++) {
          size_t j = j0 + q;
          uint64_t x = r.next();
          float keep = rho[j];
          int al[4];
          for (int a = 0; a < 4; a++) {
            float dec = (float)((x >> (12 * a)) & 0xFFF) * (1.0f / 4096.0f);
            if (dec >= keep) h[a].u = (float)r.uniform();
            al[a] = h[a].u < pp[j];
          }
          uint64_t y = r.next();
          bool newchr = (j == 0) || chr[j] != chr[j - 1];
          for (int ch = 0; ch < 2; ch++) {
            size_t i = 2 * f + ch;
            for (int gm = 0; gm < 2; gm++) {
              uint8_t& s = sel[ch * 2 + gm];
              uint32_t rr = (uint32_t)((y >> (16 * (ch * 2 + gm))) & 0xFFFF);
              if (newchr) s = rr & 1;
              else if (rr < 131) s ^= 1;  // ~0.2% recombination per step
            }
            int c = al[sel[ch * 2 + 0]] + al[2 + sel[ch * 2 + 1]];
            uint64_t x2 = r.next();
            const int ctrue = c;
            if (miss > 0 && (float)(x2 & 0xFFFF) * (1.0f / 65536.0f) < miss) c = 3;
#pragma omp atomic
            buf[q * bpv + (i >> 2)] |= (uint8_t)(bedcode[c] << (2 * (i & 3)));
            c = ctrue;
            {
              double pj = p0[j], z = (c - 2 * pj) / std::sqrt(2 * pj * (1 - pj));
              for (int t = 0; t < T; t++) {
                float b = beta[(size_t)t][j];
                if (b != 0.f) gv[(size_t)t * N + i] += z * b;
                if (nG > 1) { float b2 = beta[(size_t)(1 + env[i]) * T + t][j]; if (b2 != 0.f) gv[(size_t)((1 + env[i]) * T + t) * N + i] += z * b2; }
              }
            }
          }
        }
      }
      if (fwrite(buf.data(), 1, m * bpv, fb) != m * bpv) fail("write error");
    }
    fclose(fb);
    FILE* f = fopen((out + ".bim").c_str(), "w");
    for (size_t j = 0; j < M; j++) fprintf(f, "%d\tsnp%zu\t0\t%d\tA\tC\n", chr[j], j + 1, pos[j]);
    fclose(f);
    f = fopen((out + ".fam").c_str(), "w");
    for (size_t i = 0; i < N; i++) {
      if (fam_of[i] >= 0) fprintf(f, "fam%ld\tid%zu\t0\t0\t0\t-9\n", fam_of[i] + 1, i + 1);
      else fprintf(f, "id%zu\tid%zu\t0\t0\t0\t-9\n", i + 1, i + 1);
    }
    fclose(f);

    // ---- phenotypes ----
    auto var_of = [&](const double* v) { double m = 0, s = 0; for (size_t i = 0; i < N; i++) m += v[i] / N; for (size_t i = 0; i < N; i++) s += (v[i] - m) * (v[i] - m) / (N - 1); return s; };
    auto cov_of = [&](const double* a, const double* b) { double ma = 0, mb = 0, s = 0; for (size_t i = 0; i < N; i++) { ma += a[i] / N; mb += b[i] / N; } for (size_t i = 0; i < N; i++) s += (a[i] - ma) * (b[i] - mb) / (N - 1); return s; };
    std::vector<double> gx((size_t)T * N, 0.0);
    for (int t = 0; t < T; t++) {
      double* g = &gv[(size_t)t * N];
      double v = var_of(g), sc = exact_model ? 1.0 : (v > 0 ? std::sqrt(h2[(size_t)t] / v) : 0);
      for (size_t i = 0; i < N; i++) g[i] *= sc;
      if (nG > 1) {
        double* x = &gx[(size_t)t * N];
        for (size_t i = 0; i < N; i++) x[i] = gv[(size_t)((1 + env[i]) * T + t) * N + i];
        double vx = var_of(x), sx = exact_model ? 1.0 : (vx > 0 ? std::sqrt(h2gxe / vx) : 0);
        for (size_t i = 0; i < N; i++) x[i] *= sx;
      }
    }
    std::vector<double> cov((size_t)ncov * N), ceff((size_t)ncov * T);
    for (auto& v : cov) v = rng.normal();
    for (auto& v : ceff) v = 0.3 * rng.normal();
    Mat Re((size_t)T, (size_t)T);
    for (int s = 0; s < T; s++) for (int t = 0; t < T; t++) Re((size_t)s, (size_t)t) = s == t ? 1.0 : re;
    if (!cholesky(Re)) fail("residual correlation matrix is not positive definite");
    std::vector<double> y((size_t)T * N), ee((size_t)T * N);
    std::vector<double> zz((size_t)T);
    for (size_t i = 0; i < N; i++) {
      for (int t = 0; t < T; t++) zz[(size_t)t] = rng.normal();
      for (int t = 0; t < T; t++) {
        double e = 0;
        for (int q = 0; q <= t; q++) e += Re((size_t)t, (size_t)q) * zz[(size_t)q];
        double ve = 1.0 - h2[(size_t)t] - (nG > 1 ? h2gxe : 0.0);
        if (ve <= 0) fail("h2 (+ gxe) must be < 1");
        e *= std::sqrt(ve);
        ee[(size_t)t * N + i] = e;
        double v = gv[(size_t)t * N + i] + gx[(size_t)t * N + i] + e;
        for (int c = 0; c < ncov; c++) v += ceff[(size_t)c * T + t] * cov[(size_t)c * N + i];
        v += pop_effect * pop[i] + (nG > 1 ? 0.2 * env[i] : 0.0);
        y[(size_t)t * N + i] = v;
      }
    }
    f = fopen((out + ".truth").c_str(), "w");
    fprintf(f, "N\t%zu\nM\t%zu\nT\t%d\n", N, M, T);
    for (int t = 0; t < T; t++) {
      double vg = var_of(&gv[(size_t)t * N]), ve = var_of(&ee[(size_t)t * N]), vx = var_of(&gx[(size_t)t * N]);
      fprintf(f, "h2_target_tr%d\t%.6f\nh2_realized_tr%d\t%.6f\n", t + 1, h2[(size_t)t], t + 1, vg / (vg + vx + ve));
      if (nG > 1) fprintf(f, "h2gxe_realized_tr%d\t%.6f\n", t + 1, vx / (vg + vx + ve));
      fprintf(f, "vg_tr%d\t%.6f\nve_tr%d\t%.6f\n", t + 1, vg, t + 1, ve);
    }
    for (int s = 1; s < T; s++) for (int t = 0; t < s; t++) {
      double cg = cov_of(&gv[(size_t)s * N], &gv[(size_t)t * N]), ce = cov_of(&ee[(size_t)s * N], &ee[(size_t)t * N]);
      fprintf(f, "rg_target_tr%d%d\t%.6f\nrg_realized_tr%d%d\t%.6f\nre_realized_tr%d%d\t%.6f\ncg_tr%d%d\t%.6f\n", t + 1, s + 1, rg, t + 1, s + 1,
              cg / std::sqrt(var_of(&gv[(size_t)s * N]) * var_of(&gv[(size_t)t * N])), t + 1, s + 1, ce / std::sqrt(var_of(&ee[(size_t)s * N]) * var_of(&ee[(size_t)t * N])), t + 1, s + 1, cg);
    }
    fclose(f);
    // liability threshold
    std::vector<std::vector<int>> ymiss((size_t)T, std::vector<int>(N, 0));
    for (int t = 0; t < T; t++) {
      if (prev[(size_t)t] > 0) {
        double* yt = &y[(size_t)t * N];
        double m = 0;
        for (size_t i = 0; i < N; i++) m += yt[i] / N;
        double sd = std::sqrt(var_of(yt)), thr = norm_ppf(1 - prev[(size_t)t]);
        for (size_t i = 0; i < N; i++) yt[i] = ((yt[i] - m) / sd > thr) ? 1.0 : 0.0;
      }
      for (size_t i = 0; i < N; i++) ymiss[(size_t)t][i] = rng.uniform() < pmiss[(size_t)t];
    }
    f = fopen((out + ".phen").c_str(), "w");
    FILE* fi = fopen((out + ".fam").c_str(), "r");
    std::vector<std::string> fid(N), iid(N);
    { char a[256], b[256]; for (size_t i = 0; i < N; i++) { if (fscanf(fi, "%255s %255s %*s %*s %*s %*s", a, b) != 2) fail("fam reread"); fid[i] = a; iid[i] = b; } }
    fclose(fi);
    for (size_t i = 0; i < N; i++) {
      fprintf(f, "%s\t%s", fid[i].c_str(), iid[i].c_str());
      for (int t = 0; t < T; t++) { if (ymiss[(size_t)t][i]) fprintf(f, "\tNA"); else if (prev[(size_t)t] > 0) fprintf(f, "\t%d", (int)y[(size_t)t * N + i]); else fprintf(f, "\t%.6f", y[(size_t)t * N + i]); }
      fprintf(f, "\n");
    }
    fclose(f);
    if (ncov > 0) {
      f = fopen((out + ".qcovar").c_str(), "w");
      for (size_t i = 0; i < N; i++) { fprintf(f, "%s\t%s", fid[i].c_str(), iid[i].c_str()); for (int c = 0; c < ncov; c++) fprintf(f, "\t%.5f", cov[(size_t)c * N + i]); fprintf(f, "\n"); }
      fclose(f);
    }
    if (nG > 1) {
      f = fopen((out + ".gxe").c_str(), "w");
      for (size_t i = 0; i < N; i++) fprintf(f, "%s\t%s\t%s\n", fid[i].c_str(), iid[i].c_str(), env[i] ? "E1" : "E0");
      fclose(f);
    }
    if (npop > 1) {
      f = fopen((out + ".pop").c_str(), "w");
      for (size_t i = 0; i < N; i++) fprintf(f, "%s\t%s\tpop%d\n", fid[i].c_str(), iid[i].c_str(), pop[i]);
      fclose(f);
    }
    printf("streml-sim: wrote %s.{bed,bim,fam,phen,truth} (N=%zu, M=%zu, T=%d)\n", out.c_str(), N, M, T);
  } catch (const std::exception& e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  return 0;
}
