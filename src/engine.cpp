#include "engine.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <omp.h>

namespace streml {

static const int KB = (int)GenoStore::KB;
static const int OB = 16;  // output columns processed per cache block in pass 2
static const int IB = 16;  // input columns processed per cache block in pass 1
static const size_t SSUB = 1024;  // carrier-list variants per work item

namespace {
struct BlockMeta {
  int mk = 0;
  int ord[GenoStore::KB];
  int grp[GenoStore::KB];
  double dj[GenoStore::KB];
  const uint8_t* src[GenoStore::KB];
  std::vector<int> gstart;
  size_t t_off = 0, lut_off = 0;
  const uint32_t* gi = nullptr;
};
struct Seg { int o0, o1, jlo, jhi; };
}  // namespace

// One lock per sample stripe. A worker that finds a stripe busy moves on to another stripe and comes back later,
// so nobody waits unless every remaining stripe is being written by somebody else.
struct Engine::Locks {
  std::unique_ptr<std::atomic<uint8_t>[]> f;
  size_t n = 0;
  void resize(size_t n_) {
    if (n_ > n) { f.reset(new std::atomic<uint8_t>[n_]); n = n_; }
    for (size_t i = 0; i < n; i++) f[i].store(0, std::memory_order_relaxed);
  }
  bool try_lock(size_t i) { return f[i].exchange(1, std::memory_order_acquire) == 0; }
  void unlock(size_t i) { f[i].store(0, std::memory_order_release); }
};
template <class F>
static inline void each_stripe(Engine::Locks& L, size_t n, size_t start, std::vector<uint8_t>& done, F&& fn) {
  done.assign(n, 0);
  size_t left = n;
  start %= n;
  while (left) {
    bool progress = false;
    for (size_t k = 0; k < n; k++) {
      size_t s = start + k;
      if (s >= n) s -= n;
      if (done[s] || !L.try_lock(s)) continue;
      fn(s);
      L.unlock(s);
      done[s] = 1;
      left--;
      progress = true;
    }
    if (!progress) std::this_thread::yield();
  }
}

// per-thread scratch and accumulators (merged once at the end of a pass)
struct Engine::Work {
  ABuf<float> A;      // KB x tile
  ABuf<float> Tt;     // KB x IB
  ABuf<float> O;      // OB x tile
  ABuf<float> lut, C;
  std::vector<BlockMeta> bm;
  std::vector<std::vector<Seg>> segs;
  std::vector<double> T, gram, gram_jk, cst, acc;
  std::vector<int> olo, ohi, fill;
  std::vector<uint8_t> io, done, packed;
  double cv1 = 0, cv2 = 0;
  // carrier lists
  SparseChunk tmp;
  std::vector<float> val, lut0;
  std::vector<int> sgrp;
  std::vector<double> sdj, sT;
  std::vector<uint32_t> split;
  ABuf<float> sC, sacc;
};

Engine::Engine(GenoData& g_) : g(g_) {
  int nt = omp_get_max_threads();
  work_.resize((size_t)nt, nullptr);
  tile_locks_ = new Locks();
  stripe_locks_ = new Locks();
}
Engine::~Engine() {
  for (Work* w : work_) delete w;
  delete tile_locks_;
  delete stripe_locks_;
  if (gpu_) gpu_destroy(gpu_);
}
double Engine::gflops() const {
  if (sec_total <= 0) return 0;
  return 2.0 * (colvar1 + colvar2) * (double)g.N / sec_total * 1e-9;
}
Engine::Work& Engine::work(int tid) {
  if ((size_t)tid >= work_.size()) fail("engine: more threads than at start-up");
  Work*& wp = work_[(size_t)tid];
  if (!wp) wp = new Work();
  return *wp;
}

// ------------------------------------------------------------------------------------------------------------
// Dense variants. A work item is a "super-block" of up to nb kernel blocks (nb * KB consecutive rows of the dense
// store) that ONE thread takes through both half-passes:
//   pass 1  T = Z_b' V     tile by tile, T is private to the thread
//   mixing  C = d * Mix T  tiny
//   pass 2  Out += Z_b C'  tile by tile; each tile of Out is protected by a try-lock
// Threads therefore never wait for each other between the half-passes and there is a single fork/join per pass.

// metadata + value tables for the kernel blocks of dense rows [d0, d0 + m); returns the number of active variants
size_t Engine::prep_dense(const PassSpec& sp, Work& w, const uint8_t* ptr, size_t d0, size_t m) {
  const GenoStore& st = g.store;
  const size_t bpv = st.bpv;
  const int nin = sp.diag_mode ? 0 : sp.n_in, ng = g.n_groups;
  const int nb = (int)((m + KB - 1) / KB);
  const size_t lw = st.dosage8 ? 256 : 4;
  if (w.bm.size() < (size_t)nb) w.bm.resize((size_t)nb);
  size_t tot_mk = 0;
  for (int b = 0; b < nb; b++) {
    BlockMeta& M = w.bm[(size_t)b];
    const int mb = (int)std::min<size_t>(KB, m - (size_t)b * KB);
    M.gi = g.dense_gidx.data() + d0 + (size_t)b * KB;
    M.gstart.assign((size_t)ng + 1, 0);
    for (int q = 0; q < mb; q++) { int k = g.group[M.gi[q]]; if (k >= 0) M.gstart[(size_t)k + 1]++; }
    for (int k = 0; k < ng; k++) M.gstart[(size_t)k + 1] += M.gstart[k];
    M.mk = M.gstart[ng];
    w.fill.assign(M.gstart.begin(), M.gstart.end() - 1);
    for (int q = 0; q < mb; q++) { int k = g.group[M.gi[q]]; if (k >= 0) M.ord[w.fill[k]++] = q; }
    M.t_off = tot_mk * (size_t)std::max(nin, 1);
    M.lut_off = tot_mk * lw;
    tot_mk += (size_t)M.mk;
  }
  if (tot_mk == 0) return 0;
  if (w.lut.n < tot_mk * lw) w.lut.alloc_noinit(tot_mk * lw);
  for (int b = 0; b < nb; b++) {
    BlockMeta& M = w.bm[(size_t)b];
    const uint8_t* bptr = ptr + (size_t)b * KB * bpv;
    for (int q = 0; q < M.mk; q++) {
      size_t j = M.gi[M.ord[q]];
      M.src[q] = bptr + (size_t)M.ord[q] * bpv;
      M.grp[q] = g.group[j];
      M.dj[q] = g.weight[j];
      if (st.dosage8) g.lut256(j, w.lut.p + M.lut_off + 256 * (size_t)q, sp.lut_mode);
      else g.lut4(j, w.lut.p + M.lut_off + 4 * (size_t)q, sp.lut_mode);
    }
  }
  w.T.assign(tot_mk * (size_t)std::max(nin, 1), 0.0);
  return tot_mk;
}

// by-products of pass 1: T for the caller, Gram pairs (into the thread's accumulators)
void Engine::harvest_dense(const PassSpec& sp, Work& w, int nb, std::vector<double>* T_all) {
  const int nin = sp.n_in, ng = g.n_groups;
  const size_t npairs = sp.gram_pairs.size();
  if (!T_all && !npairs) return;
  for (int b = 0; b < nb; b++) {
    const BlockMeta& M = w.bm[(size_t)b];
    for (int q = 0; q < M.mk; q++) {
      const double* t = &w.T[M.t_off + (size_t)q * nin];
      const size_t j = M.gi[M.ord[q]];
      if (T_all) memcpy(&(*T_all)[j * nin], t, (size_t)nin * sizeof(double));
      if (npairs) {
        double* gr = &w.gram[(size_t)M.grp[q] * npairs];
        double* gj = sp.gram_by_jk ? &w.gram_jk[((size_t)g.jk[j] * ng + M.grp[q]) * npairs] : nullptr;
        const double d = M.dj[q];
        for (size_t p = 0; p < npairs; p++) {
          double v = d * t[sp.gram_pairs[p].first] * t[sp.gram_pairs[p].second];
          gr[p] += v;
          if (gj) gj[p] += v;
        }
      }
    }
  }
}

// mixing: C[o][q] = d_q * sum_e coef_e * T[q][in_e]  (per block), plus the list of output-column segments per block
void Engine::mix_dense(const PassSpec& sp, Work& w, int nb) {
  const int nin = sp.diag_mode ? 0 : sp.n_in, nout = sp.n_out, ng = g.n_groups;
  const size_t need = (size_t)nb * nout * KB;
  if (w.C.n < need) w.C.alloc_noinit(need);
  memset(w.C.p, 0, need * sizeof(float));
  if (w.segs.size() < (size_t)nb) w.segs.resize((size_t)nb);
  w.acc.resize((size_t)nout);
  w.olo.resize((size_t)nout);
  w.ohi.resize((size_t)nout);
  double cv = 0;
  for (int b = 0; b < nb; b++) {
    const BlockMeta& M = w.bm[(size_t)b];
    w.segs[(size_t)b].clear();
    if (!M.mk) continue;
    float* Cb = w.C.p + (size_t)b * nout * KB;
    std::fill(w.olo.begin(), w.olo.end(), M.mk);
    std::fill(w.ohi.begin(), w.ohi.end(), 0);
    if (sp.diag_mode) {
      for (int q = 0; q < M.mk; q++) Cb[(size_t)M.grp[q] * KB + q] = (float)M.dj[q];
      for (int k = 0; k < ng && k < nout; k++) { w.olo[k] = M.gstart[k]; w.ohi[k] = M.gstart[(size_t)k + 1]; }
    } else {
      for (int k = 0; k < ng; k++) {
        int qa = M.gstart[k], qb = M.gstart[(size_t)k + 1];
        if (qa == qb) continue;
        const std::vector<MixEntry>& mx = sp.mix[k];
        if (mx.empty()) continue;
        for (const MixEntry& e : mx) { w.olo[e.out] = std::min(w.olo[e.out], qa); w.ohi[e.out] = std::max(w.ohi[e.out], qb); }
        for (int q = qa; q < qb; q++) {
          const double* t = &w.T[M.t_off + (size_t)q * nin];
          for (const MixEntry& e : mx) w.acc[e.out] = 0;
          for (const MixEntry& e : mx) w.acc[e.out] += e.coef * t[e.in];
          const double d = M.dj[q];
          for (const MixEntry& e : mx) Cb[(size_t)e.out * KB + q] = (float)(d * w.acc[e.out]);
        }
      }
    }
    for (int o = 0; o < nout;) {
      if (w.ohi[o] <= w.olo[o]) { o++; continue; }
      int o1 = o + 1;
      while (o1 < nout && w.olo[o1] == w.olo[o] && w.ohi[o1] == w.ohi[o] && o1 - o < OB) o1++;
      w.segs[(size_t)b].push_back({o, o1, w.olo[o], w.ohi[o]});
      cv += (double)(o1 - o) * (w.ohi[o] - w.olo[o]);
      o = o1;
    }
  }
  w.cv2 += cv;
}

void Engine::dense_task(const PassSpec& sp, Work& w, int tid, const uint8_t* ptr, size_t d0, size_t m, const float* Vf, double* Vout,
                        size_t ldout, std::vector<double>* T_all) {
  const GenoStore& st = g.store;
  const size_t N = g.N, Npad = st.Npad, tl = tile_eff_;
  const int nin = sp.diag_mode ? 0 : sp.n_in, nout = sp.n_out;
  const bool do2 = nout > 0 && Vout != nullptr && (sp.diag_mode || !sp.mix.empty());
  const int nb = (int)((m + KB - 1) / KB);
  if (!ptr) {  // out-of-core: every thread reads its own super-block (the kernel's read-ahead overlaps I/O and compute)
    if (w.io.size() < m * st.bpv) w.io.resize(m * st.bpv);
    st.read_variants(d0, m, w.io.data());
    ptr = w.io.data();
  }
  const size_t tot_mk = prep_dense(sp, w, ptr, d0, m);
  if (tot_mk == 0) return;
  const size_t ntile = (Npad + tl - 1) / tl;
  if (w.A.n < (size_t)KB * tl) w.A.alloc_noinit((size_t)KB * tl);

  // ---- pass 1: T = Z^T V ----
  if (nin > 0) {
    if (sp.ext_T) {
      for (int b = 0; b < nb; b++) {
        const BlockMeta& M = w.bm[(size_t)b];
        for (int q = 0; q < M.mk; q++) memcpy(&w.T[M.t_off + (size_t)q * nin], sp.ext_T + (size_t)M.gi[M.ord[q]] * nin, (size_t)nin * sizeof(double));
      }
    } else {
      if (w.Tt.n < (size_t)KB * IB) w.Tt.alloc_noinit((size_t)KB * IB);
      for (size_t t = 0; t < ntile; t++) {
        const size_t i0 = t * tl, n = std::min(tl, Npad - i0);
        for (int b = 0; b < nb; b++) {
          const BlockMeta& M = w.bm[(size_t)b];
          if (!M.mk) continue;
          if (st.dosage8) kern::decode8(M.src, i0, n, w.lut.p + M.lut_off, M.mk, w.A.p, tl);
          else kern::decode2(M.src, i0 / 4, n / 4, w.lut.p + M.lut_off, M.mk, w.A.p, tl);
          for (int b0 = 0; b0 < nin; b0 += IB) {
            const int nbc = std::min(IB, nin - b0);
            kern::dots(w.A.p, tl, M.mk, Vf + (size_t)b0 * Npad + i0, Npad, nbc, n, w.Tt.p);
            for (int q = 0; q < M.mk; q++) {
              double* tt = &w.T[M.t_off + (size_t)q * nin + b0];
              const float* ts = w.Tt.p + (size_t)q * nbc;
              for (int c = 0; c < nbc; c++) tt[c] += (double)ts[c];
            }
          }
        }
      }
      w.cv1 += (double)tot_mk * nin;
    }
    harvest_dense(sp, w, nb, T_all);
  }
  if (!do2) return;
  mix_dense(sp, w, nb);

  // ---- pass 2: Out += Z C^T ----
  if (w.O.n < (size_t)OB * tl) w.O.alloc_noinit((size_t)OB * tl);
  each_stripe(*tile_locks_, ntile, ntile * (size_t)tid / work_.size(), w.done, [&](size_t t) {
    const size_t i0 = t * tl, n = std::min(tl, Npad - i0);
    const size_t nreal = i0 < N ? std::min(n, N - i0) : 0;
    for (int b = 0; b < nb; b++) {
      const BlockMeta& M = w.bm[(size_t)b];
      if (w.segs[(size_t)b].empty()) continue;
      if (st.dosage8) kern::decode8(M.src, i0, n, w.lut.p + M.lut_off, M.mk, w.A.p, tl);
      else kern::decode2(M.src, i0 / 4, n / 4, w.lut.p + M.lut_off, M.mk, w.A.p, tl);
      const float* Cb = w.C.p + (size_t)b * nout * KB;
      for (const Seg& sg : w.segs[(size_t)b]) {
        const int no = sg.o1 - sg.o0;
        memset(w.O.p, 0, (size_t)no * tl * sizeof(float));
        kern::axpys(w.A.p, tl, sg.jlo, sg.jhi, Cb + (size_t)sg.o0 * KB, KB, no, w.O.p, tl, n);
        for (int o = 0; o < no; o++) {
          double* dst = Vout + (size_t)(sg.o0 + o) * ldout + i0;
          const float* sp2 = w.O.p + (size_t)o * tl;
          for (size_t i = 0; i < nreal; i++) dst[i] += (double)sp2[i];
        }
      }
    }
  });
}

// GPU path: one kernel block at a time, driven from a single host thread
void Engine::gpu_block(const PassSpec& sp, Work& w, const uint8_t* ptr, size_t d0, size_t m, std::vector<double>* T_all) {
  const GenoStore& st = g.store;
  const int nin = sp.n_in, nout = sp.n_out;
  const bool do2 = nout > 0 && !sp.mix.empty();
  if (prep_dense(sp, w, ptr, d0, m) == 0) return;
  const BlockMeta& M = w.bm[0];
  if (sp.ext_T) {
    for (int q = 0; q < M.mk; q++) memcpy(&w.T[(size_t)q * nin], sp.ext_T + (size_t)M.gi[M.ord[q]] * nin, (size_t)nin * sizeof(double));
  } else {
    w.packed.resize((size_t)M.mk * st.bpv);
    for (int q = 0; q < M.mk; q++) memcpy(w.packed.data() + (size_t)q * st.bpv, M.src[q], st.bpv);
    gpu_pass1(gpu_, w.packed.data(), w.lut.p, M.mk, w.T.data());
    w.cv1 += (double)M.mk * nin;
  }
  harvest_dense(sp, w, 1, T_all);
  if (!do2) return;
  mix_dense(sp, w, 1);
  gpu_pass2(gpu_, w.C.p, KB, M.mk);
}

// ------------------------------------------------------------------------------------------------------------
// Carrier-list variants [a, b) of one chunk, processed by one thread. Every sample not listed has code 0, so with
// val[c] = lut[c] - lut[0]:
//   z_j' v      = lut0_j * colsum(v) + sum_entries val[code] * v_i
//   (Z C')_i    = sum_j lut0_j * C_j   (same for every sample -> cst)   +   sum_{entries of i} val[code] * C_j
// The scatter into the row-major accumulator Or is done sample stripe by sample stripe under try-locks.
void Engine::sparse_task(const PassSpec& sp, Work& w, int tid, const SparseChunk& ch, size_t sidx0, size_t a, size_t b, const float* Vr,
                         size_t Bp, const double* CS, double* Or, size_t Bpo, std::vector<double>* T_all) {
  const int nin = sp.diag_mode ? 0 : sp.n_in, nout = sp.n_out, ng = g.n_groups;
  const size_t npairs = sp.gram_pairs.size(), N = g.N;
  const bool do2 = Or != nullptr;
  const uint32_t MASK = 0x3FFFFFFFu;
  const size_t ns = n_stripe_;
  if (nin > 0 && w.sacc.n < Bp) w.sacc.alloc_noinit(Bp);
  for (size_t a0 = a; a0 < b; a0 += SSUB) {
    const size_t m = std::min(SSUB, b - a0);
    w.val.resize(m * 4); w.lut0.resize(m); w.sgrp.resize(m); w.sdj.resize(m);
    bool any = false;
    for (size_t v = 0; v < m; v++) {
      const size_t j = g.sparse_gidx[sidx0 + a0 + v];
      w.sgrp[v] = g.group[j];
      w.sdj[v] = g.weight[j];
      any = any || w.sgrp[v] >= 0;
      float L[4];
      g.lut4(j, L, sp.lut_mode);
      w.lut0[v] = L[0];
      for (int c = 0; c < 4; c++) w.val[v * 4 + c] = L[c] - L[0];
    }
    if (!any) continue;
    const uint32_t* ent = ch.ent.data();
    const uint32_t* off = ch.off.data() + a0;
    if (nin > 0) {
      w.sT.resize(m * (size_t)nin);
      for (size_t v = 0; v < m; v++) {
        if (w.sgrp[v] < 0) continue;
        const size_t j = g.sparse_gidx[sidx0 + a0 + v];
        double* t = &w.sT[v * nin];
        if (sp.ext_T) memcpy(t, sp.ext_T + j * nin, (size_t)nin * sizeof(double));
        else {
          kern::sparse_dot(ent + off[v], off[v + 1] - off[v], &w.val[v * 4], Vr, Bp, w.sacc.p);
          for (int c = 0; c < nin; c++) t[c] = (double)w.lut0[v] * CS[c] + (double)w.sacc.p[c];
        }
        if (T_all) memcpy(&(*T_all)[j * nin], t, (size_t)nin * sizeof(double));
        if (npairs) {
          double* gr = &w.gram[(size_t)w.sgrp[v] * npairs];
          double* gj = sp.gram_by_jk ? &w.gram_jk[((size_t)g.jk[j] * ng + w.sgrp[v]) * npairs] : nullptr;
          for (size_t p = 0; p < npairs; p++) {
            double x = w.sdj[v] * t[sp.gram_pairs[p].first] * t[sp.gram_pairs[p].second];
            gr[p] += x;
            if (gj) gj[p] += x;
          }
        }
      }
    }
    if (!do2) continue;
    if (w.sC.n < m * Bpo) w.sC.alloc_noinit(SSUB * Bpo);
    memset(w.sC.p, 0, m * Bpo * sizeof(float));
    w.acc.resize((size_t)nout);
    for (size_t v = 0; v < m; v++) {
      const int k = w.sgrp[v];
      if (k < 0) continue;
      float* c = w.sC.p + v * Bpo;
      if (sp.diag_mode) { if (k < nout) c[k] = (float)w.sdj[v]; }
      else {
        const std::vector<MixEntry>& mx = sp.mix[(size_t)k];
        if (mx.empty()) continue;
        const double* t = &w.sT[v * nin];
        for (const MixEntry& e : mx) w.acc[e.out] = 0;
        for (const MixEntry& e : mx) w.acc[e.out] += e.coef * t[e.in];
        for (const MixEntry& e : mx) c[e.out] = (float)(w.sdj[v] * w.acc[e.out]);
      }
      for (int o = 0; o < nout; o++) w.cst[(size_t)o] += (double)w.lut0[v] * (double)c[o];
    }
    // split every carrier list at the stripe boundaries
    w.split.resize(m * (ns + 1));
    auto cmp = [MASK](uint32_t x, uint32_t key) { return (x & MASK) < key; };
    for (size_t v = 0; v < m; v++) {
      uint32_t* s = &w.split[v * (ns + 1)];
      const uint32_t* e0 = ent + off[v];
      const uint32_t* e1 = ent + off[v + 1];
      s[0] = 0;
      const uint32_t* p = e0;
      for (size_t k = 1; k < ns; k++) {
        if (p < e1) p = std::lower_bound(p, e1, (uint32_t)(N * k / ns), cmp);
        s[k] = (uint32_t)(p - e0);
      }
      s[ns] = (uint32_t)(e1 - e0);
    }
    each_stripe(*stripe_locks_, ns, ns * (size_t)tid / work_.size(), w.done, [&](size_t k) {
      for (size_t v = 0; v < m; v++) {
        if (w.sgrp[v] < 0) continue;
        const uint32_t* s = &w.split[v * (ns + 1)];
        if (s[k + 1] > s[k]) kern::sparse_axpy(ent + off[v] + s[k], (size_t)(s[k + 1] - s[k]), &w.val[v * 4], w.sC.p + v * Bpo, Or, Bpo);
      }
    });
  }
}

void Engine::run(const PassSpec& sp, const double* Vin, size_t ldin, double* Vout, size_t ldout, PassOut* out) {
  if (!sp.raw && !sp.diag_mode) prepare_missing();
  const double t0 = wall_time(), c0 = cpu_time();
  const GenoStore& st = g.store;
  const size_t N = g.N, Npad = st.Npad;
  const int nin = sp.diag_mode ? 0 : sp.n_in, nout = sp.n_out, ng = g.n_groups;
  if (!sp.diag_mode && !sp.mix.empty() && (int)sp.mix.size() != ng) fail("engine: mix must have one entry list per variant group");
  if (tile % 64) fail("engine: tile must be a multiple of 64");
  const int nt = (int)work_.size();
  const size_t npairs = sp.gram_pairs.size();
  const float* scl = (!sp.raw && !sp.diag_mode && g.has_missing) ? g.sscale.data() : nullptr;
  const bool do2 = nout > 0 && Vout != nullptr && (sp.diag_mode || !sp.mix.empty());
  // variant range -> dense rows [d0,d1) and sparse lists [s0,s1)
  size_t lo = 0, hi = g.M();
  if (sp.only_jk >= 0) {
    if ((size_t)sp.only_jk >= g.jk_range.size()) fail("engine: bad jackknife block");
    lo = g.jk_range[sp.only_jk].first;
    hi = g.jk_range[sp.only_jk].second;
  }
  auto pos = [](const std::vector<uint32_t>& v, size_t x) { return (size_t)(std::lower_bound(v.begin(), v.end(), (uint32_t)x) - v.begin()); };
  const size_t d0 = pos(g.dense_gidx, lo), d1 = pos(g.dense_gidx, hi), s0 = pos(g.sparse_gidx, lo), s1 = pos(g.sparse_gidx, hi);
  const bool have_sparse = s1 > s0;
  const size_t Bp = (((size_t)nin + 15) / 16) * 16, Bpo = (((size_t)nout + 7) / 8) * 8;
  // sample tiles (dense) and stripes (carrier lists): enough of them that every thread finds a free one. Tiles are
  // only shrunk for small N / many threads, because the kernels are fastest with the default tile (measured).
  tile_eff_ = tile;
  while (tile_eff_ > 64 && (Npad + tile_eff_ - 1) / tile_eff_ < (size_t)(2 * nt)) tile_eff_ = std::max<size_t>(64, (tile_eff_ / 2 / 64) * 64);
  tile_locks_->resize((Npad + tile_eff_ - 1) / tile_eff_);
  n_stripe_ = std::min<size_t>(std::min<size_t>((size_t)(4 * nt), 256), std::max<size_t>(1, N / 256));
  stripe_locks_->resize(n_stripe_);
  // float copy of the inputs, scaled by the inverse call rate (padded rows are zero)
  std::vector<double> CS((size_t)std::max(nin, 1), 0.0);
  if (nin > 0) {
    size_t need = Npad * (size_t)nin;
    if (vf_cap_ < need) { vf_.alloc_noinit(need); vf_cap_ = need; }
    float* vf = vf_.p;
    const size_t RC = 8192, nrc = (Npad + RC - 1) / RC;
    std::vector<double> csp((size_t)nin * nrc, 0.0);
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < nin; b++)
      for (size_t rc = 0; rc < nrc; rc++) {
        const double* s = Vin + (size_t)b * ldin;
        float* d = vf + (size_t)b * Npad;
        const size_t ia = rc * RC, ib = std::min(Npad, ia + RC), ir = std::min(ib, N);
        double cs = 0;
        if (scl) for (size_t i = ia; i < ir; i++) { d[i] = (float)(s[i] * (double)scl[i]); cs += (double)d[i]; }
        else for (size_t i = ia; i < ir; i++) { d[i] = (float)s[i]; cs += (double)d[i]; }
        for (size_t i = std::max(ia, N); i < ib; i++) d[i] = 0.f;
        csp[(size_t)b * nrc + rc] = cs;
      }
    for (int b = 0; b < nin; b++) { double cs = 0; for (size_t rc = 0; rc < nrc; rc++) cs += csp[(size_t)b * nrc + rc]; CS[(size_t)b] = cs; }
    if (have_sparse) {  // row-major copy for the carrier-list kernels
      size_t nr = N * Bp;
      if (vr_cap_ < nr) { vr_.alloc_noinit(nr); vr_cap_ = nr; }
      float* vr = vr_.p;
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < N; i++) {
        float* r = vr + i * Bp;
        for (int b = 0; b < nin; b++) r[b] = vf[(size_t)b * Npad + i];
        for (size_t b = (size_t)nin; b < Bp; b++) r[b] = 0.f;
      }
    }
  }
  std::vector<double> cst((size_t)std::max(nout, 1), 0.0);
  double* Or = nullptr;
  const size_t ZC = 16384, nzc = (N + ZC - 1) / ZC;
  if (have_sparse && do2) {
    if (or_.n < N * Bpo) or_.alloc_noinit(N * Bpo);
    Or = or_.p;
#pragma omp parallel for schedule(static)
    for (size_t zc = 0; zc < nzc; zc++) memset(Or + zc * ZC * Bpo, 0, (std::min(N, (zc + 1) * ZC) - zc * ZC) * Bpo * sizeof(double));
  }
  if (Vout && nout > 0) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int o = 0; o < nout; o++)
      for (size_t zc = 0; zc < nzc; zc++) memset(Vout + (size_t)o * ldout + zc * ZC, 0, (std::min(N, (zc + 1) * ZC) - zc * ZC) * sizeof(double));
  }
  std::vector<double> gram((size_t)ng * npairs, 0.0), gram_jk;
  if (sp.gram_by_jk) gram_jk.assign((size_t)g.n_jk * ng * npairs, 0.0);
  std::vector<double> T_all;
  if (sp.collect_T && nin > 0) T_all.assign(g.M() * (size_t)nin, 0.0);
  std::vector<double>* Tp = (sp.collect_T && nin > 0) ? &T_all : nullptr;

  if (use_gpu && !gpu_ && gpu_available()) gpu_ = gpu_create(Npad, N, st.bpv, st.dosage8);
  const bool gpu_dense = gpu_ && !sp.diag_mode && sp.lut_mode == 0;  // auxiliary passes always run on the CPU
  const bool gpu_out = gpu_dense && do2;
  double cv1 = 0, cv2 = 0;

  if (gpu_dense && d1 > d0) {
    Work& w = work(0);
    w.gram.assign(gram.size(), 0.0);
    w.gram_jk.assign(gram_jk.size(), 0.0);
    w.cv1 = w.cv2 = 0;
    gpu_begin_pass(gpu_, vf_.p, nin, gpu_out ? nout : 0);
    BlockStream bs(st, d0, d1, io_vars);
    const uint8_t* base;
    size_t pj0, pm;
    while (bs.next(base, pj0, pm))
      for (size_t b0 = 0; b0 < pm; b0 += (size_t)KB) gpu_block(sp, w, base + b0 * st.bpv, pj0 + b0, std::min<size_t>((size_t)KB, pm - b0), Tp);
    if (gpu_out) gpu_end_pass(gpu_, Vout, ldout);
    for (size_t k = 0; k < gram.size(); k++) gram[k] += w.gram[k];
    for (size_t k = 0; k < gram_jk.size(); k++) gram_jk[k] += w.gram_jk[k];
    cv1 += w.cv1; cv2 += w.cv2;
  }

  // ---- work items: dense super-blocks first, then pieces of the carrier-list chunks ----
  struct Task { const uint8_t* ptr; size_t j0, m, c, a, b; bool sparse; };
  std::vector<Task> tasks;
  if (d1 > d0 && !gpu_dense) {
    // kernel blocks per super-block: small enough that every thread gets many items (little idling at the end of a
    // pass), bounded by the per-thread T / coefficient buffers and, out-of-core, by the per-thread read buffer
    size_t nb = (d1 - d0) / ((size_t)KB * (size_t)nt * 32);
    nb = std::min<size_t>(std::max<size_t>(nb, 1), 16);
    nb = std::min(nb, std::max<size_t>(1, ((size_t)4 << 20) / ((size_t)KB * 8 * (size_t)std::max(nin, 1))));
    nb = std::min(nb, std::max<size_t>(1, ((size_t)16 << 20) / ((size_t)KB * 4 * (size_t)std::max(nout, 1))));
    // Out-of-core, a thread holds the packed rows of its super-block. With many vectors that is 32 MB and never less
    // than four kernel blocks: with a single block per item every block would stream all the vectors through memory
    // again (measured: passes with 115 vectors 2.7 times slower). With few vectors 8 MB is as fast (measured).
    if (st.on_disk) {
      const bool wide = nin + nout >= 64;
      const size_t blk_bytes = (size_t)KB * st.bpv;
      nb = std::min(nb, std::max<size_t>(wide ? 4 : 1, ((size_t)(wide ? 32 : 8) << 20) / blk_bytes));
    }
    const size_t step = nb * (size_t)KB;
    for (size_t j = d0; j < d1;) {
      size_t end = st.on_disk ? d1 : std::min(d1, (j / st.slab_vars + 1) * st.slab_vars);
      size_t m = std::min(step, end - j);
      tasks.push_back({st.on_disk ? nullptr : st.ram_ptr(j), j, m, 0, 0, 0, false});
      j += m;
    }
  }
  if (have_sparse) {
    const size_t SCH = GenoStore::SCH, c0 = s0 / SCH, c1 = (s1 - 1) / SCH + 1;
    for (size_t c = c0; c < c1; c++) {
      const size_t a = std::max(s0, c * SCH) - c * SCH, b = std::min(s1, (c + 1) * SCH) - c * SCH;
      if (b <= a) continue;
      // out-of-core: a piece is read by the thread that processes it; keep it to ~32 MB of carrier lists
      size_t piece = SSUB;
      if (st.on_disk && st.sch_nv[c] > 0) {
        const double avg = (double)st.sch_ne[c] / (double)st.sch_nv[c];
        piece = (size_t)std::min<double>((double)SSUB, std::max(64.0, (double)((size_t)8 << 20) / std::max(avg, 1.0)));
      }
      for (size_t x = a; x < b; x += piece) tasks.push_back({nullptr, 0, 0, c, x, std::min(b, x + piece), true});
    }
  }
  if (!tasks.empty()) {
    std::string err;
    const float* vfp = vf_.p;
    const float* vrp = vr_.p;
    const size_t ntask = tasks.size();
    // Out-of-core with --read-ahead: the dense rows of the next few tasks are read by helper threads while the workers
    // compute. A task's buffer is taken from a small pool and returned after use. Off by default: on a machine whose
    // cores are all busy the helpers cost more than the waiting they save (measured).
    const size_t ahead = st.on_disk ? read_ahead : 0;
    std::vector<std::vector<uint8_t>> rbuf(ahead ? ntask : 0);
    std::vector<std::future<void>> rfut(ahead ? ntask : 0);
    std::unique_ptr<std::atomic<uint8_t>[]> rstate(ahead ? new std::atomic<uint8_t>[ntask] : nullptr);
    for (size_t k = 0; k < (ahead ? ntask : 0); k++) rstate[k].store(0, std::memory_order_relaxed);
    std::mutex pool_mu;
    std::vector<std::vector<uint8_t>> pool;
    auto start_read = [&](size_t k) {
      if (k >= ntask || tasks[k].sparse) return;
      // states: 0 untouched, 1 being started by the thread that won this exchange, 2 reading or read, 3 could not start
      uint8_t untouched = 0;
      if (!rstate[k].compare_exchange_strong(untouched, 1, std::memory_order_acq_rel)) return;
      {
        std::lock_guard<std::mutex> lk(pool_mu);
        if (!pool.empty()) { rbuf[k].swap(pool.back()); pool.pop_back(); }
      }
      try {
        const size_t bytes = tasks[k].m * st.bpv;
        if (rbuf[k].size() < bytes) rbuf[k].resize(bytes);
        uint8_t* dst = rbuf[k].data();
        const size_t j0 = tasks[k].j0, m = tasks[k].m;
        const GenoStore* sp0 = &st;
        rfut[k] = std::async(std::launch::async, [sp0, dst, j0, m]() { sp0->read_variants(j0, m, dst); });
        rstate[k].store(2, std::memory_order_release);
      } catch (...) {
        rstate[k].store(3, std::memory_order_release);
        throw;
      }
    };
#pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      Work& w = work(tid);
      w.gram.assign(gram.size(), 0.0);
      w.gram_jk.assign(gram_jk.size(), 0.0);
      w.cst.assign(cst.size(), 0.0);
      w.cv1 = w.cv2 = 0;
#pragma omp for schedule(dynamic, 1) nowait
      for (size_t k = 0; k < ntask; k++) {
        const Task& tk = tasks[k];
        try {
          if (!tk.sparse && ahead) {
            for (size_t q = k; q <= k + ahead; q++) start_read(q);
            uint8_t rs;
            while ((rs = rstate[k].load(std::memory_order_acquire)) == 1) std::this_thread::yield();
            if (rs != 2) fail("could not start reading genotypes from disk");
            rfut[k].get();
            dense_task(sp, w, tid, rbuf[k].data(), tk.j0, tk.m, vfp, Vout, ldout, Tp);
            std::lock_guard<std::mutex> lk(pool_mu);
            pool.emplace_back();
            pool.back().swap(rbuf[k]);
          } else if (!tk.sparse) dense_task(sp, w, tid, tk.ptr, tk.j0, tk.m, vfp, Vout, ldout, Tp);
          else if (st.on_disk) {
            st.chunk_part(tk.c, tk.a, tk.b, w.tmp);
            sparse_task(sp, w, tid, w.tmp, tk.c * GenoStore::SCH + tk.a, 0, tk.b - tk.a, vrp, Bp, CS.data(), Or, Bpo, Tp);
          } else sparse_task(sp, w, tid, st.sch[tk.c], tk.c * GenoStore::SCH, tk.a, tk.b, vrp, Bp, CS.data(), Or, Bpo, Tp);
        } catch (const std::exception& e) {
#pragma omp critical(streml_err)
          if (err.empty()) err = e.what();
        }
      }
#pragma omp critical(streml_merge)
      {
        for (size_t k = 0; k < gram.size(); k++) gram[k] += w.gram[k];
        for (size_t k = 0; k < gram_jk.size(); k++) gram_jk[k] += w.gram_jk[k];
        for (size_t k = 0; k < cst.size(); k++) cst[k] += w.cst[k];
        cv1 += w.cv1; cv2 += w.cv2;
      }
    }
    if (!err.empty()) fail("%s", err.c_str());
  }
  colvar1 += cv1;
  colvar2 += cv2;
  // finalise outputs: add the sparse part and apply the call-rate scaling
  if (do2 && (have_sparse || scl)) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int o = 0; o < nout; o++)
      for (size_t zc = 0; zc < nzc; zc++) {
        double* dst = Vout + (size_t)o * ldout;
        const size_t ia = zc * ZC, ib = std::min(N, ia + ZC);
        if (Or) { const double c = cst[(size_t)o]; for (size_t i = ia; i < ib; i++) dst[i] += Or[i * Bpo + (size_t)o] + c; }
        if (scl) for (size_t i = ia; i < ib; i++) dst[i] *= (double)scl[i];
      }
  }
  if (par::size() > 1) {
    if (Vout && nout > 0) for (int o = 0; o < nout; o++) par::sum(Vout + (size_t)o * ldout, N);
    if (!gram.empty()) par::sum(gram.data(), gram.size());
    if (!gram_jk.empty()) par::sum(gram_jk.data(), gram_jk.size());
  }
  if (out) { out->gram.swap(gram); out->gram_jk.swap(gram_jk); out->T_all.swap(T_all); }
  n_pass++;
  const double dw = wall_time() - t0, dc = cpu_time() - c0;
  sec_total += dw;
  cpu_total += dc;
  pass_clock.wall += dw;
  pass_clock.cpu += dc;
}

void Engine::diag(std::vector<double>& d) {
  PassSpec sp;
  sp.diag_mode = true; sp.lut_mode = 1; sp.raw = true;
  sp.n_out = g.n_groups;
  d.assign((size_t)g.n_groups * g.N, 0.0);
  double c1 = colvar1, c2 = colvar2, s = sec_total, cs = cpu_total;
  uint64_t np = n_pass;
  run(sp, nullptr, 0, d.data(), g.N, nullptr);
  colvar1 = c1; colvar2 = c2; sec_total = s; cpu_total = cs; n_pass = np;  // keep throughput statistics about real passes only
}
void Engine::missing_weight(std::vector<double>& u) {
  PassSpec sp;
  sp.diag_mode = true; sp.lut_mode = 2; sp.raw = true;
  sp.n_out = g.n_groups;
  u.assign((size_t)g.n_groups * g.N, 0.0);
  double c1 = colvar1, c2 = colvar2, s = sec_total, cs = cpu_total;
  uint64_t np = n_pass;
  run(sp, nullptr, 0, u.data(), g.N, nullptr);
  colvar1 = c1; colvar2 = c2; sec_total = s; cpu_total = cs; n_pass = np;
}

// Pairwise-complete normalisation without the N x N matrix.
// GCTA divides every GRM entry by the (weighted) number of variants observed in BOTH individuals,
//   N_ik = S - u_i - u_k + b_ik   (u = weighted missing count, b_ik = weighted count missing in both).
// With q_i = 1 - u_i/S the separable model N_ik ~ S q_i q_k differs from N_ik only by the covariance of the two
// individuals' missingness patterns (b_ik - u_i u_k / S), which is second order in the missing rate. It turns the
// per-pair division into a per-individual scaling s_i = 1/q_i of the standardised genotypes, which a matrix-free
// product can apply exactly. The diagonal is handled exactly: K_ii = sum_j d_j z_ij^2 / m_i.
void Engine::prepare_missing() {
  if (g.miss_ready) return;
  g.miss_ready = true;
  const size_t N = g.N;
  const int K = g.n_groups;
  std::vector<double> a, u;
  diag(a);
  missing_weight(u);
  double Stot = 0;
  for (int k = 0; k < K; k++) Stot += g.S[(size_t)k];
  g.sscale.assign(N, 1.f);
  std::vector<double> q(N, 1.0);
  bool any = false;
  double mean_miss = 0;
  for (size_t i = 0; i < N; i++) {
    double U = 0;
    for (int k = 0; k < K; k++) U += u[(size_t)k * N + i];
    if (Stot > 0 && U > 1e-12 * Stot) any = true;
    q[i] = Stot > 0 ? 1.0 - U / Stot : 1.0;
    mean_miss += (1.0 - q[i]) / (double)N;
  }
  g.has_missing = any;
  if (any && g.miss_model == 0) for (size_t i = 0; i < N; i++) g.sscale[i] = q[i] > 1e-6 ? (float)(1.0 / q[i]) : 0.f;
  g.diagn.assign((size_t)K, std::vector<double>(N, 1.0));
  g.dcorr.assign((size_t)K, std::vector<double>(N, 0.0));
  double max_grp_dev = 0;
  for (int k = 0; k < K; k++) {
    const double Sk = g.S[(size_t)k];
    if (!(Sk > 0)) continue;
    for (size_t i = 0; i < N; i++) {
      double ak = a[(size_t)k * N + i], mki = Sk - u[(size_t)k * N + i];
      double dn = mki > 1e-9 * Sk ? ak / mki : 1.0;
      if (g.miss_model == 1) dn = ak / Sk;
      g.diagn[(size_t)k][i] = dn;
      if (any) {
        double s = (double)g.sscale[i];
        g.dcorr[(size_t)k][i] = dn - s * s * ak / Sk;
        max_grp_dev = std::max(max_grp_dev, std::fabs(mki / Sk - q[i]));
      }
    }
  }
  if (any && g.miss_model != 0) {
    // mean-imputation variants: no scaling inside the passes; only the (possibly corrected) diagonal remains
    g.has_missing = (g.miss_model == 2);
    if (LOG.is_root) LOG.info("Missing genotypes: mean missing rate %.4g; --missing %s", mean_miss, g.miss_model == 1 ? "mean (mean imputation)" : "mean-fixdiag (mean-imputed off-diagonals, exact diagonal)");
    return;
  }
  if (!any || !LOG.is_root) return;
  LOG.info("Missing genotypes: mean missing rate %.4g; not mean-imputed - GRM entries are normalised per pair via call-rate scaling", mean_miss);
  if (K > 1) LOG.info("  largest difference between an individual's group-specific and overall call rate: %.2e", max_grp_dev);
  // check the separable model of the per-pair divisor on random pairs (single process, data in memory or small)
  if (par::size() > 1 || (g.store.on_disk && g.store.bytes() > ((size_t)4 << 30))) return;
  const size_t Pn = std::min<size_t>(N, 64);
  std::vector<uint32_t> idx;
  std::vector<int32_t> where(N, -1);
  Xoshiro rng(12345);
  while (idx.size() < Pn) { uint32_t i = (uint32_t)(rng.next() % N); if (where[i] < 0) { where[i] = (int32_t)idx.size(); idx.push_back(i); } }
  std::vector<double> Bm(Pn * Pn, 0.0);
  const uint8_t miss_code = g.store.dosage8 ? 255 : 3;
#pragma omp parallel
  {
    std::vector<double> Bl(Pn * Pn, 0.0);
    std::vector<uint8_t> codes(Pn);
    std::vector<int> ms;
    GenoData::Fetch f;
#pragma omp for schedule(dynamic, 256) nowait
    for (size_t j = 0; j < g.M(); j++) {
      if (g.group[j] < 0 || g.miss[j] <= 0.f) continue;
      g.fetch_codes(j, idx.data(), Pn, where.data(), codes.data(), f);
      ms.clear();
      for (size_t p = 0; p < Pn; p++) if (codes[p] == miss_code) ms.push_back((int)p);
      for (size_t x = 0; x < ms.size(); x++) for (size_t y = x + 1; y < ms.size(); y++) Bl[(size_t)ms[x] * Pn + ms[y]] += g.weight[j];
    }
#pragma omp critical(streml_pairs)
    for (size_t k = 0; k < Bm.size(); k++) Bm[k] += Bl[k];
  }
  double mx = 0, ss = 0;
  size_t np = 0;
  for (size_t x = 0; x < Pn; x++)
    for (size_t y = x + 1; y < Pn; y++) {
      double ux = (1 - q[idx[x]]) * Stot, uy = (1 - q[idx[y]]) * Stot;
      double nxy = Stot - ux - uy + Bm[x * Pn + y], model = Stot * q[idx[x]] * q[idx[y]];
      if (!(nxy > 0)) continue;
      double r = model / nxy - 1.0;
      mx = std::max(mx, std::fabs(r)); ss += r * r; np++;
    }
  if (np) {
    LOG.info("  check on %zu random pairs: call-rate model reproduces the exact pairwise-complete divisor within max %.2e (rms %.2e)", np, mx, std::sqrt(ss / (double)np));
    if (mx > 5e-3) LOG.warn("missingness patterns are strongly correlated between individuals (e.g. genotyping batches); the streamed GRM deviates from the "
                            "exact pairwise-complete GRM by up to %.1f%% for some pairs - consider restricting to variants typed in all batches", 100 * mx);
  }
}

#ifndef STREML_CUDA
bool gpu_available() { return false; }
GpuBackend* gpu_create(size_t, size_t, size_t, bool) { return nullptr; }
void gpu_destroy(GpuBackend*) {}
void gpu_begin_pass(GpuBackend*, const float*, int, int) {}
void gpu_pass1(GpuBackend*, const uint8_t*, const float*, int, double*) {}
void gpu_pass2(GpuBackend*, const float*, size_t, int) {}
void gpu_end_pass(GpuBackend*, double*, size_t) {}
#endif

}  // namespace streml
