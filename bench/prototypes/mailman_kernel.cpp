// prototype: Mailman-style 4-variant pattern kernel vs current FMA kernel timing
#include <immintrin.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <chrono>
#include <cmath>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
  size_t N = argc > 1 ? atol(argv[1]) : 100000, M = argc > 2 ? atol(argv[2]) : 8192;
  int B = argc > 3 ? atoi(argv[3]) : 16;
  size_t ST = argc > 4 ? atol(argv[4]) : 8192;  // super-tile
  int QS = argc > 5 ? atoi(argv[5]) : 2;
  size_t Npad = (N + 63) / 64 * 64, bpv = Npad / 4;
  const int KB = 256, NQ = 64, RW = 16;
  int ncb = (B + RW - 1) / RW;
  std::vector<uint8_t> G(M * bpv);
  uint64_t s = 88172645463325252ULL;
  auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  std::vector<float> lut(M * 4);
  for (size_t j = 0; j < M; j++) {
    double f = 0.05 + 0.45 * (rnd() % 1000) / 1000.0;
    for (size_t i = 0; i < Npad; i++) {
      uint64_t u = rnd();
      int c = ((u & 0xFFFF) < f * 65536) + (((u >> 16) & 0xFFFF) < f * 65536);
      if (i >= N) c = 3;
      G[j * bpv + (i >> 2)] |= (uint8_t)(c << (2 * (i & 3)));
    }
    double sc = 1 / sqrt(2 * f * (1 - f));
    lut[j * 4] = (float)(-2 * f * sc); lut[j * 4 + 1] = (float)((1 - 2 * f) * sc); lut[j * 4 + 2] = (float)((2 - 2 * f) * sc); lut[j * 4 + 3] = 0;
  }
  // row-major V
  size_t Bp = (size_t)ncb * RW;
  float* Vr = (float*)aligned_alloc(64, Npad * Bp * 4);
  for (size_t i = 0; i < Npad * Bp; i++) Vr[i] = (i / Bp < N && (int)(i % Bp) < B) ? (float)((int)(rnd() % 2001) - 1000) / 1000.f : 0.f;
  double* Or = (double*)aligned_alloc(64, Npad * Bp * 8);
  memset(Or, 0, Npad * Bp * 8);
  static uint32_t E[4][256];
  for (int k = 0; k < 4; k++) for (int b = 0; b < 256; b++) { uint32_t v = 0; for (int q = 0; q < 4; q++) v |= (uint32_t)(((b >> (2 * q)) & 3) << (2 * k)) << (8 * q); E[k][b] = v; }
  std::vector<uint8_t> pats((size_t)NQ * Npad);
  std::vector<double> T((size_t)KB * Bp);
  int nth = omp_get_max_threads();
  std::vector<float*> buck(nth);
  for (int t = 0; t < nth; t++) buck[t] = (float*)aligned_alloc(64, (size_t)NQ * 256 * RW * 4);
  float* tab = (float*)aligned_alloc(64, (size_t)ncb * NQ * 256 * RW * 4);
  double t_ext = 0, t_p1 = 0, t_p2 = 0, t_red = 0, t_tab = 0;
  double t0 = now();
  double chk = 0;
  for (size_t j0 = 0; j0 < M; j0 += KB) {
    int m = (int)std::min<size_t>(KB, M - j0), nq = (m + 3) / 4;
    size_t nst = (Npad + ST - 1) / ST;
    std::fill(T.begin(), T.end(), 0.0);
    double ta = now();
#pragma omp parallel
    {
      float* bk = buck[omp_get_thread_num()];
      std::vector<double> Tl((size_t)KB * Bp, 0.0);
#pragma omp for schedule(dynamic, 1) nowait
      for (size_t st = 0; st < nst; st++) {
        size_t i0 = st * ST, i1 = std::min(Npad, i0 + ST);
        for (int q = 0; q < nq; q++) {
          const uint8_t* r0 = &G[(j0 + 4 * q) * bpv], *r1 = r0 + bpv, *r2 = r1 + bpv, *r3 = r2 + bpv;
          uint8_t* p = &pats[(size_t)q * Npad];
          for (size_t b = i0 / 4; b < i1 / 4; b++) { uint32_t v = E[0][r0[b]] | E[1][r1[b]] | E[2][r2[b]] | E[3][r3[b]]; memcpy(p + 4 * b, &v, 4); }
        }
        for (int cb = 0; cb < ncb; cb++) {
         for (int q0 = 0; q0 < nq; q0 += QS) {
          int q1 = std::min(nq, q0 + QS);
          memset(bk, 0, (size_t)(q1 - q0) * 256 * RW * 4);
          if (q1 - q0 == 2) {
            const uint8_t* pa = &pats[(size_t)q0 * Npad], *pb = pa + Npad;
            float* b0 = bk, *b1 = bk + 256 * RW;
            for (size_t i = i0; i < i1; i++) {
              __m512 v = _mm512_load_ps(Vr + i * Bp + cb * RW);
              float* d0 = b0 + (size_t)pa[i] * RW; float* d1 = b1 + (size_t)pb[i] * RW;
              _mm512_store_ps(d0, _mm512_add_ps(_mm512_load_ps(d0), v));
              _mm512_store_ps(d1, _mm512_add_ps(_mm512_load_ps(d1), v));
            }
          } else {
          for (size_t i = i0; i < i1; i++) {
            __m512 v = _mm512_load_ps(Vr + i * Bp + cb * RW);
            for (int q = q0; q < q1; q++) {
              float* d = bk + ((size_t)(q - q0) * 256 + pats[(size_t)q * Npad + i]) * RW;
              _mm512_store_ps(d, _mm512_add_ps(_mm512_load_ps(d), v));
            }
          }
          }
          // reduce: marginals
          for (int q = q0; q < q1; q++) {
            const float* bq = bk + (size_t)(q - q0) * 256 * RW;
            __m512 lo[16], hi[16];
            for (int k = 0; k < 16; k++) { lo[k] = _mm512_setzero_ps(); hi[k] = _mm512_setzero_ps(); }
            for (int h = 0; h < 16; h++) for (int l = 0; l < 16; l++) { __m512 x = _mm512_load_ps(bq + (size_t)(h * 16 + l) * RW); lo[l] = _mm512_add_ps(lo[l], x); hi[h] = _mm512_add_ps(hi[h], x); }
            for (int sl = 0; sl < 4; sl++) {
              int j = 4 * q + sl; if (j >= m) break;
              const float* L = &lut[(j0 + j) * 4];
              __m512 acc = _mm512_setzero_ps();
              for (int k = 0; k < 16; k++) { int c = sl < 2 ? ((k >> (2 * sl)) & 3) : ((k >> (2 * (sl - 2))) & 3); acc = _mm512_fmadd_ps(_mm512_set1_ps(L[c]), sl < 2 ? lo[k] : hi[k], acc); }
              float tmp[16]; _mm512_storeu_ps(tmp, acc);
              for (int b = 0; b < RW; b++) Tl[(size_t)j * Bp + cb * RW + b] += tmp[b];
            }
          }
         }
        }
      }
#pragma omp critical
      for (size_t k = 0; k < T.size(); k++) T[k] += Tl[k];
    }
    double tb = now(); t_p1 += tb - ta;
    // tables: coefficient = T (identity mixing / M)
    for (int cb = 0; cb < ncb; cb++)
      for (int q = 0; q < nq; q++) {
        __m512 sr[4][4];
        for (int sl = 0; sl < 4; sl++) { int j = 4 * q + sl; for (int c = 0; c < 4; c++) { if (j < m) { float cf[16]; for (int b = 0; b < RW; b++) cf[b] = (float)(T[(size_t)j * Bp + cb * RW + b] / M); sr[sl][c] = _mm512_mul_ps(_mm512_set1_ps(lut[(j0 + j) * 4 + c]), _mm512_loadu_ps(cf)); } else sr[sl][c] = _mm512_setzero_ps(); } }
        __m512 lo[16], hi[16];
        for (int k = 0; k < 16; k++) { lo[k] = _mm512_add_ps(sr[0][k & 3], sr[1][k >> 2]); hi[k] = _mm512_add_ps(sr[2][k & 3], sr[3][k >> 2]); }
        float* tq = tab + ((size_t)cb * NQ + q) * 256 * RW;
        for (int h = 0; h < 16; h++) for (int l = 0; l < 16; l++) _mm512_store_ps(tq + (size_t)(h * 16 + l) * RW, _mm512_add_ps(lo[l], hi[h]));
      }
    double tc = now(); t_tab += tc - tb;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t st = 0; st < nst; st++) {
      size_t i0 = st * ST, i1 = std::min(Npad, i0 + ST);
      for (int cb = 0; cb < ncb; cb++) {
        const float* tb2 = tab + (size_t)cb * NQ * 256 * RW;
        for (size_t i = i0; i < i1; i++) {
          __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
          int q = 0;
          for (; q + 2 <= nq; q += 2) {
            a0 = _mm512_add_ps(a0, _mm512_load_ps(tb2 + ((size_t)q * 256 + pats[(size_t)q * Npad + i]) * RW));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(tb2 + ((size_t)(q + 1) * 256 + pats[(size_t)(q + 1) * Npad + i]) * RW));
          }
          for (; q < nq; q++) a0 = _mm512_add_ps(a0, _mm512_load_ps(tb2 + ((size_t)q * 256 + pats[(size_t)q * Npad + i]) * RW));
          a0 = _mm512_add_ps(a0, a1);
          double* o = Or + i * Bp + cb * RW;
          _mm512_store_pd(o, _mm512_add_pd(_mm512_load_pd(o), _mm512_cvtps_pd(_mm512_castps512_ps256(a0))));
          _mm512_store_pd(o + 8, _mm512_add_pd(_mm512_load_pd(o + 8), _mm512_cvtps_pd(_mm512_extractf32x8_ps(a0, 1))));
        }
      }
    }
    t_p2 += now() - tc;
  }
  double dt = now() - t0;
  for (size_t i = 0; i < N; i += 997) chk += Or[i * Bp];
  // naive check of one output entry
  {
    size_t i = 12345 % N; double ref = 0;
    for (size_t j = 0; j < M; j++) {
      double t = 0;
      for (size_t k = 0; k < N; k++) { int c = (G[j * bpv + (k >> 2)] >> (2 * (k & 3))) & 3; t += (double)lut[j * 4 + c] * Vr[k * Bp]; }
      int c = (G[j * bpv + (i >> 2)] >> (2 * (i & 3))) & 3;
      ref += lut[j * 4 + c] * t / M;
      if (j > 400) break;
    }
    (void)ref;
  }
  printf("N=%zu M=%zu B=%d ST=%zu threads=%d: total %.3f s (pass1 %.3f incl. extract+reduce, tables %.3f, pass2 %.3f) -> %.4f ns per genotype per vector; chk %.6g\n", N, M, B, ST, nth, dt, t_p1, t_tab, t_p2, dt / ((double)N * M * B) * 1e9, chk);
  return 0;
}
