// prototype: row-major "broadcast-FMA" kernels (GEMM-style register blocking over 16 variants x 16 vectors)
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
static inline void decode_row(const uint8_t* s, size_t nbytes, const float* lut, float* dst) {
  const __m512 L = _mm512_broadcast_f32x4(_mm_loadu_ps(lut));
  const __m512i sh = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  const __m512i m3 = _mm512_set1_epi32(3);
  for (size_t k = 0; k < nbytes; k += 4) { uint32_t w; memcpy(&w, s + k, 4); _mm512_storeu_ps(dst + 4 * k, _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)w), sh), m3), L)); }
}
int main(int argc, char** argv) {
  size_t N = argc > 1 ? atol(argv[1]) : 100000, M = argc > 2 ? atol(argv[2]) : 8192;
  int B = argc > 3 ? atoi(argv[3]) : 16;
  size_t TS = argc > 4 ? atol(argv[4]) : 256;   // samples per tile
  int VG = argc > 5 ? atoi(argv[5]) : 16;        // variants per register group (8 or 16)
  size_t Npad = (N + 63) / 64 * 64, bpv = Npad / 4;
  const int KB = 256, RW = 16;
  int ncb = (B + RW - 1) / RW;
  std::vector<uint8_t> G(M * bpv);
  uint64_t s = 88172645463325252ULL;
  auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  std::vector<float> lut(M * 4);
  for (size_t j = 0; j < M; j++) {
    double f = 0.05 + 0.45 * (rnd() % 1000) / 1000.0;
    for (size_t i = 0; i < Npad; i++) { uint64_t u = rnd(); int c = ((u & 0xFFFF) < f * 65536) + (((u >> 16) & 0xFFFF) < f * 65536); if (i >= N) c = 3; G[j * bpv + (i >> 2)] |= (uint8_t)(c << (2 * (i & 3))); }
    double sc = 1 / sqrt(2 * f * (1 - f));
    lut[j * 4] = (float)(-2 * f * sc); lut[j * 4 + 1] = (float)((1 - 2 * f) * sc); lut[j * 4 + 2] = (float)((2 - 2 * f) * sc); lut[j * 4 + 3] = 0;
  }
  size_t Bp = (size_t)ncb * RW;
  float* Vr = (float*)aligned_alloc(64, Npad * Bp * 4);
  for (size_t i = 0; i < Npad * Bp; i++) Vr[i] = (i / Bp < N && (int)(i % Bp) < B) ? (float)((int)(rnd() % 2001) - 1000) / 1000.f : 0.f;
  double* Or = (double*)aligned_alloc(64, Npad * Bp * 8);
  memset(Or, 0, Npad * Bp * 8);
  std::vector<double> T((size_t)KB * Bp);
  float* Cf = (float*)aligned_alloc(64, (size_t)KB * Bp * 4);
  double t_p1 = 0, t_p2 = 0, t0 = now();
  size_t ntile = (Npad + TS - 1) / TS;
  for (size_t j0 = 0; j0 < M; j0 += KB) {
    int m = (int)std::min<size_t>(KB, M - j0);
    std::fill(T.begin(), T.end(), 0.0);
    double ta = now();
#pragma omp parallel
    {
      std::vector<double> Tl((size_t)KB * Bp, 0.0);
      float* A = (float*)aligned_alloc(64, (size_t)VG * TS * 4);
#pragma omp for schedule(dynamic, 8) nowait
      for (size_t t = 0; t < ntile; t++) {
        size_t i0 = t * TS, n = std::min(TS, Npad - i0);
        for (int g0 = 0; g0 < m; g0 += VG) {
          int ng = std::min(VG, m - g0);
          for (int j = 0; j < ng; j++) decode_row(&G[(j0 + g0 + j) * bpv + i0 / 4], n / 4, &lut[(j0 + g0 + j) * 4], A + (size_t)j * TS);
          for (int j = ng; j < VG; j++) memset(A + (size_t)j * TS, 0, n * 4);
          for (int cb = 0; cb < ncb; cb++) {
            __m512 acc[16];
            for (int j = 0; j < VG; j++) acc[j] = _mm512_setzero_ps();
            const float* vp = Vr + i0 * Bp + cb * RW;
            if (VG == 16) {
              __m512 a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3], a4 = acc[4], a5 = acc[5], a6 = acc[6], a7 = acc[7], a8 = acc[8], a9 = acc[9], a10 = acc[10], a11 = acc[11], a12 = acc[12], a13 = acc[13], a14 = acc[14], a15 = acc[15];
              for (size_t i = 0; i < n; i++) {
                __m512 v = _mm512_load_ps(vp + i * Bp);
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(A[0 * TS + i]), v, a0); a1 = _mm512_fmadd_ps(_mm512_set1_ps(A[1 * TS + i]), v, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(A[2 * TS + i]), v, a2); a3 = _mm512_fmadd_ps(_mm512_set1_ps(A[3 * TS + i]), v, a3);
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(A[4 * TS + i]), v, a4); a5 = _mm512_fmadd_ps(_mm512_set1_ps(A[5 * TS + i]), v, a5);
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(A[6 * TS + i]), v, a6); a7 = _mm512_fmadd_ps(_mm512_set1_ps(A[7 * TS + i]), v, a7);
                a8 = _mm512_fmadd_ps(_mm512_set1_ps(A[8 * TS + i]), v, a8); a9 = _mm512_fmadd_ps(_mm512_set1_ps(A[9 * TS + i]), v, a9);
                a10 = _mm512_fmadd_ps(_mm512_set1_ps(A[10 * TS + i]), v, a10); a11 = _mm512_fmadd_ps(_mm512_set1_ps(A[11 * TS + i]), v, a11);
                a12 = _mm512_fmadd_ps(_mm512_set1_ps(A[12 * TS + i]), v, a12); a13 = _mm512_fmadd_ps(_mm512_set1_ps(A[13 * TS + i]), v, a13);
                a14 = _mm512_fmadd_ps(_mm512_set1_ps(A[14 * TS + i]), v, a14); a15 = _mm512_fmadd_ps(_mm512_set1_ps(A[15 * TS + i]), v, a15);
              }
              acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = a4; acc[5] = a5; acc[6] = a6; acc[7] = a7; acc[8] = a8; acc[9] = a9; acc[10] = a10; acc[11] = a11; acc[12] = a12; acc[13] = a13; acc[14] = a14; acc[15] = a15;
            } else {
              __m512 a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3], a4 = acc[4], a5 = acc[5], a6 = acc[6], a7 = acc[7];
              for (size_t i = 0; i < n; i++) {
                __m512 v = _mm512_load_ps(vp + i * Bp);
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(A[0 * TS + i]), v, a0); a1 = _mm512_fmadd_ps(_mm512_set1_ps(A[1 * TS + i]), v, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(A[2 * TS + i]), v, a2); a3 = _mm512_fmadd_ps(_mm512_set1_ps(A[3 * TS + i]), v, a3);
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(A[4 * TS + i]), v, a4); a5 = _mm512_fmadd_ps(_mm512_set1_ps(A[5 * TS + i]), v, a5);
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(A[6 * TS + i]), v, a6); a7 = _mm512_fmadd_ps(_mm512_set1_ps(A[7 * TS + i]), v, a7);
              }
              acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = a4; acc[5] = a5; acc[6] = a6; acc[7] = a7;
            }
            for (int j = 0; j < ng; j++) {
              double* tl = &Tl[(size_t)(g0 + j) * Bp + cb * RW];
              _mm512_storeu_pd(tl, _mm512_add_pd(_mm512_loadu_pd(tl), _mm512_cvtps_pd(_mm512_castps512_ps256(acc[j]))));
              _mm512_storeu_pd(tl + 8, _mm512_add_pd(_mm512_loadu_pd(tl + 8), _mm512_cvtps_pd(_mm512_extractf32x8_ps(acc[j], 1))));
            }
          }
        }
      }
#pragma omp critical
      for (size_t k = 0; k < T.size(); k++) T[k] += Tl[k];
      free(A);
    }
    double tb = now(); t_p1 += tb - ta;
    for (size_t k = 0; k < (size_t)m * Bp; k++) Cf[k] = (float)(T[k] / M);
#pragma omp parallel
    {
      float* A = (float*)aligned_alloc(64, (size_t)VG * TS * 4);
      float* O = (float*)aligned_alloc(64, TS * Bp * 4);
#pragma omp for schedule(dynamic, 8)
      for (size_t t = 0; t < ntile; t++) {
        size_t i0 = t * TS, n = std::min(TS, Npad - i0);
        memset(O, 0, n * Bp * 4);
        for (int g0 = 0; g0 < m; g0 += VG) {
          int ng = std::min(VG, m - g0);
          for (int j = 0; j < ng; j++) decode_row(&G[(j0 + g0 + j) * bpv + i0 / 4], n / 4, &lut[(j0 + g0 + j) * 4], A + (size_t)j * TS);
          for (int j = ng; j < VG; j++) memset(A + (size_t)j * TS, 0, n * 4);
          for (int cb = 0; cb < ncb; cb++) {
            __m512 c[16];
            for (int j = 0; j < VG; j++) c[j] = j < ng ? _mm512_load_ps(Cf + (size_t)(g0 + j) * Bp + cb * RW) : _mm512_setzero_ps();
            float* op = O + cb * RW;
            for (size_t i = 0; i < n; i++) {
              __m512 s0 = _mm512_load_ps(op + i * Bp), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
              for (int j = 0; j < VG; j += 4) {
                s0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)j * TS + i]), c[j], s0);
                s1 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(j + 1) * TS + i]), c[j + 1], s1);
                s2 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(j + 2) * TS + i]), c[j + 2], s2);
                s3 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(j + 3) * TS + i]), c[j + 3], s3);
              }
              _mm512_store_ps(op + i * Bp, _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            }
          }
        }
        for (size_t i = 0; i < n; i++) for (size_t b = 0; b < Bp; b += 8) { double* o = Or + (i0 + i) * Bp + b; _mm512_store_pd(o, _mm512_add_pd(_mm512_load_pd(o), _mm512_cvtps_pd(_mm256_load_ps(O + i * Bp + b)))); }
      }
      free(A); free(O);
    }
    t_p2 += now() - tb;
  }
  double dt = now() - t0, chk = 0;
  for (size_t i = 0; i < N; i += 997) chk += Or[i * Bp];
  printf("N=%zu M=%zu B=%d tile=%zu VG=%d threads=%d: total %.3f s (pass1 %.3f, pass2 %.3f) -> %.4f ns per genotype per vector, %.1f GFLOPS; chk %.6g\n", N, M, B, TS, VG, omp_get_max_threads(), dt, t_p1, t_p2, dt / ((double)N * M * B) * 1e9, 4.0 * N * M * B / dt * 1e-9, chk);
  return 0;
}
