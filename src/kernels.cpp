#include "kernels.hpp"
#include <cstring>

#if defined(__AVX512F__)
#include <immintrin.h>
#define STREML_SIMD 512
typedef __m512 vf;
enum { VW = 16 };
#define VLOAD(p) _mm512_loadu_ps(p)
#define VSTORE(p, v) _mm512_storeu_ps(p, v)
#define VZERO() _mm512_setzero_ps()
#define VSET1(x) _mm512_set1_ps(x)
#define VFMADD(a, b, c) _mm512_fmadd_ps(a, b, c)
#define VMUL(a, b) _mm512_mul_ps(a, b)
#define VADD(a, b) _mm512_add_ps(a, b)
static inline float VSUM(vf v) { return _mm512_reduce_add_ps(v); }
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define STREML_SIMD 256
typedef __m256 vf;
enum { VW = 8 };
#define VLOAD(p) _mm256_loadu_ps(p)
#define VSTORE(p, v) _mm256_storeu_ps(p, v)
#define VZERO() _mm256_setzero_ps()
#define VSET1(x) _mm256_set1_ps(x)
#define VFMADD(a, b, c) _mm256_fmadd_ps(a, b, c)
#define VMUL(a, b) _mm256_mul_ps(a, b)
#define VADD(a, b) _mm256_add_ps(a, b)
static inline float VSUM(vf v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}
#else
#define STREML_SIMD 0
enum { VW = 8 };
#endif

namespace streml {
namespace kern {

const char* isa_name() {
#if STREML_SIMD == 512
  return "AVX-512";
#elif STREML_SIMD == 256
  return "AVX2+FMA";
#else
  return "generic (auto-vectorised)";
#endif
}
int vec_width() { return VW; }

void decode2(const uint8_t* const* src, size_t byte0, size_t nbytes, const float* lut4, int m, float* A, size_t ldA) {
  for (int j = 0; j < m; j++) {
    const uint8_t* s = src[j] + byte0;
    const float* lut = lut4 + 4 * (size_t)j;
    float* dst = A + (size_t)j * ldA;
#if STREML_SIMD == 512
    const __m512 L = _mm512_broadcast_f32x4(_mm_loadu_ps(lut));
    const __m512i sh = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i m3 = _mm512_set1_epi32(3);
    for (size_t k = 0; k < nbytes; k += 4) {
      uint32_t w;
      memcpy(&w, s + k, 4);
      __m512i c = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)w), sh), m3);
      _mm512_storeu_ps(dst + 4 * k, _mm512_permutexvar_ps(c, L));
    }
#elif STREML_SIMD == 256
    const __m128 l4 = _mm_loadu_ps(lut);
    const __m256 L = _mm256_set_m128(l4, l4);
    const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m3 = _mm256_set1_epi32(3);
    for (size_t k = 0; k < nbytes; k += 2) {
      uint16_t w;
      memcpy(&w, s + k, 2);
      __m256i c = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w), sh), m3);
      _mm256_storeu_ps(dst + 4 * k, _mm256_permutevar8x32_ps(L, c));
    }
#else
    float tab[256][4];
    for (int b = 0; b < 256; b++)
      for (int q = 0; q < 4; q++) tab[b][q] = lut[(b >> (2 * q)) & 3];
    for (size_t k = 0; k < nbytes; k++) memcpy(dst + 4 * k, tab[s[k]], 4 * sizeof(float));
#endif
  }
}

void decode8(const uint8_t* const* src, size_t i0, size_t n, const float* lut256, int m, float* A, size_t ldA) {
  for (int j = 0; j < m; j++) {
    const uint8_t* s = src[j] + i0;
    const float* lut = lut256 + 256 * (size_t)j;
    float* dst = A + (size_t)j * ldA;
#if STREML_SIMD == 512
    for (size_t k = 0; k < n; k += 16) {
      __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(s + k)));
      _mm512_storeu_ps(dst + k, _mm512_i32gather_ps(idx, lut, 4));
    }
#else
    for (size_t k = 0; k < n; k++) dst[k] = lut[s[k]];
#endif
  }
}

#if STREML_SIMD
void dots(const float* A, size_t ldA, int m, const float* V, size_t ldV, int B, size_t n, float* T) {
  for (int j = 0; j < m; j += 2) {
    const float* a0 = A + (size_t)j * ldA;
    const bool two = (j + 1 < m);
    const float* a1 = two ? a0 + ldA : a0;
    int b = 0;
    for (; b + 4 <= B; b += 4) {
      const float* v0 = V + (size_t)b * ldV;
      const float* v1 = v0 + ldV;
      const float* v2 = v1 + ldV;
      const float* v3 = v2 + ldV;
      vf s00 = VZERO(), s01 = VZERO(), s02 = VZERO(), s03 = VZERO();
      vf s10 = VZERO(), s11 = VZERO(), s12 = VZERO(), s13 = VZERO();
      for (size_t i = 0; i < n; i += VW) {
        vf x0 = VLOAD(a0 + i), x1 = VLOAD(a1 + i);
        vf y0 = VLOAD(v0 + i), y1 = VLOAD(v1 + i), y2 = VLOAD(v2 + i), y3 = VLOAD(v3 + i);
        s00 = VFMADD(x0, y0, s00); s01 = VFMADD(x0, y1, s01); s02 = VFMADD(x0, y2, s02); s03 = VFMADD(x0, y3, s03);
        s10 = VFMADD(x1, y0, s10); s11 = VFMADD(x1, y1, s11); s12 = VFMADD(x1, y2, s12); s13 = VFMADD(x1, y3, s13);
      }
      float* t0 = T + (size_t)j * B + b;
      t0[0] = VSUM(s00); t0[1] = VSUM(s01); t0[2] = VSUM(s02); t0[3] = VSUM(s03);
      if (two) { float* t1 = t0 + B; t1[0] = VSUM(s10); t1[1] = VSUM(s11); t1[2] = VSUM(s12); t1[3] = VSUM(s13); }
    }
    for (; b < B; b++) {
      const float* v0 = V + (size_t)b * ldV;
      vf s0 = VZERO(), s1 = VZERO(), s2 = VZERO(), s3 = VZERO();
      size_t i = 0;
      for (; i + 2 * VW <= n; i += 2 * VW) {
        vf y0 = VLOAD(v0 + i), y1 = VLOAD(v0 + i + VW);
        s0 = VFMADD(VLOAD(a0 + i), y0, s0); s1 = VFMADD(VLOAD(a1 + i), y0, s1);
        s2 = VFMADD(VLOAD(a0 + i + VW), y1, s2); s3 = VFMADD(VLOAD(a1 + i + VW), y1, s3);
      }
      for (; i < n; i += VW) { vf y0 = VLOAD(v0 + i); s0 = VFMADD(VLOAD(a0 + i), y0, s0); s1 = VFMADD(VLOAD(a1 + i), y0, s1); }
      T[(size_t)j * B + b] = VSUM(VADD(s0, s2));
      if (two) T[(size_t)(j + 1) * B + b] = VSUM(VADD(s1, s3));
    }
  }
}

void axpys(const float* A, size_t ldA, int jlo, int jhi, const float* C, size_t ldC, int n_out, float* O, size_t ldO, size_t n) {
  for (int j = jlo; j < jhi; j += 4) {
    const int nj = jhi - j < 4 ? jhi - j : 4;
    const float* a0 = A + (size_t)j * ldA;
    const float* a1 = nj > 1 ? a0 + ldA : a0;
    const float* a2 = nj > 2 ? a1 + ldA : a0;
    const float* a3 = nj > 3 ? a2 + ldA : a0;
    int o = 0;
    for (; o + 2 <= n_out; o += 2) {
      const float* c = C + (size_t)o * ldC + j;
      const float* d = c + ldC;
      const vf c0 = VSET1(c[0]), c1 = VSET1(nj > 1 ? c[1] : 0.f), c2 = VSET1(nj > 2 ? c[2] : 0.f), c3 = VSET1(nj > 3 ? c[3] : 0.f);
      const vf d0 = VSET1(d[0]), d1 = VSET1(nj > 1 ? d[1] : 0.f), d2 = VSET1(nj > 2 ? d[2] : 0.f), d3 = VSET1(nj > 3 ? d[3] : 0.f);
      float* p = O + (size_t)o * ldO;
      float* q = p + ldO;
      for (size_t i = 0; i < n; i += VW) {
        vf x0 = VLOAD(a0 + i), x1 = VLOAD(a1 + i), x2 = VLOAD(a2 + i), x3 = VLOAD(a3 + i);
        vf r0 = VFMADD(c0, x0, VLOAD(p + i)), r1 = VMUL(c1, x1);
        vf u0 = VFMADD(d0, x0, VLOAD(q + i)), u1 = VMUL(d1, x1);
        r0 = VFMADD(c2, x2, r0); r1 = VFMADD(c3, x3, r1);
        u0 = VFMADD(d2, x2, u0); u1 = VFMADD(d3, x3, u1);
        VSTORE(p + i, VADD(r0, r1));
        VSTORE(q + i, VADD(u0, u1));
      }
    }
    for (; o < n_out; o++) {
      const float* c = C + (size_t)o * ldC + j;
      const vf c0 = VSET1(c[0]), c1 = VSET1(nj > 1 ? c[1] : 0.f), c2 = VSET1(nj > 2 ? c[2] : 0.f), c3 = VSET1(nj > 3 ? c[3] : 0.f);
      float* p = O + (size_t)o * ldO;
      for (size_t i = 0; i < n; i += VW) {
        vf r0 = VFMADD(c0, VLOAD(a0 + i), VLOAD(p + i)), r1 = VMUL(c1, VLOAD(a1 + i));
        r0 = VFMADD(c2, VLOAD(a2 + i), r0); r1 = VFMADD(c3, VLOAD(a3 + i), r1);
        VSTORE(p + i, VADD(r0, r1));
      }
    }
  }
}
#else
void dots(const float* A, size_t ldA, int m, const float* V, size_t ldV, int B, size_t n, float* T) {
  for (int j = 0; j < m; j++) {
    const float* a = A + (size_t)j * ldA;
    for (int b = 0; b < B; b++) {
      const float* v = V + (size_t)b * ldV;
      float s = 0;
      for (size_t i = 0; i < n; i++) s += a[i] * v[i];
      T[(size_t)j * B + b] = s;
    }
  }
}
void axpys(const float* A, size_t ldA, int jlo, int jhi, const float* C, size_t ldC, int n_out, float* O, size_t ldO, size_t n) {
  for (int j = jlo; j < jhi; j++) {
    const float* a = A + (size_t)j * ldA;
    for (int o = 0; o < n_out; o++) {
      const float c = C[(size_t)o * ldC + j];
      if (c == 0.f) continue;
      float* p = O + (size_t)o * ldO;
      for (size_t i = 0; i < n; i++) p[i] += c * a[i];
    }
  }
}
#endif

void sparse_dot(const uint32_t* ent, size_t n, const float* val, const float* Vr, size_t Bp, float* acc) {
  for (size_t b = 0; b < Bp; b++) acc[b] = 0.f;
  for (size_t e = 0; e < n; e++) {
    const uint32_t x = ent[e];
    const float v = val[x >> 30];
    const float* row = Vr + (size_t)(x & 0x3FFFFFFFu) * Bp;
#if STREML_SIMD == 512
    const __m512 vv = _mm512_set1_ps(v);
    for (size_t b = 0; b < Bp; b += 16) _mm512_storeu_ps(acc + b, _mm512_fmadd_ps(vv, _mm512_loadu_ps(row + b), _mm512_loadu_ps(acc + b)));
#else
    for (size_t b = 0; b < Bp; b++) acc[b] += v * row[b];
#endif
  }
}
void sparse_axpy(const uint32_t* ent, size_t n, const float* val, const float* crow, double* Or, size_t Bpo) {
  for (size_t e = 0; e < n; e++) {
    const uint32_t x = ent[e];
    const float v = val[x >> 30];
    double* row = Or + (size_t)(x & 0x3FFFFFFFu) * Bpo;
#if STREML_SIMD == 512
    const __m256 vv = _mm256_set1_ps(v);
    for (size_t o = 0; o < Bpo; o += 8)
      _mm512_storeu_pd(row + o, _mm512_add_pd(_mm512_loadu_pd(row + o), _mm512_cvtps_pd(_mm256_mul_ps(vv, _mm256_loadu_ps(crow + o)))));
#else
    for (size_t o = 0; o < Bpo; o++) row[o] += (double)(v * crow[o]);
#endif
  }
}

}  // namespace kern
}  // namespace streml
