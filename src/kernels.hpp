// streml - SIMD kernels (decode + FP32 GEMM-like micro-kernels). Compiled with fast-math in its own TU.
#pragma once
#include <cstddef>
#include <cstdint>

namespace streml {
namespace kern {

const char* isa_name();
int vec_width();  // floats per SIMD vector; tile lengths must be multiples of 64 samples

// Decode m variants (2-bit packed, codes 0/1/2 = dosage, 3 = missing) for samples [4*byte0, 4*(byte0+nbytes)).
// lut4: m x 4 floats (value per code). Output A[q*ldA + i]. nbytes must be a multiple of 16.
void decode2(const uint8_t* const* src, size_t byte0, size_t nbytes, const float* lut4, int m, float* A, size_t ldA);
// Decode m variants stored as 8-bit dosage codes for samples [i0, i0+n). lut256: m x 256 floats. n multiple of 64.
void decode8(const uint8_t* const* src, size_t i0, size_t n, const float* lut256, int m, float* A, size_t ldA);

// T[j*B + b] = sum_i A[j*ldA + i] * V[b*ldV + i]   (m x B, overwritten). n multiple of 64.
void dots(const float* A, size_t ldA, int m, const float* V, size_t ldV, int B, size_t n, float* T);
// O[o*ldO + i] += sum_{j in [jlo,jhi)} C[o*ldC + j] * A[j*ldA + i]  for o in [0, n_out). n multiple of 64.
void axpys(const float* A, size_t ldA, int jlo, int jhi, const float* C, size_t ldC, int n_out, float* O, size_t ldO, size_t n);

// ---- sparse (carrier-list) variants; row-major vectors: Vr[i*Bp + b], Bp a multiple of 16 ----
// acc[b] = sum over entries of val[code] * Vr[sample*Bp + b]        (acc has Bp floats, overwritten)
void sparse_dot(const uint32_t* ent, size_t n, const float* val, const float* Vr, size_t Bp, float* acc);
// Or[sample*Bpo + o] += val[code] * crow[o]  for all entries         (double accumulators, Bpo a multiple of 8)
void sparse_axpy(const uint32_t* ent, size_t n, const float* val, const float* crow, double* Or, size_t Bpo);

}  // namespace kern
}  // namespace streml
