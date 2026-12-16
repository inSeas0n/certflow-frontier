/*
 * CertFlow v1.0.0 — Frozen C-ABI Header
 * Zero-Flush AVX-512F EVEX Static Directed-Rounding ({rd-sae}/{ru-sae}) Kernels
 * + Scalar fesetround Baseline for Cohort B Comparison.
 *
 * Author: Jordan D. Endres (Independent Researcher, ORCID: 0009-0007-1081-324X)
 * License: MIT
 */

#ifndef CERTFLOW_KERNELS_H
#define CERTFLOW_KERNELS_H

#include <stdint.h>

#ifdef _WIN32
  #ifdef CERTFLOW_BUILD_DLL
    #define CERTFLOW_API __declspec(dllexport)
  #else
    #define CERTFLOW_API __declspec(dllimport)
  #endif
#else
  #define CERTFLOW_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Fail-closed return codes */
#define CERTFLOW_OK                 0
#define CERTFLOW_ERR_INVALID_ARGS  -1
#define CERTFLOW_ERR_NON_FINITE_IN -2
#define CERTFLOW_ERR_INVERTED_BOX  -3
#define CERTFLOW_ERR_NON_FINITE_OUT -4
#define CERTFLOW_ERR_NO_AVX512F    -5
#define CERTFLOW_ERR_NEG_RADIUS    -6

/* Runtime CPUID + OSXSAVE ZMM state check for AVX-512F */
CERTFLOW_API int32_t certflow_has_avx512f(void);

/*
 * Zero-flush AVX-512F EVEX outward-rounded affine transformer (CF1):
 *   y_lo[r] = RD(sum_c (W[r,c] >= 0 ? W[r,c]*x_lo[c] : W[r,c]*x_hi[c]) + b[r])
 *   y_hi[r] = RU(sum_c (W[r,c] >= 0 ? W[r,c]*x_hi[c] : W[r,c]*x_lo[c]) + b[r])
 * Handles arbitrary non-multiple in_dim (e.g., H = 120) via _mm512_maskz_loadu_ps.
 */
CERTFLOW_API int32_t certflow_affine_evex_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

/*
 * Zero-flush AVX-512F EVEX quantized bilinear weight-perturbation transformer (CF3):
 *   M_x[c]   = max(|x_lo[c]|, |x_hi[c]|)
 *   rad[r,c] = RU(delta_q[r,c] * M_x[c])
 *   y_lo[r]  = RD(sum_c (W_hat[r,c]*x_for_lo[c] - rad[r,c]) + b[r] - b_dq[r])
 *   y_hi[r]  = RU(sum_c (W_hat[r,c]*x_for_hi[c] + rad[r,c]) + b[r] + b_dq[r])
 */
CERTFLOW_API int32_t certflow_quant_affine_evex_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W_hat,
    const float* delta_q,
    const float* b,
    const float* b_dq,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

/*
 * Zero-flush AVX-512F EVEX DeepPoly / RelLens symbolic concretizer:
 *   y_lo[r] = RD(sum_c (A_lo[r,c] >= 0 ? A_lo[r,c]*x_lo[c] : A_lo[r,c]*x_hi[c]) + b_lo[r])
 *   y_hi[r] = RU(sum_c (A_hi[r,c] >= 0 ? A_hi[r,c]*x_hi[c] : A_hi[r,c]*x_lo[c]) + b_hi[r])
 */
CERTFLOW_API int32_t certflow_deeppoly_concretize_evex_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* A_lo,
    const float* b_lo,
    const float* A_hi,
    const float* b_hi,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

/* Exact outward-rounded ReLU IBP transformer */
CERTFLOW_API int32_t certflow_relu_ibp_evex_f32(
    int32_t dim,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

/* Outward-rounded LeakyReLU IBP transformer (0 <= beta <= 1) */
CERTFLOW_API int32_t certflow_leaky_relu_ibp_evex_f32(
    int32_t dim,
    float beta,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

/*
 * Hardware EVEX scalar directed-rounding probes for ATK-01 / ATK-09 verification:
 * Computes RD, RU, RNE for (a + b) and (a * b) directly via EVEX {rd-sae}/{ru-sae}/{rn-sae}.
 */
CERTFLOW_API int32_t certflow_evex_add_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru,
    float* out_rne
);

CERTFLOW_API int32_t certflow_evex_mul_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru,
    float* out_rne
);

CERTFLOW_API int32_t certflow_evex_div_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru
);

/*
 * Scalar fesetround(FE_DOWNWARD / FE_UPWARD) baselines for Cohort B comparison.
 * Includes standard per-row mode-toggle baseline and batched-direction scalar baseline.
 */
CERTFLOW_API int32_t certflow_affine_fesetround_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

CERTFLOW_API int32_t certflow_affine_fesetround_batched_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

CERTFLOW_API int32_t certflow_quant_affine_fesetround_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W_hat,
    const float* delta_q,
    const float* b,
    const float* b_dq,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
);

#ifdef __cplusplus
}
#endif

#endif /* CERTFLOW_KERNELS_H */
