/*
 * CertFlow v1.0.0 — Zero-Flush AVX-512F EVEX Directed-Rounding C++20 Kernels
 *
 * Design invariants (W4 + windows-native-simd-cuda.md):
 *  - Compiled under MSVC /O2 /arch:AVX512 /fp:strict /std:c++20 /LD /W3
 *  - Explicit #pragma float_control(precise, on, push) + #pragma fp_contract(off)
 *    + #pragma fenv_access(on) preventing FMA contraction & rounding rewrites.
 *  - Uses AVX-512F EVEX static embedded rounding {rd-sae}/{ru-sae} directly in
 *    512-bit vector instructions (_mm512_add_round_ps, _mm512_mul_round_ps,
 *    _mm512_sub_round_ps, _mm512_div_round_ps) with ZERO MXCSR mode toggles in
 *    the EVEX hot loop.
 *  - Prevents MSVC 19.44 EVEX {1to16} broadcast folding by keeping all rounded
 *    operands in register/vector loads (never foldable _mm512_set1_ps directly
 *    into a _round_ps intrinsic; verified via dumpbin /disasm: 0 {1to16} ops).
 *  - Single-pass fused AVX-512F IEEE-754 exponent NaN/Inf mask check on W/W_hat/dq
 *    + 4-row register blocking sharing x_lo/x_hi ZMM loads across 4 accumulators.
 *  - Handles arbitrary non-multiple hidden widths (e.g. H = 120 = 7*16 + 8)
 *    via zero-masked loads (_mm512_maskz_loadu_ps) eliminating tail garbage.
 *  - Enforces strict FTZ=0 / DAZ=0 scoped guard so subnormals never flush inward.
 *  - Rejects NaN, ±Inf, negative radii, and inverted intervals (l > u) fail-closed.
 */

#define CERTFLOW_BUILD_DLL

#if defined(_MSC_VER)
  #pragma float_control(precise, on, push)
  #pragma fp_contract(off)
  #pragma fenv_access(on)
#endif

#include "certflow_kernels.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
  #include <intrin.h>
#endif
#include <immintrin.h>

#if defined(_MSC_VER) || defined(__AVX512F__)
  #define CERTFLOW_COMPILE_AVX512 1
#else
  #define CERTFLOW_COMPILE_AVX512 0
#endif

#if defined(_MSC_VER)
  #define CERTFLOW_NOINLINE __declspec(noinline)
#else
  #define CERTFLOW_NOINLINE __attribute__((noinline))
#endif

namespace {

#if CERTFLOW_COMPILE_AVX512
constexpr int kRdSae = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
constexpr int kRuSae = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
constexpr int kRnSae = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
#endif

struct ScopedNoFtzGuard {
    unsigned int orig_csr;
    bool modified;

    ScopedNoFtzGuard() noexcept : orig_csr(_mm_getcsr()), modified(false) {
        constexpr unsigned int kFtzDazMask = 0x8040u;
        if ((orig_csr & kFtzDazMask) != 0u) {
            _mm_setcsr(orig_csr & ~kFtzDazMask);
            modified = true;
        }
    }

    ~ScopedNoFtzGuard() noexcept {
        if (modified) {
            _mm_setcsr(orig_csr);
        }
    }
};

static int32_t detect_avx512f_once() noexcept {
#if defined(_MSC_VER)
    int cpu_info[4] = {0, 0, 0, 0};
    __cpuid(cpu_info, 0);
    if (cpu_info[0] < 7) {
        return 0;
    }
    __cpuid(cpu_info, 1);
    if ((cpu_info[2] & (1 << 27)) == 0) {
        return 0;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) {
        return 0;
    }
    __cpuidex(cpu_info, 7, 0);
    return ((cpu_info[1] & (1 << 16)) != 0) ? 1 : 0;
#else
    return 0;
#endif
}

static inline int32_t cached_has_avx512f() noexcept {
    static const int32_t kHasAvx512f = detect_avx512f_once();
    return kHasAvx512f;
}

#if CERTFLOW_COMPILE_AVX512
CERTFLOW_NOINLINE __m512 load_scalar_lane0_no_bcst(float val) noexcept {
    alignas(64) float buf[16] = {
        val, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#endif
    return _mm512_load_ps(buf);
}

CERTFLOW_NOINLINE __m512 load_splat16_no_bcst(float val) noexcept {
    alignas(64) float buf[16];
    for (int i = 0; i < 16; ++i) {
        buf[i] = val;
    }
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#endif
    return _mm512_load_ps(buf);
}

static inline __mmask16 nonfinite_mask_ps(__m512 v, __m512i exp_mask) noexcept {
    const __m512i bits = _mm512_castps_si512(v);
    return _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, exp_mask), exp_mask);
}

static inline float hsum_rd_zmm(__m512 v) noexcept {
    __m512 t = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm512_add_round_ps(v, t, kRdSae);
    t = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm512_add_round_ps(v, t, kRdSae);
    t = _mm512_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm512_add_round_ps(v, t, kRdSae);
    t = _mm512_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm512_add_round_ps(v, t, kRdSae);
    return _mm512_cvtss_f32(v);
}

static inline float hsum_ru_zmm(__m512 v) noexcept {
    __m512 t = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm512_add_round_ps(v, t, kRuSae);
    t = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm512_add_round_ps(v, t, kRuSae);
    t = _mm512_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm512_add_round_ps(v, t, kRuSae);
    t = _mm512_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm512_add_round_ps(v, t, kRuSae);
    return _mm512_cvtss_f32(v);
}
#else
CERTFLOW_NOINLINE float scalar_add_mode(float a, float b, int mode) noexcept {
    const int saved = std::fegetround();
    std::fesetround(mode);
    volatile float va = a;
    volatile float vb = b;
    volatile float r = va + vb;
    const float out = r;
    std::fesetround(saved);
    return out;
}

CERTFLOW_NOINLINE float scalar_mul_mode(float a, float b, int mode) noexcept {
    const int saved = std::fegetround();
    std::fesetround(mode);
    volatile float va = a;
    volatile float vb = b;
    volatile float r = va * vb;
    const float out = r;
    std::fesetround(saved);
    return out;
}

CERTFLOW_NOINLINE float scalar_div_mode(float a, float b, int mode) noexcept {
    const int saved = std::fegetround();
    std::fesetround(mode);
    volatile float va = a;
    volatile float vb = b;
    volatile float r = va / vb;
    const float out = r;
    std::fesetround(saved);
    return out;
}
#endif

static inline int32_t validate_box(int32_t dim, const float* lo, const float* hi) noexcept {
    if (dim < 0 || (dim > 0 && (!lo || !hi))) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    for (int32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(lo[i]) || !std::isfinite(hi[i])) {
            return CERTFLOW_ERR_NON_FINITE_IN;
        }
        if (lo[i] > hi[i]) {
            return CERTFLOW_ERR_INVERTED_BOX;
        }
    }
    return CERTFLOW_OK;
}

static inline int32_t validate_finite_arr(int32_t count, const float* arr) noexcept {
    if (count < 0 || (count > 0 && !arr)) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (!std::isfinite(arr[i])) {
            return CERTFLOW_ERR_NON_FINITE_IN;
        }
    }
    return CERTFLOW_OK;
}

static inline int32_t validate_nonneg_finite_arr(int32_t count, const float* arr) noexcept {
    if (count < 0 || (count > 0 && !arr)) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (!std::isfinite(arr[i])) {
            return CERTFLOW_ERR_NON_FINITE_IN;
        }
        if (arr[i] < 0.0f) {
            return CERTFLOW_ERR_NEG_RADIUS;
        }
    }
    return CERTFLOW_OK;
}

}  // namespace

extern "C" {

CERTFLOW_API int32_t certflow_has_avx512f(void) {
    return cached_has_avx512f();
}

CERTFLOW_API int32_t certflow_affine_evex_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
) {
#if !CERTFLOW_COMPILE_AVX512
    return certflow_affine_fesetround_f32(out_dim, in_dim, W, b, x_lo, x_hi, y_lo, y_hi);
#else
    if (!cached_has_avx512f()) {
        return CERTFLOW_ERR_NO_AVX512F;
    }
    if (out_dim <= 0 || in_dim <= 0 || !W || !b || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const int32_t vec_end = in_dim & ~15;
    const int32_t rem = in_dim - vec_end;
    const __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : 0;
    const __mmask16 lane0_mask = static_cast<__mmask16>(1u);
    __mmask16 any_nonfin = 0;

    int32_t r = 0;
    const size_t stride = static_cast<size_t>(in_dim);

    // 4-row register-blocked fast path sharing x_lo / x_hi ZMM loads across 4 rows
    for (; r + 3 < out_dim; r += 4) {
        const float* w0 = W + static_cast<size_t>(r) * stride;
        const float* w1 = w0 + stride;
        const float* w2 = w1 + stride;
        const float* w3 = w2 + stride;

        __m512 lo0 = _mm512_maskz_loadu_ps(lane0_mask, b + r);
        __m512 hi0 = lo0;
        __m512 lo1 = _mm512_maskz_loadu_ps(lane0_mask, b + r + 1);
        __m512 hi1 = lo1;
        __m512 lo2 = _mm512_maskz_loadu_ps(lane0_mask, b + r + 2);
        __m512 hi2 = lo2;
        __m512 lo3 = _mm512_maskz_loadu_ps(lane0_mask, b + r + 3);
        __m512 hi3 = lo3;

        for (int32_t c = 0; c < vec_end; c += 16) {
            const __m512 xl = _mm512_loadu_ps(x_lo + c);
            const __m512 xh = _mm512_loadu_ps(x_hi + c);

            const __m512 vw0 = _mm512_loadu_ps(w0 + c);
            any_nonfin |= nonfinite_mask_ps(vw0, exp_mask);
            const __mmask16 m0 = _mm512_cmp_ps_mask(vw0, vzero, _CMP_LT_OQ);
            lo0 = _mm512_add_round_ps(lo0, _mm512_mul_round_ps(vw0, _mm512_mask_mov_ps(xl, m0, xh), kRdSae), kRdSae);
            hi0 = _mm512_add_round_ps(hi0, _mm512_mul_round_ps(vw0, _mm512_mask_mov_ps(xh, m0, xl), kRuSae), kRuSae);

            const __m512 vw1 = _mm512_loadu_ps(w1 + c);
            any_nonfin |= nonfinite_mask_ps(vw1, exp_mask);
            const __mmask16 m1 = _mm512_cmp_ps_mask(vw1, vzero, _CMP_LT_OQ);
            lo1 = _mm512_add_round_ps(lo1, _mm512_mul_round_ps(vw1, _mm512_mask_mov_ps(xl, m1, xh), kRdSae), kRdSae);
            hi1 = _mm512_add_round_ps(hi1, _mm512_mul_round_ps(vw1, _mm512_mask_mov_ps(xh, m1, xl), kRuSae), kRuSae);

            const __m512 vw2 = _mm512_loadu_ps(w2 + c);
            any_nonfin |= nonfinite_mask_ps(vw2, exp_mask);
            const __mmask16 m2 = _mm512_cmp_ps_mask(vw2, vzero, _CMP_LT_OQ);
            lo2 = _mm512_add_round_ps(lo2, _mm512_mul_round_ps(vw2, _mm512_mask_mov_ps(xl, m2, xh), kRdSae), kRdSae);
            hi2 = _mm512_add_round_ps(hi2, _mm512_mul_round_ps(vw2, _mm512_mask_mov_ps(xh, m2, xl), kRuSae), kRuSae);

            const __m512 vw3 = _mm512_loadu_ps(w3 + c);
            any_nonfin |= nonfinite_mask_ps(vw3, exp_mask);
            const __mmask16 m3 = _mm512_cmp_ps_mask(vw3, vzero, _CMP_LT_OQ);
            lo3 = _mm512_add_round_ps(lo3, _mm512_mul_round_ps(vw3, _mm512_mask_mov_ps(xl, m3, xh), kRdSae), kRdSae);
            hi3 = _mm512_add_round_ps(hi3, _mm512_mul_round_ps(vw3, _mm512_mask_mov_ps(xh, m3, xl), kRuSae), kRuSae);
        }

        if (rem > 0) {
            const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
            const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);

            const __m512 vw0 = _mm512_maskz_loadu_ps(tail_mask, w0 + vec_end);
            any_nonfin |= nonfinite_mask_ps(vw0, exp_mask);
            const __mmask16 m0 = _mm512_cmp_ps_mask(vw0, vzero, _CMP_LT_OQ);
            lo0 = _mm512_add_round_ps(lo0, _mm512_mul_round_ps(vw0, _mm512_mask_mov_ps(xl, m0, xh), kRdSae), kRdSae);
            hi0 = _mm512_add_round_ps(hi0, _mm512_mul_round_ps(vw0, _mm512_mask_mov_ps(xh, m0, xl), kRuSae), kRuSae);

            const __m512 vw1 = _mm512_maskz_loadu_ps(tail_mask, w1 + vec_end);
            any_nonfin |= nonfinite_mask_ps(vw1, exp_mask);
            const __mmask16 m1 = _mm512_cmp_ps_mask(vw1, vzero, _CMP_LT_OQ);
            lo1 = _mm512_add_round_ps(lo1, _mm512_mul_round_ps(vw1, _mm512_mask_mov_ps(xl, m1, xh), kRdSae), kRdSae);
            hi1 = _mm512_add_round_ps(hi1, _mm512_mul_round_ps(vw1, _mm512_mask_mov_ps(xh, m1, xl), kRuSae), kRuSae);

            const __m512 vw2 = _mm512_maskz_loadu_ps(tail_mask, w2 + vec_end);
            any_nonfin |= nonfinite_mask_ps(vw2, exp_mask);
            const __mmask16 m2 = _mm512_cmp_ps_mask(vw2, vzero, _CMP_LT_OQ);
            lo2 = _mm512_add_round_ps(lo2, _mm512_mul_round_ps(vw2, _mm512_mask_mov_ps(xl, m2, xh), kRdSae), kRdSae);
            hi2 = _mm512_add_round_ps(hi2, _mm512_mul_round_ps(vw2, _mm512_mask_mov_ps(xh, m2, xl), kRuSae), kRuSae);

            const __m512 vw3 = _mm512_maskz_loadu_ps(tail_mask, w3 + vec_end);
            any_nonfin |= nonfinite_mask_ps(vw3, exp_mask);
            const __mmask16 m3 = _mm512_cmp_ps_mask(vw3, vzero, _CMP_LT_OQ);
            lo3 = _mm512_add_round_ps(lo3, _mm512_mul_round_ps(vw3, _mm512_mask_mov_ps(xl, m3, xh), kRdSae), kRdSae);
            hi3 = _mm512_add_round_ps(hi3, _mm512_mul_round_ps(vw3, _mm512_mask_mov_ps(xh, m3, xl), kRuSae), kRuSae);
        }

        if (any_nonfin != 0) {
            return CERTFLOW_ERR_NON_FINITE_IN;
        }
        y_lo[r] = hsum_rd_zmm(lo0);
        y_hi[r] = hsum_ru_zmm(hi0);
        y_lo[r + 1] = hsum_rd_zmm(lo1);
        y_hi[r + 1] = hsum_ru_zmm(hi1);
        y_lo[r + 2] = hsum_rd_zmm(lo2);
        y_hi[r + 2] = hsum_ru_zmm(hi2);
        y_lo[r + 3] = hsum_rd_zmm(lo3);
        y_hi[r + 3] = hsum_ru_zmm(hi3);
    }

    // Remaining 0..3 rows
    for (; r < out_dim; ++r) {
        const float* w_row = W + static_cast<size_t>(r) * stride;
        __m512 acc_lo = _mm512_maskz_loadu_ps(lane0_mask, b + r);
        __m512 acc_hi = acc_lo;

        for (int32_t c = 0; c < vec_end; c += 16) {
            const __m512 w = _mm512_loadu_ps(w_row + c);
            any_nonfin |= nonfinite_mask_ps(w, exp_mask);
            const __m512 xl = _mm512_loadu_ps(x_lo + c);
            const __m512 xh = _mm512_loadu_ps(x_hi + c);
            const __mmask16 m_neg = _mm512_cmp_ps_mask(w, vzero, _CMP_LT_OQ);
            acc_lo = _mm512_add_round_ps(acc_lo, _mm512_mul_round_ps(w, _mm512_mask_mov_ps(xl, m_neg, xh), kRdSae), kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, _mm512_mul_round_ps(w, _mm512_mask_mov_ps(xh, m_neg, xl), kRuSae), kRuSae);
        }
        if (rem > 0) {
            const __m512 w = _mm512_maskz_loadu_ps(tail_mask, w_row + vec_end);
            any_nonfin |= nonfinite_mask_ps(w, exp_mask);
            const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
            const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);
            const __mmask16 m_neg = _mm512_cmp_ps_mask(w, vzero, _CMP_LT_OQ);
            acc_lo = _mm512_add_round_ps(acc_lo, _mm512_mul_round_ps(w, _mm512_mask_mov_ps(xl, m_neg, xh), kRdSae), kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, _mm512_mul_round_ps(w, _mm512_mask_mov_ps(xh, m_neg, xl), kRuSae), kRuSae);
        }
        if (any_nonfin != 0) {
            return CERTFLOW_ERR_NON_FINITE_IN;
        }
        y_lo[r] = hsum_rd_zmm(acc_lo);
        y_hi[r] = hsum_ru_zmm(acc_hi);
    }

    for (int32_t i = 0; i < out_dim; ++i) {
        if (!std::isfinite(y_lo[i]) || !std::isfinite(y_hi[i]) || y_lo[i] > y_hi[i]) {
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
    }
    return CERTFLOW_OK;
#endif
}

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
) {
#if !CERTFLOW_COMPILE_AVX512
    return certflow_quant_affine_fesetround_f32(
        out_dim, in_dim, W_hat, delta_q, b, b_dq, x_lo, x_hi, y_lo, y_hi);
#else
    if (!cached_has_avx512f()) {
        return CERTFLOW_ERR_NO_AVX512F;
    }
    if (out_dim <= 0 || in_dim <= 0 || !W_hat || !delta_q || !b || !b_dq ||
        !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_nonneg_finite_arr(out_dim, b_dq);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const int32_t vec_end = in_dim & ~15;
    const int32_t rem = in_dim - vec_end;
    const __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : 0;
    const __mmask16 lane0_mask = static_cast<__mmask16>(1u);
    __mmask16 any_nonfin = 0;
    __mmask16 any_negradius = 0;

    const size_t stride = static_cast<size_t>(in_dim);

    for (int32_t r = 0; r < out_dim; ++r) {
        const size_t row_off = static_cast<size_t>(r) * stride;
        const float* w_row = W_hat + row_off;
        const float* dq_row = delta_q + row_off;

        const __m512 vb = _mm512_maskz_loadu_ps(lane0_mask, b + r);
        const __m512 vbdq = _mm512_maskz_loadu_ps(lane0_mask, b_dq + r);
        __m512 acc_lo = _mm512_sub_round_ps(vb, vbdq, kRdSae);
        __m512 acc_hi = _mm512_add_round_ps(vb, vbdq, kRuSae);

        for (int32_t c = 0; c < vec_end; c += 16) {
            const __m512 w = _mm512_loadu_ps(w_row + c);
            const __m512 dq = _mm512_loadu_ps(dq_row + c);
            any_nonfin |= nonfinite_mask_ps(w, exp_mask) | nonfinite_mask_ps(dq, exp_mask);
            any_negradius |= _mm512_cmp_ps_mask(dq, vzero, _CMP_LT_OQ);

            const __m512 xl = _mm512_loadu_ps(x_lo + c);
            const __m512 xh = _mm512_loadu_ps(x_hi + c);

            const __mmask16 m_neg = _mm512_cmp_ps_mask(w, vzero, _CMP_LT_OQ);
            const __m512 x_for_lo = _mm512_mask_mov_ps(xl, m_neg, xh);
            const __m512 x_for_hi = _mm512_mask_mov_ps(xh, m_neg, xl);

            const __m512 axl = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xl), abs_mask));
            const __m512 axh = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xh), abs_mask));
            const __m512 mx = _mm512_max_ps(axl, axh);
            const __m512 rad = _mm512_mul_round_ps(dq, mx, kRuSae);

            const __m512 p_lo = _mm512_sub_round_ps(_mm512_mul_round_ps(w, x_for_lo, kRdSae), rad, kRdSae);
            const __m512 p_hi = _mm512_add_round_ps(_mm512_mul_round_ps(w, x_for_hi, kRuSae), rad, kRuSae);
            acc_lo = _mm512_add_round_ps(acc_lo, p_lo, kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, p_hi, kRuSae);
        }

        if (rem > 0) {
            const __m512 w = _mm512_maskz_loadu_ps(tail_mask, w_row + vec_end);
            const __m512 dq = _mm512_maskz_loadu_ps(tail_mask, dq_row + vec_end);
            any_nonfin |= nonfinite_mask_ps(w, exp_mask) | nonfinite_mask_ps(dq, exp_mask);
            any_negradius |= _mm512_cmp_ps_mask(dq, vzero, _CMP_LT_OQ);

            const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
            const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);

            const __mmask16 m_neg = _mm512_cmp_ps_mask(w, vzero, _CMP_LT_OQ);
            const __m512 x_for_lo = _mm512_mask_mov_ps(xl, m_neg, xh);
            const __m512 x_for_hi = _mm512_mask_mov_ps(xh, m_neg, xl);

            const __m512 axl = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xl), abs_mask));
            const __m512 axh = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xh), abs_mask));
            const __m512 mx = _mm512_max_ps(axl, axh);
            const __m512 rad = _mm512_mul_round_ps(dq, mx, kRuSae);

            const __m512 p_lo = _mm512_sub_round_ps(_mm512_mul_round_ps(w, x_for_lo, kRdSae), rad, kRdSae);
            const __m512 p_hi = _mm512_add_round_ps(_mm512_mul_round_ps(w, x_for_hi, kRuSae), rad, kRuSae);
            acc_lo = _mm512_add_round_ps(acc_lo, p_lo, kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, p_hi, kRuSae);
        }

        if (any_nonfin != 0) return CERTFLOW_ERR_NON_FINITE_IN;
        if (any_negradius != 0) return CERTFLOW_ERR_NEG_RADIUS;

        const float s_lo = hsum_rd_zmm(acc_lo);
        const float s_hi = hsum_ru_zmm(acc_hi);
        if (!std::isfinite(s_lo) || !std::isfinite(s_hi) || s_lo > s_hi) {
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
        y_lo[r] = s_lo;
        y_hi[r] = s_hi;
    }
    return CERTFLOW_OK;
#endif
}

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
) {
#if !CERTFLOW_COMPILE_AVX512
    if (out_dim <= 0 || in_dim <= 0 || !A_lo || !b_lo || !A_hi || !b_hi ||
        !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b_lo);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim * in_dim, A_lo);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim * in_dim, A_hi);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const int saved_round = std::fegetround();
    for (int32_t r = 0; r < out_dim; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        const float* al_row = A_lo + row_off;
        const float* ah_row = A_hi + row_off;
        std::fesetround(FE_DOWNWARD);
        volatile float acc_lo = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            volatile float w = al_row[c];
            volatile float xv = (w >= 0.0f) ? x_lo[c] : x_hi[c];
            volatile float prod = w * xv;
            acc_lo = acc_lo + prod;
        }
        volatile float blo_v = b_lo[r];
        acc_lo = acc_lo + blo_v;

        std::fesetround(FE_UPWARD);
        volatile float acc_hi = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            volatile float w = ah_row[c];
            volatile float xv = (w >= 0.0f) ? x_hi[c] : x_lo[c];
            volatile float prod = w * xv;
            acc_hi = acc_hi + prod;
        }
        volatile float bhi_v = b_hi[r];
        acc_hi = acc_hi + bhi_v;

        const float slo = acc_lo;
        const float shi = acc_hi;
        if (!std::isfinite(slo) || !std::isfinite(shi) || slo > shi) {
            std::fesetround(saved_round);
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
        y_lo[r] = slo;
        y_hi[r] = shi;
    }
    std::fesetround(saved_round);
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) {
        return CERTFLOW_ERR_NO_AVX512F;
    }
    if (out_dim <= 0 || in_dim <= 0 || !A_lo || !b_lo || !A_hi || !b_hi ||
        !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b_lo);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b_hi);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const int32_t vec_end = in_dim & ~15;
    const int32_t rem = in_dim - vec_end;
    const __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : 0;
    const __mmask16 lane0_mask = static_cast<__mmask16>(1u);
    __mmask16 any_nonfin = 0;

    for (int32_t r = 0; r < out_dim; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        const float* al_row = A_lo + row_off;
        const float* ah_row = A_hi + row_off;
        __m512 acc_lo = _mm512_maskz_loadu_ps(lane0_mask, b_lo + r);
        __m512 acc_hi = _mm512_maskz_loadu_ps(lane0_mask, b_hi + r);

        for (int32_t c = 0; c < vec_end; c += 16) {
            const __m512 al = _mm512_loadu_ps(al_row + c);
            const __m512 ah = _mm512_loadu_ps(ah_row + c);
            any_nonfin |= nonfinite_mask_ps(al, exp_mask) | nonfinite_mask_ps(ah, exp_mask);
            const __m512 xl = _mm512_loadu_ps(x_lo + c);
            const __m512 xh = _mm512_loadu_ps(x_hi + c);

            const __mmask16 ml_neg = _mm512_cmp_ps_mask(al, vzero, _CMP_LT_OQ);
            const __mmask16 mh_neg = _mm512_cmp_ps_mask(ah, vzero, _CMP_LT_OQ);
            const __m512 x_for_lo = _mm512_mask_mov_ps(xl, ml_neg, xh);
            const __m512 x_for_hi = _mm512_mask_mov_ps(xh, mh_neg, xl);

            acc_lo = _mm512_add_round_ps(acc_lo, _mm512_mul_round_ps(al, x_for_lo, kRdSae), kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, _mm512_mul_round_ps(ah, x_for_hi, kRuSae), kRuSae);
        }

        if (rem > 0) {
            const __m512 al = _mm512_maskz_loadu_ps(tail_mask, al_row + vec_end);
            const __m512 ah = _mm512_maskz_loadu_ps(tail_mask, ah_row + vec_end);
            any_nonfin |= nonfinite_mask_ps(al, exp_mask) | nonfinite_mask_ps(ah, exp_mask);
            const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
            const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);

            const __mmask16 ml_neg = _mm512_cmp_ps_mask(al, vzero, _CMP_LT_OQ);
            const __mmask16 mh_neg = _mm512_cmp_ps_mask(ah, vzero, _CMP_LT_OQ);
            const __m512 x_for_lo = _mm512_mask_mov_ps(xl, ml_neg, xh);
            const __m512 x_for_hi = _mm512_mask_mov_ps(xh, mh_neg, xl);

            acc_lo = _mm512_add_round_ps(acc_lo, _mm512_mul_round_ps(al, x_for_lo, kRdSae), kRdSae);
            acc_hi = _mm512_add_round_ps(acc_hi, _mm512_mul_round_ps(ah, x_for_hi, kRuSae), kRuSae);
        }

        if (any_nonfin != 0) return CERTFLOW_ERR_NON_FINITE_IN;
        const float s_lo = hsum_rd_zmm(acc_lo);
        const float s_hi = hsum_ru_zmm(acc_hi);
        if (!std::isfinite(s_lo) || !std::isfinite(s_hi) || s_lo > s_hi) {
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
        y_lo[r] = s_lo;
        y_hi[r] = s_hi;
    }
    return CERTFLOW_OK;
#endif
}

CERTFLOW_API int32_t certflow_relu_ibp_evex_f32(
    int32_t dim,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
) {
#if !CERTFLOW_COMPILE_AVX512
    if (dim <= 0 || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    for (int32_t i = 0; i < dim; ++i) {
        y_lo[i] = (x_lo[i] > 0.0f) ? x_lo[i] : 0.0f;
        y_hi[i] = (x_hi[i] > 0.0f) ? x_hi[i] : 0.0f;
    }
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) {
        return CERTFLOW_ERR_NO_AVX512F;
    }
    if (dim <= 0 || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;

    const __m512 vzero = _mm512_setzero_ps();
    const int32_t vec_end = dim & ~15;
    const int32_t rem = dim - vec_end;
    const __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : 0;

    for (int32_t i = 0; i < vec_end; i += 16) {
        _mm512_storeu_ps(y_lo + i, _mm512_max_ps(_mm512_loadu_ps(x_lo + i), vzero));
        _mm512_storeu_ps(y_hi + i, _mm512_max_ps(_mm512_loadu_ps(x_hi + i), vzero));
    }
    if (rem > 0) {
        const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
        const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);
        _mm512_mask_storeu_ps(y_lo + vec_end, tail_mask, _mm512_max_ps(xl, vzero));
        _mm512_mask_storeu_ps(y_hi + vec_end, tail_mask, _mm512_max_ps(xh, vzero));
    }
    return CERTFLOW_OK;
#endif
}

CERTFLOW_API int32_t certflow_leaky_relu_ibp_evex_f32(
    int32_t dim,
    float beta,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
) {
#if !CERTFLOW_COMPILE_AVX512
    if (dim <= 0 || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    if (!std::isfinite(beta) || beta < 0.0f || beta > 1.0f) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    ScopedNoFtzGuard ftz_guard;
    for (int32_t i = 0; i < dim; ++i) {
        y_lo[i] = (x_lo[i] < 0.0f) ? scalar_mul_mode(beta, x_lo[i], FE_DOWNWARD) : x_lo[i];
        y_hi[i] = (x_hi[i] < 0.0f) ? scalar_mul_mode(beta, x_hi[i], FE_UPWARD) : x_hi[i];
    }
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) {
        return CERTFLOW_ERR_NO_AVX512F;
    }
    if (dim <= 0 || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    if (!std::isfinite(beta) || beta < 0.0f || beta > 1.0f) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vbeta = load_splat16_no_bcst(beta);
    const int32_t vec_end = dim & ~15;
    const int32_t rem = dim - vec_end;
    const __mmask16 tail_mask = (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : 0;

    for (int32_t i = 0; i < vec_end; i += 16) {
        const __m512 xl = _mm512_loadu_ps(x_lo + i);
        const __m512 xh = _mm512_loadu_ps(x_hi + i);
        const __mmask16 ml_neg = _mm512_cmp_ps_mask(xl, vzero, _CMP_LT_OQ);
        const __mmask16 mh_neg = _mm512_cmp_ps_mask(xh, vzero, _CMP_LT_OQ);
        const __m512 b_xl = _mm512_mul_round_ps(vbeta, xl, kRdSae);
        const __m512 b_xh = _mm512_mul_round_ps(vbeta, xh, kRuSae);
        _mm512_storeu_ps(y_lo + i, _mm512_mask_mov_ps(xl, ml_neg, b_xl));
        _mm512_storeu_ps(y_hi + i, _mm512_mask_mov_ps(xh, mh_neg, b_xh));
    }
    if (rem > 0) {
        const __m512 xl = _mm512_maskz_loadu_ps(tail_mask, x_lo + vec_end);
        const __m512 xh = _mm512_maskz_loadu_ps(tail_mask, x_hi + vec_end);
        const __mmask16 ml_neg = _mm512_cmp_ps_mask(xl, vzero, _CMP_LT_OQ);
        const __mmask16 mh_neg = _mm512_cmp_ps_mask(xh, vzero, _CMP_LT_OQ);
        const __m512 b_xl = _mm512_mul_round_ps(vbeta, xl, kRdSae);
        const __m512 b_xh = _mm512_mul_round_ps(vbeta, xh, kRuSae);
        _mm512_mask_storeu_ps(y_lo + vec_end, tail_mask, _mm512_mask_mov_ps(xl, ml_neg, b_xl));
        _mm512_mask_storeu_ps(y_hi + vec_end, tail_mask, _mm512_mask_mov_ps(xh, mh_neg, b_xh));
    }
    return CERTFLOW_OK;
#endif
}

CERTFLOW_API int32_t certflow_evex_add_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru,
    float* out_rne
) {
#if !CERTFLOW_COMPILE_AVX512
    if (!out_rd || !out_ru || !out_rne) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;
    ScopedNoFtzGuard ftz_guard;
    *out_rd = scalar_add_mode(a, b, FE_DOWNWARD);
    *out_ru = scalar_add_mode(a, b, FE_UPWARD);
    *out_rne = scalar_add_mode(a, b, FE_TONEAREST);
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) return CERTFLOW_ERR_NO_AVX512F;
    if (!out_rd || !out_ru || !out_rne) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;

    ScopedNoFtzGuard ftz_guard;
    const __m512 va = load_scalar_lane0_no_bcst(a);
    const __m512 vb = load_scalar_lane0_no_bcst(b);
    *out_rd = _mm512_cvtss_f32(_mm512_add_round_ps(va, vb, kRdSae));
    *out_ru = _mm512_cvtss_f32(_mm512_add_round_ps(va, vb, kRuSae));
    *out_rne = _mm512_cvtss_f32(_mm512_add_round_ps(va, vb, kRnSae));
    return CERTFLOW_OK;
#endif
}

CERTFLOW_API int32_t certflow_evex_mul_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru,
    float* out_rne
) {
#if !CERTFLOW_COMPILE_AVX512
    if (!out_rd || !out_ru || !out_rne) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;
    ScopedNoFtzGuard ftz_guard;
    *out_rd = scalar_mul_mode(a, b, FE_DOWNWARD);
    *out_ru = scalar_mul_mode(a, b, FE_UPWARD);
    *out_rne = scalar_mul_mode(a, b, FE_TONEAREST);
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) return CERTFLOW_ERR_NO_AVX512F;
    if (!out_rd || !out_ru || !out_rne) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;

    ScopedNoFtzGuard ftz_guard;
    const __m512 va = load_scalar_lane0_no_bcst(a);
    const __m512 vb = load_scalar_lane0_no_bcst(b);
    *out_rd = _mm512_cvtss_f32(_mm512_mul_round_ps(va, vb, kRdSae));
    *out_ru = _mm512_cvtss_f32(_mm512_mul_round_ps(va, vb, kRuSae));
    *out_rne = _mm512_cvtss_f32(_mm512_mul_round_ps(va, vb, kRnSae));
    return CERTFLOW_OK;
#endif
}

CERTFLOW_API int32_t certflow_evex_div_probe_f32(
    float a,
    float b,
    float* out_rd,
    float* out_ru
) {
#if !CERTFLOW_COMPILE_AVX512
    if (!out_rd || !out_ru || b == 0.0f) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;
    ScopedNoFtzGuard ftz_guard;
    *out_rd = scalar_div_mode(a, b, FE_DOWNWARD);
    *out_ru = scalar_div_mode(a, b, FE_UPWARD);
    if (!std::isfinite(*out_rd) || !std::isfinite(*out_ru)) {
        return CERTFLOW_ERR_NON_FINITE_OUT;
    }
    return CERTFLOW_OK;
#else
    if (!cached_has_avx512f()) return CERTFLOW_ERR_NO_AVX512F;
    if (!out_rd || !out_ru || b == 0.0f) return CERTFLOW_ERR_INVALID_ARGS;
    if (!std::isfinite(a) || !std::isfinite(b)) return CERTFLOW_ERR_NON_FINITE_IN;

    ScopedNoFtzGuard ftz_guard;
    const __m512 va = load_scalar_lane0_no_bcst(a);
    const __m512 vb = load_scalar_lane0_no_bcst(b);
    *out_rd = _mm512_cvtss_f32(_mm512_div_round_ps(va, vb, kRdSae));
    *out_ru = _mm512_cvtss_f32(_mm512_div_round_ps(va, vb, kRuSae));
    if (!std::isfinite(*out_rd) || !std::isfinite(*out_ru)) {
        return CERTFLOW_ERR_NON_FINITE_OUT;
    }
    return CERTFLOW_OK;
#endif
}

/* ============================================================================
 * Scalar fesetround Baselines (Cohort B Comparison)
 * ============================================================================ */

CERTFLOW_API int32_t certflow_affine_fesetround_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
) {
    if (out_dim <= 0 || in_dim <= 0 || !W || !b || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim * in_dim, W);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const int saved_round = std::fegetround();

    for (int32_t r = 0; r < out_dim; ++r) {
        const float* w_row = W + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

        std::fesetround(FE_DOWNWARD);
        float acc_lo = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            const float w = w_row[c];
            const float xv = (w >= 0.0f) ? x_lo[c] : x_hi[c];
            acc_lo = acc_lo + (w * xv);
        }
        acc_lo = acc_lo + b[r];

        std::fesetround(FE_UPWARD);
        float acc_hi = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            const float w = w_row[c];
            const float xv = (w >= 0.0f) ? x_hi[c] : x_lo[c];
            acc_hi = acc_hi + (w * xv);
        }
        acc_hi = acc_hi + b[r];

        if (!std::isfinite(acc_lo) || !std::isfinite(acc_hi) || acc_lo > acc_hi) {
            std::fesetround(saved_round);
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
        y_lo[r] = acc_lo;
        y_hi[r] = acc_hi;
    }

    std::fesetround(saved_round);
    return CERTFLOW_OK;
}

CERTFLOW_API int32_t certflow_affine_fesetround_batched_f32(
    int32_t out_dim,
    int32_t in_dim,
    const float* W,
    const float* b,
    const float* x_lo,
    const float* x_hi,
    float* y_lo,
    float* y_hi
) {
    if (out_dim <= 0 || in_dim <= 0 || !W || !b || !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim * in_dim, W);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const int saved_round = std::fegetround();

    std::fesetround(FE_DOWNWARD);
    for (int32_t r = 0; r < out_dim; ++r) {
        const float* w_row = W + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float acc_lo = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            const float w = w_row[c];
            const float xv = (w >= 0.0f) ? x_lo[c] : x_hi[c];
            acc_lo = acc_lo + (w * xv);
        }
        y_lo[r] = acc_lo + b[r];
    }

    std::fesetround(FE_UPWARD);
    for (int32_t r = 0; r < out_dim; ++r) {
        const float* w_row = W + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float acc_hi = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            const float w = w_row[c];
            const float xv = (w >= 0.0f) ? x_hi[c] : x_lo[c];
            acc_hi = acc_hi + (w * xv);
        }
        y_hi[r] = acc_hi + b[r];
    }

    std::fesetround(saved_round);

    for (int32_t r = 0; r < out_dim; ++r) {
        if (!std::isfinite(y_lo[r]) || !std::isfinite(y_hi[r]) || y_lo[r] > y_hi[r]) {
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
    }
    return CERTFLOW_OK;
}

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
) {
    if (out_dim <= 0 || in_dim <= 0 || !W_hat || !delta_q || !b || !b_dq ||
        !x_lo || !x_hi || !y_lo || !y_hi) {
        return CERTFLOW_ERR_INVALID_ARGS;
    }
    int32_t rc = validate_box(in_dim, x_lo, x_hi);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim, b);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_nonneg_finite_arr(out_dim, b_dq);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_finite_arr(out_dim * in_dim, W_hat);
    if (rc != CERTFLOW_OK) return rc;
    rc = validate_nonneg_finite_arr(out_dim * in_dim, delta_q);
    if (rc != CERTFLOW_OK) return rc;

    ScopedNoFtzGuard ftz_guard;
    const int saved_round = std::fegetround();

    for (int32_t r = 0; r < out_dim; ++r) {
        const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        const float* w_row = W_hat + row_off;
        const float* dq_row = delta_q + row_off;

        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        for (int32_t c = 0; c < in_dim; ++c) {
            const float w = w_row[c];
            const float dq = dq_row[c];
            const float mx = std::fmax(std::fabs(x_lo[c]), std::fabs(x_hi[c]));

            std::fesetround(FE_UPWARD);
            const float rad = dq * mx;
            const float xv_hi = (w >= 0.0f) ? x_hi[c] : x_lo[c];
            acc_hi = acc_hi + ((w * xv_hi) + rad);

            std::fesetround(FE_DOWNWARD);
            const float xv_lo = (w >= 0.0f) ? x_lo[c] : x_hi[c];
            acc_lo = acc_lo + ((w * xv_lo) - rad);
        }

        std::fesetround(FE_DOWNWARD);
        acc_lo = acc_lo + (b[r] - b_dq[r]);
        std::fesetround(FE_UPWARD);
        acc_hi = acc_hi + (b[r] + b_dq[r]);

        if (!std::isfinite(acc_lo) || !std::isfinite(acc_hi) || acc_lo > acc_hi) {
            std::fesetround(saved_round);
            return CERTFLOW_ERR_NON_FINITE_OUT;
        }
        y_lo[r] = acc_lo;
        y_hi[r] = acc_hi;
    }

    std::fesetround(saved_round);
    return CERTFLOW_OK;
}

}  // extern "C"

#if defined(_MSC_VER)
  #pragma float_control(pop)
#endif
