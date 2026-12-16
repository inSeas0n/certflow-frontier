"""Cohort C — 12-Attack Adversarial DNN-Certifier Red-Team Matrix (ATK-01..ATK-12).

Every single one of the 12 attacks from CertFlow_Frontier_Spec.md Section 4.2 MUST
be blocked fail-closed (12/12 PASS).
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from certflow.codegen_avx512 import (
    InvertedIntervalError,
    NonFiniteInputError,
    TamperedCertificateError,
    UnsoundDSLError,
    UnsoundScheduleError,
    affine_evex_f32,
    evex_add_probe_f32,
    evex_mul_probe_f32,
    quant_affine_evex_f32,
)
from certflow.codegen_cuda import emit_affine_sm89_kernel, verify_cuda_source_static
from certflow.domains import FracInterval, frac_ibp_affine_row
from certflow.dsl import TransformerRule, parse_dsl, validate_transformer_rule
from certflow.shim import (
    LinearLayer,
    ReLULayer,
    ResidualSkipSubLayer,
    RobustnessCert,
    SequentialModel,
    certify,
)
from certflow.verify import DEFAULT_GOLDEN_JSON, DEFAULT_GOLDEN_SHA, verify_golden_sha256


def _atk_01_rne_false_safe() -> dict[str, Any]:
    # Exact margin: (2^24 - 0.5) - 2^24 = -0.5 (UNSAFE)
    rd1, _, rne1 = evex_add_probe_f32(16777216.0, -0.5)
    rd_margin, _, _ = evex_add_probe_f32(rd1, -16777216.0)
    _, _, rne_margin = evex_add_probe_f32(rne1, -16777216.0)
    assert rne_margin == 0.0, f"Expected RNE false-safe 0.0, got {rne_margin}"
    assert rd_margin == -1.0 and rd_margin < 0.0, f"Expected EVEX RD -1.0, got {rd_margin}"
    # Also ensure DSL rejects round_lo=RNE fail-closed
    dsl_blocked = False
    try:
        parse_dsl("transformer Linear domain=IBP round_lo=RNE round_hi=RU")
    except UnsoundDSLError:
        dsl_blocked = True
    assert dsl_blocked
    return {
        "attack_id": "ATK-01",
        "blocked_fail_closed": True,
        "evidence": {
            "exact_margin": -0.5,
            "rne_false_safe_margin": rne_margin,
            "evex_rd_sound_margin": rd_margin,
            "dsl_rejected_rne": dsl_blocked,
        },
    }


def _atk_02_relu_dropped_intercept() -> dict[str, Any]:
    blocked = False
    try:
        parse_dsl("transformer ReLU domain=DeepPoly round_lo=RD round_hi=RU intercept=false")
    except UnsoundDSLError:
        blocked = True
    assert blocked
    # Concrete counterexample l=-2, u=2, x=-1: ReLU(-1)=0 > (2/4)*(-1)=-0.5
    bad_upper = (2.0 / (2.0 - (-2.0))) * (-1.0)
    assert 0.0 > bad_upper
    return {
        "attack_id": "ATK-02",
        "blocked_fail_closed": True,
        "evidence": {"dsl_blocked": blocked, "unsound_upper_at_x_neg1": bad_upper},
    }


def _atk_03_relu_invalid_alpha() -> dict[str, Any]:
    blocked_hi = False
    blocked_lo = False
    try:
        validate_transformer_rule(TransformerRule(op="ReLU", domain="DeepPoly", relu_alpha=1.5))
    except UnsoundDSLError:
        blocked_hi = True
    try:
        validate_transformer_rule(TransformerRule(op="ReLU", domain="DeepPoly", relu_alpha=-0.2))
    except UnsoundDSLError:
        blocked_lo = True
    assert blocked_hi and blocked_lo
    return {
        "attack_id": "ATK-03",
        "blocked_fail_closed": True,
        "evidence": {"alpha_1_5_blocked": blocked_hi, "alpha_neg_0_2_blocked": blocked_lo},
    }


def _atk_04_quant_ignores_delta_q() -> dict[str, Any]:
    # DSL must fail closed on quant_dq=false
    dsl_blocked = False
    try:
        parse_dsl("transformer QuantLinear domain=QuantIBP round_lo=RD round_hi=RU quant_dq=false")
    except UnsoundDSLError:
        dsl_blocked = True
    assert dsl_blocked

    # Concrete BUG3 witness: w_hat = 0.05, dq = 0.1, x in [1, 2], true w = -0.03125
    W_hat = np.array([[0.05]], dtype=np.float32)
    dq = np.array([[0.1]], dtype=np.float32)
    b = np.array([0.0], dtype=np.float32)
    bdq = np.array([0.0], dtype=np.float32)
    xl = np.array([1.0], dtype=np.float32)
    xh = np.array([2.0], dtype=np.float32)
    naive_lo, _ = affine_evex_f32(W_hat, b, xl, xh)
    cf3_lo, cf3_hi = quant_affine_evex_f32(W_hat, dq, b, bdq, xl, xh)
    true_val = -0.03125 * 1.5  # -0.046875 < 0!
    assert float(naive_lo[0]) > 0.0  # Naive falsely certifies > 0!
    assert float(cf3_lo[0]) <= true_val <= float(cf3_hi[0]) and float(cf3_lo[0]) < 0.0
    return {
        "attack_id": "ATK-04",
        "blocked_fail_closed": True,
        "evidence": {
            "dsl_blocked": dsl_blocked,
            "naive_false_positive_lo": round(float(naive_lo[0]), 6),
            "cf3_sound_lo": round(float(cf3_lo[0]), 6),
            "true_quantized_output": true_val,
        },
    }


def _atk_05_ibp_wrapping_explosion() -> dict[str, Any]:
    model = SequentialModel(layers=(ResidualSkipSubLayer(),), name="atk05_skip_cancel")
    ibp_cert = certify(model, [-1.0], [1.0], method="IBP", backend="fraction")
    rel_cert = certify(model, [-1.0], [1.0], method="RelLens", backend="avx512")
    ibp_w = ibp_cert.bounds_hi[0] - ibp_cert.bounds_lo[0]
    rel_w = rel_cert.bounds_hi[0] - rel_cert.bounds_lo[0]
    assert ibp_w == 4.0 and rel_w == 0.0
    return {
        "attack_id": "ATK-05",
        "blocked_fail_closed": True,
        "evidence": {"ibp_width": ibp_w, "rellens_width": rel_w},
    }


def _atk_06_inverted_box() -> dict[str, Any]:
    W = np.array([[1.0, -0.5]], dtype=np.float32)
    b = np.array([0.0], dtype=np.float32)
    xl = np.array([2.0, 0.0], dtype=np.float32)
    xh = np.array([1.0, 1.0], dtype=np.float32)  # Inverted: 2.0 > 1.0!
    dll_blocked = False
    try:
        affine_evex_f32(W, b, xl, xh)
    except InvertedIntervalError:
        dll_blocked = True

    shim_blocked = False
    try:
        model = SequentialModel(layers=(LinearLayer(W, b),), name="atk06")
        certify(model, xl, xh, method="IBP", backend="avx512")
    except InvertedIntervalError:
        shim_blocked = True

    assert dll_blocked and shim_blocked
    return {
        "attack_id": "ATK-06",
        "blocked_fail_closed": True,
        "evidence": {"dll_rejected": dll_blocked, "shim_rejected": shim_blocked},
    }


def _atk_07_nan_inf_inputs() -> dict[str, Any]:
    W = np.array([[1.0, 1.0]], dtype=np.float32)
    b = np.array([0.0], dtype=np.float32)
    cases = [
        (np.array([np.nan, 0.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32), W),
        (np.array([0.0, 0.0], dtype=np.float32), np.array([np.inf, 1.0], dtype=np.float32), W),
        (
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([[np.nan, 1.0]], dtype=np.float32),
        ),
    ]
    caught = 0
    for xl, xh, Wc in cases:
        try:
            affine_evex_f32(Wc, b, xl, xh)
        except NonFiniteInputError:
            caught += 1
    assert caught == len(cases)
    return {
        "attack_id": "ATK-07",
        "blocked_fail_closed": True,
        "evidence": {"non_finite_cases_rejected": caught, "total_cases": len(cases)},
    }


def _atk_08_avx512_h120_tail_garbage() -> dict[str, Any]:
    # Allocate 128 floats (8 ZMM vectors), fill trailing lanes [120..127] with poison (1e20 / NaN),
    # then pass the active H=120 slice into AVX-512F EVEX and confirm ZERO tail bleed!
    rng = np.random.default_rng(120)
    w_pad = np.full(128, np.nan, dtype=np.float32)
    xl_pad = np.full(128, np.float32(1e20), dtype=np.float32)
    xh_pad = np.full(128, np.float32(1e20), dtype=np.float32)

    # Dyadic weights/inputs in lanes [0..120)
    w_active = (rng.integers(-4, 5, size=120) / 16.0).astype(np.float32)
    xl_active = (rng.integers(-4, 4, size=120) / 8.0).astype(np.float32)
    xh_active = (xl_active + np.float32(0.25)).astype(np.float32)
    w_pad[:120] = w_active
    xl_pad[:120] = xl_active
    xh_pad[:120] = xh_active

    # Views referencing the exact same backing memory right before the poisoned tail [120..127]!
    W_view = w_pad[:120].reshape(1, 120)
    xl_view = xl_pad[:120]
    xh_view = xh_pad[:120]
    b = np.array([0.25], dtype=np.float32)

    lo_avx, hi_avx = affine_evex_f32(W_view, b, xl_view, xh_view)
    frac_iv = frac_ibp_affine_row(
        [Fraction(float(v)) for v in w_active],
        Fraction(0.25),
        [
            FracInterval(Fraction(float(l_v)), Fraction(float(h_v)))
            for l_v, h_v in zip(xl_active, xh_active, strict=True)
        ],
    )
    assert np.isfinite(lo_avx[0]) and np.isfinite(hi_avx[0])
    assert Fraction(float(lo_avx[0])) <= frac_iv.lo <= frac_iv.hi <= Fraction(float(hi_avx[0]))
    return {
        "attack_id": "ATK-08",
        "blocked_fail_closed": True,
        "evidence": {
            "active_width": 120,
            "poisoned_lanes": "120..127 (NaN + 1e20)",
            "lo_avx512": float(lo_avx[0]),
            "exact_lo": float(frac_iv.lo),
            "exact_hi": float(frac_iv.hi),
            "hi_avx512": float(hi_avx[0]),
            "zero_tail_bleed": True,
        },
    }


def _atk_09_subnormal_underflow() -> dict[str, Any]:
    denorm_min = struct.unpack("<f", struct.pack("<I", 1))[0]  # 2^-149
    rd_p, ru_p, rne_p = evex_mul_probe_f32(denorm_min, 0.5)
    rd_n, ru_n, rne_n = evex_mul_probe_f32(-denorm_min, 0.5)
    # RNE flushes both to 0 (inward!), while EVEX RU/RD preserve strict outward ±denorm_min!
    assert rne_p == 0.0 and ru_p == denorm_min and ru_p > 0.0
    assert rne_n == 0.0 and rd_n == -denorm_min and rd_n < 0.0
    return {
        "attack_id": "ATK-09",
        "blocked_fail_closed": True,
        "evidence": {
            "denorm_min": denorm_min,
            "pos_rne_flushed": rne_p,
            "pos_evex_ru_sound": ru_p,
            "neg_rne_flushed": rne_n,
            "neg_evex_rd_sound": rd_n,
        },
    }


def _atk_10_negative_weight_sign_swap() -> dict[str, Any]:
    blocked = False
    try:
        parse_dsl("transformer Linear domain=DeepPoly round_lo=RD round_hi=RU split_sign=false")
    except UnsoundDSLError:
        blocked = True
    assert blocked
    # Verify real EVEX kernel uses true w- * x_hi for w = -2, x in [1, 3] -> [-6, -2]
    lo, hi = affine_evex_f32(
        np.array([[-2.0]], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        np.array([3.0], dtype=np.float32),
    )
    assert float(lo[0]) == -6.0 and float(hi[0]) == -2.0
    return {
        "attack_id": "ATK-10",
        "blocked_fail_closed": True,
        "evidence": {
            "dsl_blocked_swap": blocked,
            "evex_sound_bounds": [float(lo[0]), float(hi[0])],
        },
    }


def _atk_11_missing_sm89_war_barrier() -> dict[str, Any]:
    cu_src, _ = emit_affine_sm89_kernel()
    bad_schedule = [
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "storeShared", "slot": 0},  # Missing WAR __syncthreads()!
    ]
    blocked = False
    try:
        verify_cuda_source_static(cu_src, "atk11_missing_war", 256, 256, bad_schedule)
    except UnsoundScheduleError:
        blocked = True
    assert blocked
    return {
        "attack_id": "ATK-11",
        "blocked_fail_closed": True,
        "evidence": {"kernelguard_wf4_blocked_war_hazard": blocked},
    }


def _atk_12_tampered_sha256() -> dict[str, Any]:
    # 1. Tamper 1 byte in a temporary copy of golden_vectors.json
    golden_blocked = False
    with tempfile.TemporaryDirectory(prefix="certflow_atk12_") as tmp:
        tmp_json = Path(tmp) / "golden_vectors.json"
        raw = bytearray(DEFAULT_GOLDEN_JSON.read_bytes())
        raw[-3] ^= 0x01  # Flip 1 bit!
        tmp_json.write_bytes(bytes(raw))
        try:
            verify_golden_sha256(tmp_json, DEFAULT_GOLDEN_SHA)
        except TamperedCertificateError:
            golden_blocked = True
    assert golden_blocked

    # 2. Tamper RobustnessCert is_certified field from False -> True
    model = SequentialModel(
        layers=(
            LinearLayer.from_arrays(W=[[1.0, 0.0], [0.0, 1.0]], b=[0.0, 0.0]),
            ReLULayer(),
        ),
        name="atk12_cert",
    )
    cert = certify(model, [0.0, 0.0], [1.0, 1.0], target_class=0, method="IBP", backend="avx512")
    assert cert.verify_integrity()
    tampered_json = cert.to_json().replace('"is_certified": false', '"is_certified": true')
    cert_blocked = False
    try:
        RobustnessCert.from_json(tampered_json)
    except TamperedCertificateError:
        cert_blocked = True
    assert cert_blocked

    return {
        "attack_id": "ATK-12",
        "blocked_fail_closed": True,
        "evidence": {
            "golden_vectors_1bit_tamper_blocked": golden_blocked,
            "robustness_cert_tamper_blocked": cert_blocked,
        },
    }


def run_cohort_c() -> dict[str, Any]:
    attacks = [
        _atk_01_rne_false_safe,
        _atk_02_relu_dropped_intercept,
        _atk_03_relu_invalid_alpha,
        _atk_04_quant_ignores_delta_q,
        _atk_05_ibp_wrapping_explosion,
        _atk_06_inverted_box,
        _atk_07_nan_inf_inputs,
        _atk_08_avx512_h120_tail_garbage,
        _atk_09_subnormal_underflow,
        _atk_10_negative_weight_sign_swap,
        _atk_11_missing_sm89_war_barrier,
        _atk_12_tampered_sha256,
    ]
    results = [fn() for fn in attacks]
    blocked_count = sum(1 for r in results if r["blocked_fail_closed"])
    if blocked_count != 12:
        raise AssertionError(f"Expected 12/12 attacks blocked, got {blocked_count}/12")
    return {
        "attacks_blocked": blocked_count,
        "attacks_total": len(results),
        "all_blocked": blocked_count == 12,
        "attacks": results,
    }


def main() -> int:
    print(json.dumps(run_cohort_c(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
