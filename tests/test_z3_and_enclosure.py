"""Z3 Symbolic Suite, 3-Way Lean/AVX-512/Fraction Enclosure, and Quantized Codec Tests."""

from __future__ import annotations

import os
from fractions import Fraction

import numpy as np

from certflow import QuantScheme, has_avx512f, quantize_weights, verify_three_way_enclosure
from certflow.codegen_avx512 import (
    affine_evex_f32,
    deeppoly_concretize_evex_f32,
    leaky_relu_ibp_evex_f32,
    quant_affine_evex_f32,
    relu_ibp_evex_f32,
)
from certflow.domains import (
    FracInterval,
    frac_ibp_affine_row,
    frac_ibp_quant_linear,
    frac_leaky_relu,
    frac_relu,
)
from proofs.symbolic.verify_certflow_z3 import run_z3_suite


def test_z3_symbolic_and_fp32_suite() -> None:
    report = run_z3_suite()
    assert report["all_passed"] is True
    assert report["checks_passed"] == 12


def test_three_way_golden_vector_enclosure_10_networks() -> None:
    assert isinstance(has_avx512f(), bool)
    if os.name == "nt":
        assert has_avx512f() is True
    report = verify_three_way_enclosure()
    assert report["all_passed"] is True
    assert report["networks_passed"] == 10
    assert report["total_outputs_checked"] == 143
    assert report["inward_rounding_violations"] == 0


def test_randomized_avx512_evex_enclosure_non_multiple_widths() -> None:
    rng = np.random.default_rng(777)
    for in_dim in (1, 7, 15, 16, 17, 31, 63, 120, 127):
        out_dim = 5
        W = np.ascontiguousarray(rng.uniform(-1.5, 1.5, size=(out_dim, in_dim)), dtype=np.float32)
        b = np.ascontiguousarray(rng.uniform(-0.5, 0.5, size=(out_dim,)), dtype=np.float32)
        x_mid = rng.uniform(-2.0, 2.0, size=(in_dim,)).astype(np.float32)
        x_rad = rng.uniform(0.0, 0.5, size=(in_dim,)).astype(np.float32)
        x_lo = np.ascontiguousarray(x_mid - x_rad, dtype=np.float32)
        x_hi = np.ascontiguousarray(x_mid + x_rad, dtype=np.float32)

        lo_ev, hi_ev = affine_evex_f32(W, b, x_lo, x_hi)
        ivs_f = [
            FracInterval(Fraction(float(lv)), Fraction(float(hv)))
            for lv, hv in zip(x_lo, x_hi, strict=True)
        ]
        for r in range(out_dim):
            exact = frac_ibp_affine_row(
                [Fraction(float(v)) for v in W[r]], Fraction(float(b[r])), ivs_f
            )
            assert Fraction(float(lo_ev[r])) <= exact.lo <= exact.hi <= Fraction(float(hi_ev[r]))

        # Also check deeppoly_concretize_evex_f32 with separate A_lo/A_hi
        lo_dp, hi_dp = deeppoly_concretize_evex_f32(W, b, W, b, x_lo, x_hi)
        assert np.array_equal(lo_dp, lo_ev)
        assert np.array_equal(hi_dp, hi_ev)


def test_relu_and_leaky_relu_evex_enclosure() -> None:
    x_lo = np.array([-3.0, -0.5, 0.0, 0.25, -1.25] * 25, dtype=np.float32)  # dim=125 (tail=13)
    x_hi = np.array([-1.0, 0.75, 0.5, 2.0, 0.125] * 25, dtype=np.float32)
    r_lo, r_hi = relu_ibp_evex_f32(x_lo, x_hi)
    for i in range(x_lo.shape[0]):
        assert Fraction(float(r_lo[i])) <= frac_relu(Fraction(float(x_lo[i])))
        assert Fraction(float(r_hi[i])) >= frac_relu(Fraction(float(x_hi[i])))

    beta = np.float32(0.1)  # Non-dyadic in float32!
    lr_lo, lr_hi = leaky_relu_ibp_evex_f32(x_lo, x_hi, float(beta))
    beta_f = Fraction(float(beta))
    for i in range(x_lo.shape[0]):
        assert Fraction(float(lr_lo[i])) <= frac_leaky_relu(beta_f, Fraction(float(x_lo[i])))
        assert Fraction(float(lr_hi[i])) >= frac_leaky_relu(beta_f, Fraction(float(x_hi[i])))


def test_all_four_quantized_codecs_cf3_enclosure() -> None:
    rng = np.random.default_rng(1234)
    W = np.ascontiguousarray(rng.normal(0.0, 0.6, size=(8, 24)), dtype=np.float32)
    b = np.ascontiguousarray(rng.uniform(-0.2, 0.2, size=(8,)), dtype=np.float32)
    bdq = np.zeros(8, dtype=np.float32)
    x_lo = np.ascontiguousarray(rng.uniform(-1.0, 0.0, size=(24,)), dtype=np.float32)
    x_hi = np.ascontiguousarray(x_lo + np.float32(0.5), dtype=np.float32)
    x_sample = (0.5 * (x_lo.astype(np.float64) + x_hi.astype(np.float64))).astype(np.float32)
    y_true = W.astype(np.float64) @ x_sample.astype(np.float64) + b.astype(np.float64)

    ivs_f = [
        FracInterval(Fraction(float(lv)), Fraction(float(hv)))
        for lv, hv in zip(x_lo, x_hi, strict=True)
    ]

    for scheme in (
        QuantScheme.Q4_0,
        QuantScheme.Q8_0,
        QuantScheme.EZ_LATTICE_E8,
        QuantScheme.SPHERELUT_K4,
    ):
        qw = quantize_weights(W, scheme)
        assert np.all(np.abs(W.astype(np.float64) - qw.w_hat.astype(np.float64)) <= qw.delta_q)
        lo_ev, hi_ev = quant_affine_evex_f32(qw.w_hat, qw.delta_q, b, bdq, x_lo, x_hi)
        frac_out = frac_ibp_quant_linear(
            [[Fraction(float(v)) for v in row] for row in qw.w_hat],
            [[Fraction(float(v)) for v in row] for row in qw.delta_q],
            [Fraction(float(v)) for v in b],
            [Fraction(float(v)) for v in bdq],
            ivs_f,
        )
        for r in range(8):
            assert (
                Fraction(float(lo_ev[r]))
                <= frac_out[r].lo
                <= frac_out[r].hi
                <= Fraction(float(hi_ev[r]))
            )
            assert float(lo_ev[r]) <= y_true[r] <= float(hi_ev[r])
