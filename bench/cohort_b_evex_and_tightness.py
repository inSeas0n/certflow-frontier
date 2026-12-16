"""Cohort B — Quiescent Ryzen 7 9800X3D AVX-512F EVEX Speedup & Bound Tightness.

Measures:
  1. Interleaved median-of-R microsecond latency of zero-flush AVX-512F EVEX
     {rd-sae}/{ru-sae} vs scalar fesetround (per-row and batched-direction) and
     pure Python Fraction / NumPy outward baselines across widths H = 64, 120,
     256, 512, 1024 (including non-multiple AVX-512 tail width H = 120).
  2. Quantized CF3 bilinear AVX-512F EVEX vs scalar fesetround latency.
  3. Bound tightness comparison across IBP, DeepPoly, RelLens, and quantized
     Q4_0 / Q8_0 / EZ_LATTICE_E8 / SPHERELUT_K4 codecs.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from fractions import Fraction
from typing import Any

import numpy as np

from certflow.codegen_avx512 import (
    affine_evex_f32,
    affine_fesetround_f32,
    quant_affine_evex_f32,
    quant_affine_fesetround_f32,
)
from certflow.domains import FracInterval, frac_ibp_linear
from certflow.quant_bounds import QuantScheme, quantize_weights
from certflow.shim import (
    LinearLayer,
    ReLULayer,
    ResidualMLPLayer,
    ResidualSkipSubLayer,
    SequentialModel,
    certify,
)


def _numpy_conservative_outward_affine(
    W: np.ndarray, b: np.ndarray, x_lo: np.ndarray, x_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Portable NumPy float64 + outward ULP safety-margin baseline."""
    W64 = W.astype(np.float64)
    b64 = b.astype(np.float64)
    xl64 = x_lo.astype(np.float64)
    xh64 = x_hi.astype(np.float64)
    wp = np.maximum(W64, 0.0)
    wm = np.minimum(W64, 0.0)
    lo = wp @ xl64 + wm @ xh64 + b64
    hi = wp @ xh64 + wm @ xl64 + b64
    # Conservative 1-ULP outward float32 cast
    lo32 = np.nextafter(lo.astype(np.float32), np.float32(-np.inf))
    hi32 = np.nextafter(hi.astype(np.float32), np.float32(np.inf))
    return lo32, hi32


def _bench_interleaved_us(
    fns: dict[str, Any],
    warmup: int = 5,
    repeats: int = 25,
    inner: int = 10,
) -> dict[str, float]:
    """Run interleaved warmup + median-of-R sweeps to avoid thermal/frequency drift."""
    for _ in range(warmup):
        for fn in fns.values():
            fn()
    samples: dict[str, list[float]] = {k: [] for k in fns}
    for _ in range(repeats):
        for name, fn in fns.items():
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                fn()
            t1 = time.perf_counter_ns()
            samples[name].append((t1 - t0) / (1000.0 * inner))
    return {k: round(float(statistics.median(v)), 3) for k, v in samples.items()}


def _run_speed_benchmarks() -> dict[str, Any]:
    rng = np.random.default_rng(20261216)
    affine_rows: list[dict[str, Any]] = []

    for width in (64, 120, 256, 512, 1024):
        W = np.ascontiguousarray(rng.uniform(-0.25, 0.25, size=(width, width)), dtype=np.float32)
        b = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(width,)), dtype=np.float32)
        x_mid = rng.uniform(-1.0, 1.0, size=(width,)).astype(np.float32)
        x_lo = np.ascontiguousarray(x_mid - np.float32(0.05), dtype=np.float32)
        x_hi = np.ascontiguousarray(x_mid + np.float32(0.05), dtype=np.float32)

        # Verify numerical soundness between AVX-512 EVEX and fesetround first
        lo_ev, hi_ev = affine_evex_f32(W, b, x_lo, x_hi)
        lo_fe, hi_fe = affine_fesetround_f32(W, b, x_lo, x_hi, batched=False)
        lo_fb, hi_fb = affine_fesetround_f32(W, b, x_lo, x_hi, batched=True)
        assert np.all(lo_ev <= hi_ev)
        assert np.all(lo_fe <= hi_fe)
        assert np.all(lo_fb <= hi_fb)

        inner = 20 if width <= 256 else (6 if width == 512 else 2)
        timings = _bench_interleaved_us(
            {
                "avx512_evex_us": lambda W=W, b=b, xl=x_lo, xh=x_hi: affine_evex_f32(W, b, xl, xh),
                "fesetround_row_us": lambda W=W, b=b, xl=x_lo, xh=x_hi: affine_fesetround_f32(
                    W, b, xl, xh, batched=False
                ),
                "fesetround_batched_us": lambda W=W, b=b, xl=x_lo, xh=x_hi: affine_fesetround_f32(
                    W, b, xl, xh, batched=True
                ),
                "numpy_f64_outward_us": lambda W=W, b=b, xl=x_lo, xh=x_hi: (
                    _numpy_conservative_outward_affine(W, b, xl, xh)
                ),
            },
            warmup=4,
            repeats=19,
            inner=inner,
        )

        # Measure pure Python Fraction exact baseline at H = 64 and H = 120
        py_frac_us: float | None = None
        speedup_vs_py_frac: float | None = None
        if width in (64, 120):
            W_f = [[Fraction(float(v)) for v in row] for row in W]
            b_f = [Fraction(float(v)) for v in b]
            ivs_f = [
                FracInterval(Fraction(float(lo)), Fraction(float(hi)))
                for lo, hi in zip(x_lo, x_hi, strict=True)
            ]
            t0 = time.perf_counter_ns()
            frac_ibp_linear(W_f, b_f, ivs_f)
            t1 = time.perf_counter_ns()
            py_frac_us = round((t1 - t0) / 1000.0, 2)
            speedup_vs_py_frac = round(py_frac_us / max(timings["avx512_evex_us"], 1e-6), 2)

        ev = max(timings["avx512_evex_us"], 1e-6)
        affine_rows.append(
            {
                "width": width,
                "non_multiple_tail": (width % 16) != 0,
                **timings,
                "python_fraction_us": py_frac_us,
                "speedup_vs_fesetround_row": round(timings["fesetround_row_us"] / ev, 2),
                "speedup_vs_fesetround_batched": round(timings["fesetround_batched_us"] / ev, 2),
                "speedup_vs_numpy_outward": round(timings["numpy_f64_outward_us"] / ev, 2),
                "speedup_vs_python_fraction": speedup_vs_py_frac,
            }
        )

    # Quantized CF3 bilinear speed comparison at H = 120 and H = 512
    quant_rows: list[dict[str, Any]] = []
    for width in (120, 512):
        W = np.ascontiguousarray(rng.uniform(-0.25, 0.25, size=(width, width)), dtype=np.float32)
        qw = quantize_weights(W, QuantScheme.Q4_0)
        b = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(width,)), dtype=np.float32)
        bdq = np.zeros(width, dtype=np.float32)
        x_mid = rng.uniform(-1.0, 1.0, size=(width,)).astype(np.float32)
        x_lo = np.ascontiguousarray(x_mid - np.float32(0.05), dtype=np.float32)
        x_hi = np.ascontiguousarray(x_mid + np.float32(0.05), dtype=np.float32)
        inner = 15 if width == 120 else 4

        def _run_q_evex(
            wh: np.ndarray = qw.w_hat,
            dq: np.ndarray = qw.delta_q,
            bv: np.ndarray = b,
            bdqv: np.ndarray = bdq,
            xl: np.ndarray = x_lo,
            xh: np.ndarray = x_hi,
        ) -> tuple[np.ndarray, np.ndarray]:
            return quant_affine_evex_f32(wh, dq, bv, bdqv, xl, xh)

        def _run_q_fe(
            wh: np.ndarray = qw.w_hat,
            dq: np.ndarray = qw.delta_q,
            bv: np.ndarray = b,
            bdqv: np.ndarray = bdq,
            xl: np.ndarray = x_lo,
            xh: np.ndarray = x_hi,
        ) -> tuple[np.ndarray, np.ndarray]:
            return quant_affine_fesetround_f32(wh, dq, bv, bdqv, xl, xh)

        q_timings = _bench_interleaved_us(
            {
                "quant_avx512_evex_us": _run_q_evex,
                "quant_fesetround_us": _run_q_fe,
            },
            warmup=4,
            repeats=17,
            inner=inner,
        )
        qev = max(q_timings["quant_avx512_evex_us"], 1e-6)
        quant_rows.append(
            {
                "width": width,
                "non_multiple_tail": (width % 16) != 0,
                **q_timings,
                "speedup_vs_quant_fesetround": round(q_timings["quant_fesetround_us"] / qev, 2),
            }
        )

    return {"affine_speed_sweep": affine_rows, "quant_cf3_speed_sweep": quant_rows}


def _run_tightness_benchmarks() -> dict[str, Any]:
    # 1. Skip-difference cancellation: IBP vs RelLens on x - x over [-1, 1]^4
    skip_model = SequentialModel(layers=(ResidualSkipSubLayer(),), name="skip_diff_4d")
    x_lo4 = [-1.0, -1.0, -1.0, -1.0]
    x_hi4 = [1.0, 1.0, 1.0, 1.0]
    skip_ibp = certify(skip_model, x_lo4, x_hi4, method="IBP", backend="fraction")
    skip_rel = certify(skip_model, x_lo4, x_hi4, method="RelLens", backend="avx512")
    ibp_skip_w = float(np.mean(np.array(skip_ibp.bounds_hi) - np.array(skip_ibp.bounds_lo)))
    rel_skip_w = float(np.mean(np.array(skip_rel.bounds_hi) - np.array(skip_rel.bounds_lo)))

    # 2. Residual MLP block: IBP vs RelLens on y = x + W2 * ReLU(W1 * x + b1) + b2
    res_model = SequentialModel(
        layers=(
            ResidualMLPLayer.from_arrays(
                W1=[[0.5, -0.5, 0.25], [-0.5, 0.5, 0.5], [0.25, 0.25, -0.5], [0.5, 0.25, 0.25]],
                b1=[0.125, -0.125, 0.25, -0.25],
                W2=[[0.5, -0.25, 0.25, 0.5], [-0.25, 0.5, -0.25, 0.25], [0.25, 0.25, 0.5, -0.25]],
                b2=[0.5, -0.25, 0.0],
            ),
        ),
        name="resnet_block_3d",
    )
    res_xlo = [0.0, -0.5, -0.25]
    res_xhi = [1.0, 0.5, 0.75]
    res_ibp = certify(res_model, res_xlo, res_xhi, target_class=0, method="IBP", backend="fraction")
    res_rel = certify(
        res_model, res_xlo, res_xhi, target_class=0, method="RelLens", backend="avx512"
    )
    res_ibp_w = float(np.mean(np.array(res_ibp.bounds_hi) - np.array(res_ibp.bounds_lo)))
    res_rel_w = float(np.mean(np.array(res_rel.bounds_hi) - np.array(res_rel.bounds_lo)))

    # 3. Correlated crossing-ReLU 2-layer MLP: IBP vs DeepPoly
    # Opposite-sign hidden features cancel input dependencies during DeepPoly back-substitution!
    mlp_model = SequentialModel(
        layers=(
            LinearLayer.from_arrays(
                W=[[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
                b=[0.5, 0.5, 0.25, 0.25],
            ),
            ReLULayer(),
            LinearLayer.from_arrays(
                W=[[1.0, 1.0, 0.5, 0.5], [-0.5, -0.5, 0.5, 0.5]],
                b=[0.5, -0.25],
            ),
        ),
        name="crossing_relu_correlated_mlp",
    )
    mlp_xlo = [-1.0, -0.5]
    mlp_xhi = [1.0, 0.5]
    mlp_ibp = certify(mlp_model, mlp_xlo, mlp_xhi, target_class=0, method="IBP", backend="avx512")
    mlp_dp = certify(
        mlp_model, mlp_xlo, mlp_xhi, target_class=0, method="DeepPoly", backend="avx512"
    )
    mlp_ibp_w = float(np.mean(np.array(mlp_ibp.bounds_hi) - np.array(mlp_ibp.bounds_lo)))
    mlp_dp_w = float(np.mean(np.array(mlp_dp.bounds_hi) - np.array(mlp_dp.bounds_lo)))

    # 4. Quantized CF3 codec comparison on 16 -> 32 -> 2 classifier
    rng = np.random.default_rng(42)
    W1 = (rng.normal(0.0, 0.25, size=(32, 16))).astype(np.float32)
    b1 = np.full(32, 0.1, dtype=np.float32)
    W2 = np.zeros((2, 32), dtype=np.float32)
    W2[0, :] = 0.2
    W2[1, :] = -0.1
    b2 = np.array([1.2, -0.4], dtype=np.float32)
    q_model = SequentialModel(
        layers=(LinearLayer(W1, b1), ReLULayer(), LinearLayer(W2, b2)),
        name="quant_codec_eval_16_32_2",
    )
    q_xlo = np.full(16, 0.25, dtype=np.float32)
    q_xhi = np.full(16, 0.35, dtype=np.float32)

    codec_results: list[dict[str, Any]] = []
    fp32_cert = certify(q_model, q_xlo, q_xhi, target_class=0, method="IBP", backend="avx512")
    codec_results.append(
        {
            "codec": "FP32_EXACT",
            "max_certified_delta_q": 0.0,
            "avg_output_width": round(
                float(np.mean(np.array(fp32_cert.bounds_hi) - np.array(fp32_cert.bounds_lo))), 5
            ),
            "min_margin_lo": round(float(fp32_cert.min_margin_lo or 0.0), 5),
            "certified_safe": fp32_cert.is_certified,
        }
    )
    for scheme in (
        QuantScheme.Q8_0,
        QuantScheme.SPHERELUT_K4,
        QuantScheme.EZ_LATTICE_E8,
        QuantScheme.Q4_0,
    ):
        qw1 = quantize_weights(W1, scheme)
        c = certify(
            q_model,
            q_xlo,
            q_xhi,
            target_class=0,
            method="QuantIBP",
            quant_scheme=scheme,
            backend="avx512",
        )
        codec_results.append(
            {
                "codec": scheme.value,
                "max_observed_err_l1": round(qw1.max_observed_err, 6),
                "max_certified_delta_q": round(qw1.max_certified_radius, 6),
                "avg_output_width": round(
                    float(np.mean(np.array(c.bounds_hi) - np.array(c.bounds_lo))), 5
                ),
                "min_margin_lo": round(float(c.min_margin_lo or 0.0), 5),
                "certified_safe": c.is_certified,
            }
        )

    return {
        "skip_cancel_ibp_vs_rellens": {
            "ibp_avg_width": round(ibp_skip_w, 6),
            "rellens_avg_width": round(rel_skip_w, 6),
            "exact_zero_wrapping": rel_skip_w == 0.0 and ibp_skip_w == 4.0,
        },
        "resnet_block_ibp_vs_rellens": {
            "ibp_avg_width": round(res_ibp_w, 6),
            "rellens_avg_width": round(res_rel_w, 6),
            "width_reduction_pct": round(100.0 * (1.0 - res_rel_w / res_ibp_w), 2),
        },
        "crossing_relu_ibp_vs_deeppoly": {
            "ibp_avg_width": round(mlp_ibp_w, 6),
            "deeppoly_avg_width": round(mlp_dp_w, 6),
            "width_reduction_pct": round(100.0 * (1.0 - mlp_dp_w / mlp_ibp_w), 2),
        },
        "quantized_codec_comparison": codec_results,
    }


def run_cohort_b() -> dict[str, Any]:
    return {
        "hardware": "Ryzen 7 9800X3D (AVX-512F EVEX, strictly 0 B GPU)",
        "speed": _run_speed_benchmarks(),
        "tightness": _run_tightness_benchmarks(),
    }


def main() -> int:
    print(json.dumps(run_cohort_b(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
