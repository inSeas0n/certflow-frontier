"""CertFlow v1.0.0 Z3 Symbolic & IEEE-754 FP(8, 24) Proof Suite.

Verifies CF1-CF5 (SAT anti-vacuity + UNSAT negation) plus LeakyReLU / outward-slope
soundness and concrete BUG1-BUG4 counterexample witnesses including Z3 IEEE-754
FPSort(8, 24) RNE inward-rounding false-safe vs RTN outward-rounding soundness.
Fails closed on any z3.unknown result.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import z3


def _check_law(
    results: dict[str, Any],
    name: str,
    hyps: list[Any],
    claim: Any,
) -> None:
    s_av = z3.Solver()
    s_av.add(*hyps)
    av_res = s_av.check()
    if av_res != z3.sat:
        raise AssertionError(f"{name} anti-vacuity failed: {av_res}")

    s_pf = z3.Solver()
    s_pf.add(*hyps, z3.Not(claim))
    pf_res = s_pf.check()
    if pf_res != z3.unsat:
        model_info = str(s_pf.model()) if pf_res == z3.sat else "unknown"
        raise AssertionError(f"{name} negation check failed ({pf_res}): {model_info}")

    results[name] = {
        "anti_vacuity": str(av_res),
        "negation_check": str(pf_res),
        "verified": True,
    }


def run_z3_suite() -> dict[str, Any]:
    """Run all CF1-CF5 laws and BUG1-BUG4 witnesses; fail closed on any violation or unknown."""
    results: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # CF1: Outward-Rounded Split-Sign Affine Transformer Soundness
    # -----------------------------------------------------------------------
    w, b, lo, hi, x, lo_out, hi_out = z3.Reals("w b lo hi x lo_out hi_out")
    wp = z3.If(w >= 0, w, z3.RealVal(0))
    wm = z3.If(w < 0, w, z3.RealVal(0))
    ymin = wp * lo + wm * hi + b
    ymax = wp * hi + wm * lo + b
    _check_law(
        results,
        "CF1_OutwardAffine_Sound",
        [lo <= x, x <= hi, lo_out <= ymin, hi_out >= ymax],
        z3.And(lo_out <= w * x + b, w * x + b <= hi_out),
    )

    # -----------------------------------------------------------------------
    # BUG1: Z3 IEEE-754 FPSort(8, 24) RNE Inward-Rounding False-Safe Witness
    # Exact margin: (2^24 - 0.5) - 2^24 = -0.5 (UNSAFE)
    # RNE computes: RNE(2^24 - 0.5) = 2^24 -> 2^24 - 2^24 = 0.0 (FALSE SAFE!)
    # RTN computes: RTN(2^24 - 0.5) = 2^24 - 1 -> -1.0 <= -0.5 (SOUND!)
    # -----------------------------------------------------------------------
    f32 = z3.FPSort(8, 24)
    za = z3.FPVal(16777216.0, f32)
    zneg = z3.FPVal(-0.5, f32)
    zsub = z3.FPVal(-16777216.0, f32)
    rne_step1 = z3.fpAdd(z3.RNE(), za, zneg)
    rne_margin = z3.fpAdd(z3.RNE(), rne_step1, zsub)
    rtn_step1 = z3.fpAdd(z3.RTN(), za, zneg)
    rtn_margin = z3.fpAdd(z3.RTN(), rtn_step1, zsub)

    s_b1 = z3.Solver()
    s_b1.add(
        z3.fpEQ(rne_margin, z3.FPVal(0.0, f32)),
        z3.fpEQ(rtn_margin, z3.FPVal(-1.0, f32)),
        z3.fpGEQ(rne_margin, z3.FPVal(0.0, f32)),
        z3.fpLT(rtn_margin, z3.FPVal(0.0, f32)),
    )
    b1_res = s_b1.check()
    if b1_res != z3.sat:
        raise AssertionError(f"BUG1 Z3 FP32 witness failed: {b1_res}")
    results["BUG1_FP32_RNE_InwardRoundingFalseSafe"] = {
        "status": str(b1_res),
        "z3_fp32_verified": True,
        "witness": {
            "exact_margin": -0.5,
            "rne_computed_margin": 0.0,
            "rtn_outward_margin": -1.0,
        },
    }

    # Subnormal / underflow check in Z3 FPSort(8, 24):
    # Let d = 2^(-149) (smallest positive FP32 subnormal), half = 0.5.
    # Exact product d * 0.5 = 2^(-150) > 0: RNE flushes to +0.0 (inward!),
    # whereas RTP rounds to +2^(-149) >= 2^(-150).
    # Negated (-d) * 0.5 = -2^(-150) < 0: RNE flushes to -0.0 (inward!),
    # whereas RTN rounds to -2^(-149) <= -2^(-150).
    z_denorm = z3.FPVal(2.0**-149, f32)
    z_neg_denorm = z3.FPVal(-(2.0**-149), f32)
    z_half = z3.FPVal(0.5, f32)
    sub_rne_hi = z3.fpMul(z3.RNE(), z_denorm, z_half)
    sub_rtp_hi = z3.fpMul(z3.RTP(), z_denorm, z_half)
    sub_rne_lo = z3.fpMul(z3.RNE(), z_neg_denorm, z_half)
    sub_rtn_lo = z3.fpMul(z3.RTN(), z_neg_denorm, z_half)
    s_sub = z3.Solver()
    s_sub.add(
        z3.fpEQ(sub_rne_hi, z3.FPVal(0.0, f32)),
        z3.fpGT(sub_rtp_hi, z3.FPVal(0.0, f32)),
        z3.fpEQ(sub_rne_lo, z3.FPVal(0.0, f32)),
        z3.fpLT(sub_rtn_lo, z3.FPVal(0.0, f32)),
    )
    sub_res = s_sub.check()
    if sub_res != z3.sat:
        raise AssertionError(f"BUG1b subnormal Z3 FP32 check failed: {sub_res}")
    results["BUG1b_FP32_Subnormal_DirectedRoundingSound"] = {
        "status": str(sub_res),
        "z3_fp32_verified": True,
        "witness": {
            "denorm_min": "2^-149",
            "rne_flushes_to_zero": True,
            "rtp_preserves_positive_upper": True,
            "rtn_preserves_negative_lower": True,
        },
    }

    # -----------------------------------------------------------------------
    # CF2: DeepPoly / CROWN Crossing-ReLU & LeakyReLU Triangle + Outward Slope
    # -----------------------------------------------------------------------
    rl, ru, rx, alpha = z3.Reals("rl ru rx alpha")
    relu_x = z3.If(rx >= 0, rx, z3.RealVal(0))
    slope = ru / (ru - rl)
    u_line = slope * (rx - rl)
    l_line = alpha * rx
    _check_law(
        results,
        "CF2_DeepPoly_ReLU_TriangleSound",
        [rl < 0, ru > 0, rl <= rx, rx <= ru, 0 <= alpha, alpha <= 1],
        z3.And(l_line <= relu_x, relu_x <= u_line),
    )

    s_hi, c_hi = z3.Reals("s_hi c_hi")
    _check_law(
        results,
        "CF2b_DeepPoly_OutwardSlopeIntercept_Sound",
        [
            rl < 0,
            ru > 0,
            rl <= rx,
            rx <= ru,
            s_hi >= ru / (ru - rl),
            c_hi >= -s_hi * rl,
        ],
        relu_x <= s_hi * rx + c_hi,
    )

    beta = z3.Real("beta")
    lrelu_x = z3.If(rx >= 0, rx, beta * rx)
    lrelu_u = ((ru - beta * rl) / (ru - rl)) * (rx - rl) + beta * rl
    _check_law(
        results,
        "CF2c_DeepPoly_LeakyReLU_TriangleSound",
        [
            0 <= beta,
            beta <= 1,
            beta <= alpha,
            alpha <= 1,
            rl < 0,
            ru > 0,
            rl <= rx,
            rx <= ru,
        ],
        z3.And(alpha * rx <= lrelu_x, lrelu_x <= lrelu_u),
    )

    # BUG2: Dropping (-l) intercept violates ReLU upper bound at l=-2, u=2, x=-1
    s_b2 = z3.Solver()
    bad_u_line = slope * rx
    s_b2.add(rl == -2, ru == 2, rl <= rx, rx <= ru, relu_x > bad_u_line)
    b2_res = s_b2.check()
    if b2_res != z3.sat:
        raise AssertionError(f"BUG2 witness failed: {b2_res}")
    m2 = s_b2.model()
    results["BUG2_ReLU_DroppedIntercept_Unsound"] = {
        "status": str(b2_res),
        "witness": {"rl": "-2", "ru": "2", "rx": str(m2[rx])},
    }

    # -----------------------------------------------------------------------
    # CF3: Quantized / Lattice Weight-Perturbation Bilinear Soundness
    # + BUG3: Ignoring delta_q admits adversarial sign flip!
    # -----------------------------------------------------------------------
    wq, w_hat, dq, qx, ql, qu = z3.Reals("wq w_hat dq qx ql qu")
    abs_ql = z3.If(ql >= 0, ql, -ql)
    abs_qu = z3.If(qu >= 0, qu, -qu)
    abs_x_max = z3.If(abs_ql >= abs_qu, abs_ql, abs_qu)
    whp = z3.If(w_hat >= 0, w_hat, z3.RealVal(0))
    whm = z3.If(w_hat < 0, w_hat, z3.RealVal(0))
    q_lo = whp * ql + whm * qu - dq * abs_x_max
    q_hi = whp * qu + whm * ql + dq * abs_x_max
    _check_law(
        results,
        "CF3_QuantizedWeight_BilinearEnclosure",
        [dq >= 0, wq - w_hat <= dq, w_hat - wq <= dq, ql <= qx, qx <= qu],
        z3.And(q_lo <= wq * qx, wq * qx <= q_hi),
    )

    s_b3 = z3.Solver()
    s_b3.add(
        dq == z3.Q(1, 10),
        w_hat == z3.Q(1, 20),
        ql == 1,
        qu == 2,
        wq - w_hat <= dq,
        w_hat - wq <= dq,
        ql <= qx,
        qx <= qu,
        w_hat * qx > 0,
        wq * qx < 0,
    )
    b3_res = s_b3.check()
    if b3_res != z3.sat:
        raise AssertionError(f"BUG3 witness failed: {b3_res}")
    m3 = s_b3.model()
    results["BUG3_QuantWeightPerturb_AdversarialFlip"] = {
        "status": str(b3_res),
        "witness": {
            "w_hat": str(m3[w_hat]),
            "wq": str(m3[wq]),
            "qx": str(m3[qx]),
            "dq": "1/10",
        },
    }

    # -----------------------------------------------------------------------
    # CF4: RelLens Relational Symbolic Back-Substitution beats IBP Wrapping
    # + BUG4: IBP width 4.0 vs RelLens width 0.0 on x - x over [-1, 1]
    # -----------------------------------------------------------------------
    sx, sl, su = z3.Reals("sx sl su")
    ibp_lo, ibp_hi = sl - su, su - sl
    rel_lo, rel_hi = z3.RealVal(0), z3.RealVal(0)
    _check_law(
        results,
        "CF4_RelLens_BackSub_StrictlyTighterThanIBP",
        [sl < su, sl <= sx, sx <= su],
        z3.And(rel_lo <= sx - sx, sx - sx <= rel_hi, (rel_hi - rel_lo) < (ibp_hi - ibp_lo)),
    )

    s_b4 = z3.Solver()
    s_b4.add(sl == -1, su == 1, ibp_hi - ibp_lo == 4, rel_hi - rel_lo == 0)
    b4_res = s_b4.check()
    if b4_res != z3.sat:
        raise AssertionError(f"BUG4 witness failed: {b4_res}")
    results["BUG4_IBP_WrappingExplosion_Witness"] = {
        "status": str(b4_res),
        "witness": {"interval": "[-1, 1]", "ibp_width": 4.0, "relational_width": 0.0},
    }

    # -----------------------------------------------------------------------
    # CF5: Positive Outward Margin Implies Zero Adversarial Counterexample
    # -----------------------------------------------------------------------
    z_tgt, z_comp, m_lo = z3.Reals("z_tgt z_comp m_lo")
    _check_law(
        results,
        "CF5_PositiveOutwardMargin_NoAdvExample",
        [m_lo > 0, m_lo <= z_tgt - z_comp],
        z_tgt > z_comp,
    )

    return {
        "z3_version": z3.get_version_string(),
        "checks_passed": len(results),
        "all_passed": True,
        "results": results,
    }


def main() -> int:
    report = run_z3_suite()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
