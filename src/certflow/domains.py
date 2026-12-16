"""CertFlow v1.0.0 — Abstract Domains (IBP, DeepPoly/CROWN, RelLens, QuantIBP).

Provides TWO mathematically coupled execution engines:
  1. Exact Python `Fraction` Mirror: bit-for-bit rational mirror of Lean 4.37.0
     `CertFlow.InhabitationAndRefinement`, guaranteeing zero semantic drift.
  2. Zero-Flush Hardware AVX-512F EVEX Outward-Rounded Engine (`{rd-sae}/{ru-sae}`):
     executes affine, quantized-bilinear (CF3), DeepPoly, and RelLens bounds in
     native float32 AVX-512F EVEX hardware with strict outward enclosure
     `lo_avx512 <= lo_lean <= true_output <= hi_lean <= hi_avx512`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from certflow.codegen_avx512 import (
    CertFlowError,
    InvertedIntervalError,
    NegativeRadiusError,
    NonFiniteInputError,
    affine_evex_f32,
    affine_fesetround_f32,
    deeppoly_concretize_evex_f32,
    evex_add_probe_f32,
    evex_div_probe_f32,
    evex_mul_probe_f32,
    leaky_relu_ibp_evex_f32,
    quant_affine_evex_f32,
    relu_ibp_evex_f32,
)

# ---------------------------------------------------------------------------
# Exact Python Fraction Mirror (mirrors Lean 4 CertFlow.InhabitationAndRefinement)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FracInterval:
    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise InvertedIntervalError(f"Inverted Fraction interval: {self.lo} > {self.hi}")

    def contains(self, x: Fraction) -> bool:
        return self.lo <= x <= self.hi

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    @property
    def abs_max(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))


@dataclass(frozen=True)
class FracLinExpr:
    coeffs: tuple[Fraction, ...]
    bias: Fraction


def frac_from_pair(pair: list[int] | tuple[int, int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))


def frac_relu(x: Fraction) -> Fraction:
    return x if x > 0 else Fraction(0)


def frac_leaky_relu(beta: Fraction, x: Fraction) -> Fraction:
    return x if x >= 0 else beta * x


def frac_dot_affine(ws: list[Fraction], b: Fraction, xs: list[Fraction]) -> Fraction:
    acc = Fraction(0)
    for w, x in zip(ws, xs, strict=True):
        acc += w * x
    return acc + b


def frac_ibp_affine_row(ws: list[Fraction], b: Fraction, ivs: list[FracInterval]) -> FracInterval:
    lo = Fraction(0)
    hi = Fraction(0)
    for w, iv in zip(ws, ivs, strict=True):
        if w >= 0:
            lo += w * iv.lo
            hi += w * iv.hi
        else:
            lo += w * iv.hi
            hi += w * iv.lo
    return FracInterval(lo + b, hi + b)


def frac_ibp_linear(
    W: list[list[Fraction]], b: list[Fraction], ivs: list[FracInterval]
) -> list[FracInterval]:
    return [frac_ibp_affine_row(row, bias, ivs) for row, bias in zip(W, b, strict=True)]


def frac_ibp_quant_linear(
    W_hat: list[list[Fraction]],
    delta_q: list[list[Fraction]],
    b: list[Fraction],
    b_dq: list[Fraction],
    ivs: list[FracInterval],
) -> list[FracInterval]:
    out: list[FracInterval] = []
    for wh_row, dq_row, bh, bdq in zip(W_hat, delta_q, b, b_dq, strict=True):
        if bdq < 0:
            raise NegativeRadiusError(f"Negative bias radius: {bdq}")
        lo = Fraction(0)
        hi = Fraction(0)
        for wh, dq, iv in zip(wh_row, dq_row, ivs, strict=True):
            if dq < 0:
                raise NegativeRadiusError(f"Negative weight radius: {dq}")
            mx = iv.abs_max
            rad = dq * mx
            if wh >= 0:
                lo += wh * iv.lo - rad
                hi += wh * iv.hi + rad
            else:
                lo += wh * iv.hi - rad
                hi += wh * iv.lo + rad
        out.append(FracInterval(lo + bh - bdq, hi + bh + bdq))
    return out


def frac_conv1d_to_rows(
    kernel: list[Fraction], bias: Fraction, in_len: int
) -> tuple[list[list[Fraction]], list[Fraction]]:
    k = len(kernel)
    out_len = in_len - k + 1
    W: list[list[Fraction]] = []
    b: list[Fraction] = []
    for pos in range(out_len):
        row = [kernel[j - pos] if pos <= j < pos + k else Fraction(0) for j in range(in_len)]
        W.append(row)
        b.append(bias)
    return W, b


def _frac_identity_sym(n: int) -> list[tuple[FracLinExpr, FracLinExpr]]:
    sym: list[tuple[FracLinExpr, FracLinExpr]] = []
    for i in range(n):
        c = tuple(Fraction(1) if i == j else Fraction(0) for j in range(n))
        e = FracLinExpr(c, Fraction(0))
        sym.append((e, e))
    return sym


def _frac_concretize_sym(
    sym: list[tuple[FracLinExpr, FracLinExpr]], input_ivs: list[FracInterval]
) -> list[FracInterval]:
    out: list[FracInterval] = []
    for e_lo, e_hi in sym:
        lo_iv = frac_ibp_affine_row(list(e_lo.coeffs), e_lo.bias, input_ivs)
        hi_iv = frac_ibp_affine_row(list(e_hi.coeffs), e_hi.bias, input_ivs)
        out.append(FracInterval(lo_iv.lo, hi_iv.hi))
    return out


def _frac_sym_linear(
    W: list[list[Fraction]],
    b: list[Fraction],
    sym: list[tuple[FracLinExpr, FracLinExpr]],
    n_in: int,
) -> list[tuple[FracLinExpr, FracLinExpr]]:
    out: list[tuple[FracLinExpr, FracLinExpr]] = []
    for row, bias in zip(W, b, strict=True):
        lo_c = [Fraction(0)] * n_in
        hi_c = [Fraction(0)] * n_in
        lo_b = bias
        hi_b = bias
        for w, (e_lo, e_hi) in zip(row, sym, strict=True):
            if w >= 0:
                for k in range(n_in):
                    lo_c[k] += w * e_lo.coeffs[k]
                    hi_c[k] += w * e_hi.coeffs[k]
                lo_b += w * e_lo.bias
                hi_b += w * e_hi.bias
            else:
                for k in range(n_in):
                    lo_c[k] += w * e_hi.coeffs[k]
                    hi_c[k] += w * e_lo.coeffs[k]
                lo_b += w * e_hi.bias
                hi_b += w * e_lo.bias
        out.append((FracLinExpr(tuple(lo_c), lo_b), FracLinExpr(tuple(hi_c), hi_b)))
    return out


def _frac_sym_relu(
    sym: list[tuple[FracLinExpr, FracLinExpr]],
    input_ivs: list[FracInterval],
    n_in: int,
) -> list[tuple[FracLinExpr, FracLinExpr]]:
    conc = _frac_concretize_sym(sym, input_ivs)
    zero_e = FracLinExpr(tuple(Fraction(0) for _ in range(n_in)), Fraction(0))
    out: list[tuple[FracLinExpr, FracLinExpr]] = []
    for (e_lo, e_hi), iv in zip(sym, conc, strict=True):
        if iv.hi <= 0:
            out.append((zero_e, zero_e))
        elif iv.lo >= 0:
            out.append((e_lo, e_hi))
        else:
            slope = iv.hi / (iv.hi - iv.lo)
            intercept = slope * (-iv.lo)
            new_hi = FracLinExpr(
                tuple(slope * c for c in e_hi.coeffs), slope * e_hi.bias + intercept
            )
            new_lo = e_lo if iv.hi >= -iv.lo else zero_e
            out.append((new_lo, new_hi))
    return out


def _frac_sym_leaky_relu(
    beta: Fraction,
    sym: list[tuple[FracLinExpr, FracLinExpr]],
    input_ivs: list[FracInterval],
) -> list[tuple[FracLinExpr, FracLinExpr]]:
    if beta < 0 or beta > 1:
        raise CertFlowError(f"LeakyReLU beta must be in [0, 1], got {beta}")
    conc = _frac_concretize_sym(sym, input_ivs)
    out: list[tuple[FracLinExpr, FracLinExpr]] = []
    for (e_lo, e_hi), iv in zip(sym, conc, strict=True):
        if iv.hi <= 0:
            out.append(
                (
                    FracLinExpr(tuple(beta * c for c in e_lo.coeffs), beta * e_lo.bias),
                    FracLinExpr(tuple(beta * c for c in e_hi.coeffs), beta * e_hi.bias),
                )
            )
        elif iv.lo >= 0:
            out.append((e_lo, e_hi))
        else:
            slope = (iv.hi - beta * iv.lo) / (iv.hi - iv.lo)
            intercept = slope * (-iv.lo) + beta * iv.lo
            new_hi = FracLinExpr(
                tuple(slope * c for c in e_hi.coeffs), slope * e_hi.bias + intercept
            )
            alpha = Fraction(1) if iv.hi >= -iv.lo else beta
            new_lo = FracLinExpr(tuple(alpha * c for c in e_lo.coeffs), alpha * e_lo.bias)
            out.append((new_lo, new_hi))
    return out


def _frac_sym_add(
    a: list[tuple[FracLinExpr, FracLinExpr]], b: list[tuple[FracLinExpr, FracLinExpr]]
) -> list[tuple[FracLinExpr, FracLinExpr]]:
    return [
        (
            FracLinExpr(
                tuple(c1 + c2 for c1, c2 in zip(a_lo.coeffs, b_lo.coeffs, strict=True)),
                a_lo.bias + b_lo.bias,
            ),
            FracLinExpr(
                tuple(c1 + c2 for c1, c2 in zip(a_hi.coeffs, b_hi.coeffs, strict=True)),
                a_hi.bias + b_hi.bias,
            ),
        )
        for (a_lo, a_hi), (b_lo, b_hi) in zip(a, b, strict=True)
    ]


def _frac_sym_sub(
    a: list[tuple[FracLinExpr, FracLinExpr]], b: list[tuple[FracLinExpr, FracLinExpr]]
) -> list[tuple[FracLinExpr, FracLinExpr]]:
    return [
        (
            FracLinExpr(
                tuple(c1 - c2 for c1, c2 in zip(a_lo.coeffs, b_hi.coeffs, strict=True)),
                a_lo.bias - b_hi.bias,
            ),
            FracLinExpr(
                tuple(c1 - c2 for c1, c2 in zip(a_hi.coeffs, b_lo.coeffs, strict=True)),
                a_hi.bias - b_lo.bias,
            ),
        )
        for (a_lo, a_hi), (b_lo, b_hi) in zip(a, b, strict=True)
    ]


def eval_network_spec_fraction(
    net_spec: dict[str, Any],
) -> tuple[list[FracInterval], list[Fraction], list[FracInterval] | None]:
    """Run exact Fraction abstract bounds + true concrete output matching Lean 4 verbatim."""
    x_lo = [frac_from_pair(p) for p in net_spec["x_lo"]]
    x_hi = [frac_from_pair(p) for p in net_spec["x_hi"]]
    x_true = [frac_from_pair(p) for p in net_spec["x_true"]]
    ivs0 = [FracInterval(lo, hi) for lo, hi in zip(x_lo, x_hi, strict=True)]
    method = str(net_spec["method"])
    layers = net_spec["layers"]
    n_in = len(ivs0)

    # Concrete true evaluation
    cur_x = list(x_true)
    for layer in layers:
        ltype = layer["type"]
        if ltype == "linear":
            W = [[frac_from_pair(p) for p in row] for row in layer["W"]]
            b = [frac_from_pair(p) for p in layer["b"]]
            cur_x = [frac_dot_affine(row, bias, cur_x) for row, bias in zip(W, b, strict=True)]
        elif ltype == "quant_linear":
            W_t = [[frac_from_pair(p) for p in row] for row in layer["W_true"]]
            b = [frac_from_pair(p) for p in layer["b"]]
            cur_x = [frac_dot_affine(row, bias, cur_x) for row, bias in zip(W_t, b, strict=True)]
        elif ltype == "relu":
            cur_x = [frac_relu(v) for v in cur_x]
        elif ltype == "leaky_relu":
            beta = frac_from_pair(layer["beta"])
            cur_x = [frac_leaky_relu(beta, v) for v in cur_x]
        elif ltype == "conv1d":
            kernel = [frac_from_pair(p) for p in layer["kernel"]]
            bias = frac_from_pair(layer["bias"])
            W, b = frac_conv1d_to_rows(kernel, bias, len(cur_x))
            cur_x = [frac_dot_affine(row, bi, cur_x) for row, bi in zip(W, b, strict=True)]
        elif ltype == "skip_sub_identity":
            cur_x = [v - v for v in cur_x]
        elif ltype == "residual_mlp":
            W1 = [[frac_from_pair(p) for p in row] for row in layer["W1"]]
            b1 = [frac_from_pair(p) for p in layer["b1"]]
            W2 = [[frac_from_pair(p) for p in row] for row in layer["W2"]]
            b2 = [frac_from_pair(p) for p in layer["b2"]]
            h1 = [frac_relu(frac_dot_affine(r, bi, cur_x)) for r, bi in zip(W1, b1, strict=True)]
            h2 = [frac_dot_affine(r, bi, h1) for r, bi in zip(W2, b2, strict=True)]
            cur_x = [a + c for a, c in zip(cur_x, h2, strict=True)]
        else:
            raise CertFlowError(f"Unsupported layer type: {ltype}")

    hidden_ivs: list[FracInterval] | None = None
    if method in ("IBP", "QuantIBP"):
        cur_iv = list(ivs0)
        for layer in layers:
            ltype = layer["type"]
            if ltype == "linear":
                W = [[frac_from_pair(p) for p in row] for row in layer["W"]]
                b = [frac_from_pair(p) for p in layer["b"]]
                cur_iv = frac_ibp_linear(W, b, cur_iv)
            elif ltype == "quant_linear":
                W_hat = [[frac_from_pair(p) for p in row] for row in layer["W_hat"]]
                dq = [[frac_from_pair(p) for p in row] for row in layer["delta_q"]]
                b = [frac_from_pair(p) for p in layer["b"]]
                b_dq = [frac_from_pair(p) for p in layer["b_dq"]]
                cur_iv = frac_ibp_quant_linear(W_hat, dq, b, b_dq, cur_iv)
            elif ltype == "relu":
                cur_iv = [FracInterval(frac_relu(iv.lo), frac_relu(iv.hi)) for iv in cur_iv]
                if "hidden_lean_bounds" in net_spec:
                    hidden_ivs = list(cur_iv)
            elif ltype == "leaky_relu":
                beta = frac_from_pair(layer["beta"])
                cur_iv = [
                    FracInterval(frac_leaky_relu(beta, iv.lo), frac_leaky_relu(beta, iv.hi))
                    for iv in cur_iv
                ]
            elif ltype == "conv1d":
                kernel = [frac_from_pair(p) for p in layer["kernel"]]
                bias = frac_from_pair(layer["bias"])
                W, b = frac_conv1d_to_rows(kernel, bias, len(cur_iv))
                cur_iv = frac_ibp_linear(W, b, cur_iv)
            elif ltype == "skip_sub_identity":
                cur_iv = [FracInterval(iv.lo - iv.hi, iv.hi - iv.lo) for iv in cur_iv]
            elif ltype == "residual_mlp":
                W1 = [[frac_from_pair(p) for p in row] for row in layer["W1"]]
                b1 = [frac_from_pair(p) for p in layer["b1"]]
                W2 = [[frac_from_pair(p) for p in row] for row in layer["W2"]]
                b2 = [frac_from_pair(p) for p in layer["b2"]]
                h1 = frac_ibp_linear(W1, b1, cur_iv)
                h1r = [FracInterval(frac_relu(iv.lo), frac_relu(iv.hi)) for iv in h1]
                h2 = frac_ibp_linear(W2, b2, h1r)
                cur_iv = [
                    FracInterval(a.lo + c.lo, a.hi + c.hi) for a, c in zip(cur_iv, h2, strict=True)
                ]
        return cur_iv, cur_x, hidden_ivs

    if method in ("DeepPoly", "CROWN", "RelLens"):
        sym = _frac_identity_sym(n_in)
        for layer in layers:
            ltype = layer["type"]
            if ltype == "linear":
                W = [[frac_from_pair(p) for p in row] for row in layer["W"]]
                b = [frac_from_pair(p) for p in layer["b"]]
                sym = _frac_sym_linear(W, b, sym, n_in)
            elif ltype == "conv1d":
                kernel = [frac_from_pair(p) for p in layer["kernel"]]
                bias = frac_from_pair(layer["bias"])
                W, b = frac_conv1d_to_rows(kernel, bias, len(sym))
                sym = _frac_sym_linear(W, b, sym, n_in)
            elif ltype == "relu":
                sym = _frac_sym_relu(sym, ivs0, n_in)
            elif ltype == "leaky_relu":
                beta = frac_from_pair(layer["beta"])
                sym = _frac_sym_leaky_relu(beta, sym, ivs0)
            elif ltype == "skip_sub_identity":
                sym = _frac_sym_sub(sym, sym)
            elif ltype == "residual_mlp":
                W1 = [[frac_from_pair(p) for p in row] for row in layer["W1"]]
                b1 = [frac_from_pair(p) for p in layer["b1"]]
                W2 = [[frac_from_pair(p) for p in row] for row in layer["W2"]]
                b2 = [frac_from_pair(p) for p in layer["b2"]]
                h1 = _frac_sym_linear(W1, b1, sym, n_in)
                h2 = _frac_sym_relu(h1, ivs0, n_in)
                h3 = _frac_sym_linear(W2, b2, h2, n_in)
                sym = _frac_sym_add(sym, h3)
            else:
                raise CertFlowError(f"Unsupported layer type for {method}: {ltype}")
        return _frac_concretize_sym(sym, ivs0), cur_x, None

    raise CertFlowError(f"Unsupported method: {method}")


# ---------------------------------------------------------------------------
# Hardware AVX-512F EVEX Outward-Rounded Propagator (Zero Inward Rounding!)
# ---------------------------------------------------------------------------


def _pair_to_f32_outward(pair: list[int] | tuple[int, int]) -> tuple[float, float]:
    """Convert exact rational num/den into strict outward-enclosing float32 pair (lo32, hi32)."""
    f = frac_from_pair(pair)
    v32 = np.float32(float(f))
    f32_exact = Fraction(float(v32))
    lo32 = float(v32) if f32_exact <= f else float(np.nextafter(v32, np.float32(-np.inf)))
    hi32 = float(v32) if f32_exact >= f else float(np.nextafter(v32, np.float32(np.inf)))
    return lo32, hi32


def _pair_to_f32_exact(pair: list[int] | tuple[int, int]) -> float:
    lo32, hi32 = _pair_to_f32_outward(pair)
    if lo32 != hi32:
        raise CertFlowError(f"Expected exact float32 dyadic parameter, got {pair}")
    return lo32


def _evex_rd_add(a: float, b: float) -> float:
    rd, _, _ = evex_add_probe_f32(a, b)
    return rd


def _evex_ru_add(a: float, b: float) -> float:
    _, ru, _ = evex_add_probe_f32(a, b)
    return ru


def _evex_rd_mul(a: float, b: float) -> float:
    rd, _, _ = evex_mul_probe_f32(a, b)
    return rd


def _evex_ru_mul(a: float, b: float) -> float:
    _, ru, _ = evex_mul_probe_f32(a, b)
    return ru


def _evex_sym_linear(
    W: NDArray[np.float32],
    b: NDArray[np.float32],
    A_lo: NDArray[np.float32],
    b_lo: NDArray[np.float32],
    A_hi: NDArray[np.float32],
    b_hi: NDArray[np.float32],
    x_abs_max: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Sound outward-rounded symbolic linear composition in FP32 via AVX-512F EVEX.

    Tracks interval coefficient enclosures [c_rd, c_ru] during matrix multiplication
    and folds any non-zero FP32 coefficient rounding width conservatively into b_lo/b_hi
    via EVEX {rd-sae}/{ru-sae} so the symbolic linear bounds remain 100% sound!
    """
    out_dim, mid_dim = W.shape
    in_dim = A_lo.shape[1]
    new_A_lo = np.zeros((out_dim, in_dim), dtype=np.float32)
    new_A_hi = np.zeros((out_dim, in_dim), dtype=np.float32)
    new_b_lo = np.zeros(out_dim, dtype=np.float32)
    new_b_hi = np.zeros(out_dim, dtype=np.float32)

    for r in range(out_dim):
        # Accumulate bias conservatively
        bl = float(b[r])
        bh = float(b[r])
        for m in range(mid_dim):
            w = float(W[r, m])
            if w == 0.0:
                continue
            if w > 0.0:
                bl = _evex_rd_add(bl, _evex_rd_mul(w, float(b_lo[m])))
                bh = _evex_ru_add(bh, _evex_ru_mul(w, float(b_hi[m])))
            else:
                bl = _evex_rd_add(bl, _evex_rd_mul(w, float(b_hi[m])))
                bh = _evex_ru_add(bh, _evex_ru_mul(w, float(b_lo[m])))

        # Accumulate each input column coefficient with exact RD/RU interval tracking
        for k in range(in_dim):
            cl_rd = 0.0
            cl_ru = 0.0
            ch_rd = 0.0
            ch_ru = 0.0
            for m in range(mid_dim):
                w = float(W[r, m])
                if w == 0.0:
                    continue
                if w > 0.0:
                    al_mk = float(A_lo[m, k])
                    ah_mk = float(A_hi[m, k])
                else:
                    al_mk = float(A_hi[m, k])
                    ah_mk = float(A_lo[m, k])
                p_l_rd, p_l_ru, _ = evex_mul_probe_f32(w, al_mk)
                cl_rd = _evex_rd_add(cl_rd, p_l_rd)
                cl_ru = _evex_ru_add(cl_ru, p_l_ru)

                p_h_rd, p_h_ru, _ = evex_mul_probe_f32(w, ah_mk)
                ch_rd = _evex_rd_add(ch_rd, p_h_rd)
                ch_ru = _evex_ru_add(ch_ru, p_h_ru)

            # Use cl_rd as coefficient and absorb (cl_ru - cl_rd) * M_x into b_lo (RD)
            new_A_lo[r, k] = np.float32(cl_rd)
            if cl_ru > cl_rd:
                err_l = _evex_ru_add(cl_ru, -cl_rd)
                slack_l = _evex_ru_mul(err_l, float(x_abs_max[k]))
                bl = _evex_rd_add(bl, -slack_l)

            # Use ch_ru as coefficient and absorb (ch_ru - ch_rd) * M_x into b_hi (RU)
            new_A_hi[r, k] = np.float32(ch_ru)
            if ch_ru > ch_rd:
                err_h = _evex_ru_add(ch_ru, -ch_rd)
                slack_h = _evex_ru_mul(err_h, float(x_abs_max[k]))
                bh = _evex_ru_add(bh, slack_h)

        new_b_lo[r] = np.float32(bl)
        new_b_hi[r] = np.float32(bh)

    return new_A_lo, new_b_lo, new_A_hi, new_b_hi


def _evex_sym_relu(
    A_lo: NDArray[np.float32],
    b_lo: NDArray[np.float32],
    A_hi: NDArray[np.float32],
    b_hi: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
    x_abs_max: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Sound outward-rounded DeepPoly ReLU relaxation using AVX-512F EVEX {rd-sae}/{ru-sae}.

    Applies Lean Theorem `cf2_deeppoly_relu_triangle_sound`:
      s_hi = RU(u / RD(u - l)) >= u / (u - l)
      c_hi = RU(s_hi * (-l))   >= -s_hi * l
    and folds any FP32 scaling error of `s_hi * A_hi` conservatively into `b_hi`.
    """
    conc_lo, conc_hi = deeppoly_concretize_evex_f32(A_lo, b_lo, A_hi, b_hi, x_lo, x_hi)
    n_neurons, in_dim = A_lo.shape
    out_A_lo = np.zeros_like(A_lo)
    out_b_lo = np.zeros_like(b_lo)
    out_A_hi = np.zeros_like(A_hi)
    out_b_hi = np.zeros_like(b_hi)

    for i in range(n_neurons):
        lo_i = float(conc_lo[i])
        hi_i = float(conc_hi[i])
        if hi_i <= 0.0:
            continue
        if lo_i >= 0.0:
            out_A_lo[i] = A_lo[i]
            out_b_lo[i] = b_lo[i]
            out_A_hi[i] = A_hi[i]
            out_b_hi[i] = b_hi[i]
            continue

        # Crossing ReLU: lo_i < 0 < hi_i
        # Denominator rounded DOWN so s_hi = RU(hi_i / denom_rd) >= exact u / (u - l)
        denom_rd = _evex_rd_add(hi_i, -lo_i)
        _, s_hi = evex_div_probe_f32(hi_i, denom_rd)
        c_hi = _evex_ru_mul(s_hi, -lo_i)

        # Upper line: s_hi * (A_hi[i] · x + b_hi[i]) + c_hi
        bh = _evex_ru_add(_evex_ru_mul(s_hi, float(b_hi[i])), c_hi)
        for k in range(in_dim):
            c_rd, c_ru, _ = evex_mul_probe_f32(s_hi, float(A_hi[i, k]))
            out_A_hi[i, k] = np.float32(c_ru)
            if c_ru > c_rd:
                err = _evex_ru_add(c_ru, -c_rd)
                bh = _evex_ru_add(bh, _evex_ru_mul(err, float(x_abs_max[k])))
        out_b_hi[i] = np.float32(bh)

        # Lower line: alpha = 1 if hi_i >= -lo_i else 0 (exact dyadic!)
        if hi_i >= -lo_i:
            out_A_lo[i] = A_lo[i]
            out_b_lo[i] = b_lo[i]

    return out_A_lo, out_b_lo, out_A_hi, out_b_hi


def _evex_sym_leaky_relu(
    beta: float,
    A_lo: NDArray[np.float32],
    b_lo: NDArray[np.float32],
    A_hi: NDArray[np.float32],
    b_hi: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
    x_abs_max: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Sound outward-rounded DeepPoly LeakyReLU relaxation using AVX-512F EVEX."""
    if not np.isfinite(beta) or beta < 0.0 or beta > 1.0:
        raise CertFlowError(f"LeakyReLU beta must be finite in [0, 1], got {beta}")
    conc_lo, conc_hi = deeppoly_concretize_evex_f32(A_lo, b_lo, A_hi, b_hi, x_lo, x_hi)
    n_neurons, in_dim = A_lo.shape
    out_A_lo = np.zeros_like(A_lo)
    out_b_lo = np.zeros_like(b_lo)
    out_A_hi = np.zeros_like(A_hi)
    out_b_hi = np.zeros_like(b_hi)

    for i in range(n_neurons):
        lo_i = float(conc_lo[i])
        hi_i = float(conc_hi[i])
        if lo_i >= 0.0:
            out_A_lo[i] = A_lo[i]
            out_b_lo[i] = b_lo[i]
            out_A_hi[i] = A_hi[i]
            out_b_hi[i] = b_hi[i]
            continue
        if hi_i <= 0.0:
            bl = _evex_rd_mul(beta, float(b_lo[i]))
            bh = _evex_ru_mul(beta, float(b_hi[i]))
            for k in range(in_dim):
                l_rd, l_ru, _ = evex_mul_probe_f32(beta, float(A_lo[i, k]))
                out_A_lo[i, k] = np.float32(l_rd)
                if l_ru > l_rd:
                    bl = _evex_rd_add(
                        bl, -_evex_ru_mul(_evex_ru_add(l_ru, -l_rd), float(x_abs_max[k]))
                    )
                h_rd, h_ru, _ = evex_mul_probe_f32(beta, float(A_hi[i, k]))
                out_A_hi[i, k] = np.float32(h_ru)
                if h_ru > h_rd:
                    bh = _evex_ru_add(
                        bh, _evex_ru_mul(_evex_ru_add(h_ru, -h_rd), float(x_abs_max[k]))
                    )
            out_b_lo[i] = np.float32(bl)
            out_b_hi[i] = np.float32(bh)
            continue

        # Crossing LeakyReLU: lo_i < 0 < hi_i
        # Upper chord: s_exact = (u - beta*l) / (u - l), intercept = (s - beta) * (-l)
        # Choose s_hi >= s_exact and c_hi >= s_hi*(-l) + beta*l (both verified at x=l and x=u!)
        neg_beta_l_ru = _evex_ru_mul(beta, -lo_i)
        num_ru = _evex_ru_add(hi_i, neg_beta_l_ru)
        denom_rd = _evex_rd_add(hi_i, -lo_i)
        _, s_hi = evex_div_probe_f32(num_ru, denom_rd)
        c_hi = _evex_ru_add(_evex_ru_mul(s_hi, -lo_i), _evex_ru_mul(beta, lo_i))

        bh = _evex_ru_add(_evex_ru_mul(s_hi, float(b_hi[i])), c_hi)
        for k in range(in_dim):
            h_rd, h_ru, _ = evex_mul_probe_f32(s_hi, float(A_hi[i, k]))
            out_A_hi[i, k] = np.float32(h_ru)
            if h_ru > h_rd:
                bh = _evex_ru_add(bh, _evex_ru_mul(_evex_ru_add(h_ru, -h_rd), float(x_abs_max[k])))
        out_b_hi[i] = np.float32(bh)

        alpha = 1.0 if hi_i >= -lo_i else beta
        bl = _evex_rd_mul(alpha, float(b_lo[i]))
        for k in range(in_dim):
            l_rd, l_ru, _ = evex_mul_probe_f32(alpha, float(A_lo[i, k]))
            out_A_lo[i, k] = np.float32(l_rd)
            if l_ru > l_rd:
                bl = _evex_rd_add(bl, -_evex_ru_mul(_evex_ru_add(l_ru, -l_rd), float(x_abs_max[k])))
        out_b_lo[i] = np.float32(bl)

    return out_A_lo, out_b_lo, out_A_hi, out_b_hi


def _evex_sym_add(
    A1_lo: NDArray[np.float32],
    b1_lo: NDArray[np.float32],
    A1_hi: NDArray[np.float32],
    b1_hi: NDArray[np.float32],
    A2_lo: NDArray[np.float32],
    b2_lo: NDArray[np.float32],
    A2_hi: NDArray[np.float32],
    b2_hi: NDArray[np.float32],
    x_abs_max: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    out_dim, in_dim = A1_lo.shape
    out_A_lo = np.empty_like(A1_lo)
    out_A_hi = np.empty_like(A1_hi)
    out_b_lo = np.empty_like(b1_lo)
    out_b_hi = np.empty_like(b1_hi)
    for r in range(out_dim):
        bl = _evex_rd_add(float(b1_lo[r]), float(b2_lo[r]))
        bh = _evex_ru_add(float(b1_hi[r]), float(b2_hi[r]))
        for k in range(in_dim):
            l_rd, l_ru, _ = evex_add_probe_f32(float(A1_lo[r, k]), float(A2_lo[r, k]))
            out_A_lo[r, k] = np.float32(l_rd)
            if l_ru > l_rd:
                bl = _evex_rd_add(bl, -_evex_ru_mul(_evex_ru_add(l_ru, -l_rd), float(x_abs_max[k])))
            h_rd, h_ru, _ = evex_add_probe_f32(float(A1_hi[r, k]), float(A2_hi[r, k]))
            out_A_hi[r, k] = np.float32(h_ru)
            if h_ru > h_rd:
                bh = _evex_ru_add(bh, _evex_ru_mul(_evex_ru_add(h_ru, -h_rd), float(x_abs_max[k])))
        out_b_lo[r] = np.float32(bl)
        out_b_hi[r] = np.float32(bh)
    return out_A_lo, out_b_lo, out_A_hi, out_b_hi


def _evex_sym_sub(
    A1_lo: NDArray[np.float32],
    b1_lo: NDArray[np.float32],
    A1_hi: NDArray[np.float32],
    b1_hi: NDArray[np.float32],
    A2_lo: NDArray[np.float32],
    b2_lo: NDArray[np.float32],
    A2_hi: NDArray[np.float32],
    b2_hi: NDArray[np.float32],
    x_abs_max: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    return _evex_sym_add(
        A1_lo,
        b1_lo,
        A1_hi,
        b1_hi,
        -A2_hi,
        -b2_hi,
        -A2_lo,
        -b2_lo,
        x_abs_max,
    )


def _conv1d_to_f32_rows(
    kernel: NDArray[np.float32], bias: float, in_len: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    k = kernel.shape[0]
    out_len = in_len - k + 1
    W = np.zeros((out_len, in_dim := in_len), dtype=np.float32)
    b = np.full(out_len, np.float32(bias), dtype=np.float32)
    for pos in range(out_len):
        W[pos, pos : pos + k] = kernel
    _ = in_dim
    return W, b


def eval_network_spec_avx512(
    net_spec: dict[str, Any],
    backend: str = "avx512",
) -> tuple[
    NDArray[np.float32], NDArray[np.float32], tuple[NDArray[np.float32], NDArray[np.float32]] | None
]:
    """Run hardware AVX-512F EVEX outward-rounded certification on a golden network spec."""
    x_lo = np.array([_pair_to_f32_outward(p)[0] for p in net_spec["x_lo"]], dtype=np.float32)
    x_hi = np.array([_pair_to_f32_outward(p)[1] for p in net_spec["x_hi"]], dtype=np.float32)
    if not (np.all(np.isfinite(x_lo)) and np.all(np.isfinite(x_hi))):
        raise NonFiniteInputError("Non-finite input box")
    if np.any(x_lo > x_hi):
        raise InvertedIntervalError("Inverted input box")

    method = str(net_spec["method"])
    layers = net_spec["layers"]
    n_in = x_lo.shape[0]

    if method in ("IBP", "QuantIBP"):
        cur_lo, cur_hi = x_lo.copy(), x_hi.copy()
        hidden_bounds: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        for layer in layers:
            ltype = layer["type"]
            if ltype == "linear":
                W = np.array(
                    [[_pair_to_f32_exact(p) for p in row] for row in layer["W"]],
                    dtype=np.float32,
                )
                b = np.array([_pair_to_f32_exact(p) for p in layer["b"]], dtype=np.float32)
                if backend == "avx512":
                    cur_lo, cur_hi = affine_evex_f32(W, b, cur_lo, cur_hi)
                elif backend == "fesetround":
                    cur_lo, cur_hi = affine_fesetround_f32(W, b, cur_lo, cur_hi)
                else:
                    raise CertFlowError(f"Unknown backend: {backend}")
            elif ltype == "quant_linear":
                W_hat = np.array(
                    [[_pair_to_f32_exact(p) for p in row] for row in layer["W_hat"]],
                    dtype=np.float32,
                )
                dq = np.array(
                    [[_pair_to_f32_outward(p)[1] for p in row] for row in layer["delta_q"]],
                    dtype=np.float32,
                )
                b = np.array([_pair_to_f32_exact(p) for p in layer["b"]], dtype=np.float32)
                b_dq = np.array(
                    [_pair_to_f32_outward(p)[1] for p in layer["b_dq"]], dtype=np.float32
                )
                cur_lo, cur_hi = quant_affine_evex_f32(W_hat, dq, b, b_dq, cur_lo, cur_hi)
            elif ltype == "relu":
                cur_lo, cur_hi = relu_ibp_evex_f32(cur_lo, cur_hi)
                if "hidden_lean_bounds" in net_spec:
                    hidden_bounds = (cur_lo.copy(), cur_hi.copy())
            elif ltype == "leaky_relu":
                beta = _pair_to_f32_exact(layer["beta"])
                cur_lo, cur_hi = leaky_relu_ibp_evex_f32(cur_lo, cur_hi, beta)
            elif ltype == "conv1d":
                kernel = np.array(
                    [_pair_to_f32_exact(p) for p in layer["kernel"]], dtype=np.float32
                )
                bias = _pair_to_f32_exact(layer["bias"])
                W, b = _conv1d_to_f32_rows(kernel, bias, cur_lo.shape[0])
                cur_lo, cur_hi = affine_evex_f32(W, b, cur_lo, cur_hi)
            else:
                raise CertFlowError(f"Unsupported IBP layer: {ltype}")
        return cur_lo, cur_hi, hidden_bounds

    if method in ("DeepPoly", "CROWN", "RelLens"):
        A_lo = np.eye(n_in, dtype=np.float32)
        b_lo = np.zeros(n_in, dtype=np.float32)
        A_hi = np.eye(n_in, dtype=np.float32)
        b_hi = np.zeros(n_in, dtype=np.float32)
        x_abs_max = np.maximum(np.abs(x_lo), np.abs(x_hi)).astype(np.float32)

        for layer in layers:
            ltype = layer["type"]
            if ltype == "linear":
                W = np.array(
                    [[_pair_to_f32_exact(p) for p in row] for row in layer["W"]],
                    dtype=np.float32,
                )
                b = np.array([_pair_to_f32_exact(p) for p in layer["b"]], dtype=np.float32)
                A_lo, b_lo, A_hi, b_hi = _evex_sym_linear(W, b, A_lo, b_lo, A_hi, b_hi, x_abs_max)
            elif ltype == "conv1d":
                kernel = np.array(
                    [_pair_to_f32_exact(p) for p in layer["kernel"]], dtype=np.float32
                )
                bias = _pair_to_f32_exact(layer["bias"])
                W, b = _conv1d_to_f32_rows(kernel, bias, A_lo.shape[0])
                A_lo, b_lo, A_hi, b_hi = _evex_sym_linear(W, b, A_lo, b_lo, A_hi, b_hi, x_abs_max)
            elif ltype == "relu":
                A_lo, b_lo, A_hi, b_hi = _evex_sym_relu(
                    A_lo, b_lo, A_hi, b_hi, x_lo, x_hi, x_abs_max
                )
            elif ltype == "leaky_relu":
                beta = _pair_to_f32_exact(layer["beta"])
                A_lo, b_lo, A_hi, b_hi = _evex_sym_leaky_relu(
                    beta, A_lo, b_lo, A_hi, b_hi, x_lo, x_hi, x_abs_max
                )
            elif ltype == "skip_sub_identity":
                A_lo, b_lo, A_hi, b_hi = _evex_sym_sub(
                    A_lo, b_lo, A_hi, b_hi, A_lo, b_lo, A_hi, b_hi, x_abs_max
                )
            elif ltype == "residual_mlp":
                W1 = np.array(
                    [[_pair_to_f32_exact(p) for p in row] for row in layer["W1"]],
                    dtype=np.float32,
                )
                b1 = np.array([_pair_to_f32_exact(p) for p in layer["b1"]], dtype=np.float32)
                W2 = np.array(
                    [[_pair_to_f32_exact(p) for p in row] for row in layer["W2"]],
                    dtype=np.float32,
                )
                b2 = np.array([_pair_to_f32_exact(p) for p in layer["b2"]], dtype=np.float32)
                h1_Al, h1_bl, h1_Ah, h1_bh = _evex_sym_linear(
                    W1, b1, A_lo, b_lo, A_hi, b_hi, x_abs_max
                )
                h2_Al, h2_bl, h2_Ah, h2_bh = _evex_sym_relu(
                    h1_Al, h1_bl, h1_Ah, h1_bh, x_lo, x_hi, x_abs_max
                )
                h3_Al, h3_bl, h3_Ah, h3_bh = _evex_sym_linear(
                    W2, b2, h2_Al, h2_bl, h2_Ah, h2_bh, x_abs_max
                )
                A_lo, b_lo, A_hi, b_hi = _evex_sym_add(
                    A_lo, b_lo, A_hi, b_hi, h3_Al, h3_bl, h3_Ah, h3_bh, x_abs_max
                )
            else:
                raise CertFlowError(f"Unsupported symbolic layer: {ltype}")

        out_lo, out_hi = deeppoly_concretize_evex_f32(A_lo, b_lo, A_hi, b_hi, x_lo, x_hi)
        return out_lo, out_hi, None

    raise CertFlowError(f"Unsupported method: {method}")
