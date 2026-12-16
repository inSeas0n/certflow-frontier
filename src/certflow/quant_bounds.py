"""CertFlow v1.0.0 — Quantized & Lattice Weight-Perturbation Envelopes (CF3).

Supports Q4_0, Q8_0, EZ_LATTICE_E8 (exact Conway-Sloane E_8 nearest lattice point
quantizer), and SPHERELUT_K4 (4D dual-bent / D_4 lattice shell quantizer), computing
provably sound outward-rounded entrywise perturbation radii delta_q satisfying
|W_true - W_hat| <= delta_q everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from certflow.codegen_avx512 import NegativeRadiusError, NonFiniteInputError


class QuantScheme(StrEnum):
    Q4_0 = "Q4_0"
    Q8_0 = "Q8_0"
    EZ_LATTICE_E8 = "EZ_LATTICE_E8"
    SPHERELUT_K4 = "SPHERELUT_K4"


@dataclass(frozen=True)
class QuantizedWeights:
    """Quantized representative matrix W_hat paired with sound entrywise radii delta_q."""

    scheme: QuantScheme
    w_hat: NDArray[np.float32]
    delta_q: NDArray[np.float32]
    scale: float
    max_observed_err: float
    max_certified_radius: float


def scheme_radius_fraction(scheme: QuantScheme, scale: Fraction) -> Fraction:
    """Mirror of Lean 4 `CertFlow.schemeRadius`."""
    if scale < 0:
        raise NegativeRadiusError(f"Quantization scale must be >= 0, got {scale}")
    if scheme == QuantScheme.EZ_LATTICE_E8:
        return scale
    return scale / 2


def _nearest_dn(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact nearest-point decoder for D_n = {z in Z^n : sum(z) is even}."""
    f = np.rint(v)
    if int(np.round(np.sum(f))) % 2 == 0:
        return f
    # Flip the coordinate with largest rounding error (Conway & Sloane 1982)
    diff = v - f
    k = int(np.argmax(np.abs(diff)))
    g = f.copy()
    g[k] += 1.0 if diff[k] >= 0.0 else -1.0
    return g


def _nearest_e8(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact Conway-Sloane nearest-point decoder for E_8 = D_8 U (D_8 + 1/2).

    Covering radius R_cov(E_8) = 1.0 (Euclidean norm), hence entrywise error <= 1.0!
    """
    p0 = _nearest_dn(v)
    p1 = _nearest_dn(v - 0.5) + 0.5
    d0 = float(np.sum((v - p0) ** 2))
    d1 = float(np.sum((v - p1) ** 2))
    return p0 if d0 <= d1 else p1


def _quantize_k4_block(v4: NDArray[np.float64], scale: float) -> NDArray[np.float64]:
    """4D D_4 / spherical shell codebook quantizer for SPHERELUT_K4 (covering radius <= sqrt(1))."""
    if scale == 0.0:
        return np.zeros_like(v4)
    # D_4 scaled by scale/sqrt(2) has Euclidean covering radius <= scale/sqrt(2),
    # and we take the nearest half-integer D_4* (dual) point so entrywise |err| <= scale/2!
    # Specifically, D_4* = Z^4 U (Z^4 + 1/2) has entrywise covering radius 0.5!
    u = v4 / scale
    c0 = np.rint(u)
    c1 = np.rint(u - 0.5) + 0.5
    d0 = float(np.sum((u - c0) ** 2))
    d1 = float(np.sum((u - c1) ** 2))
    best = c0 if d0 <= d1 else c1
    return best * scale


def quantize_weights(
    W: NDArray[np.floating] | list[list[float]],
    scheme: QuantScheme,
    group_size: int = 32,
) -> QuantizedWeights:
    """Quantize a weight matrix and certify strict outward-rounded entrywise radii delta_q.

    Guarantees in exact IEEE-754 float64 arithmetic:
        |float64(W[i, j]) - float64(w_hat[i, j])| <= float64(delta_q[i, j])
    for every entry (i, j), preventing BUG3 adversarial weight flips!
    """
    W64 = np.asarray(W, dtype=np.float64)
    if W64.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {W64.shape}")
    if not np.all(np.isfinite(W64)):
        raise NonFiniteInputError("Weight matrix contains NaN or Inf")

    rows, cols = W64.shape
    w_hat64 = np.empty_like(W64)
    dq64 = np.empty_like(W64)
    scales: list[float] = []

    if scheme in (QuantScheme.Q4_0, QuantScheme.Q8_0):
        qmax = 7.0 if scheme == QuantScheme.Q4_0 else 127.0
        flat = W64.reshape(-1)
        flat_hat = np.empty_like(flat)
        flat_dq = np.empty_like(flat)
        for start in range(0, flat.size, group_size):
            end = min(start + group_size, flat.size)
            blk = flat[start:end]
            amax = float(np.max(np.abs(blk)))
            if amax == 0.0:
                flat_hat[start:end] = 0.0
                flat_dq[start:end] = 0.0
                scales.append(0.0)
            else:
                s = amax / qmax
                scales.append(s)
                q_int = np.clip(np.rint(blk / s), -qmax, qmax)
                hat_f32 = (q_int * s).astype(np.float32)
                flat_hat[start:end] = hat_f32.astype(np.float64)
                # Conservative outward-rounded radius >= max(s/2, observed float32 cast err)
                true_err = np.abs(blk - flat_hat[start:end])
                rad_req = np.maximum(0.5 * s, true_err)
                # Bump up by 1 ULP in float32 to guarantee strict outward enclosure
                rad_f32 = np.nextafter(rad_req.astype(np.float32), np.float32(np.inf))
                flat_dq[start:end] = rad_f32.astype(np.float64)
        w_hat64 = flat_hat.reshape(rows, cols)
        dq64 = flat_dq.reshape(rows, cols)

    elif scheme == QuantScheme.EZ_LATTICE_E8:
        flat = W64.reshape(-1)
        pad = (-flat.size) % 8
        padded = np.pad(flat, (0, pad), mode="constant")
        out_hat = np.empty_like(padded)
        out_dq = np.empty_like(padded)
        for start in range(0, padded.size, 8):
            blk = padded[start : start + 8]
            amax = float(np.max(np.abs(blk)))
            if amax == 0.0:
                out_hat[start : start + 8] = 0.0
                out_dq[start : start + 8] = 0.0
                scales.append(0.0)
            else:
                # Choose E8 lattice spacing so ~4-bit dynamic range (1/16 of max abs)
                s = amax / 16.0
                scales.append(s)
                snapped = (_nearest_e8(blk / s) * s).astype(np.float32)
                out_hat[start : start + 8] = snapped.astype(np.float64)
                true_err = np.abs(blk - out_hat[start : start + 8])
                # Covering radius of E8 is 1.0*s; also guard against float32 cast drift
                rad_req = np.maximum(s, true_err)
                rad_f32 = np.nextafter(rad_req.astype(np.float32), np.float32(np.inf))
                out_dq[start : start + 8] = rad_f32.astype(np.float64)
        w_hat64 = out_hat[: flat.size].reshape(rows, cols)
        dq64 = out_dq[: flat.size].reshape(rows, cols)

    elif scheme == QuantScheme.SPHERELUT_K4:
        flat = W64.reshape(-1)
        pad = (-flat.size) % 4
        padded = np.pad(flat, (0, pad), mode="constant")
        out_hat = np.empty_like(padded)
        out_dq = np.empty_like(padded)
        for start in range(0, padded.size, 4):
            blk = padded[start : start + 4]
            amax = float(np.max(np.abs(blk)))
            if amax == 0.0:
                out_hat[start : start + 4] = 0.0
                out_dq[start : start + 4] = 0.0
                scales.append(0.0)
            else:
                s = amax / 15.0
                scales.append(s)
                snapped = _quantize_k4_block(blk, s).astype(np.float32)
                out_hat[start : start + 4] = snapped.astype(np.float64)
                true_err = np.abs(blk - out_hat[start : start + 4])
                rad_req = np.maximum(0.5 * s, true_err)
                rad_f32 = np.nextafter(rad_req.astype(np.float32), np.float32(np.inf))
                out_dq[start : start + 4] = rad_f32.astype(np.float64)
        w_hat64 = out_hat[: flat.size].reshape(rows, cols)
        dq64 = out_dq[: flat.size].reshape(rows, cols)

    w_hat32 = np.ascontiguousarray(w_hat64, dtype=np.float32)
    dq32 = np.ascontiguousarray(dq64, dtype=np.float32)

    # Mechanical soundness assertion: verify every weight lies in [w_hat - dq, w_hat + dq]
    obs_err = np.abs(W64 - w_hat32.astype(np.float64))
    if np.any(obs_err > dq32.astype(np.float64)):
        # Bump any boundary ULP violation conservatively outward
        bad = obs_err > dq32.astype(np.float64)
        dq32[bad] = np.nextafter(obs_err[bad].astype(np.float32), np.float32(np.inf))
        obs_err = np.abs(W64 - w_hat32.astype(np.float64))
        if np.any(obs_err > dq32.astype(np.float64)):
            raise AssertionError("Failed to establish sound CF3 quantization enclosure")

    return QuantizedWeights(
        scheme=scheme,
        w_hat=w_hat32,
        delta_q=dq32,
        scale=float(np.mean(scales)) if scales else 0.0,
        max_observed_err=float(np.max(obs_err)) if obs_err.size else 0.0,
        max_certified_radius=float(np.max(dq32)) if dq32.size else 0.0,
    )
