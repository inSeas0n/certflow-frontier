"""CertFlow v1.0.0 — Drop-In `certflow.certify()` & `auto_LiRPA`-Compatible Shim.

Provides:
  - `SequentialModel` / lightweight layer specs (`LinearLayer`, `QuantLinearLayer`,
    `ReLULayer`, `LeakyReLULayer`, `Conv1DLayer`, `ResidualSkipSubLayer`, `ResidualMLPLayer`)
  - `certify(model, x_lo, x_hi, target_class, method=..., quant_scheme=..., backend=...)`
  - `auto_LiRPA`-compatible `PerturbationLpNorm`, `BoundedTensor`, and `BoundedModule`
    (`compute_bounds(x=(bt,), method="IBP"|"CROWN"|"DeepPoly"|"RelLens")`)
  - `RobustnessCert` with SHA-256 tamper detection (ATK-12), JSON export, and
    Pure-Init Lean 4.37.0 proof certificate theorem emission.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from certflow.codegen_avx512 import (
    CertFlowError,
    InvertedIntervalError,
    NonFiniteInputError,
    TamperedCertificateError,
    evex_add_probe_f32,
)
from certflow.domains import eval_network_spec_avx512, eval_network_spec_fraction
from certflow.quant_bounds import QuantScheme, quantize_weights


def _f32_to_pair(val: float) -> list[int]:
    if not np.isfinite(val):
        raise NonFiniteInputError(f"Non-finite parameter rejected: {val!r}")
    f = Fraction(float(np.float32(val)))
    return [f.numerator, f.denominator]


def _vec_to_pairs(arr: NDArray[np.floating] | list[float]) -> list[list[int]]:
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(a)):
        raise NonFiniteInputError("Vector contains NaN or Inf")
    return [_f32_to_pair(float(v)) for v in a]


def _mat_to_pairs(arr: NDArray[np.floating] | list[list[float]]) -> list[list[list[int]]]:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2:
        raise CertFlowError(f"Expected 2D matrix, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise NonFiniteInputError("Matrix contains NaN or Inf")
    return [[_f32_to_pair(float(v)) for v in row] for row in a]


@dataclass(frozen=True)
class LinearLayer:
    W: NDArray[np.float32]
    b: NDArray[np.float32]

    @classmethod
    def from_arrays(
        cls, W: NDArray[np.floating] | list[list[float]], b: NDArray[np.floating] | list[float]
    ) -> LinearLayer:
        return cls(
            W=np.ascontiguousarray(W, dtype=np.float32),
            b=np.ascontiguousarray(b, dtype=np.float32),
        )


@dataclass(frozen=True)
class ReLULayer:
    pass


@dataclass(frozen=True)
class LeakyReLULayer:
    beta: float = 0.25


@dataclass(frozen=True)
class Conv1DLayer:
    kernel: NDArray[np.float32]
    bias: float

    @classmethod
    def from_arrays(cls, kernel: NDArray[np.floating] | list[float], bias: float) -> Conv1DLayer:
        return cls(kernel=np.ascontiguousarray(kernel, dtype=np.float32), bias=float(bias))


@dataclass(frozen=True)
class ResidualSkipSubLayer:
    """Identity difference block y = x - x demonstrating RelLens cancellation."""


@dataclass(frozen=True)
class ResidualMLPLayer:
    """Residual block y = x + W2 * ReLU(W1 * x + b1) + b2."""

    W1: NDArray[np.float32]
    b1: NDArray[np.float32]
    W2: NDArray[np.float32]
    b2: NDArray[np.float32]

    @classmethod
    def from_arrays(
        cls,
        W1: NDArray[np.floating] | list[list[float]],
        b1: NDArray[np.floating] | list[float],
        W2: NDArray[np.floating] | list[list[float]],
        b2: NDArray[np.floating] | list[float],
    ) -> ResidualMLPLayer:
        return cls(
            W1=np.ascontiguousarray(W1, dtype=np.float32),
            b1=np.ascontiguousarray(b1, dtype=np.float32),
            W2=np.ascontiguousarray(W2, dtype=np.float32),
            b2=np.ascontiguousarray(b2, dtype=np.float32),
        )


LayerObj = (
    LinearLayer | ReLULayer | LeakyReLULayer | Conv1DLayer | ResidualSkipSubLayer | ResidualMLPLayer
)


@dataclass(frozen=True)
class SequentialModel:
    """Lightweight CPU-only network container accepted by certflow.certify & BoundedModule."""

    layers: tuple[LayerObj, ...]
    name: str = "certflow_model"


@dataclass(frozen=True)
class RobustnessCert:
    """Tamper-evident proof-carrying robustness certificate (JSON + Lean 4.37.0)."""

    model_name: str
    method: str
    backend: str
    quant_scheme: str | None
    target_class: int | None
    bounds_lo: list[float]
    bounds_hi: list[float]
    min_margin_lo: float | None
    is_certified: bool
    sha256: str

    def _canonical_payload(self) -> str:
        body = {
            "model_name": self.model_name,
            "method": self.method,
            "backend": self.backend,
            "quant_scheme": self.quant_scheme,
            "target_class": self.target_class,
            "bounds_lo": self.bounds_lo,
            "bounds_hi": self.bounds_hi,
            "min_margin_lo": self.min_margin_lo,
            "is_certified": self.is_certified,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":"))

    def verify_integrity(self) -> bool:
        """Fail-closed SHA-256 tamper verification (ATK-12)."""
        expected = hashlib.sha256(self._canonical_payload().encode("utf-8")).hexdigest()
        if expected != self.sha256:
            raise TamperedCertificateError(
                f"RobustnessCert SHA-256 mismatch: expected {expected}, got {self.sha256}"
            )
        return True

    def to_json(self) -> str:
        data = json.loads(self._canonical_payload())
        data["sha256"] = self.sha256
        return json.dumps(data, indent=2) + "\n"

    @classmethod
    def from_json(cls, raw_json: str) -> RobustnessCert:
        obj = json.loads(raw_json)
        cert = cls(
            model_name=str(obj["model_name"]),
            method=str(obj["method"]),
            backend=str(obj["backend"]),
            quant_scheme=obj["quant_scheme"],
            target_class=obj["target_class"],
            bounds_lo=[float(v) for v in obj["bounds_lo"]],
            bounds_hi=[float(v) for v in obj["bounds_hi"]],
            min_margin_lo=None if obj["min_margin_lo"] is None else float(obj["min_margin_lo"]),
            is_certified=bool(obj["is_certified"]),
            sha256=str(obj["sha256"]),
        )
        cert.verify_integrity()
        return cert

    def to_lean_theorem(self, theorem_name: str = "certflow_emitted_margin_cert") -> str:
        """Export a self-contained Pure-Init Lean 4.37.0 theorem for a certified positive margin."""
        if not self.is_certified or self.min_margin_lo is None or self.min_margin_lo <= 0.0:
            raise CertFlowError("Cannot emit positive-margin Lean certificate for uncertified run")
        mf = Fraction(self.min_margin_lo)
        q_lit = f"(Q.mkPos ({mf.numerator}) {mf.denominator})"
        return (
            "import CertFlow\n"
            "open CertFlow\n\n"
            f"theorem {theorem_name} (z_tgt z_comp : Q)\n"
            f"    (hbound : Q.le {q_lit} (Q.sub z_tgt z_comp)) :\n"
            "    Q.lt z_comp z_tgt :=\n"
            f"  cf5_positive_outward_margin z_tgt z_comp {q_lit}\n"
            "    (by decide) hbound\n"
        )


def _model_to_spec(
    model: SequentialModel,
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
    method: str,
    quant_scheme: QuantScheme | None,
) -> dict[str, Any]:
    if not (np.all(np.isfinite(x_lo)) and np.all(np.isfinite(x_hi))):
        raise NonFiniteInputError("Input box contains NaN or ±Inf")
    if np.any(x_lo > x_hi):
        raise InvertedIntervalError("Input box violates x_lo <= x_hi")

    x_mid = ((x_lo.astype(np.float64) + x_hi.astype(np.float64)) * 0.5).astype(np.float32)
    x_mid = np.clip(x_mid, x_lo, x_hi)
    effective_method = "QuantIBP" if quant_scheme is not None else method
    spec_layers: list[dict[str, Any]] = []

    for layer in model.layers:
        if isinstance(layer, LinearLayer):
            if quant_scheme is not None:
                qw = quantize_weights(layer.W, quant_scheme)
                b_zero_dq = np.zeros_like(layer.b, dtype=np.float32)
                spec_layers.append(
                    {
                        "type": "quant_linear",
                        "W_hat": _mat_to_pairs(qw.w_hat),
                        "W_true": _mat_to_pairs(layer.W),
                        "delta_q": _mat_to_pairs(qw.delta_q),
                        "b": _vec_to_pairs(layer.b),
                        "b_dq": _vec_to_pairs(b_zero_dq),
                    }
                )
            else:
                spec_layers.append(
                    {"type": "linear", "W": _mat_to_pairs(layer.W), "b": _vec_to_pairs(layer.b)}
                )
        elif isinstance(layer, ReLULayer):
            spec_layers.append({"type": "relu"})
        elif isinstance(layer, LeakyReLULayer):
            spec_layers.append({"type": "leaky_relu", "beta": _f32_to_pair(layer.beta)})
        elif isinstance(layer, Conv1DLayer):
            spec_layers.append(
                {
                    "type": "conv1d",
                    "kernel": _vec_to_pairs(layer.kernel),
                    "bias": _f32_to_pair(layer.bias),
                }
            )
        elif isinstance(layer, ResidualSkipSubLayer):
            spec_layers.append({"type": "skip_sub_identity"})
        elif isinstance(layer, ResidualMLPLayer):
            spec_layers.append(
                {
                    "type": "residual_mlp",
                    "W1": _mat_to_pairs(layer.W1),
                    "b1": _vec_to_pairs(layer.b1),
                    "W2": _mat_to_pairs(layer.W2),
                    "b2": _vec_to_pairs(layer.b2),
                }
            )
        else:
            raise CertFlowError(f"Unsupported layer object: {type(layer).__name__}")

    return {
        "id": model.name,
        "method": effective_method,
        "x_lo": _vec_to_pairs(x_lo),
        "x_hi": _vec_to_pairs(x_hi),
        "x_true": _vec_to_pairs(x_mid),
        "layers": spec_layers,
    }


def _seal_cert(
    model_name: str,
    method: str,
    backend: str,
    quant_scheme: str | None,
    target_class: int | None,
    bounds_lo: list[float],
    bounds_hi: list[float],
    min_margin_lo: float | None,
    is_certified: bool,
) -> RobustnessCert:
    draft = RobustnessCert(
        model_name=model_name,
        method=method,
        backend=backend,
        quant_scheme=quant_scheme,
        target_class=target_class,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        min_margin_lo=min_margin_lo,
        is_certified=is_certified,
        sha256="",
    )
    digest = hashlib.sha256(draft._canonical_payload().encode("utf-8")).hexdigest()
    return RobustnessCert(
        model_name=model_name,
        method=method,
        backend=backend,
        quant_scheme=quant_scheme,
        target_class=target_class,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        min_margin_lo=min_margin_lo,
        is_certified=is_certified,
        sha256=digest,
    )


def certify(
    model: SequentialModel,
    x_lo: NDArray[np.floating] | list[float],
    x_hi: NDArray[np.floating] | list[float],
    *,
    target_class: int | None = None,
    method: str = "RelLens",
    quant_scheme: QuantScheme | str | None = None,
    backend: str = "avx512",
) -> RobustnessCert:
    """Drop-in proof-carrying robustness certification API."""
    xl = np.ascontiguousarray(x_lo, dtype=np.float32).reshape(-1)
    xh = np.ascontiguousarray(x_hi, dtype=np.float32).reshape(-1)
    qscheme = QuantScheme(quant_scheme) if isinstance(quant_scheme, str) else quant_scheme
    spec = _model_to_spec(model, xl, xh, method=method, quant_scheme=qscheme)
    effective_method = str(spec["method"])

    if backend == "fraction":
        ivs, _, _ = eval_network_spec_fraction(spec)
        lo_list = [float(iv.lo) for iv in ivs]
        hi_list = [float(iv.hi) for iv in ivs]
        min_margin: float | None = None
        certified = False
        if target_class is not None:
            if not (0 <= target_class < len(ivs)):
                raise CertFlowError(f"target_class {target_class} out of range [0, {len(ivs)})")
            margins = [
                ivs[target_class].lo - ivs[c].hi for c in range(len(ivs)) if c != target_class
            ]
            if margins:
                min_m = min(margins)
                min_margin = float(min_m)
                certified = min_m > 0
            else:
                certified = True
    elif backend in ("avx512", "fesetround"):
        y_lo, y_hi, _ = eval_network_spec_avx512(spec, backend=backend)
        lo_list = [float(v) for v in y_lo]
        hi_list = [float(v) for v in y_hi]
        min_margin = None
        certified = False
        if target_class is not None:
            if not (0 <= target_class < len(lo_list)):
                raise CertFlowError(f"target_class {target_class} out of range [0, {len(lo_list)})")
            margins_rd = [
                evex_add_probe_f32(lo_list[target_class], -hi_list[c])[0]
                for c in range(len(lo_list))
                if c != target_class
            ]
            if margins_rd:
                min_margin = min(margins_rd)
                certified = min_margin > 0.0
            else:
                certified = True
    else:
        raise CertFlowError(f"Unsupported backend: {backend!r}")

    return _seal_cert(
        model_name=model.name,
        method=effective_method,
        backend=backend,
        quant_scheme=None if qscheme is None else qscheme.value,
        target_class=target_class,
        bounds_lo=lo_list,
        bounds_hi=hi_list,
        min_margin_lo=min_margin,
        is_certified=certified,
    )


# ---------------------------------------------------------------------------
# auto_LiRPA-Compatible Drop-In Shim (`PerturbationLpNorm`, `BoundedTensor`, `BoundedModule`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerturbationLpNorm:
    """auto_LiRPA-compatible L_inf perturbation box specification."""

    eps: float | None = None
    norm: float = float("inf")
    x_L: NDArray[np.float32] | None = None
    x_U: NDArray[np.float32] | None = None


class BoundedTensor:
    """auto_LiRPA-compatible bounded input tensor."""

    def __init__(
        self,
        x: NDArray[np.floating] | list[float],
        ptb: PerturbationLpNorm,
    ) -> None:
        self.data = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        self.ptb = ptb
        if ptb.x_L is not None and ptb.x_U is not None:
            self.x_lo = np.ascontiguousarray(ptb.x_L, dtype=np.float32).reshape(-1)
            self.x_hi = np.ascontiguousarray(ptb.x_U, dtype=np.float32).reshape(-1)
        elif ptb.eps is not None:
            if not np.isfinite(ptb.eps) or ptb.eps < 0.0:
                raise CertFlowError(f"Invalid perturbation eps={ptb.eps}")
            # Outward-rounded box construction via EVEX {rd-sae} / {ru-sae}
            self.x_lo = np.array(
                [evex_add_probe_f32(float(v), -float(ptb.eps))[0] for v in self.data],
                dtype=np.float32,
            )
            self.x_hi = np.array(
                [evex_add_probe_f32(float(v), float(ptb.eps))[1] for v in self.data],
                dtype=np.float32,
            )
        else:
            self.x_lo = self.data.copy()
            self.x_hi = self.data.copy()


class BoundedModule:
    """auto_LiRPA-compatible drop-in wrapper backed by CertFlow AVX-512F EVEX kernels."""

    def __init__(
        self,
        model: SequentialModel,
        *,
        quant_scheme: QuantScheme | str | None = None,
        backend: str = "avx512",
    ) -> None:
        self.model = model
        self.quant_scheme = quant_scheme
        self.backend = backend
        self.last_cert: RobustnessCert | None = None

    def compute_bounds(
        self,
        x: tuple[BoundedTensor, ...] | BoundedTensor,
        *,
        method: str = "CROWN",
        target_class: int | None = None,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        bt = x[0] if isinstance(x, tuple) else x
        mapped = "RelLens" if method.upper() in ("CROWN", "RELLENS") else method
        cert = certify(
            self.model,
            bt.x_lo,
            bt.x_hi,
            target_class=target_class,
            method=mapped,
            quant_scheme=self.quant_scheme,
            backend=self.backend,
        )
        self.last_cert = cert
        return (
            np.asarray(cert.bounds_lo, dtype=np.float32),
            np.asarray(cert.bounds_hi, dtype=np.float32),
        )
