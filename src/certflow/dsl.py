"""CertFlow v1.0.0 — ConstraintFlow-Style Declarative Abstract-Transformer DSL.

Allows authoring declarative abstract transformers for IBP, DeepPoly/CROWN,
RelLens, and Quantized (CF3) operators and enforces static fail-closed soundness
validation (catching BUG1/ATK-01 inward rounding, BUG2/ATK-02 dropped ReLU
intercept, ATK-03 invalid alpha slope, BUG3/ATK-04 missing delta_q radius, and
ATK-10 negative-weight sign swaps) before codegen or execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from certflow.codegen_avx512 import UnsoundDSLError


@dataclass(frozen=True)
class TransformerRule:
    """Declarative abstract transformer rule in the CertFlow DSL."""

    op: str
    domain: str
    rounding_lo: str = "RD"
    rounding_hi: str = "RU"
    split_sign_correct: bool = True
    relu_alpha: float | None = None
    relu_include_neg_l_intercept: bool = True
    include_quant_radius_dq: bool = True
    preserve_relational_coeffs: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CertFlowProgram:
    """Validated declarative CertFlow specification ready for AVX-512 / sm_89 compilation."""

    name: str
    rules: tuple[TransformerRule, ...]
    soundness_checked: bool = False


_VALID_OPS = frozenset(
    {"Linear", "QuantLinear", "Conv1D", "ReLU", "LeakyReLU", "ResidualAdd", "ResidualSub"}
)
_VALID_DOMAINS = frozenset({"IBP", "DeepPoly", "CROWN", "RelLens", "QuantIBP"})


def validate_transformer_rule(rule: TransformerRule) -> None:
    """Fail-closed static soundness validator for a declarative CertFlow DSL rule."""
    if rule.op not in _VALID_OPS:
        raise UnsoundDSLError(f"Unknown operator in CertFlow DSL: {rule.op!r}")
    if rule.domain not in _VALID_DOMAINS:
        raise UnsoundDSLError(f"Unknown abstract domain in CertFlow DSL: {rule.domain!r}")

    # ATK-01 / BUG1: Lower bounds MUST round downward (RD), upper bounds MUST round upward (RU)
    if rule.rounding_lo != "RD":
        raise UnsoundDSLError(
            f"{rule.op}: lower-bound rounding must be 'RD' (outward), got {rule.rounding_lo!r}"
        )
    if rule.rounding_hi != "RU":
        raise UnsoundDSLError(
            f"{rule.op}: upper-bound rounding must be 'RU' (outward), got {rule.rounding_hi!r}"
        )

    # ATK-10: Split-sign rule for affine/conv/quantized transformers
    if rule.op in ("Linear", "QuantLinear", "Conv1D") and not rule.split_sign_correct:
        raise UnsoundDSLError(
            f"{rule.op}: unsound weight split-sign rule (w+/w- swap rejected fail-closed)"
        )

    # ATK-02 / BUG2 & ATK-03: Crossing-ReLU / LeakyReLU triangle invariants
    if rule.op == "ReLU":
        if not rule.relu_include_neg_l_intercept:
            raise UnsoundDSLError(
                "ReLU: upper chord missing '-l' intercept violates CF2 (BUG2 rejected fail-closed)"
            )
        if rule.relu_alpha is not None and not (0.0 <= rule.relu_alpha <= 1.0):
            raise UnsoundDSLError(
                f"ReLU: crossing lower slope alpha={rule.relu_alpha} outside [0, 1] (ATK-03)"
            )
    if rule.op == "LeakyReLU":
        beta = float(rule.params.get("beta", 0.01))
        if not (0.0 <= beta <= 1.0):
            raise UnsoundDSLError(f"LeakyReLU: beta={beta} outside [0, 1]")
        if not rule.relu_include_neg_l_intercept:
            raise UnsoundDSLError("LeakyReLU: upper chord missing intercept (rejected fail-closed)")
        if rule.relu_alpha is not None and not (beta <= rule.relu_alpha <= 1.0):
            raise UnsoundDSLError(
                f"LeakyReLU: slope alpha={rule.relu_alpha} outside [beta={beta}, 1.0]"
            )

    # ATK-04 / BUG3: Quantized transformers MUST include bilinear delta_q * M_x radius
    if rule.op == "QuantLinear" and not rule.include_quant_radius_dq:
        raise UnsoundDSLError(
            "QuantLinear: missing delta_q * M_x bilinear radius violates CF3 (BUG3 rejected)"
        )

    # RelLens coefficient consistency (neg_10)
    if rule.domain == "RelLens" and not rule.preserve_relational_coeffs:
        raise UnsoundDSLError("RelLens: dropping symbolic relational coefficients is unsound")


def validate_program(prog: CertFlowProgram) -> CertFlowProgram:
    """Validate every rule in a CertFlow DSL program fail-closed."""
    if not prog.rules:
        raise UnsoundDSLError("CertFlow program must contain at least one transformer rule")
    for r in prog.rules:
        validate_transformer_rule(r)
    return CertFlowProgram(name=prog.name, rules=prog.rules, soundness_checked=True)


def parse_dsl(source: str, name: str = "certflow_dsl_spec") -> CertFlowProgram:
    """Parse a concise ConstraintFlow-style declarative CertFlow DSL specification.

    Syntax (one directive per non-empty, non-comment line):
        transformer <Op> domain=<Domain> round_lo=RD round_hi=RU [alpha=0.5]
                    [intercept=true] [quant_dq=true] [split_sign=true] [beta=0.25]
    """
    rules: list[TransformerRule] = []
    for lineno, raw in enumerate(source.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        tokens = line.split()
        if len(tokens) < 2 or tokens[0] != "transformer":
            raise UnsoundDSLError(f"DSL syntax error on line {lineno}: {line!r}")
        op = tokens[1]
        kv: dict[str, str] = {}
        for tok in tokens[2:]:
            if "=" not in tok:
                raise UnsoundDSLError(f"Malformed attribute {tok!r} on line {lineno}")
            k, v = tok.split("=", 1)
            kv[k.strip()] = v.strip()

        def _as_bool(mapping: dict[str, str], key: str, default: bool) -> bool:
            val = mapping.get(key)
            if val is None:
                return default
            low = val.lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
            raise UnsoundDSLError(f"Expected boolean for {key}, got {val!r}")

        params: dict[str, Any] = {}
        if "beta" in kv:
            params["beta"] = float(kv["beta"])
        if "scheme" in kv:
            params["scheme"] = kv["scheme"]

        alpha_val = float(kv["alpha"]) if "alpha" in kv else None
        rules.append(
            TransformerRule(
                op=op,
                domain=kv.get("domain", "DeepPoly"),
                rounding_lo=kv.get("round_lo", "RD"),
                rounding_hi=kv.get("round_hi", "RU"),
                split_sign_correct=_as_bool(kv, "split_sign", True),
                relu_alpha=alpha_val,
                relu_include_neg_l_intercept=_as_bool(kv, "intercept", True),
                include_quant_radius_dq=_as_bool(kv, "quant_dq", True),
                preserve_relational_coeffs=_as_bool(kv, "relational", True),
                params=params,
            )
        )
    return validate_program(CertFlowProgram(name=name, rules=tuple(rules)))


CANONICAL_CERTFLOW_DSL = """
# CertFlow v1.0.0 Canonical Sound Abstract Transformer Specification
transformer Linear      domain=DeepPoly round_lo=RD round_hi=RU split_sign=true
transformer Conv1D      domain=DeepPoly round_lo=RD round_hi=RU split_sign=true
transformer ReLU        domain=DeepPoly round_lo=RD round_hi=RU alpha=0.5 intercept=true
transformer LeakyReLU   domain=DeepPoly round_lo=RD round_hi=RU beta=0.25 alpha=0.5 intercept=true
transformer QuantLinear domain=QuantIBP round_lo=RD round_hi=RU split_sign=true quant_dq=true
transformer ResidualAdd domain=RelLens  round_lo=RD round_hi=RU relational=true
transformer ResidualSub domain=RelLens  round_lo=RD round_hi=RU relational=true
""".strip()
