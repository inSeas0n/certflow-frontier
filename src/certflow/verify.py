"""CertFlow v1.0.0 — 3-Way Soundness Enclosure Verifier (Lean <-> AVX-512F <-> Fraction).

Eliminates the SCI = ∞ formalization-to-execution gap by verifying:
  1. Cryptographic SHA-256 integrity of artifacts/golden_vectors.json vs .sha256 (ATK-12).
  2. Exact rational equality between Lean 4.37.0 (`EmitGoldenVectors.lean`) and Python `Fraction`.
  3. Strict 3-way hardware outward enclosure on 100% of outputs (including H=120 hidden tails):
         lo_avx512 <= lo_lean <= true_output <= hi_lean <= hi_avx512
     with ZERO inward-rounding violations.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from certflow.codegen_avx512 import TamperedCertificateError
from certflow.domains import (
    eval_network_spec_avx512,
    eval_network_spec_fraction,
    frac_from_pair,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_JSON = _REPO_ROOT / "artifacts" / "golden_vectors.json"
DEFAULT_GOLDEN_SHA = _REPO_ROOT / "artifacts" / "golden_vectors.sha256"


def verify_golden_sha256(
    json_path: Path = DEFAULT_GOLDEN_JSON,
    sha_path: Path = DEFAULT_GOLDEN_SHA,
) -> str:
    """Verify artifacts/golden_vectors.json matches artifacts/golden_vectors.sha256 fail-closed."""
    raw = json_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected_line = sha_path.read_text(encoding="utf-8").strip()
    expected = expected_line.split()[0] if expected_line else ""
    if actual != expected:
        raise TamperedCertificateError(
            f"Golden vector SHA-256 mismatch: expected {expected}, computed {actual}"
        )
    return actual


def verify_three_way_enclosure(
    json_path: Path = DEFAULT_GOLDEN_JSON,
    sha_path: Path = DEFAULT_GOLDEN_SHA,
) -> dict[str, Any]:
    """Run full 3-way Lean <-> AVX-512F EVEX <-> Python Fraction enclosure audit on all networks."""
    digest = verify_golden_sha256(json_path, sha_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    networks = payload["networks"]

    net_reports: list[dict[str, Any]] = []
    total_outputs_checked = 0
    total_inward_violations = 0

    for net in networks:
        net_id = str(net["id"])
        lean_lo = [frac_from_pair(p) for p in net["lean_bounds"]["lo"]]
        lean_hi = [frac_from_pair(p) for p in net["lean_bounds"]["hi"]]
        lean_true = [frac_from_pair(p) for p in net["true_output"]]

        # 1. Exact Python Fraction mirror vs Lean 4.37.0 oracle
        py_ivs, py_true, py_hidden = eval_network_spec_fraction(net)
        for i, (ll, lh, lt, piv, pt) in enumerate(
            zip(lean_lo, lean_hi, lean_true, py_ivs, py_true, strict=True)
        ):
            if piv.lo != ll or piv.hi != lh or pt != lt:
                raise AssertionError(
                    f"{net_id}[{i}]: Python Fraction mirror drifted from Lean! "
                    f"lean=({ll}, {lt}, {lh}) vs py=({piv.lo}, {pt}, {piv.hi})"
                )

        # 2. Compiled C++20 AVX-512F EVEX DLL vs Lean 4.37.0 exact rationals
        avx_lo, avx_hi, avx_hidden = eval_network_spec_avx512(net, backend="avx512")

        max_lo_gap = 0.0
        max_hi_gap = 0.0
        for i, (ll, lh, lt, al, ah) in enumerate(
            zip(lean_lo, lean_hi, lean_true, avx_lo, avx_hi, strict=True)
        ):
            al_f = Fraction(float(al))
            ah_f = Fraction(float(ah))
            total_outputs_checked += 1
            if not (al_f <= ll <= lt <= lh <= ah_f):
                total_inward_violations += 1
                raise AssertionError(
                    f"3-way outward enclosure VIOLATION on {net_id}[{i}]: "
                    f"lo_avx={float(al)} <= lo_lean={float(ll)} <= true={float(lt)} "
                    f"<= hi_lean={float(lh)} <= hi_avx={float(ah)}"
                )
            max_lo_gap = max(max_lo_gap, float(ll - al_f))
            max_hi_gap = max(max_hi_gap, float(ah_f - lh))

        hidden_checked = 0
        if "hidden_lean_bounds" in net:
            h_lean_lo = [frac_from_pair(p) for p in net["hidden_lean_bounds"]["lo"]]
            h_lean_hi = [frac_from_pair(p) for p in net["hidden_lean_bounds"]["hi"]]
            assert py_hidden is not None and avx_hidden is not None
            h_avx_lo, h_avx_hi = avx_hidden
            for j, (hll, hlh, hpiv, hal, hah) in enumerate(
                zip(h_lean_lo, h_lean_hi, py_hidden, h_avx_lo, h_avx_hi, strict=True)
            ):
                assert hpiv.lo == hll and hpiv.hi == hlh
                hal_f = Fraction(float(hal))
                hah_f = Fraction(float(hah))
                total_outputs_checked += 1
                hidden_checked += 1
                if not (hal_f <= hll <= hlh <= hah_f):
                    total_inward_violations += 1
                    raise AssertionError(
                        f"3-way hidden-tail enclosure VIOLATION on {net_id}.hidden[{j}]"
                    )

        net_reports.append(
            {
                "id": net_id,
                "method": net["method"],
                "outputs_checked": len(lean_true),
                "hidden_checked": hidden_checked,
                "exact_lean_fraction_parity": True,
                "three_way_outward_enclosed": True,
                "max_lo_outward_slack": max_lo_gap,
                "max_hi_outward_slack": max_hi_gap,
            }
        )

    return {
        "golden_vectors_sha256": digest,
        "networks_passed": len(net_reports),
        "networks_total": len(networks),
        "total_outputs_checked": total_outputs_checked,
        "inward_rounding_violations": total_inward_violations,
        "all_passed": (len(net_reports) == len(networks)) and (total_inward_violations == 0),
        "networks": net_reports,
    }
