"""Phase-0 Formal Lean 4.37.0 Verification Tests (Pure-Init, Sequential).

Checks:
  1. Lexical hygiene across lean/CertFlow/*.lean (zero sorry, admit, native_decide,
     bv_decide, grind, custom axiom, Mathlib).
  2. VerifyAxioms.lean audits all 62 public theorems with 0 sorryAx,
     0 Lean.ofReduceBool, 0 Lean.trustCompiler, 0 Classical.choice, 0 Quot.sound.
  3. All 10 lean/neg/neg_01..neg_10.lean controls fail strictly on Lean kernel
     elaboration (rc = 1).
  4. Dynamically emitted RobustnessCert.to_lean_theorem() typechecks cleanly under
     Lean 4.37.0 with -D warningAsError=true -D warn.sorry=true.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from certflow import LinearLayer, ReLULayer, SequentialModel, certify

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def test_lean_lexical_hygiene() -> None:
    lean_files = sorted((LEAN_DIR / "CertFlow").glob("*.lean"))
    assert len(lean_files) == 5, f"Expected 5 core Lean modules, found {len(lean_files)}"
    forbidden_patterns = [
        (r"\bsorry\b", "sorry"),
        (r"\badmit\b", "admit"),
        (r"\bnative_decide\b", "native_decide"),
        (r"\bbv_decide\b", "bv_decide"),
        (r"\bgrind\b", "grind"),
        (r"^\s*axiom\b", "custom axiom"),
        (r"^\s*import\s+Mathlib\b", "Mathlib import"),
    ]
    for path in lean_files:
        text = path.read_text(encoding="utf-8")
        # Strip line comments and block comments for accurate code scan
        no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
        code_only = "\n".join(line.split("--", 1)[0] for line in no_block.splitlines())
        for pat, label in forbidden_patterns:
            assert not re.search(pat, code_only, flags=re.MULTILINE), (
                f"Forbidden {label} found in {path.name}"
            )


def test_lean_verify_axioms_zero_choice() -> None:
    proc = subprocess.run(
        [
            "lake",
            "-d",
            str(LEAN_DIR),
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            "-D",
            "linter.unusedVariables=true",
            str(LEAN_DIR / "VerifyAxioms.lean"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"VerifyAxioms.lean failed:\n{proc.stdout}\n{proc.stderr}"
    lines = [
        line.strip()
        for line in proc.stdout.splitlines()
        if "depends on axioms:" in line or "does not depend on any axioms" in line
    ]
    assert len(lines) == 62, f"Expected 62 audited public theorems, got {len(lines)}"
    for forbidden in (
        "sorryAx",
        "Lean.ofReduceBool",
        "Lean.trustCompiler",
        "Classical.choice",
        "Quot.sound",
    ):
        assert forbidden not in proc.stdout, f"Forbidden axiom {forbidden} found in VerifyAxioms!"


def test_lean_10_negative_controls_fail_kernel_elaboration() -> None:
    neg_files = sorted((LEAN_DIR / "neg").glob("neg_*.lean"))
    assert len(neg_files) == 10, f"Expected 10 negative controls, found {len(neg_files)}"
    for neg in neg_files:
        proc = subprocess.run(
            [
                "lake",
                "-d",
                str(LEAN_DIR),
                "env",
                "lean",
                "-D",
                "warningAsError=true",
                "-D",
                "warn.sorry=true",
                str(neg),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(REPO_ROOT),
        )
        out = proc.stdout + proc.stderr
        assert proc.returncode == 1, f"{neg.name} unexpectedly returned rc={proc.returncode}"
        assert "proved that the proposition" in out or "evaluated to `false`" in out, (
            f"{neg.name} did not fail on kernel falsification:\n{out}"
        )
        assert "unknown" not in out.lower(), f"{neg.name} had an unknown identifier error:\n{out}"


def test_emitted_lean_robustness_certificate_typechecks() -> None:
    model = SequentialModel(
        layers=(
            LinearLayer.from_arrays(W=[[1.0, 0.5], [-0.5, 0.5]], b=[0.5, -0.25]),
            ReLULayer(),
            LinearLayer.from_arrays(W=[[1.0, -0.25], [-0.5, 0.5]], b=[1.0, -0.5]),
        ),
        name="lean_cert_export_test",
    )
    cert = certify(model, [0.5, 0.0], [1.0, 0.5], target_class=0, method="DeepPoly")
    assert cert.is_certified
    lean_code = cert.to_lean_theorem("test_exported_margin_theorem")
    with tempfile.TemporaryDirectory(prefix="certflow_lean_cert_") as tmp:
        cert_file = Path(tmp) / "ExportedCert.lean"
        cert_file.write_text(lean_code, encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [
                "lake",
                "-d",
                str(LEAN_DIR),
                "env",
                "lean",
                "-D",
                "warningAsError=true",
                "-D",
                "warn.sorry=true",
                str(cert_file),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(REPO_ROOT),
        )
        assert proc.returncode == 0, f"Exported Lean cert failed:\n{proc.stdout}\n{proc.stderr}"
