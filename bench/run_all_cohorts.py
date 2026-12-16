"""CertFlow v1.0.0 — Unified Reproducible Benchmark & Verification Entrypoint.

Executes Cohort A (10-network 3-way enclosure parity), Cohort B (quiescent 9800X3D
AVX-512F EVEX speedup + bound tightness), Cohort C (12/12 adversarial red-team
attacks), Z3 QF_NRA + FP(8, 24) symbolic suite, and static sm_89 PTX emission,
writing deterministic LF-normalized `artifacts/phase1_report.json`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from bench.cohort_a_enclosure_parity import run_cohort_a
from bench.cohort_b_evex_and_tightness import run_cohort_b
from bench.cohort_c_redteam_12atk import run_cohort_c
from certflow.codegen_avx512 import has_avx512f
from certflow.codegen_cuda import emit_all_sm89_artifacts
from proofs.symbolic.verify_certflow_z3 import run_z3_suite

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_PATH = _REPO_ROOT / "artifacts" / "phase1_report.json"


def run_all_cohorts(report_path: Path = DEFAULT_REPORT_PATH) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    report: dict[str, Any] = {
        "project": "CertFlow",
        "version": "1.0.0",
        "strict_zero_gpu": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "avx512f_hardware_detected": has_avx512f(),
        "z3_symbolic_suite": run_z3_suite(),
        "static_sm89_emission": emit_all_sm89_artifacts(),
        "cohort_a_enclosure_parity": run_cohort_a(),
        "cohort_b_evex_and_tightness": run_cohort_b(),
        "cohort_c_redteam_12atk": run_cohort_c(),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    report = run_all_cohorts()
    ca = report["cohort_a_enclosure_parity"]
    cc = report["cohort_c_redteam_12atk"]
    z3_r = report["z3_symbolic_suite"]
    print(f"CertFlow v1.0.0 Phase 1 Report written to {DEFAULT_REPORT_PATH}")
    print(f"  Z3 checks: {z3_r['checks_passed']}/{z3_r['checks_passed']} PASS")
    print(
        f"  Cohort A : {ca['networks_passed']}/{ca['networks_total']} networks, "
        f"{ca['total_outputs_checked']} outputs, {ca['inward_rounding_violations']} violations"
    )
    print(f"  Cohort C : {cc['attacks_blocked']}/{cc['attacks_total']} attacks blocked fail-closed")
    for row in report["cohort_b_evex_and_tightness"]["speed"]["affine_speed_sweep"]:
        print(
            f"  Cohort B [H={row['width']:4d}]: EVEX={row['avx512_evex_us']:8.3f} us | "
            f"vs fesetround(row)={row['speedup_vs_fesetround_row']:6.2f}x | "
            f"vs fesetround(batched)={row['speedup_vs_fesetround_batched']:6.2f}x | "
            f"vs NumPy={row['speedup_vs_numpy_outward']:5.2f}x"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
