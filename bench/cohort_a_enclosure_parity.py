"""Cohort A — 10-Network 3-Way Outward Enclosure Parity Audit.

Verifies 100% 3-way soundness enclosure:
    lo_avx512 <= lo_lean <= true_output <= hi_lean <= hi_avx512
and exact Lean <-> Python Fraction parity across all 10 canonical networks
(including non-multiple AVX-512 H=120 hidden tails).
"""

from __future__ import annotations

import json
import sys
from typing import Any

from certflow.verify import verify_three_way_enclosure


def run_cohort_a() -> dict[str, Any]:
    report = verify_three_way_enclosure()
    if not report["all_passed"] or report["networks_passed"] != 10:
        raise AssertionError(f"Cohort A failed: {report}")
    if report["inward_rounding_violations"] != 0:
        raise AssertionError("Cohort A detected inward-rounding violations!")
    return report


def main() -> int:
    print(json.dumps(run_cohort_a(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
