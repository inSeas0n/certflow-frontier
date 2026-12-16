-- Negative Control 01 (`BUG1`): Inward-rounded lower bound `0.0` falsely claims to bound exact `-0.5`.
import CertFlow
open CertFlow

theorem neg_01_inward_rounding_lower_bound :
    Q.le Q.zero (Q.mkPos (-1) 2) := by
  decide
