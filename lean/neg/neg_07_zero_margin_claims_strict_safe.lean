-- Negative Control 07: Zero margin `m_lo = 0` cannot prove strict safety `z_comp < z_tgt` when `z_tgt = z_comp = 1`.
import CertFlow
open CertFlow

theorem neg_07_zero_margin_claims_strict_safe :
    Q.lt Q.one Q.one := by
  decide
