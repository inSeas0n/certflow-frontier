-- Negative Control 05: Inverted interval `[3, 1]` (`l > u`) must NOT be accepted as valid.
import CertFlow
open CertFlow

theorem neg_05_inverted_interval_accepted :
    (RatInterval.mk (Q.ofInt 3) (Q.ofInt 1)).valid := by
  unfold RatInterval.valid
  decide
