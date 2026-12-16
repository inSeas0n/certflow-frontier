-- Negative Control 10: Dropping a non-zero coefficient in RelLens symbolic back-substitution breaks enclosure.
import CertFlow
open CertFlow

theorem neg_10_unsound_rellens_coeff_mismatch :
    let badExpr : LinExpr := ⟨[Q.zero], Q.zero⟩ -- dropped coefficient `1`!
    let ivs := [RatInterval.mk (Q.ofInt 1) (Q.ofInt 2)]
    (concretizeLin badExpr ivs).contains (evalLin ⟨[Q.one], Q.zero⟩ [Q.ofInt 2]) := by
  exact ⟨by decide, by decide⟩
