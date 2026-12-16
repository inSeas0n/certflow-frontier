-- Negative Control 06: Swapping `w+`/`w-` on negative weight `w = -2` over `[1, 3]` fails to enclose `w * 3 = -6`.
import CertFlow
open CertFlow

theorem neg_06_negative_weight_sign_swap :
    let w := Q.ofInt (-2)
    let lo_wrong := Q.mul w (Q.ofInt 1) -- -2, instead of w * 3 = -6!
    Q.le lo_wrong (Q.mul w (Q.ofInt 3)) := by
  decide
