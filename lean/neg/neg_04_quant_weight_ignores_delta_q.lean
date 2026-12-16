-- Negative Control 04 (`BUG3`): Ignoring quantization radius `delta_q = 1/10` fails to enclose `w_true * x` (`w_hat=1/20, w_true=-1/32, x=3/2`).
import CertFlow
open CertFlow

theorem neg_04_quant_weight_ignores_delta_q :
    let iv : RatInterval := ⟨Q.ofInt 1, Q.ofInt 2⟩
    let w_hat := Q.mkPos 1 20
    let w_true := Q.mkPos (-1) 32
    let x := Q.mkPos 3 2
    (RatInterval.affineStep w_hat Q.zero iv).contains (Q.mul w_true x) := by
  exact ⟨by decide, by decide⟩
