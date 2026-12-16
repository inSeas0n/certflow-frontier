-- Negative Control 02 (`BUG2`): Crossing-ReLU upper line dropping `-l` intercept violates soundness at `l=-2, u=2, x=-1`.
import CertFlow
open CertFlow

theorem neg_02_relu_dropped_intercept :
    let l := Q.ofInt (-2)
    let u := Q.ofInt 2
    let x := Q.ofInt (-1)
    let badSlope := reluUpperSlope l u (by decide)
    Q.le (reluQ x) (Q.mul badSlope x) := by
  decide
