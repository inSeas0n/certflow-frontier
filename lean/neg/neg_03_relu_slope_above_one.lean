-- Negative Control 03: Crossing-ReLU invalid lower slope `alpha = 2 > 1` breaks `alpha * x <= ReLU(x)` at `x = 1`.
import CertFlow
open CertFlow

theorem neg_03_relu_slope_above_one :
    Q.le (reluLowerLine (Q.ofInt 2) Q.one) (reluQ Q.one) := by
  decide
