-- Negative Control 08: Unmasked AVX-512 tail with garbage `1` in inactive lane bleeds into dot product.
import CertFlow
open CertFlow

theorem neg_08_unmasked_avx512_tail_garbage :
    let w_active := [Q.one]
    let w_garbage := [Q.ofInt 10]
    let x_active := [Q.one]
    let x_garbage := [Q.ofInt 5]
    Q.eqv (RatInterval.dotProd (w_active ++ w_garbage) (x_active ++ x_garbage))
          (RatInterval.dotProd w_active x_active) := by
  decide
