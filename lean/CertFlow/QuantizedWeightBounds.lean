/-
  CertFlow.QuantizedWeightBounds
  Bilinear quantized/lattice weight-perturbation enclosure (`CF3` closing `BUG3`),
  instantiated for `Q4_0`, `Q8_0`, `EZ_LATTICE_E8`, and `SPHERELUT_K4` quantization radii,
  plus joint weight+activation layer propagation soundness.

  Pure-Init 100% constructive Lean 4.37.0: zero Mathlib, zero sorryAx,
  zero native_decide, zero bv_decide, zero grind, zero Classical.choice.
-/

import CertFlow.OutwardInterval

namespace CertFlow

/-- Supported quantized and lattice weight codecs (`CodecCert × ConstraintFlow`). -/
inductive QuantScheme where
  | Q4_0
  | Q8_0
  | EZ_LATTICE_E8
  | SPHERELUT_K4
deriving Repr, DecidableEq

/-- Per-scheme conservative entrywise weight-perturbation radius `delta_q` from nonnegative step/scale. -/
def schemeRadius (s : QuantScheme) (scale : Q) : Q :=
  match s with
  | QuantScheme.Q4_0 => Q.mul scale (Q.mkPos 1 2)
  | QuantScheme.Q8_0 => Q.mul scale (Q.mkPos 1 2)
  | QuantScheme.EZ_LATTICE_E8 => scale
  | QuantScheme.SPHERELUT_K4 => Q.mul scale (Q.mkPos 1 2)

theorem schemeRadius_nonneg (s : QuantScheme) {scale : Q} (hs : 0 ≤ scale.num) :
    0 ≤ (schemeRadius s scale).num := by
  cases s with
  | Q4_0 => unfold schemeRadius Q.mul Q.mkPos; dsimp only; rw [Int.mul_one]; exact hs
  | Q8_0 => unfold schemeRadius Q.mul Q.mkPos; dsimp only; rw [Int.mul_one]; exact hs
  | EZ_LATTICE_E8 => exact hs
  | SPHERELUT_K4 => unfold schemeRadius Q.mul Q.mkPos; dsimp only; rw [Int.mul_one]; exact hs

/-- Maximum activation magnitude `M_x = max(|lo|, |hi|)`. -/
def ivAbsMax (iv : RatInterval) : Q := Q.max (Q.abs iv.lo) (Q.abs iv.hi)

theorem ivAbsMax_nonneg (iv : RatInterval) : 0 ≤ (ivAbsMax iv).num := by
  have h1 : Q.le Q.zero (Q.abs iv.lo) := (Q.zero_le_iff _).mpr (Q.abs_nonneg iv.lo)
  exact (Q.zero_le_iff _).mp (Q.le_trans h1 (Q.le_max_left _ _))

theorem ivAbsMax_ge_abs {iv : RatInterval} {x : Q} (hx : iv.contains x) :
    Q.le (Q.abs x) (ivAbsMax iv) := by
  have hlo : Q.le (Q.neg (ivAbsMax iv)) x := by
    have h1 : Q.le (Q.abs iv.lo) (ivAbsMax iv) := Q.le_max_left _ _
    have h2 : Q.le (Q.neg (ivAbsMax iv)) (Q.neg (Q.abs iv.lo)) := Q.neg_le_neg h1
    exact Q.le_trans h2 (Q.le_trans (Q.neg_abs_le iv.lo) hx.1)
  have hhi : Q.le x (ivAbsMax iv) := by
    have h1 : Q.le (Q.abs iv.hi) (ivAbsMax iv) := Q.le_max_right _ _
    exact Q.le_trans hx.2 (Q.le_trans (Q.le_abs iv.hi) h1)
  exact Q.abs_le_of_bounds hlo hhi

/-- Product magnitude bound: if `|a| ≤ A` and `|b| ≤ B` (`A ≥ 0`), then `-A*B ≤ a*b ≤ A*B`. -/
theorem mul_abs_enclosure {a b A B : Q}
    (hA : 0 ≤ A.num)
    (ha : Q.le (Q.abs a) A) (hb : Q.le (Q.abs b) B) :
    Q.le (Q.neg (Q.mul A B)) (Q.mul a b) ∧ Q.le (Q.mul a b) (Q.mul A B) := by
  have ha_lo : Q.le (Q.neg A) a := Q.le_trans (Q.neg_le_neg ha) (Q.neg_abs_le a)
  have ha_hi : Q.le a A := Q.le_trans (Q.le_abs a) ha
  have hb_lo : Q.le (Q.neg B) b := Q.le_trans (Q.neg_le_neg hb) (Q.neg_abs_le b)
  have hb_hi : Q.le b B := Q.le_trans (Q.le_abs b) hb
  if hbn : 0 ≤ b.num then
    have h1 : Q.le (Q.mul (Q.neg A) b) (Q.mul a b) := Q.mul_le_mul_of_nonneg_right hbn ha_lo
    have h2 : Q.le (Q.mul a b) (Q.mul A b) := Q.mul_le_mul_of_nonneg_right hbn ha_hi
    have h3 : Q.le (Q.mul A b) (Q.mul A B) := Q.mul_le_mul_of_nonneg_left hA hb_hi
    have h4 : Q.le (Q.neg (Q.mul A B)) (Q.mul (Q.neg A) b) :=
      Q.le_trans (Q.neg_le_neg h3) (Q.le_of_eqv (Q.eqv_symm (Q.neg_mul_eqv A b)))
    exact ⟨Q.le_trans h4 h1, Q.le_trans h2 h3⟩
  else
    have hb_nonpos : b.num ≤ 0 := Q.int_nonpos_of_not_nonneg hbn
    have h1 : Q.le (Q.mul A b) (Q.mul a b) := Q.mul_le_mul_of_nonpos_right hb_nonpos ha_hi
    have h2 : Q.le (Q.mul a b) (Q.mul (Q.neg A) b) := Q.mul_le_mul_of_nonpos_right hb_nonpos ha_lo
    have h3 : Q.le (Q.mul A (Q.neg B)) (Q.mul A b) := Q.mul_le_mul_of_nonneg_left hA hb_lo
    have h4 : Q.le (Q.neg (Q.mul A B)) (Q.mul A b) :=
      Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.mul_neg_eqv A B))) h3
    have hneg_b : Q.le (Q.neg b) B := by
      have t := Q.neg_le_neg hb_lo
      have hnn : Q.eqv (Q.neg (Q.neg B)) B := by unfold Q.eqv Q.neg; simp
      exact Q.le_trans t (Q.le_of_eqv hnn)
    have h5 : Q.le (Q.mul (Q.neg A) b) (Q.mul A B) := by
      have heq : Q.eqv (Q.mul (Q.neg A) b) (Q.mul A (Q.neg b)) :=
        Q.eqv_trans (Q.neg_mul_eqv A b) (Q.eqv_symm (Q.mul_neg_eqv A b))
      exact Q.le_trans (Q.le_of_eqv heq) (Q.mul_le_mul_of_nonneg_left hA hneg_b)
    exact ⟨Q.le_trans h4 h1, Q.le_trans h2 h5⟩

/-- Bilinear quantized weight-perturbation interval:
    `[w_hat+ * lo + w_hat- * hi - dq * M_x,  w_hat+ * hi + w_hat- * lo + dq * M_x]`. -/
def quantMulInterval (w_hat dq : Q) (iv : RatInterval) : RatInterval :=
  let base := RatInterval.affineStep w_hat Q.zero iv
  let rad := Q.mul dq (ivAbsMax iv)
  ⟨Q.sub base.lo rad, Q.add base.hi rad⟩

/-- **CF3 (Quantized Weight-Perturbation Bilinear Enclosure, closing BUG3)**:
    Whenever deployed weight `w` satisfies `|w - w_hat| ≤ dq` (`dq ≥ 0`) and `x ∈ iv`,
    `w * x ∈ quantMulInterval w_hat dq iv`. -/
theorem cf3_quantized_bilinear_sound (w w_hat dq x : Q) (iv : RatInterval)
    (hdq : 0 ≤ dq.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) dq)
    (hx : iv.contains x) :
    (quantMulInterval w_hat dq iv).contains (Q.mul w x) := by
  unfold quantMulInterval RatInterval.contains
  dsimp only
  have hdecomp : Q.eqv (Q.add (Q.mul w_hat x) (Q.mul (Q.sub w w_hat) x)) (Q.mul w x) := by
    have h1 := Q.eqv_symm (Q.add_mul_distrib_eqv w_hat (Q.sub w w_hat) x)
    have hadd : Q.eqv (Q.add w_hat (Q.sub w w_hat)) w :=
      Q.eqv_trans (Q.add_comm_eqv w_hat (Q.sub w w_hat)) (Q.add_sub_cancel_eqv w w_hat)
    have h2 : Q.eqv (Q.mul (Q.add w_hat (Q.sub w w_hat)) x) (Q.mul w x) := by
      unfold Q.eqv Q.mul Q.denInt at *
      simp only [Int.natCast_mul]
      have hmul := congrArg (fun z => z * x.num * (x.den : Int)) hadd
      have hl : (Q.add w_hat (Q.sub w w_hat)).num * x.num * ((w.den : Int) * (x.den : Int)) =
                (Q.add w_hat (Q.sub w w_hat)).num * (w.den : Int) * x.num * (x.den : Int) := by
        rw [Q.int_mul_mul_mul_comm, ← Int.mul_assoc]
      have hr : w.num * x.num * (((Q.add w_hat (Q.sub w w_hat)).den : Int) * (x.den : Int)) =
                w.num * ((Q.add w_hat (Q.sub w w_hat)).den : Int) * x.num * (x.den : Int) := by
        rw [Q.int_mul_mul_mul_comm, ← Int.mul_assoc]
      rw [hl, hr]; exact hmul
    exact Q.eqv_trans h1 h2
  have hbase_raw := RatInterval.cf1_split_sign_affine_sound w_hat Q.zero x iv hx
  have hbase : (RatInterval.affineStep w_hat Q.zero iv).contains (Q.mul w_hat x) := by
    have hz := Q.add_zero_eqv (Q.mul w_hat x)
    exact ⟨Q.le_trans hbase_raw.1 (Q.le_of_eqv hz),
           Q.le_trans (Q.le_of_eqv (Q.eqv_symm hz)) hbase_raw.2⟩
  have hpert := mul_abs_enclosure hdq hw (ivAbsMax_ge_abs hx)
  have hlo : Q.le (Q.sub (RatInterval.affineStep w_hat Q.zero iv).lo (Q.mul dq (ivAbsMax iv)))
                  (Q.add (Q.mul w_hat x) (Q.mul (Q.sub w w_hat) x)) :=
    Q.add_le_add hbase.1 hpert.1
  have hhi : Q.le (Q.add (Q.mul w_hat x) (Q.mul (Q.sub w w_hat) x))
                  (Q.add (RatInterval.affineStep w_hat Q.zero iv).hi (Q.mul dq (ivAbsMax iv))) :=
    Q.add_le_add hbase.2 hpert.2
  exact ⟨Q.le_trans hlo (Q.le_of_eqv hdecomp),
         Q.le_trans (Q.le_of_eqv (Q.eqv_symm hdecomp)) hhi⟩

/-- **CF3 Outward-Rounded Soundness**: hardware/software outward rounding preserves CF3 enclosure. -/
theorem cf3_outward_quantized_sound (w w_hat dq x lo_out hi_out : Q) (iv : RatInterval)
    (hdq : 0 ≤ dq.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) dq)
    (hx : iv.contains x)
    (hout : RatInterval.OutwardEncloses (quantMulInterval w_hat dq iv) lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains (Q.mul w x) :=
  RatInterval.outward_preserves_contains (cf3_quantized_bilinear_sound w w_hat dq x iv hdq hw hx) hout

/-- Weight-perturbation hypothesis list predicate: `|w_i - w_hat_i| ≤ dq_i` and `0 ≤ dq_i`. -/
def allWeightsWithin : List Q → List Q → List Q → Prop
  | [], [], [] => True
  | w :: ws, wh :: whs, dq :: dqs =>
      (0 ≤ dq.num ∧ Q.le (Q.abs (Q.sub w wh)) dq) ∧ allWeightsWithin ws whs dqs
  | [], [], _ :: _ => False
  | [], _ :: _, _ => False
  | _ :: _, [], _ => False
  | _ :: _, _ :: _, [] => False

/-- Multi-weight quantized dot-product interval accumulator (structurally recursive, 0 axioms). -/
def quantDotProdInterval : List Q → List Q → List RatInterval → RatInterval
  | wh :: whs, dq :: dqs, iv :: ivs =>
      RatInterval.add (quantMulInterval wh dq iv) (quantDotProdInterval whs dqs ivs)
  | [], _, _ => RatInterval.singleton Q.zero
  | _ :: _, [], _ => RatInterval.singleton Q.zero
  | _ :: _, _ :: _, [] => RatInterval.singleton Q.zero

/-- **CF3 Vector Quantized Dot-Product Soundness**: joint weight+activation propagation. -/
theorem cf3_quant_dot_prod_sound :
    ∀ (ws whs dqs : List Q) (ivs : List RatInterval) (xs : List Q),
      allWeightsWithin ws whs dqs →
      RatInterval.allContains ivs xs →
      (quantDotProdInterval whs dqs ivs).contains (RatInterval.dotProd ws xs)
  | [], [], [], [], [], _, _ => RatInterval.singleton_contains Q.zero
  | [], [], [], _ :: _, [], _, h => False.elim h
  | [], [], [], [], _ :: _, _, h => False.elim h
  | [], [], [], _ :: _, _ :: _, _, _ => RatInterval.singleton_contains Q.zero
  | w :: ws, wh :: whs, dq :: dqs, iv :: ivs, x :: xs, ⟨⟨hdq, hw⟩, hwt⟩, ⟨hx, hxt⟩ => by
      unfold quantDotProdInterval RatInterval.dotProd
      exact RatInterval.add_sound
        (cf3_quantized_bilinear_sound w wh dq x iv hdq hw hx)
        (cf3_quant_dot_prod_sound ws whs dqs ivs xs hwt hxt)
  | _ :: _, _ :: _, _ :: _, [], [], _, _ => RatInterval.singleton_contains Q.zero
  | _ :: _, _ :: _, _ :: _, _ :: _, [], _, h => False.elim h
  | _ :: _, _ :: _, _ :: _, [], _ :: _, _, h => False.elim h
  | [], _ :: _, _, _, _, h, _ => False.elim h
  | [], [], _ :: _, _, _, h, _ => False.elim h
  | _ :: _, [], _, _, _, h, _ => False.elim h
  | _ :: _, _ :: _, [], _, _, h, _ => False.elim h

/-- Quantized affine layer interval with quantized bias radius `b_dq ≥ 0`. -/
def quantDotAffineInterval (whs dqs : List Q) (b_hat b_dq : Q) (ivs : List RatInterval) : RatInterval :=
  let d := quantDotProdInterval whs dqs ivs
  RatInterval.add d ⟨Q.sub b_hat b_dq, Q.add b_hat b_dq⟩

theorem cf3_quant_dot_affine_sound (ws whs dqs : List Q) (b b_hat b_dq : Q)
    (ivs : List RatInterval) (xs : List Q)
    (hws : allWeightsWithin ws whs dqs)
    (hb : Q.le (Q.abs (Q.sub b b_hat)) b_dq)
    (hxs : RatInterval.allContains ivs xs) :
    (quantDotAffineInterval whs dqs b_hat b_dq ivs).contains (RatInterval.dotAffineEval ws xs b) := by
  unfold quantDotAffineInterval RatInterval.dotAffineEval
  have hb_iv : (RatInterval.mk (Q.sub b_hat b_dq) (Q.add b_hat b_dq)).contains b := by
    have hlo1 : Q.le (Q.neg b_dq) (Q.sub b b_hat) :=
      Q.le_trans (Q.neg_le_neg hb) (Q.neg_abs_le _)
    have hhi1 : Q.le (Q.sub b b_hat) b_dq := Q.le_trans (Q.le_abs _) hb
    have hlo2 := Q.add_le_add hlo1 (Q.le_refl b_hat)
    have hhi2 := Q.add_le_add hhi1 (Q.le_refl b_hat)
    have hcomm_lo : Q.eqv (Q.sub b_hat b_dq) (Q.add (Q.neg b_dq) b_hat) :=
      Q.add_comm_eqv b_hat (Q.neg b_dq)
    have hcomm_hi : Q.eqv (Q.add b_dq b_hat) (Q.add b_hat b_dq) :=
      Q.add_comm_eqv b_dq b_hat
    exact ⟨Q.le_trans (Q.le_of_eqv hcomm_lo) (Q.le_trans hlo2 (Q.le_of_eqv (Q.add_sub_cancel_eqv b b_hat))),
           Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.add_sub_cancel_eqv b b_hat))) (Q.le_trans hhi2 (Q.le_of_eqv hcomm_hi))⟩
  exact RatInterval.add_sound (cf3_quant_dot_prod_sound ws whs dqs ivs xs hws hxs) hb_iv

/-! ### Per-Scheme Instantiated Theorems (`Q4_0`, `Q8_0`, `EZ_LATTICE_E8`, `SPHERELUT_K4`) -/

theorem cf3_q4_0_sound (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.Q4_0 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.Q4_0 scale) iv).contains (Q.mul w x) :=
  cf3_quantized_bilinear_sound w w_hat _ x iv (schemeRadius_nonneg QuantScheme.Q4_0 hs) hw hx

theorem cf3_q8_0_sound (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.Q8_0 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.Q8_0 scale) iv).contains (Q.mul w x) :=
  cf3_quantized_bilinear_sound w w_hat _ x iv (schemeRadius_nonneg QuantScheme.Q8_0 hs) hw hx

theorem cf3_ez_lattice_e8_sound (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.EZ_LATTICE_E8 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.EZ_LATTICE_E8 scale) iv).contains (Q.mul w x) :=
  cf3_quantized_bilinear_sound w w_hat _ x iv (schemeRadius_nonneg QuantScheme.EZ_LATTICE_E8 hs) hw hx

theorem cf3_spherelut_k4_sound (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.SPHERELUT_K4 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.SPHERELUT_K4 scale) iv).contains (Q.mul w x) :=
  cf3_quantized_bilinear_sound w w_hat _ x iv (schemeRadius_nonneg QuantScheme.SPHERELUT_K4 hs) hw hx

end CertFlow
