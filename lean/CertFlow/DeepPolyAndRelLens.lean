/-
  CertFlow.DeepPolyAndRelLens
  Crossing-ReLU and LeakyReLU triangle relaxation soundness (`CF2` closing `BUG2`),
  symbolic linear expressions and split-sign back-substitution soundness,
  `RelLens` residual skip-connection cancellation (`CF4` strictly tighter than IBP),
  and `Conv1D` window lowering soundness.

  Pure-Init 100% constructive Lean 4.37.0: zero Mathlib, zero sorryAx,
  zero native_decide, zero bv_decide, zero grind, zero Classical.choice.
-/

import CertFlow.OutwardInterval

namespace CertFlow

/-! ### ReLU & LeakyReLU Exact Definitions and IBP Soundness -/

/-- Exact rational ReLU `max(x, 0)`. -/
def reluQ (x : Q) : Q := Q.max x Q.zero

/-- Exact rational LeakyReLU (`x` if `x ≥ 0`, `beta * x` if `x < 0`). -/
def leakyReluQ (beta x : Q) : Q :=
  if 0 ≤ x.num then x else Q.mul beta x

theorem reluQ_eq_self_of_nonneg {x : Q} (hx : 0 ≤ x.num) : reluQ x = x := by
  unfold reluQ Q.max
  have hle : Q.le Q.zero x := (Q.zero_le_iff x).mpr hx
  simp only [hle, ↓reduceIte]

theorem reluQ_eq_zero_of_nonpos {x : Q} (hx : x.num ≤ 0) : Q.eqv (reluQ x) Q.zero := by
  unfold reluQ Q.max
  if hle : Q.le Q.zero x then
    simp only [hle, ↓reduceIte]
    have h0 : 0 ≤ x.num := (Q.zero_le_iff x).mp hle
    have hxz : x.num = 0 := Int.le_antisymm hx h0
    unfold Q.eqv Q.zero Q.ofInt Q.denInt
    simp only [hxz, Int.zero_mul]
  else
    simp only [hle, ↓reduceIte]
    exact Q.eqv_refl Q.zero

theorem reluQ_mono {x y : Q} (hxy : Q.le x y) : Q.le (reluQ x) (reluQ y) := by
  unfold reluQ
  exact Q.max_le (Q.le_trans hxy (Q.le_max_left y Q.zero)) (Q.le_max_right y Q.zero)

/-- Exact IBP transformer for ReLU. -/
def reluIBP (iv : RatInterval) : RatInterval := ⟨reluQ iv.lo, reluQ iv.hi⟩

theorem reluIBP_sound {iv : RatInterval} {x : Q} (hx : iv.contains x) :
    (reluIBP iv).contains (reluQ x) :=
  ⟨reluQ_mono hx.1, reluQ_mono hx.2⟩

theorem relu_inactive_exact {iv : RatInterval} {x : Q}
    (hhi : Q.le iv.hi Q.zero) (hx : iv.contains x) :
    Q.eqv (reluQ x) Q.zero := by
  have hx0 : Q.le x Q.zero := Q.le_trans hx.2 hhi
  exact reluQ_eq_zero_of_nonpos ((Q.le_zero_iff x).mp hx0)

theorem relu_active_exact {iv : RatInterval} {x : Q}
    (hlo : Q.le Q.zero iv.lo) (hx : iv.contains x) :
    reluQ x = x := by
  have hx0 : Q.le Q.zero x := Q.le_trans hlo hx.1
  exact reluQ_eq_self_of_nonneg ((Q.zero_le_iff x).mp hx0)

/-! ### Constructive `Q.divPos` Cancellation -/

theorem divPos_mul_denom_eqv (a b : Q) (hb : 0 < b.num) :
    Q.eqv (Q.mul (Q.divPos a b hb) b) a := by
  unfold Q.eqv Q.mul Q.divPos Q.denInt
  dsimp only
  simp only [Int.natCast_mul]
  rw [Q.ofNat_toNat_of_pos hb]
  rw [Q.int_mul_right_comm a.num (b.den : Int) b.num,
      Q.int_mul_right_comm (a.num * b.num) (b.den : Int) (a.den : Int),
      Q.int_mul_right_comm a.num b.num (a.den : Int),
      Int.mul_assoc a.num (a.den : Int) b.num,
      Int.mul_assoc a.num ((a.den : Int) * b.num) (b.den : Int)]

theorem le_divPos_iff {a b c : Q} (hb : 0 < b.num) :
    Q.le c (Q.divPos a b hb) ↔ Q.le (Q.mul c b) a := by
  constructor
  · intro h
    have hmul := Q.mul_le_mul_of_nonneg_right (Int.le_of_lt hb) h
    exact Q.le_trans hmul (Q.le_of_eqv (divPos_mul_denom_eqv a b hb))
  · intro h
    unfold Q.le Q.divPos Q.mul Q.denInt at *
    dsimp only at *
    simp only [Int.natCast_mul] at *
    rw [Q.ofNat_toNat_of_pos hb]
    have hbd : (0 : Int) < (b.den : Int) := Int.natCast_pos.mpr b.den_pos
    have hmul : (c.num * b.num * (a.den : Int)) * (b.den : Int) ≤
                (a.num * ((c.den : Int) * (b.den : Int))) * (b.den : Int) :=
      Int.mul_le_mul_of_nonneg_right h (Int.le_of_lt hbd)
    have hl : c.num * ((a.den : Int) * b.num) * (b.den : Int) =
              c.num * b.num * (a.den : Int) * (b.den : Int) := by
      rw [Int.mul_comm (a.den : Int) b.num, ← Int.mul_assoc c.num b.num (a.den : Int)]
    have hr : a.num * (b.den : Int) * (c.den : Int) * (b.den : Int) =
              a.num * ((c.den : Int) * (b.den : Int)) * (b.den : Int) := by
      rw [Int.mul_assoc a.num (b.den : Int) (c.den : Int), Int.mul_comm (b.den : Int) (c.den : Int)]
    exact Q.int_le_of_mul_pos_right hbd (by rw [hl, hr]; exact hmul)

/-! ### DeepPoly / CROWN Crossing-ReLU Triangle Soundness (`CF2` closing `BUG2`) -/

/-- Crossing-ReLU upper chord slope `u / (u - l)`. -/
def reluUpperSlope (l u : Q) (hlu : Q.lt l u) : Q :=
  Q.divPos u (Q.sub u l) (Q.sub_pos_of_lt hlu)

/-- Crossing-ReLU upper chord intercept `(u / (u - l)) * (-l)`. -/
def reluUpperIntercept (l u : Q) (hlu : Q.lt l u) : Q :=
  Q.mul (reluUpperSlope l u hlu) (Q.neg l)

/-- Crossing-ReLU upper bounding line `(u / (u - l)) * (x - l)`. -/
def reluUpperLine (l u x : Q) (hlu : Q.lt l u) : Q :=
  Q.mul (reluUpperSlope l u hlu) (Q.sub x l)

/-- Crossing-ReLU lower bounding line `alpha * x` (`0 ≤ alpha ≤ 1`). -/
def reluLowerLine (alpha x : Q) : Q := Q.mul alpha x

/-- **CF2 (Lower Bound)**: for any `0 ≤ alpha ≤ 1`, `alpha * x ≤ ReLU(x)`. -/
theorem cf2_relu_lower_sound (alpha x : Q)
    (ha0 : Q.le Q.zero alpha) (ha1 : Q.le alpha Q.one) :
    Q.le (reluLowerLine alpha x) (reluQ x) := by
  unfold reluLowerLine
  have h0 : 0 ≤ alpha.num := (Q.zero_le_iff alpha).mp ha0
  if hx : 0 ≤ x.num then
    rw [reluQ_eq_self_of_nonneg hx]
    have h1 : Q.le (Q.mul alpha x) (Q.mul Q.one x) := Q.mul_le_mul_of_nonneg_right hx ha1
    exact Q.le_trans h1 (Q.le_of_eqv (Q.one_mul_eqv x))
  else
    have hxn : x.num ≤ 0 := Q.int_nonpos_of_not_nonneg hx
    have hz : Q.eqv (reluQ x) Q.zero := reluQ_eq_zero_of_nonpos hxn
    have hneg : Q.le (Q.mul alpha x) (Q.mul alpha Q.zero) :=
      Q.mul_le_mul_of_nonneg_left h0 ((Q.le_zero_iff x).mpr hxn)
    exact Q.le_trans hneg
      (Q.le_trans (Q.le_of_eqv (Q.mul_zero_eqv alpha)) (Q.le_of_eqv (Q.eqv_symm hz)))

/-- **CF2 (Upper Bound, closing BUG2)**: for `l < 0 < u` and `l ≤ x ≤ u`,
    `ReLU(x) ≤ (u / (u - l)) * (x - l)`. -/
theorem cf2_relu_upper_sound (l u x : Q)
    (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u)
    (hlx : Q.le l x) (hxu : Q.le x u) :
    Q.le (reluQ x) (reluUpperLine l u x (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) := by
  have hlu : Q.lt l u := Q.lt_of_lt_of_le hl (Q.le_of_lt hu)
  have hdpos : 0 < (Q.sub u l).num := Q.sub_pos_of_lt hlu
  have hslope_pos : 0 ≤ (reluUpperSlope l u hlu).num := by
    unfold reluUpperSlope Q.divPos
    dsimp only
    have hu_pos : 0 < u.num := (Q.zero_lt_iff u).mp hu
    have hd_pos : (0 : Int) < (Q.sub u l).denInt := Q.denInt_pos _
    exact Int.mul_nonneg (Int.le_of_lt hu_pos) (Int.le_of_lt hd_pos)
  unfold reluUpperLine
  if hx : 0 ≤ x.num then
    rw [reluQ_eq_self_of_nonneg hx]
    have hdiv_eq : Q.eqv (Q.mul (reluUpperSlope l u hlu) (Q.sub x l))
                         (Q.divPos (Q.mul u (Q.sub x l)) (Q.sub u l) hdpos) := by
      unfold reluUpperSlope Q.divPos Q.mul Q.eqv Q.denInt
      dsimp only
      simp only [Int.natCast_mul]
      rw [Q.int_mul_right_comm u.num ((Q.sub u l).den : Int) (Q.sub x l).num,
          Q.int_mul_right_comm (u.den : Int) ((Q.sub x l).den : Int) ((Q.sub u l).num.toNat : Int)]
    apply Q.le_trans _ (Q.le_of_eqv (Q.eqv_symm hdiv_eq))
    rw [le_divPos_iff hdpos]
    have h1 := Q.mul_sub_distrib_eqv x u l
    have h2 := Q.mul_sub_distrib_eqv u x l
    have hln : l.num ≤ 0 := Int.le_of_lt ((Q.lt_zero_iff l).mp hl)
    have hmul : Q.le (Q.mul u l) (Q.mul x l) := Q.mul_le_mul_of_nonpos_right hln hxu
    have hcomm : Q.eqv (Q.mul x u) (Q.mul u x) := Q.mul_comm_eqv x u
    have hsub : Q.le (Q.sub (Q.mul x u) (Q.mul x l)) (Q.sub (Q.mul u x) (Q.mul u l)) :=
      Q.sub_le_sub (Q.le_of_eqv hcomm) hmul
    exact Q.le_trans (Q.le_of_eqv h1) (Q.le_trans hsub (Q.le_of_eqv (Q.eqv_symm h2)))
  else
    have hxn : x.num ≤ 0 := Q.int_nonpos_of_not_nonneg hx
    have hz : Q.eqv (reluQ x) Q.zero := reluQ_eq_zero_of_nonpos hxn
    have hxl_nonneg : Q.le Q.zero (Q.sub x l) := by
      have hss := Q.sub_le_sub hlx (Q.le_refl l)
      exact Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.sub_self_eqv_zero l))) hss
    have hprod : Q.le (Q.mul (reluUpperSlope l u hlu) Q.zero)
                      (Q.mul (reluUpperSlope l u hlu) (Q.sub x l)) :=
      Q.mul_le_mul_of_nonneg_left hslope_pos hxl_nonneg
    exact Q.le_trans (Q.le_of_eqv hz)
      (Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.mul_zero_eqv _))) hprod)

/-- **CF2 Combined Outward-Rounded DeepPoly ReLU Triangle Theorem**:
    If `s_hi ≥ u / (u - l)` and `c_hi ≥ -s_hi * l`, then `alpha * x ≤ ReLU(x) ≤ s_hi * x + c_hi`. -/
theorem cf2_deeppoly_relu_triangle_sound (l u x alpha s_hi c_hi : Q)
    (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u)
    (hlx : Q.le l x) (hxu : Q.le x u)
    (ha0 : Q.le Q.zero alpha) (ha1 : Q.le alpha Q.one)
    (hs : Q.le (reluUpperSlope l u (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) s_hi)
    (hc : Q.le (Q.mul s_hi (Q.neg l)) c_hi) :
    Q.le (reluLowerLine alpha x) (reluQ x) ∧
    Q.le (reluQ x) (Q.add (Q.mul s_hi x) c_hi) := by
  have hlo := cf2_relu_lower_sound alpha x ha0 ha1
  have hup := cf2_relu_upper_sound l u x hl hu hlx hxu
  have hlu : Q.lt l u := Q.lt_of_lt_of_le hl (Q.le_of_lt hu)
  have hxl_nonneg : 0 ≤ (Q.sub x l).num := by
    have h1 : Q.le Q.zero (Q.sub x l) := by
      have hss := Q.sub_le_sub hlx (Q.le_refl l)
      exact Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.sub_self_eqv_zero l))) hss
    exact (Q.zero_le_iff _).mp h1
  have hstep1 : Q.le (reluUpperLine l u x hlu) (Q.mul s_hi (Q.sub x l)) :=
    Q.mul_le_mul_of_nonneg_right hxl_nonneg hs
  have hdist : Q.eqv (Q.mul s_hi (Q.sub x l)) (Q.add (Q.mul s_hi x) (Q.mul s_hi (Q.neg l))) :=
    Q.mul_add_distrib_eqv s_hi x (Q.neg l)
  have hstep2 : Q.le (Q.add (Q.mul s_hi x) (Q.mul s_hi (Q.neg l))) (Q.add (Q.mul s_hi x) c_hi) :=
    Q.add_le_add (Q.le_refl _) hc
  exact ⟨hlo, Q.le_trans hup (Q.le_trans hstep1 (Q.le_trans (Q.le_of_eqv hdist) hstep2))⟩

/-! ### LeakyReLU IBP & Crossing Triangle Soundness -/

theorem leakyReluQ_mono {beta x y : Q} (hb : 0 ≤ beta.num) (hxy : Q.le x y) :
    Q.le (leakyReluQ beta x) (leakyReluQ beta y) := by
  unfold leakyReluQ
  if hx : 0 ≤ x.num then
    have hy : 0 ≤ y.num := (Q.zero_le_iff y).mp (Q.le_trans ((Q.zero_le_iff x).mpr hx) hxy)
    simp only [hx, hy, ↓reduceIte]
    exact hxy
  else
    simp only [hx, ↓reduceIte]
    if hy : 0 ≤ y.num then
      simp only [hy, ↓reduceIte]
      have hxn : x.num ≤ 0 := Q.int_nonpos_of_not_nonneg hx
      have hbx : Q.le (Q.mul beta x) (Q.mul beta Q.zero) :=
        Q.mul_le_mul_of_nonneg_left hb ((Q.le_zero_iff x).mpr hxn)
      exact Q.le_trans hbx
        (Q.le_trans (Q.le_of_eqv (Q.mul_zero_eqv beta)) ((Q.zero_le_iff y).mpr hy))
    else
      simp only [hy, ↓reduceIte]
      exact Q.mul_le_mul_of_nonneg_left hb hxy

def leakyReluIBP (beta : Q) (iv : RatInterval) : RatInterval :=
  ⟨leakyReluQ beta iv.lo, leakyReluQ beta iv.hi⟩

theorem leakyReluIBP_sound {beta : Q} {iv : RatInterval} {x : Q}
    (hb : 0 ≤ beta.num) (hx : iv.contains x) :
    (leakyReluIBP beta iv).contains (leakyReluQ beta x) :=
  ⟨leakyReluQ_mono hb hx.1, leakyReluQ_mono hb hx.2⟩

/-- Crossing LeakyReLU upper chord slope `(u - beta * l) / (u - l)`. -/
def leakyReluUpperSlope (beta l u : Q) (hlu : Q.lt l u) : Q :=
  Q.divPos (Q.sub u (Q.mul beta l)) (Q.sub u l) (Q.sub_pos_of_lt hlu)

/-- Crossing LeakyReLU upper chord line `slope * (x - l) + beta * l`. -/
def leakyReluUpperLine (beta l u x : Q) (hlu : Q.lt l u) : Q :=
  Q.add (Q.mul (leakyReluUpperSlope beta l u hlu) (Q.sub x l)) (Q.mul beta l)

/-- Constructive 2-step algebraic helper: `(a - c) * (b - d) == (a*b + c*d) - (a*d + c*b)`. -/
theorem mul_sub_sub_expand (a b c d : Q) :
    Q.eqv (Q.mul (Q.sub a c) (Q.sub b d))
          (Q.add (Q.add (Q.mul a b) (Q.mul c d)) (Q.neg (Q.add (Q.mul a d) (Q.mul c b)))) := by
  -- Step 1: `(a - c)*(b - d) = a*(b - d) + (-c)*(b - d)`
  have h1 := Q.add_mul_distrib_eqv a (Q.neg c) (Q.sub b d)
  -- Step 2: `a*(b - d) = a*b + (- (a*d))` and `(-c)*(b - d) = -(c*b) + c*d`
  have h2a := Q.mul_sub_distrib_eqv a b d
  have h2b : Q.eqv (Q.mul (Q.neg c) (Q.sub b d)) (Q.add (Q.neg (Q.mul c b)) (Q.mul c d)) := by
    have t1 := Q.mul_add_distrib_eqv (Q.neg c) b (Q.neg d)
    have t2 := Q.neg_mul_eqv c b
    have t3 : Q.eqv (Q.mul (Q.neg c) (Q.neg d)) (Q.mul c d) := by
      unfold Q.eqv Q.mul Q.neg Q.denInt; dsimp only
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    exact Q.eqv_trans t1 (Q.add_eqv_congr t2 t3)
  have hstep := Q.eqv_trans h1 (Q.add_eqv_congr h2a h2b)
  -- Reassociate `(ab + -ad) + (-cb + cd) == (ab + cd) + -(ad + cb)`
  have hneg_add (p q : Q) : Q.eqv (Q.add (Q.neg p) (Q.neg q)) (Q.neg (Q.add p q)) := by
    unfold Q.eqv Q.add Q.neg Q.denInt; dsimp only
    rw [Int.neg_mul, Int.neg_mul, Int.neg_add]
  have hreassoc (p q r s : Q) :
      Q.eqv (Q.add (Q.add p q) (Q.add r s)) (Q.add (Q.add p s) (Q.add q r)) := by
    have e1 := Q.add_assoc_eqv p q (Q.add r s)
    have e2 := Q.add_eqv_congr (Q.eqv_refl p) (Q.eqv_symm (Q.add_assoc_eqv q r s))
    have e3 := Q.add_eqv_congr (Q.eqv_refl p) (Q.add_comm_eqv (Q.add q r) s)
    have e4 := Q.eqv_symm (Q.add_assoc_eqv p s (Q.add q r))
    exact Q.eqv_trans e1 (Q.eqv_trans e2 (Q.eqv_trans e3 e4))
  exact Q.eqv_trans hstep
    (Q.eqv_trans (hreassoc (Q.mul a b) (Q.neg (Q.mul a d)) (Q.neg (Q.mul c b)) (Q.mul c d))
      (Q.add_eqv_congr (Q.eqv_refl _) (hneg_add (Q.mul a d) (Q.mul c b))))

/-- **Crossing LeakyReLU Triangle Soundness**:
    For `beta ≤ 1`, `beta ≤ alpha ≤ 1`, `l < 0 < u`, `l ≤ x ≤ u`,
    `alpha * x ≤ LeakyReLU(beta, x) ≤ ((u - beta*l)/(u - l)) * (x - l) + beta * l`. -/
theorem leaky_relu_triangle_sound (beta alpha l u x : Q)
    (hb1 : Q.le beta Q.one)
    (hba : Q.le beta alpha) (ha1 : Q.le alpha Q.one)
    (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u)
    (hlx : Q.le l x) (hxu : Q.le x u) :
    Q.le (Q.mul alpha x) (leakyReluQ beta x) ∧
    Q.le (leakyReluQ beta x) (leakyReluUpperLine beta l u x (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) := by
  have hlu : Q.lt l u := Q.lt_of_lt_of_le hl (Q.le_of_lt hu)
  have hdpos : 0 < (Q.sub u l).num := Q.sub_pos_of_lt hlu
  -- Lower bound: `alpha * x ≤ leakyReluQ beta x`
  have hlo : Q.le (Q.mul alpha x) (leakyReluQ beta x) := by
    unfold leakyReluQ
    if hx : 0 ≤ x.num then
      simp only [hx, ↓reduceIte]
      exact Q.le_trans (Q.mul_le_mul_of_nonneg_right hx ha1) (Q.le_of_eqv (Q.one_mul_eqv x))
    else
      simp only [hx, ↓reduceIte]
      exact Q.mul_le_mul_of_nonpos_right (Q.int_nonpos_of_not_nonneg hx) hba
  -- Upper bound
  have hup : Q.le (leakyReluQ beta x) (leakyReluUpperLine beta l u x hlu) := by
    unfold leakyReluUpperLine
    have hdiv_eq : Q.eqv (Q.mul (leakyReluUpperSlope beta l u hlu) (Q.sub x l))
                         (Q.divPos (Q.mul (Q.sub u (Q.mul beta l)) (Q.sub x l)) (Q.sub u l) hdpos) := by
      unfold leakyReluUpperSlope Q.divPos Q.mul Q.eqv Q.denInt
      dsimp only
      simp only [Int.natCast_mul]
      rw [Q.int_mul_right_comm _ ((Q.sub u l).den : Int) (Q.sub x l).num,
          Q.int_mul_right_comm _ ((Q.sub x l).den : Int) ((Q.sub u l).num.toNat : Int)]
    have hgoal_sub : Q.le (Q.sub (leakyReluQ beta x) (Q.mul beta l))
                          (Q.mul (leakyReluUpperSlope beta l u hlu) (Q.sub x l)) →
                     Q.le (leakyReluQ beta x)
                          (Q.add (Q.mul (leakyReluUpperSlope beta l u hlu) (Q.sub x l)) (Q.mul beta l)) := by
      intro hsub
      have hadd := Q.add_le_add hsub (Q.le_refl (Q.mul beta l))
      exact Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.add_sub_cancel_eqv _ _))) hadd
    apply hgoal_sub
    apply Q.le_trans _ (Q.le_of_eqv (Q.eqv_symm hdiv_eq))
    rw [le_divPos_iff hdpos]
    unfold leakyReluQ
    if hx : 0 ≤ x.num then
      simp only [hx, ↓reduceIte]
      -- Expand `(x - bl)*(u - l)` and `(u - bl)*(x - l)` via `mul_sub_sub_expand`!
      have hexpL := mul_sub_sub_expand x u (Q.mul beta l) l
      have hexpR := mul_sub_sub_expand u x (Q.mul beta l) l
      -- First terms match: `x*u + bl*l == u*x + bl*l`
      have hfirst : Q.eqv (Q.add (Q.mul x u) (Q.mul (Q.mul beta l) l))
                          (Q.add (Q.mul u x) (Q.mul (Q.mul beta l) l)) :=
        Q.add_eqv_congr (Q.mul_comm_eqv x u) (Q.eqv_refl _)
      -- Second terms: need `u*l + bl*x ≤ x*l + bl*u`!
      -- Follows from `k = bl - l ≥ 0` ⇒ `k * x ≤ k * u` ⇒ `bl*x - l*x ≤ bl*u - l*u` ⇒ add `l*x + l*u`!
      have hln : l.num ≤ 0 := Int.le_of_lt ((Q.lt_zero_iff l).mp hl)
      have hbl_ge_l : Q.le l (Q.mul beta l) :=
        Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.one_mul_eqv l)))
          (Q.mul_le_mul_of_nonpos_right hln hb1)
      have hk_nn : 0 ≤ (Q.sub (Q.mul beta l) l).num := by
        have h1 : Q.le Q.zero (Q.sub (Q.mul beta l) l) :=
          Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.sub_self_eqv_zero l)))
            (Q.sub_le_sub hbl_ge_l (Q.le_refl l))
        exact (Q.zero_le_iff _).mp h1
      have hkxu : Q.le (Q.mul (Q.sub (Q.mul beta l) l) x) (Q.mul (Q.sub (Q.mul beta l) l) u) :=
        Q.mul_le_mul_of_nonneg_left hk_nn hxu
      have hsub_dist (v : Q) :
          Q.eqv (Q.mul (Q.sub (Q.mul beta l) l) v) (Q.sub (Q.mul (Q.mul beta l) v) (Q.mul v l)) := by
        have t1 := Q.add_mul_distrib_eqv (Q.mul beta l) (Q.neg l) v
        have t2 : Q.eqv (Q.mul (Q.neg l) v) (Q.neg (Q.mul v l)) :=
          Q.eqv_trans (Q.neg_mul_eqv l v)
            (Q.eqv_of_le_and_le (Q.neg_le_neg (Q.le_of_eqv (Q.mul_comm_eqv v l)))
                                (Q.neg_le_neg (Q.le_of_eqv (Q.mul_comm_eqv l v))))
        exact Q.eqv_trans t1 (Q.add_eqv_congr (Q.eqv_refl _) t2)
      have hdiff_le : Q.le (Q.sub (Q.mul (Q.mul beta l) x) (Q.mul x l))
                           (Q.sub (Q.mul (Q.mul beta l) u) (Q.mul u l)) :=
        Q.le_trans (Q.le_of_eqv (Q.eqv_symm (hsub_dist x)))
          (Q.le_trans hkxu (Q.le_of_eqv (hsub_dist u)))
      -- Add `x*l + u*l` to both sides:
      have hadd_both := Q.add_le_add hdiff_le (Q.le_refl (Q.add (Q.mul x l) (Q.mul u l)))
      have hsimpL : Q.eqv (Q.add (Q.mul u l) (Q.mul (Q.mul beta l) x))
                          (Q.add (Q.sub (Q.mul (Q.mul beta l) x) (Q.mul x l)) (Q.add (Q.mul x l) (Q.mul u l))) := by
        have t1 := Q.eqv_symm (Q.add_assoc_eqv (Q.sub (Q.mul (Q.mul beta l) x) (Q.mul x l)) (Q.mul x l) (Q.mul u l))
        have t2 := Q.add_eqv_congr (Q.add_sub_cancel_eqv (Q.mul (Q.mul beta l) x) (Q.mul x l)) (Q.eqv_refl (Q.mul u l))
        have t3 := Q.add_comm_eqv (Q.mul (Q.mul beta l) x) (Q.mul u l)
        exact Q.eqv_symm (Q.eqv_trans t1 (Q.eqv_trans t2 t3))
      have hsimpR : Q.eqv (Q.add (Q.sub (Q.mul (Q.mul beta l) u) (Q.mul u l)) (Q.add (Q.mul x l) (Q.mul u l)))
                          (Q.add (Q.mul x l) (Q.mul (Q.mul beta l) u)) := by
        have t0 := Q.add_eqv_congr (Q.eqv_refl (Q.sub (Q.mul (Q.mul beta l) u) (Q.mul u l))) (Q.add_comm_eqv (Q.mul x l) (Q.mul u l))
        have t1 := Q.eqv_symm (Q.add_assoc_eqv (Q.sub (Q.mul (Q.mul beta l) u) (Q.mul u l)) (Q.mul u l) (Q.mul x l))
        have t2 := Q.add_eqv_congr (Q.add_sub_cancel_eqv (Q.mul (Q.mul beta l) u) (Q.mul u l)) (Q.eqv_refl (Q.mul x l))
        have t3 := Q.add_comm_eqv (Q.mul (Q.mul beta l) u) (Q.mul x l)
        exact Q.eqv_trans t0 (Q.eqv_trans t1 (Q.eqv_trans t2 t3))
      have hsecond : Q.le (Q.add (Q.mul u l) (Q.mul (Q.mul beta l) x))
                          (Q.add (Q.mul x l) (Q.mul (Q.mul beta l) u)) :=
        Q.le_trans (Q.le_of_eqv hsimpL) (Q.le_trans hadd_both (Q.le_of_eqv hsimpR))
      have hcomb := Q.add_le_add (Q.le_of_eqv hfirst) (Q.neg_le_neg hsecond)
      exact Q.le_trans (Q.le_of_eqv hexpL) (Q.le_trans hcomb (Q.le_of_eqv (Q.eqv_symm hexpR)))
    else
      simp only [hx, ↓reduceIte]
      have hxl : 0 ≤ (Q.sub x l).num := by
        have h1 : Q.le Q.zero (Q.sub x l) := by
          have hss := Q.sub_le_sub hlx (Q.le_refl l)
          exact Q.le_trans (Q.le_of_eqv (Q.eqv_symm (Q.sub_self_eqv_zero l))) hss
        exact (Q.zero_le_iff _).mp h1
      have hstep_sub : Q.eqv (Q.sub (Q.mul beta x) (Q.mul beta l)) (Q.mul beta (Q.sub x l)) :=
        Q.eqv_symm (Q.mul_sub_distrib_eqv beta x l)
      have hbeta_ul_le : Q.le (Q.mul beta (Q.sub u l)) (Q.sub u (Q.mul beta l)) := by
        have hu_nn : 0 ≤ u.num := Int.le_of_lt ((Q.zero_lt_iff u).mp hu)
        have hbu : Q.le (Q.mul beta u) u :=
          Q.le_trans (Q.mul_le_mul_of_nonneg_right hu_nn hb1) (Q.le_of_eqv (Q.one_mul_eqv u))
        have hdist := Q.mul_sub_distrib_eqv beta u l
        exact Q.le_trans (Q.le_of_eqv hdist) (Q.sub_le_sub hbu (Q.le_refl (Q.mul beta l)))
      have hmul_xl := Q.mul_le_mul_of_nonneg_right hxl hbeta_ul_le
      have hreassoc : Q.eqv (Q.mul (Q.sub (Q.mul beta x) (Q.mul beta l)) (Q.sub u l))
                            (Q.mul (Q.mul beta (Q.sub u l)) (Q.sub x l)) := by
        have h1 : Q.eqv (Q.mul (Q.sub (Q.mul beta x) (Q.mul beta l)) (Q.sub u l))
                        (Q.mul (Q.mul beta (Q.sub x l)) (Q.sub u l)) :=
          Q.eqv_of_le_and_le
            (Q.mul_le_mul_of_nonneg_right (Int.le_of_lt hdpos) (Q.le_of_eqv hstep_sub))
            (Q.mul_le_mul_of_nonneg_right (Int.le_of_lt hdpos) (Q.le_of_eqv (Q.eqv_symm hstep_sub)))
        have h2 : Q.eqv (Q.mul (Q.mul beta (Q.sub x l)) (Q.sub u l))
                        (Q.mul (Q.mul beta (Q.sub u l)) (Q.sub x l)) :=
          Q.eqv_trans (Q.mul_assoc_eqv beta (Q.sub x l) (Q.sub u l))
            (Q.eqv_trans
              (Q.eqv_of_le_and_le
                (Q.le_of_eqv (by
                  unfold Q.eqv Q.mul Q.denInt; dsimp only; simp only [Int.natCast_mul]
                  rw [Int.mul_comm (Q.sub x l).num (Q.sub u l).num,
                      Int.mul_comm ((Q.sub x l).den : Int) ((Q.sub u l).den : Int)]))
                (Q.le_of_eqv (by
                  unfold Q.eqv Q.mul Q.denInt; dsimp only; simp only [Int.natCast_mul]
                  rw [Int.mul_comm (Q.sub u l).num (Q.sub x l).num,
                      Int.mul_comm ((Q.sub u l).den : Int) ((Q.sub x l).den : Int)])))
              (Q.eqv_symm (Q.mul_assoc_eqv beta (Q.sub u l) (Q.sub x l))))
        exact Q.eqv_trans h1 h2
      exact Q.le_trans (Q.le_of_eqv hreassoc) hmul_xl
  exact ⟨hlo, hup⟩

/-! ### Symbolic Linear Expressions, Back-Substitution & `RelLens` Skip Cancellation (`CF4`) -/

/-- Symbolic affine linear form `c₀ + ∑ aᵢ xᵢ`. -/
structure LinExpr where
  coeffs : List Q
  bias : Q
deriving Repr

/-- Exact evaluation of a symbolic linear expression at concrete vector `xs`. -/
def evalLin (e : LinExpr) (xs : List Q) : Q :=
  RatInterval.dotAffineEval e.coeffs xs e.bias

/-- Concretize a symbolic linear expression over input box `ivs` via `CF1`. -/
def concretizeLin (e : LinExpr) (ivs : List RatInterval) : RatInterval :=
  RatInterval.dotAffineInterval e.coeffs e.bias ivs

theorem concretizeLin_sound (e : LinExpr) (ivs : List RatInterval) (xs : List Q)
    (hxs : RatInterval.allContains ivs xs) :
    (concretizeLin e ivs).contains (evalLin e xs) :=
  RatInterval.cf1_dot_affine_sound e.coeffs e.bias ivs xs hxs

/-- Scale a linear form by scalar `c`. -/
def scaleLin (c : Q) (e : LinExpr) : LinExpr :=
  ⟨e.coeffs.map (Q.mul c), Q.mul c e.bias⟩

/-- Zip-add two coefficient lists (structurally recursive, 0 axioms). -/
def zipAdd : List Q → List Q → List Q
  | [], bs => bs
  | a :: as, [] => a :: as
  | a :: as, b :: bs => Q.add a b :: zipAdd as bs

/-- Zip-subtract two coefficient lists (structurally recursive, 0 axioms). -/
def zipSub : List Q → List Q → List Q
  | [], bs => bs.map Q.neg
  | a :: as, [] => a :: as
  | a :: as, b :: bs => Q.sub a b :: zipSub as bs

/-- Symbolic addition of two linear forms. -/
def addLin (e1 e2 : LinExpr) : LinExpr :=
  ⟨zipAdd e1.coeffs e2.coeffs, Q.add e1.bias e2.bias⟩

/-- Symbolic subtraction of two linear forms (`RelLens` relational difference). -/
def subLin (e1 e2 : LinExpr) : LinExpr :=
  ⟨zipSub e1.coeffs e2.coeffs, Q.sub e1.bias e2.bias⟩

theorem dotProd_map_mul (c : Q) :
    ∀ (ws xs : List Q),
      Q.eqv (RatInterval.dotProd (ws.map (Q.mul c)) xs) (Q.mul c (RatInterval.dotProd ws xs))
  | [], _ => by
      unfold RatInterval.dotProd
      exact Q.eqv_symm (Q.mul_zero_eqv c)
  | _ :: _, [] => by
      unfold RatInterval.dotProd
      exact Q.eqv_symm (Q.mul_zero_eqv c)
  | w :: ws, x :: xs => by
      unfold RatInterval.dotProd
      have hih := dotProd_map_mul c ws xs
      have hhead : Q.eqv (Q.mul (Q.mul c w) x) (Q.mul c (Q.mul w x)) := Q.mul_assoc_eqv c w x
      have hsum := Q.add_eqv_congr hhead hih
      exact Q.eqv_trans hsum (Q.eqv_symm (Q.mul_add_distrib_eqv c _ _))

theorem scaleLin_eval_eqv (c : Q) (e : LinExpr) (xs : List Q) :
    Q.eqv (evalLin (scaleLin c e) xs) (Q.mul c (evalLin e xs)) := by
  unfold evalLin scaleLin RatInterval.dotAffineEval
  have hdot := dotProd_map_mul c e.coeffs xs
  have hsum := Q.add_eqv_congr hdot (Q.eqv_refl (Q.mul c e.bias))
  exact Q.eqv_trans hsum (Q.eqv_symm (Q.mul_add_distrib_eqv c _ _))

/-- Split-sign symbolic back-substitution of a linear bound pair `(e_lo, e_hi)` through scalar weight `w`. -/
def backsubScalar (w : Q) (e_lo e_hi : LinExpr) : LinExpr × LinExpr :=
  if 0 ≤ w.num then
    (scaleLin w e_lo, scaleLin w e_hi)
  else
    (scaleLin w e_hi, scaleLin w e_lo)

/-- **Symbolic Back-Substitution Soundness**:
    If `evalLin e_lo xs ≤ y ≤ evalLin e_hi xs`, then back-substituting through `w`
    produces linear forms `(e_lo', e_hi')` enclosing `w * y` symbolically. -/
theorem backsub_scalar_sound (w y : Q) (e_lo e_hi : LinExpr) (xs : List Q)
    (hlo : Q.le (evalLin e_lo xs) y) (hhi : Q.le y (evalLin e_hi xs)) :
    let (r_lo, r_hi) := backsubScalar w e_lo e_hi
    Q.le (evalLin r_lo xs) (Q.mul w y) ∧ Q.le (Q.mul w y) (evalLin r_hi xs) := by
  unfold backsubScalar
  if hw : 0 ≤ w.num then
    simp only [hw, ↓reduceIte]
    have h1 := Q.mul_le_mul_of_nonneg_left hw hlo
    have h2 := Q.mul_le_mul_of_nonneg_left hw hhi
    exact ⟨Q.le_trans (Q.le_of_eqv (scaleLin_eval_eqv w e_lo xs)) h1,
           Q.le_trans h2 (Q.le_of_eqv (Q.eqv_symm (scaleLin_eval_eqv w e_hi xs)))⟩
  else
    simp only [hw, ↓reduceIte]
    have hwn : w.num ≤ 0 := Q.int_nonpos_of_not_nonneg hw
    have h1 := Q.mul_le_mul_of_nonpos_left hwn hhi
    have h2 := Q.mul_le_mul_of_nonpos_left hwn hlo
    exact ⟨Q.le_trans (Q.le_of_eqv (scaleLin_eval_eqv w e_hi xs)) h1,
           Q.le_trans h2 (Q.le_of_eqv (Q.eqv_symm (scaleLin_eval_eqv w e_lo xs)))⟩

/-- **CF4 (`RelLens` Residual Skip Cancellation, closing BUG4)**:
    On `x - x` for `x ∈ [l, u]` with `l < u`, symbolic relational subtraction `subLin`
    concretizes to exact `[0, 0]` (`width = 0`), strictly tighter than IBP width `2*(u - l) > 0`. -/
theorem cf4_rellens_skip_cancellation (l u x : Q)
    (hlu : Q.lt l u) (hx : (RatInterval.mk l u).contains x) :
    let idExpr : LinExpr := ⟨[Q.one], Q.zero⟩
    let relIv := concretizeLin (subLin idExpr idExpr) [RatInterval.mk l u]
    let ibpIv := RatInterval.sub (RatInterval.mk l u) (RatInterval.mk l u)
    relIv.contains (Q.sub x x) ∧ Q.eqv relIv.width Q.zero ∧ Q.lt relIv.width ibpIv.width := by
  dsimp only
  have hrel_zero : Q.eqv (concretizeLin (subLin ⟨[Q.one], Q.zero⟩ ⟨[Q.one], Q.zero⟩) [⟨l, u⟩]).lo Q.zero ∧
                   Q.eqv (concretizeLin (subLin ⟨[Q.one], Q.zero⟩ ⟨[Q.one], Q.zero⟩) [⟨l, u⟩]).hi Q.zero := by
    change Q.eqv (Q.add (Q.add (Q.add (Q.add (Q.mul Q.zero l) (Q.mul Q.zero u)) Q.zero) Q.zero) Q.zero) Q.zero ∧
           Q.eqv (Q.add (Q.add (Q.add (Q.add (Q.mul Q.zero u) (Q.mul Q.zero l)) Q.zero) Q.zero) Q.zero) Q.zero
    have hzeroPair (a b : Q) :
        Q.eqv (Q.add (Q.add (Q.add (Q.add (Q.mul Q.zero a) (Q.mul Q.zero b)) Q.zero) Q.zero) Q.zero) Q.zero :=
      Q.eqv_trans (Q.add_zero_eqv _)
        (Q.eqv_trans (Q.add_zero_eqv _)
          (Q.eqv_trans (Q.add_zero_eqv _)
            (Q.eqv_trans (Q.add_eqv_congr (Q.zero_mul_eqv a) (Q.zero_mul_eqv b)) (Q.add_zero_eqv Q.zero))))
    exact ⟨hzeroPair l u, hzeroPair u l⟩
  have hsubx : Q.eqv (Q.sub x x) Q.zero := Q.sub_self_eqv_zero x
  have hcont : (concretizeLin (subLin ⟨[Q.one], Q.zero⟩ ⟨[Q.one], Q.zero⟩) [⟨l, u⟩]).contains (Q.sub x x) :=
    ⟨Q.le_of_eqv (Q.eqv_trans hrel_zero.1 (Q.eqv_symm hsubx)),
     Q.le_of_eqv (Q.eqv_trans hsubx (Q.eqv_symm hrel_zero.2))⟩
  have hwid_zero : Q.eqv (concretizeLin (subLin ⟨[Q.one], Q.zero⟩ ⟨[Q.one], Q.zero⟩) [⟨l, u⟩]).width Q.zero := by
    unfold RatInterval.width
    have hzz : Q.eqv (Q.sub Q.zero Q.zero) Q.zero := Q.sub_self_eqv_zero Q.zero
    have h1 := Q.sub_le_sub (Q.le_of_eqv hrel_zero.2) (Q.le_of_eqv (Q.eqv_symm hrel_zero.1))
    have h2 := Q.sub_le_sub (Q.le_of_eqv (Q.eqv_symm hrel_zero.2)) (Q.le_of_eqv hrel_zero.1)
    exact Q.eqv_of_le_and_le (Q.le_trans h1 (Q.le_of_eqv hzz)) (Q.le_trans (Q.le_of_eqv (Q.eqv_symm hzz)) h2)
  have hibp_pos : Q.lt Q.zero (RatInterval.sub ⟨l, u⟩ ⟨l, u⟩).width := by
    -- `ibpIv = [l - u, u - l]`; since `l < u`, `0 < u - l` and `l - u < 0`, so `0 < (u - l) - (l - u)`!
    have hpos_ul : Q.lt Q.zero (Q.sub u l) := (Q.zero_lt_iff _).mpr (Q.sub_pos_of_lt hlu)
    have hneg_lu : Q.le (Q.sub l u) Q.zero := by
      have hss := Q.sub_le_sub (Q.le_of_lt hlu) (Q.le_refl u)
      exact Q.le_trans hss (Q.le_of_eqv (Q.sub_self_eqv_zero u))
    have hle_step : Q.le (Q.sub u l) (Q.sub (Q.sub u l) (Q.sub l u)) := by
      have h1 := Q.sub_le_sub (Q.le_refl (Q.sub u l)) hneg_lu
      have hz : Q.eqv (Q.sub (Q.sub u l) Q.zero) (Q.sub u l) := by
        unfold Q.sub; exact Q.eqv_trans (Q.add_eqv_congr (Q.eqv_refl _) (by unfold Q.eqv Q.neg Q.zero Q.ofInt; simp)) (Q.add_zero_eqv _)
      exact Q.le_trans (Q.le_of_eqv (Q.eqv_symm hz)) h1
    exact Q.lt_of_lt_of_le hpos_ul hle_step
  have _ := hx
  exact ⟨hcont, hwid_zero, Q.lt_of_le_of_lt (Q.le_of_eqv hwid_zero) hibp_pos⟩

/-! ### `Conv1D` Window Lowering Soundness -/

theorem allContains_drop :
    ∀ (n : Nat) (ivs : List RatInterval) (xs : List Q),
      RatInterval.allContains ivs xs →
      RatInterval.allContains (ivs.drop n) (xs.drop n)
  | 0, _, _, h => h
  | _ + 1, [], [], _ => trivial
  | _ + 1, _ :: _, [], h => False.elim h
  | _ + 1, [], _ :: _, h => False.elim h
  | n + 1, _ :: ivs, _ :: xs, ⟨_, htail⟩ => allContains_drop n ivs xs htail

theorem allContains_take :
    ∀ (n : Nat) (ivs : List RatInterval) (xs : List Q),
      RatInterval.allContains ivs xs →
      RatInterval.allContains (ivs.take n) (xs.take n)
  | 0, _, _, _ => trivial
  | _ + 1, [], [], _ => trivial
  | _ + 1, _ :: _, [], h => False.elim h
  | _ + 1, [], _ :: _, h => False.elim h
  | n + 1, _ :: ivs, _ :: xs, ⟨hhead, htail⟩ => ⟨hhead, allContains_take n ivs xs htail⟩

/-- Concrete 1D convolution output at window position `pos`. -/
def conv1dEvalAt (kernel : List Q) (bias : Q) (signal : List Q) (pos : Nat) : Q :=
  RatInterval.dotAffineEval kernel ((signal.drop pos).take kernel.length) bias

/-- Abstract interval 1D convolution lowered to split-sign dot product. -/
def conv1dIntervalAt (kernel : List Q) (bias : Q) (ivs : List RatInterval) (pos : Nat) : RatInterval :=
  RatInterval.dotAffineInterval kernel bias ((ivs.drop pos).take kernel.length)

/-- **`Conv1D` Lowering Soundness**: sliding-window dot-product interval soundly encloses
    concrete 1D convolution at every output index `pos`. -/
theorem conv1d_lowering_sound (kernel : List Q) (bias : Q)
    (ivs : List RatInterval) (signal : List Q) (pos : Nat)
    (hxs : RatInterval.allContains ivs signal) :
    (conv1dIntervalAt kernel bias ivs pos).contains (conv1dEvalAt kernel bias signal pos) :=
  RatInterval.cf1_dot_affine_sound kernel bias _ _
    (allContains_take kernel.length _ _ (allContains_drop pos ivs signal hxs))

end CertFlow
