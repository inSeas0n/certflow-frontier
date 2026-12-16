/-
  CertFlow.OutwardInterval
  Pure-Init 100% constructive exact rational arithmetic (`Q`), rational intervals
  (`RatInterval`), outward-rounding specification, fail-closed inverted-interval
  guard, and split-sign affine transformer soundness (`CF1` closing `BUG1`).

  Zero Mathlib, zero sorryAx, zero native_decide, zero bv_decide, zero grind,
  zero Classical.choice.
-/

namespace CertFlow

/-- Constructive exact rational number with strictly positive denominator. -/
structure Q where
  num : Int
  den : Nat
  den_pos : 0 < den
deriving Repr

namespace Q

/-- Denominator cast to `Int`. -/
def denInt (a : Q) : Int := (a.den : Int)

theorem denInt_pos (a : Q) : (0 : Int) < a.denInt :=
  Int.natCast_pos.mpr a.den_pos

theorem denInt_nonneg (a : Q) : (0 : Int) ≤ a.denInt :=
  Int.le_of_lt (denInt_pos a)

/-- Embed an integer as a rational. -/
def ofInt (n : Int) : Q := ⟨n, 1, Nat.zero_lt_one⟩

/-- Construct a rational from integer numerator and positive natural denominator. -/
def mkPos (n : Int) (d : Nat) (hd : 0 < d := by decide) : Q := ⟨n, d, hd⟩

def zero : Q := ofInt 0
def one : Q := ofInt 1

/-- Rational equivalence via exact cross-multiplication. -/
def eqv (a b : Q) : Prop := a.num * b.denInt = b.num * a.denInt

/-- Rational non-strict ordering via exact cross-multiplication. -/
def le (a b : Q) : Prop := a.num * b.denInt ≤ b.num * a.denInt

/-- Rational strict ordering via exact cross-multiplication. -/
def lt (a b : Q) : Prop := a.num * b.denInt < b.num * a.denInt

instance instDecidableEqv (a b : Q) : Decidable (eqv a b) :=
  inferInstanceAs (Decidable (a.num * b.denInt = b.num * a.denInt))

instance instDecidableLe (a b : Q) : Decidable (le a b) :=
  inferInstanceAs (Decidable (a.num * b.denInt ≤ b.num * a.denInt))

instance instDecidableLt (a b : Q) : Decidable (lt a b) :=
  inferInstanceAs (Decidable (a.num * b.denInt < b.num * a.denInt))

/-- Boolean ordering helpers. -/
def ble (a b : Q) : Bool := decide (le a b)
def blt (a b : Q) : Bool := decide (lt a b)
def beqv (a b : Q) : Bool := decide (eqv a b)

/-- Negation. -/
def neg (a : Q) : Q := ⟨-a.num, a.den, a.den_pos⟩

/-- Addition. -/
def add (a b : Q) : Q :=
  ⟨a.num * b.denInt + b.num * a.denInt, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Subtraction. -/
def sub (a b : Q) : Q := add a (neg b)

/-- Multiplication. -/
def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

theorem toNat_pos_of_pos {z : Int} (hz : 0 < z) : 0 < z.toNat :=
  match z, hz with
  | Int.ofNat 0, h => False.elim (Int.lt_irrefl 0 h)
  | Int.ofNat (k + 1), _ => Nat.succ_pos k
  | Int.negSucc k, h =>
      False.elim (Int.not_lt.mpr (Int.le_of_lt (Int.negSucc_lt_zero k)) h)

theorem ofNat_toNat_of_pos {z : Int} (hz : 0 < z) : ((z.toNat : Nat) : Int) = z :=
  Int.toNat_of_nonneg (Int.le_of_lt hz)

/-- Exact division by a strictly positive rational. -/
def divPos (a b : Q) (hb : 0 < b.num) : Q :=
  ⟨a.num * b.denInt, a.den * b.num.toNat, Nat.mul_pos a.den_pos (toNat_pos_of_pos hb)⟩

/-- Structurally recursive fuel-bounded Euclidean GCD (0 axioms, 0 Classical.choice). -/
def gcdFuel : Nat → Nat → Nat → Nat
  | 0, _, _ => 1
  | fuel + 1, a, b => if b == 0 then a else gcdFuel fuel b (a % b)

/-- Reduce fraction by GCD while preserving positive denominator (100% constructive, 0 Classical.choice). -/
def reduce (a : Q) : Q :=
  let g := gcdFuel 256 a.num.natAbs a.den
  if hg : 0 < g ∧ a.num % (g : Int) = 0 ∧ a.den % g = 0 then
    ⟨a.num / (g : Int), a.den / g,
      Nat.div_pos (Nat.le_of_dvd a.den_pos (Nat.dvd_of_mod_eq_zero hg.2.2)) hg.1⟩
  else
    a

/-- Maximum of two rationals. -/
def max (a b : Q) : Q := if le b a then a else b

/-- Minimum of two rationals. -/
def min (a b : Q) : Q := if le a b then a else b

/-- Absolute value of a rational. -/
def abs (a : Q) : Q := if 0 ≤ a.num then a else neg a

/-- Positive part `max(w, 0)`. -/
def posPart (w : Q) : Q := if 0 ≤ w.num then w else zero

/-- Negative part `min(w, 0)`. -/
def negPart (w : Q) : Q := if 0 ≤ w.num then zero else w

/-! ### Constructive 0-Classical.choice Integer & Rational Lemmas -/

theorem int_mul_right_comm (a b c : Int) : a * b * c = a * c * b := by
  rw [Int.mul_assoc, Int.mul_comm b c, ← Int.mul_assoc]

theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← Int.mul_assoc, Int.mul_comm a b, Int.mul_assoc]

theorem int_mul_mul_mul_comm (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) := by
  rw [Int.mul_assoc, int_mul_left_comm b c d, ← Int.mul_assoc]

theorem int_le_of_mul_pos_right {a b d : Int} (hd : 0 < d) (h : a * d ≤ b * d) : a ≤ b := by
  match Int.decLt b a with
  | isFalse hnot => exact Int.not_lt.mp hnot
  | isTrue hlt =>
      have hmul : b * d < a * d := Int.mul_lt_mul_of_pos_right hlt hd
      exact False.elim (Int.not_lt.mpr h hmul)

theorem int_lt_of_mul_pos_right {a b d : Int} (hd : 0 < d) (h : a * d < b * d) : a < b := by
  match Int.decLe b a with
  | isFalse hnot => exact Int.not_le.mp hnot
  | isTrue hge =>
      have hmul : b * d ≤ a * d := Int.mul_le_mul_of_nonneg_right hge (Int.le_of_lt hd)
      exact False.elim (Int.not_lt.mpr hmul h)

theorem int_eq_of_mul_pos_right {a b d : Int} (hd : 0 < d) (h : a * d = b * d) : a = b :=
  Int.le_antisymm
    (int_le_of_mul_pos_right hd (Int.le_of_eq h))
    (int_le_of_mul_pos_right hd (Int.le_of_eq h.symm))

theorem int_nonpos_of_not_nonneg {z : Int} (h : ¬ (0 ≤ z)) : z ≤ 0 :=
  Int.le_of_lt (Int.not_le.mp h)

theorem int_neg_nonneg_of_nonpos {z : Int} (h : z ≤ 0) : 0 ≤ -z := by
  have h1 := Int.neg_le_neg h
  rw [Int.neg_zero] at h1
  exact h1

theorem eqv_refl (a : Q) : eqv a a := rfl

theorem eqv_symm {a b : Q} (h : eqv a b) : eqv b a := h.symm

theorem eqv_of_le_and_le {a b : Q} (h1 : le a b) (h2 : le b a) : eqv a b :=
  Int.le_antisymm h1 h2

theorem eqv_trans {a b c : Q} (hab : eqv a b) (hbc : eqv b c) : eqv a c := by
  unfold eqv at *
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have h1 : a.num * c.denInt * b.denInt = c.num * a.denInt * b.denInt := by
    calc a.num * c.denInt * b.denInt
        = (a.num * b.denInt) * c.denInt := int_mul_right_comm _ _ _
      _ = (b.num * a.denInt) * c.denInt := by rw [hab]
      _ = (b.num * c.denInt) * a.denInt := int_mul_right_comm _ _ _
      _ = (c.num * b.denInt) * a.denInt := by rw [hbc]
      _ = c.num * a.denInt * b.denInt := int_mul_right_comm _ _ _
  exact int_eq_of_mul_pos_right hb h1

theorem le_refl (a : Q) : le a a := Int.le_refl _

theorem le_of_eqv {a b : Q} (h : eqv a b) : le a b := Int.le_of_eq h

theorem le_of_lt {a b : Q} (h : lt a b) : le a b := Int.le_of_lt h

theorem le_trans {a b c : Q} (hab : le a b) (hbc : le b c) : le a c := by
  unfold le at *
  have ha : (0 : Int) ≤ a.denInt := denInt_nonneg a
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) ≤ c.denInt := denInt_nonneg c
  have h1 : (a.num * b.denInt) * c.denInt ≤ (b.num * a.denInt) * c.denInt :=
    Int.mul_le_mul_of_nonneg_right hab hc
  have h2 : (b.num * c.denInt) * a.denInt ≤ (c.num * b.denInt) * a.denInt :=
    Int.mul_le_mul_of_nonneg_right hbc ha
  have hr1 : a.num * c.denInt * b.denInt = (a.num * b.denInt) * c.denInt := int_mul_right_comm _ _ _
  have hr2 : (b.num * a.denInt) * c.denInt = (b.num * c.denInt) * a.denInt := int_mul_right_comm _ _ _
  have hr3 : (c.num * b.denInt) * a.denInt = c.num * a.denInt * b.denInt := int_mul_right_comm _ _ _
  exact int_le_of_mul_pos_right hb (by rw [hr1, ← hr3]; exact Int.le_trans h1 (by rw [hr2]; exact h2))

theorem lt_of_lt_of_le {a b c : Q} (hab : lt a b) (hbc : le b c) : lt a c := by
  unfold lt le at *
  have ha : (0 : Int) < a.denInt := denInt_pos a
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) < c.denInt := denInt_pos c
  have h1 : (a.num * b.denInt) * c.denInt < (b.num * a.denInt) * c.denInt :=
    Int.mul_lt_mul_of_pos_right hab hc
  have h2 : (b.num * c.denInt) * a.denInt ≤ (c.num * b.denInt) * a.denInt :=
    Int.mul_le_mul_of_nonneg_right hbc (Int.le_of_lt ha)
  have hr1 : a.num * c.denInt * b.denInt = (a.num * b.denInt) * c.denInt := int_mul_right_comm _ _ _
  have hr2 : (b.num * a.denInt) * c.denInt = (b.num * c.denInt) * a.denInt := int_mul_right_comm _ _ _
  have hr3 : (c.num * b.denInt) * a.denInt = c.num * a.denInt * b.denInt := int_mul_right_comm _ _ _
  exact int_lt_of_mul_pos_right hb (by rw [hr1, ← hr3]; exact Int.lt_of_lt_of_le h1 (by rw [hr2]; exact h2))

theorem lt_of_le_of_lt {a b c : Q} (hab : le a b) (hbc : lt b c) : lt a c := by
  unfold lt le at *
  have ha : (0 : Int) < a.denInt := denInt_pos a
  have hb : (0 : Int) < b.denInt := denInt_pos b
  have hc : (0 : Int) < c.denInt := denInt_pos c
  have h1 : (a.num * b.denInt) * c.denInt ≤ (b.num * a.denInt) * c.denInt :=
    Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hc)
  have h2 : (b.num * c.denInt) * a.denInt < (c.num * b.denInt) * a.denInt :=
    Int.mul_lt_mul_of_pos_right hbc ha
  have hr1 : a.num * c.denInt * b.denInt = (a.num * b.denInt) * c.denInt := int_mul_right_comm _ _ _
  have hr2 : (b.num * a.denInt) * c.denInt = (b.num * c.denInt) * a.denInt := int_mul_right_comm _ _ _
  have hr3 : (c.num * b.denInt) * a.denInt = c.num * a.denInt * b.denInt := int_mul_right_comm _ _ _
  exact int_lt_of_mul_pos_right hb (by rw [hr1, ← hr3]; exact Int.lt_of_le_of_lt h1 (by rw [hr2]; exact h2))

theorem le_zero_iff (a : Q) : le a zero ↔ a.num ≤ 0 := by
  unfold le zero ofInt denInt
  simp

theorem zero_le_iff (a : Q) : le zero a ↔ 0 ≤ a.num := by
  unfold le zero ofInt denInt
  simp

theorem lt_zero_iff (a : Q) : lt a zero ↔ a.num < 0 := by
  unfold lt zero ofInt denInt
  simp

theorem zero_lt_iff (a : Q) : lt zero a ↔ 0 < a.num := by
  unfold lt zero ofInt denInt
  simp

theorem eqv_reduce (a : Q) : eqv (reduce a) a := by
  unfold reduce
  dsimp only
  let g := gcdFuel 256 a.num.natAbs a.den
  if hg : 0 < g ∧ a.num % (g : Int) = 0 ∧ a.den % g = 0 then
    simp only [g, hg]
    unfold eqv denInt
    have hdvd_num : (g : Int) ∣ a.num := Int.dvd_of_emod_eq_zero hg.2.1
    have hdvd_den : g ∣ a.den := Nat.dvd_of_mod_eq_zero hg.2.2
    have hgn : a.num / (g : Int) * (g : Int) = a.num := Int.ediv_mul_cancel hdvd_num
    have hgd : (a.den / g) * g = a.den := Nat.div_mul_cancel hdvd_den
    have hgd_int : ((a.den / g : Nat) : Int) * (g : Int) = (a.den : Int) := by
      rw [← Int.natCast_mul, hgd]
    have hgpos : (0 : Int) < (g : Int) := Int.natCast_pos.mpr hg.1
    apply int_eq_of_mul_pos_right hgpos
    calc a.num / ↑g * ↑a.den * ↑g
        = (a.num / ↑g * ↑g) * ↑a.den := int_mul_right_comm _ _ _
      _ = a.num * ↑a.den := by rw [hgn]
      _ = a.num * (↑(a.den / g) * ↑g) := by rw [hgd_int]
      _ = a.num * ↑(a.den / g) * ↑g := (Int.mul_assoc _ _ _).symm
  else
    simp only [g, hg, ↓reduceDIte]
    exact eqv_refl a

theorem neg_le_neg {a b : Q} (h : le a b) : le (neg b) (neg a) := by
  unfold le neg denInt at *
  dsimp only
  rw [Int.neg_mul, Int.neg_mul]
  exact Int.neg_le_neg h

theorem add_le_add {a b c d : Q} (hab : le a b) (hcd : le c d) : le (add a c) (add b d) := by
  unfold le add denInt at *
  simp only [Int.natCast_mul]
  have ha : (0 : Int) ≤ (a.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr a.den_pos)
  have hb : (0 : Int) ≤ (b.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr b.den_pos)
  have hc : (0 : Int) ≤ (c.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr c.den_pos)
  have hd : (0 : Int) ≤ (d.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr d.den_pos)
  have h1 : (a.num * (b.den : Int)) * ((c.den : Int) * (d.den : Int)) ≤
            (b.num * (a.den : Int)) * ((c.den : Int) * (d.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right hab (Int.mul_nonneg hc hd)
  have h2 : (c.num * (d.den : Int)) * ((a.den : Int) * (b.den : Int)) ≤
            (d.num * (c.den : Int)) * ((a.den : Int) * (b.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right hcd (Int.mul_nonneg ha hb)
  have hl : (a.num * (c.den : Int) + c.num * (a.den : Int)) * ((b.den : Int) * (d.den : Int)) =
            (a.num * (b.den : Int)) * ((c.den : Int) * (d.den : Int)) +
            (c.num * (d.den : Int)) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.add_mul]
    have t1 : a.num * (c.den : Int) * ((b.den : Int) * (d.den : Int)) =
              a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) :=
      int_mul_mul_mul_comm _ _ _ _
    have t2 : c.num * (a.den : Int) * ((b.den : Int) * (d.den : Int)) =
              c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) := by
      rw [Int.mul_comm (b.den : Int) (d.den : Int), int_mul_mul_mul_comm,
          Int.mul_comm (a.den : Int) (b.den : Int), Int.mul_comm (b.den : Int) (a.den : Int)]
    rw [t1, t2]
  have hr : (b.num * (d.den : Int) + d.num * (b.den : Int)) * ((a.den : Int) * (c.den : Int)) =
            (b.num * (a.den : Int)) * ((c.den : Int) * (d.den : Int)) +
            (d.num * (c.den : Int)) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.add_mul]
    have t1 : b.num * (d.den : Int) * ((a.den : Int) * (c.den : Int)) =
              b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) := by
      rw [int_mul_mul_mul_comm, Int.mul_comm (d.den : Int) (c.den : Int)]
    have t2 : d.num * (b.den : Int) * ((a.den : Int) * (c.den : Int)) =
              d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) := by
      rw [Int.mul_comm (a.den : Int) (c.den : Int), int_mul_mul_mul_comm,
          Int.mul_comm (b.den : Int) (a.den : Int)]
    rw [t1, t2]
  rw [hl, hr]
  exact Int.add_le_add h1 h2

theorem add_eqv_congr {a b c d : Q} (hab : eqv a b) (hcd : eqv c d) :
    eqv (add a c) (add b d) :=
  eqv_of_le_and_le
    (add_le_add (le_of_eqv hab) (le_of_eqv hcd))
    (add_le_add (le_of_eqv (eqv_symm hab)) (le_of_eqv (eqv_symm hcd)))

theorem sub_le_sub {a b c d : Q} (hab : le a b) (hdc : le d c) : le (sub a c) (sub b d) :=
  add_le_add hab (neg_le_neg hdc)

theorem add_zero_eqv (a : Q) : eqv (add a zero) a := by
  unfold eqv add zero ofInt denInt
  simp

theorem zero_add_eqv (a : Q) : eqv (add zero a) a := by
  unfold eqv add zero ofInt denInt
  simp

theorem add_comm_eqv (a b : Q) : eqv (add a b) (add b a) := by
  unfold eqv add denInt
  simp only [Int.natCast_mul]
  rw [Int.add_comm (a.num * ↑b.den), Int.mul_comm (↑b.den) (↑a.den)]

theorem add_assoc_eqv (a b c : Q) : eqv (add (add a b) c) (add a (add b c)) := by
  unfold eqv add denInt
  dsimp only
  simp only [Int.natCast_mul, Int.add_mul]
  have h1 : a.num * ↑b.den * ↑c.den * (↑a.den * (↑b.den * ↑c.den)) =
            a.num * (↑b.den * ↑c.den) * (↑a.den * ↑b.den * ↑c.den) := by
    rw [Int.mul_assoc a.num ↑b.den ↑c.den, Int.mul_assoc ↑a.den ↑b.den ↑c.den]
  have h2 : b.num * ↑a.den * ↑c.den * (↑a.den * (↑b.den * ↑c.den)) =
            b.num * ↑c.den * ↑a.den * (↑a.den * ↑b.den * ↑c.den) := by
    rw [int_mul_right_comm b.num ↑a.den ↑c.den, Int.mul_assoc ↑a.den ↑b.den ↑c.den]
  have h3 : c.num * (↑a.den * ↑b.den) * (↑a.den * (↑b.den * ↑c.den)) =
            c.num * ↑b.den * ↑a.den * (↑a.den * ↑b.den * ↑c.den) := by
    rw [Int.mul_comm ↑a.den ↑b.den, ← Int.mul_assoc c.num ↑b.den ↑a.den,
        Int.mul_comm ↑b.den ↑a.den, Int.mul_assoc ↑a.den ↑b.den ↑c.den]
  rw [h1, h2, h3, Int.add_assoc]

theorem mul_comm_eqv (a b : Q) : eqv (mul a b) (mul b a) := by
  unfold eqv mul denInt
  simp only [Int.natCast_mul]
  rw [Int.mul_comm a.num b.num, Int.mul_comm (↑a.den) (↑b.den)]

theorem mul_zero_eqv (a : Q) : eqv (mul a zero) zero := by
  unfold eqv mul zero ofInt denInt
  simp

theorem zero_mul_eqv (a : Q) : eqv (mul zero a) zero := by
  unfold eqv mul zero ofInt denInt
  simp

theorem one_mul_eqv (a : Q) : eqv (mul one a) a := by
  unfold eqv mul one ofInt denInt
  simp

theorem mul_one_eqv (a : Q) : eqv (mul a one) a := by
  unfold eqv mul one ofInt denInt
  simp

theorem mul_assoc_eqv (a b c : Q) : eqv (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eqv mul denInt
  dsimp only
  simp only [Int.natCast_mul]
  rw [Int.mul_assoc a.num b.num c.num, Int.mul_assoc (a.den : Int) (b.den : Int) (c.den : Int)]

theorem mul_le_mul_of_nonneg_left {w x y : Q} (hw : 0 ≤ w.num) (hxy : le x y) :
    le (mul w x) (mul w y) := by
  unfold le mul denInt at *
  simp only [Int.natCast_mul]
  have hwd : (0 : Int) ≤ (w.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr w.den_pos)
  have hmul : (x.num * (y.den : Int)) * (w.num * (w.den : Int)) ≤
              (y.num * (x.den : Int)) * (w.num * (w.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right hxy (Int.mul_nonneg hw hwd)
  have hl : w.num * x.num * ((w.den : Int) * (y.den : Int)) =
            (x.num * (y.den : Int)) * (w.num * (w.den : Int)) := by
    rw [Int.mul_comm w.num x.num, Int.mul_comm (w.den : Int) (y.den : Int), int_mul_mul_mul_comm]
  have hr : w.num * y.num * ((w.den : Int) * (x.den : Int)) =
            (y.num * (x.den : Int)) * (w.num * (w.den : Int)) := by
    rw [Int.mul_comm w.num y.num, Int.mul_comm (w.den : Int) (x.den : Int), int_mul_mul_mul_comm]
  rw [hl, hr]
  exact hmul

theorem mul_le_mul_of_nonpos_left {w x y : Q} (hw : w.num ≤ 0) (hxy : le x y) :
    le (mul w y) (mul w x) := by
  have hneg : 0 ≤ (neg w).num := int_neg_nonneg_of_nonpos hw
  have h1 : le (mul (neg w) x) (mul (neg w) y) := mul_le_mul_of_nonneg_left hneg hxy
  have h2 := neg_le_neg h1
  have hnw1 : eqv (mul w y) (neg (mul (neg w) y)) := by
    unfold eqv mul neg denInt
    dsimp only
    simp only [Int.neg_mul, Int.neg_neg]
  have hnw2 : eqv (neg (mul (neg w) x)) (mul w x) := by
    unfold eqv mul neg denInt
    dsimp only
    simp only [Int.neg_mul, Int.neg_neg]
  exact le_trans (le_of_eqv hnw1) (le_trans h2 (le_of_eqv hnw2))

theorem mul_le_mul_of_nonneg_right {a b x : Q} (hx : 0 ≤ x.num) (hab : le a b) :
    le (mul a x) (mul b x) :=
  le_trans (le_of_eqv (mul_comm_eqv a x))
    (le_trans (mul_le_mul_of_nonneg_left hx hab) (le_of_eqv (mul_comm_eqv x b)))

theorem mul_le_mul_of_nonpos_right {a b x : Q} (hx : x.num ≤ 0) (hab : le a b) :
    le (mul b x) (mul a x) :=
  le_trans (le_of_eqv (mul_comm_eqv b x))
    (le_trans (mul_le_mul_of_nonpos_left hx hab) (le_of_eqv (mul_comm_eqv x a)))

theorem le_max_left (a b : Q) : le a (max a b) := by
  unfold max
  if h : le b a then
    simp only [h, ↓reduceIte]
    exact le_refl a
  else
    simp only [h, ↓reduceIte]
    exact Int.le_of_lt (Int.not_le.mp h)

theorem le_max_right (a b : Q) : le b (max a b) := by
  unfold max
  if h : le b a then
    simp only [h, ↓reduceIte]
  else
    simp only [h, ↓reduceIte]; exact le_refl b

theorem max_le {a b c : Q} (ha : le a c) (hb : le b c) : le (max a b) c := by
  unfold max
  if h : le b a then
    simp only [h, ↓reduceIte]; exact ha
  else
    simp only [h, ↓reduceIte]; exact hb

theorem abs_nonneg (a : Q) : 0 ≤ (abs a).num := by
  unfold abs
  if h : 0 ≤ a.num then
    simp only [h, ↓reduceIte]
  else
    simp only [h, ↓reduceIte]
    exact int_neg_nonneg_of_nonpos (int_nonpos_of_not_nonneg h)

theorem neg_abs_le (a : Q) : le (neg (abs a)) a := by
  unfold abs
  if h : 0 ≤ a.num then
    simp only [h, ↓reduceIte]
    unfold le neg denInt
    dsimp only
    have hd : (0 : Int) ≤ (a.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr a.den_pos)
    have hneg : -a.num ≤ 0 := by
      have t := Int.neg_le_neg h; rw [Int.neg_zero] at t; exact t
    exact Int.mul_le_mul_of_nonneg_right (Int.le_trans hneg h) hd
  else
    simp only [h, ↓reduceIte]
    unfold le neg denInt
    dsimp only
    simp only [Int.neg_neg]
    exact Int.le_refl _

theorem le_abs (a : Q) : le a (abs a) := by
  unfold abs
  if h : 0 ≤ a.num then
    simp only [h, ↓reduceIte]; exact le_refl a
  else
    simp only [h, ↓reduceIte]
    unfold le neg denInt
    dsimp only
    have hd : (0 : Int) ≤ (a.den : Int) := Int.le_of_lt (Int.natCast_pos.mpr a.den_pos)
    have hnp : a.num ≤ 0 := int_nonpos_of_not_nonneg h
    have hnn : 0 ≤ -a.num := int_neg_nonneg_of_nonpos hnp
    exact Int.mul_le_mul_of_nonneg_right (Int.le_trans hnp hnn) hd

theorem abs_le_of_bounds {a m : Q} (hlo : le (neg m) a) (hhi : le a m) : le (abs a) m := by
  unfold abs
  if h : 0 ≤ a.num then
    simp only [h, ↓reduceIte]; exact hhi
  else
    simp only [h, ↓reduceIte]
    have h1 := neg_le_neg hlo
    have hnn : eqv (neg (neg m)) m := by unfold eqv neg; simp
    exact le_trans h1 (le_of_eqv hnn)

theorem sub_self_eqv_zero (a : Q) : eqv (sub a a) zero := by
  unfold eqv sub add neg zero ofInt denInt
  dsimp only
  rw [Int.neg_mul, Int.add_right_neg, Int.zero_mul, Int.zero_mul]

theorem sub_pos_of_lt {a b : Q} (h : lt a b) : 0 < (sub b a).num := by
  unfold lt at h
  unfold sub add neg
  dsimp only
  rw [Int.neg_mul, ← Int.sub_eq_add_neg]
  exact Int.sub_pos.mpr h

theorem add_sub_cancel_eqv (a b : Q) : eqv (add (sub a b) b) a := by
  unfold eqv sub add neg denInt
  dsimp only
  simp only [Int.natCast_mul, Int.add_mul, Int.neg_mul]
  have h1 : a.num * ↑b.den * ↑b.den * ↑a.den = a.num * (↑a.den * ↑b.den * ↑b.den) := by
    rw [Int.mul_assoc a.num ↑b.den ↑b.den, Int.mul_assoc a.num (↑b.den * ↑b.den) ↑a.den,
        Int.mul_comm (↑b.den * ↑b.den) ↑a.den, ← Int.mul_assoc ↑a.den ↑b.den ↑b.den]
  have h2 : b.num * ↑a.den * ↑b.den * ↑a.den = b.num * (↑a.den * ↑b.den) * ↑a.den := by
    rw [Int.mul_assoc b.num ↑a.den ↑b.den]
  rw [h1, h2, Int.add_assoc, Int.add_left_neg, Int.add_zero]

theorem mul_add_distrib_eqv (a b c : Q) : eqv (mul a (add b c)) (add (mul a b) (mul a c)) := by
  unfold eqv mul add denInt
  dsimp only
  simp only [Int.natCast_mul, Int.mul_add, Int.add_mul]
  have h1 : a.num * (b.num * ↑c.den) * (↑a.den * ↑b.den * (↑a.den * ↑c.den)) =
            a.num * b.num * (↑a.den * ↑c.den) * (↑a.den * (↑b.den * ↑c.den)) := by
    rw [← Int.mul_assoc a.num b.num ↑c.den, Int.mul_assoc (a.num * b.num),
        Int.mul_comm (↑a.den * ↑b.den) (↑a.den * ↑c.den),
        int_mul_left_comm ↑c.den (↑a.den * ↑c.den) (↑a.den * ↑b.den),
        Int.mul_comm ↑c.den (↑a.den * ↑b.den), Int.mul_assoc ↑a.den ↑b.den ↑c.den,
        ← Int.mul_assoc]
  have h2 : a.num * (c.num * ↑b.den) * (↑a.den * ↑b.den * (↑a.den * ↑c.den)) =
            a.num * c.num * (↑a.den * ↑b.den) * (↑a.den * (↑b.den * ↑c.den)) := by
    rw [← Int.mul_assoc a.num c.num ↑b.den, Int.mul_assoc (a.num * c.num),
        int_mul_left_comm ↑b.den (↑a.den * ↑b.den) (↑a.den * ↑c.den),
        int_mul_left_comm ↑b.den ↑a.den ↑c.den, ← Int.mul_assoc]
  rw [h1, h2]

theorem add_mul_distrib_eqv (a b c : Q) : eqv (mul (add a b) c) (add (mul a c) (mul b c)) :=
  eqv_trans (mul_comm_eqv (add a b) c)
    (eqv_trans (mul_add_distrib_eqv c a b)
      (add_eqv_congr (mul_comm_eqv c a) (mul_comm_eqv c b)))

theorem mul_neg_eqv (a b : Q) : eqv (mul a (neg b)) (neg (mul a b)) := by
  unfold eqv mul neg denInt
  dsimp only
  simp only [Int.mul_neg]

theorem neg_mul_eqv (a b : Q) : eqv (mul (neg a) b) (neg (mul a b)) := by
  unfold eqv mul neg denInt
  dsimp only
  simp only [Int.neg_mul]

theorem mul_sub_distrib_eqv (a b c : Q) : eqv (mul a (sub b c)) (sub (mul a b) (mul a c)) := by
  unfold sub
  exact eqv_trans (mul_add_distrib_eqv a b (neg c))
    (add_eqv_congr (eqv_refl (mul a b)) (mul_neg_eqv a c))

end Q

/-! ### Exact Rational Intervals, Fail-Closed Guards & Outward Rounding (`CF1`) -/

/-- Closed rational interval `[lo, hi]`. -/
structure RatInterval where
  lo : Q
  hi : Q
deriving Repr

namespace RatInterval

/-- An interval is valid iff `lo ≤ hi`. -/
def valid (iv : RatInterval) : Prop := Q.le iv.lo iv.hi

/-- Containment `lo ≤ x ≤ hi`. -/
def contains (iv : RatInterval) (x : Q) : Prop := Q.le iv.lo x ∧ Q.le x iv.hi

/-- Interval width `hi - lo`. -/
def width (iv : RatInterval) : Q := Q.sub iv.hi iv.lo

/-- Construct a degenerate point interval `[x, x]`. -/
def singleton (x : Q) : RatInterval := ⟨x, x⟩

/-- Fail-closed inverted-interval validator: rejects `hi < lo` (`none`). -/
def validate (iv : RatInterval) : Option RatInterval :=
  if Q.le iv.lo iv.hi then some iv else none

theorem validate_sound {iv iv' : RatInterval} (h : validate iv = some iv') :
    iv' = iv ∧ iv.valid := by
  unfold validate at h
  if hle : Q.le iv.lo iv.hi then
    simp only [hle, ↓reduceIte, Option.some.injEq] at h
    exact ⟨h.symm, hle⟩
  else
    simp only [hle, ↓reduceIte] at h
    cases h

theorem validate_rejects_inverted {iv : RatInterval} (hinv : Q.lt iv.hi iv.lo) :
    validate iv = none := by
  unfold validate
  have hnot : ¬ Q.le iv.lo iv.hi := Int.not_le.mpr hinv
  simp only [hnot, ↓reduceIte]

theorem contains_implies_valid {iv : RatInterval} {x : Q} (hx : iv.contains x) : iv.valid :=
  Q.le_trans hx.1 hx.2

theorem singleton_contains (x : Q) : (singleton x).contains x :=
  ⟨Q.le_refl x, Q.le_refl x⟩

/-- Outward-rounding specification: `[lo_out, hi_out]` encloses `[iv.lo, iv.hi]`. -/
def OutwardEncloses (iv : RatInterval) (lo_out hi_out : Q) : Prop :=
  Q.le lo_out iv.lo ∧ Q.le iv.hi hi_out

theorem outward_preserves_contains {iv : RatInterval} {lo_out hi_out x : Q}
    (hx : iv.contains x) (hout : OutwardEncloses iv lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains x :=
  ⟨Q.le_trans hout.1 hx.1, Q.le_trans hx.2 hout.2⟩

theorem outward_preserves_valid {iv : RatInterval} {lo_out hi_out : Q}
    (hv : iv.valid) (hout : OutwardEncloses iv lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).valid :=
  Q.le_trans hout.1 (Q.le_trans hv hout.2)

/-- Exact interval addition `[l1 + l2, u1 + u2]`. -/
def add (a b : RatInterval) : RatInterval :=
  ⟨Q.add a.lo b.lo, Q.add a.hi b.hi⟩

/-- Exact interval subtraction `[l1 - u2, u1 - l2]`. -/
def sub (a b : RatInterval) : RatInterval :=
  ⟨Q.sub a.lo b.hi, Q.sub a.hi b.lo⟩

theorem add_sound {a b : RatInterval} {x y : Q}
    (hx : a.contains x) (hy : b.contains y) :
    (add a b).contains (Q.add x y) :=
  ⟨Q.add_le_add hx.1 hy.1, Q.add_le_add hx.2 hy.2⟩

theorem sub_sound {a b : RatInterval} {x y : Q}
    (hx : a.contains x) (hy : b.contains y) :
    (sub a b).contains (Q.sub x y) :=
  ⟨Q.sub_le_sub hx.1 hy.2, Q.sub_le_sub hx.2 hy.1⟩

/-- Split-sign scalar affine interval transformer (`w+ * l + w- * u + b`, `w+ * u + w- * l + b`). -/
def affineStep (w b : Q) (iv : RatInterval) : RatInterval :=
  let wp := Q.posPart w
  let wm := Q.negPart w
  ⟨Q.add (Q.add (Q.mul wp iv.lo) (Q.mul wm iv.hi)) b,
   Q.add (Q.add (Q.mul wp iv.hi) (Q.mul wm iv.lo)) b⟩

/-- **CF1 (Scalar Split-Sign Affine Soundness, closing BUG1)**:
    For any `w, b, x` with `x ∈ [iv.lo, iv.hi]`, `w * x + b ∈ affineStep w b iv`. -/
theorem cf1_split_sign_affine_sound (w b x : Q) (iv : RatInterval) (hx : iv.contains x) :
    (affineStep w b iv).contains (Q.add (Q.mul w x) b) := by
  unfold affineStep contains
  dsimp only
  if hw : 0 ≤ w.num then
    have hwp : Q.posPart w = w := by unfold Q.posPart; simp only [hw, ↓reduceIte]
    have hwm : Q.negPart w = Q.zero := by unfold Q.negPart; simp only [hw, ↓reduceIte]
    rw [hwp, hwm]
    have hlo1 : Q.le (Q.mul w iv.lo) (Q.mul w x) := Q.mul_le_mul_of_nonneg_left hw hx.1
    have hhi1 : Q.le (Q.mul w x) (Q.mul w iv.hi) := Q.mul_le_mul_of_nonneg_left hw hx.2
    have hzm1 : Q.eqv (Q.add (Q.mul w iv.lo) (Q.mul Q.zero iv.hi)) (Q.mul w iv.lo) :=
      Q.eqv_trans (Q.add_eqv_congr (Q.eqv_refl _) (Q.zero_mul_eqv iv.hi)) (Q.add_zero_eqv _)
    have hzm2 : Q.eqv (Q.add (Q.mul w iv.hi) (Q.mul Q.zero iv.lo)) (Q.mul w iv.hi) :=
      Q.eqv_trans (Q.add_eqv_congr (Q.eqv_refl _) (Q.zero_mul_eqv iv.lo)) (Q.add_zero_eqv _)
    exact ⟨Q.add_le_add (Q.le_trans (Q.le_of_eqv hzm1) hlo1) (Q.le_refl b),
           Q.add_le_add (Q.le_trans hhi1 (Q.le_of_eqv (Q.eqv_symm hzm2))) (Q.le_refl b)⟩
  else
    have hwn : w.num ≤ 0 := Q.int_nonpos_of_not_nonneg hw
    have hwp : Q.posPart w = Q.zero := by unfold Q.posPart; simp only [hw, ↓reduceIte]
    have hwm : Q.negPart w = w := by unfold Q.negPart; simp only [hw, ↓reduceIte]
    rw [hwp, hwm]
    have hlo1 : Q.le (Q.mul w iv.hi) (Q.mul w x) := Q.mul_le_mul_of_nonpos_left hwn hx.2
    have hhi1 : Q.le (Q.mul w x) (Q.mul w iv.lo) := Q.mul_le_mul_of_nonpos_left hwn hx.1
    have hzm1 : Q.eqv (Q.add (Q.mul Q.zero iv.lo) (Q.mul w iv.hi)) (Q.mul w iv.hi) :=
      Q.eqv_trans (Q.add_eqv_congr (Q.zero_mul_eqv iv.lo) (Q.eqv_refl _)) (Q.zero_add_eqv _)
    have hzm2 : Q.eqv (Q.add (Q.mul Q.zero iv.hi) (Q.mul w iv.lo)) (Q.mul w iv.lo) :=
      Q.eqv_trans (Q.add_eqv_congr (Q.zero_mul_eqv iv.hi) (Q.eqv_refl _)) (Q.zero_add_eqv _)
    exact ⟨Q.add_le_add (Q.le_trans (Q.le_of_eqv hzm1) hlo1) (Q.le_refl b),
           Q.add_le_add (Q.le_trans hhi1 (Q.le_of_eqv (Q.eqv_symm hzm2))) (Q.le_refl b)⟩

/-- **CF1 Outward-Rounded Soundness**: any hardware/software outward rounding of
    `affineStep` preserves containment of `w * x + b`. -/
theorem cf1_outward_affine_sound (w b x lo_out hi_out : Q) (iv : RatInterval)
    (hx : iv.contains x)
    (hout : OutwardEncloses (affineStep w b iv) lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains (Q.add (Q.mul w x) b) :=
  outward_preserves_contains (cf1_split_sign_affine_sound w b x iv hx) hout

/-- Exact multi-input dot product `∑ w_i * x_i`. -/
def dotProd : List Q → List Q → Q
  | w :: ws, x :: xs => Q.add (Q.mul w x) (dotProd ws xs)
  | [], _ => Q.zero
  | _ :: _, [] => Q.zero

/-- Split-sign interval dot product. -/
def dotProdInterval : List Q → List RatInterval → RatInterval
  | w :: ws, iv :: ivs =>
      let head := affineStep w Q.zero iv
      let tail := dotProdInterval ws ivs
      add head tail
  | [], _ => singleton Q.zero
  | _ :: _, [] => singleton Q.zero

/-- Elementwise interval containment for lists. -/
def allContains : List RatInterval → List Q → Prop
  | [], [] => True
  | iv :: ivs, x :: xs => iv.contains x ∧ allContains ivs xs
  | [], _ :: _ => False
  | _ :: _, [] => False

/-- **CF1 Vector Dot-Product Affine Soundness**: by induction over arbitrary input width. -/
theorem cf1_dot_prod_sound :
    ∀ (ws : List Q) (ivs : List RatInterval) (xs : List Q),
      allContains ivs xs →
      (dotProdInterval ws ivs).contains (dotProd ws xs)
  | [], [], [], _ => singleton_contains Q.zero
  | [], _ :: _, [], h => False.elim h
  | [], [], _ :: _, h => False.elim h
  | [], _ :: _, _ :: _, _ => singleton_contains Q.zero
  | _ :: _, [], [], _ => singleton_contains Q.zero
  | _ :: _, _ :: _, [], h => False.elim h
  | _ :: _, [], _ :: _, h => False.elim h
  | w :: ws, iv :: ivs, x :: xs, ⟨hhead, htail⟩ => by
      unfold dotProdInterval dotProd
      dsimp only
      have h1 : (affineStep w Q.zero iv).contains (Q.add (Q.mul w x) Q.zero) :=
        cf1_split_sign_affine_sound w Q.zero x iv hhead
      have h1' : (affineStep w Q.zero iv).contains (Q.mul w x) := by
        have hz := Q.add_zero_eqv (Q.mul w x)
        exact ⟨Q.le_trans h1.1 (Q.le_of_eqv hz), Q.le_trans (Q.le_of_eqv (Q.eqv_symm hz)) h1.2⟩
      have h2 := cf1_dot_prod_sound ws ivs xs htail
      exact add_sound h1' h2

/-- Multi-input affine layer `dotProd ws xs + b`. -/
def dotAffineEval (ws xs : List Q) (b : Q) : Q :=
  Q.add (dotProd ws xs) b

/-- Multi-input affine interval transformer with bias `b`. -/
def dotAffineInterval (ws : List Q) (b : Q) (ivs : List RatInterval) : RatInterval :=
  add (dotProdInterval ws ivs) (singleton b)

theorem cf1_dot_affine_sound (ws : List Q) (b : Q) (ivs : List RatInterval) (xs : List Q)
    (hxs : allContains ivs xs) :
    (dotAffineInterval ws b ivs).contains (dotAffineEval ws xs b) :=
  add_sound (cf1_dot_prod_sound ws ivs xs hxs) (singleton_contains b)

end RatInterval

end CertFlow
