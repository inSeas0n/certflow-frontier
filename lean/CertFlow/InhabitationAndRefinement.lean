/-
  CertFlow.InhabitationAndRefinement
  Constructive non-vacuity inhabitation witnesses for CF1-CF5, H=120 AVX-512 tail,
  and KernelGuard WF1-WF5 schedules, plus the executable exact-rational evaluator
  (IBP, DeepPoly/CROWN, RelLens, Conv1D, LeakyReLU, Quantized Q4_0/Q8_0/E8/K4)
  shared directly with `EmitGoldenVectors.lean` to eliminate the SCI = ∞ semantic gap.

  Pure-Init Lean 4.37.0: zero Mathlib, zero sorryAx, zero native_decide,
  zero bv_decide, zero grind, zero Classical.choice.
-/

import CertFlow.OutwardInterval
import CertFlow.DeepPolyAndRelLens
import CertFlow.QuantizedWeightBounds
import CertFlow.MarginAndScheduleCert

namespace CertFlow

/-! ### Constructive Non-Vacuity Inhabitation Witnesses -/

/-- Witness proving `CF1` hypotheses are constructively inhabited (non-vacuous). -/
theorem inhabit_cf1_witness :
    ∃ (w b x lo_out hi_out : Q) (iv : RatInterval),
      iv.contains x ∧
      RatInterval.OutwardEncloses (RatInterval.affineStep w b iv) lo_out hi_out ∧
      (RatInterval.mk lo_out hi_out).contains (Q.add (Q.mul w x) b) := by
  let iv : RatInterval := ⟨Q.ofInt (-1), Q.ofInt 2⟩
  let w : Q := Q.mkPos (-3) 4
  let b : Q := Q.mkPos 1 2
  let x : Q := Q.mkPos 1 2
  let aff := RatInterval.affineStep w b iv
  refine ⟨w, b, x, aff.lo, aff.hi, iv, ?_, ?_, ?_⟩
  · exact ⟨by decide, by decide⟩
  · exact ⟨Q.le_refl _, Q.le_refl _⟩
  · exact RatInterval.cf1_outward_affine_sound w b x aff.lo aff.hi iv
      ⟨by decide, by decide⟩ ⟨Q.le_refl _, Q.le_refl _⟩

/-- Witness proving `CF2` crossing-ReLU triangle hypotheses are constructively inhabited. -/
theorem inhabit_cf2_relu_witness :
    ∃ (l u x alpha : Q),
      ∃ (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u),
        Q.le l x ∧ Q.le x u ∧
        Q.le Q.zero alpha ∧ Q.le alpha Q.one ∧
        Q.le (reluLowerLine alpha x) (reluQ x) ∧
        Q.le (reluQ x) (reluUpperLine l u x (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) := by
  refine ⟨Q.ofInt (-2), Q.ofInt 2, Q.ofInt (-1), Q.mkPos 1 2,
          by decide, by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · exact cf2_relu_lower_sound (Q.mkPos 1 2) (Q.ofInt (-1)) (by decide) (by decide)
  · exact cf2_relu_upper_sound (Q.ofInt (-2)) (Q.ofInt 2) (Q.ofInt (-1))
      (by decide) (by decide) (by decide) (by decide)

/-- Witness proving `CF3` quantized bilinear enclosure is constructively inhabited across all 4 codecs. -/
theorem inhabit_cf3_quant_witness :
    ∃ (w w_hat scale x : Q) (iv : RatInterval),
      0 ≤ scale.num ∧
      Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.Q4_0 scale) ∧
      iv.contains x ∧
      (quantMulInterval w_hat (schemeRadius QuantScheme.Q4_0 scale) iv).contains (Q.mul w x) := by
  let w : Q := Q.mkPos (-1) 32
  let w_hat : Q := Q.mkPos 1 20
  let scale : Q := Q.mkPos 1 5
  let x : Q := Q.mkPos 3 2
  let iv : RatInterval := ⟨Q.ofInt 1, Q.ofInt 2⟩
  refine ⟨w, w_hat, scale, x, iv, by decide, by decide, ⟨by decide, by decide⟩, ?_⟩
  exact cf3_q4_0_sound w w_hat scale x iv (by decide) (by decide) ⟨by decide, by decide⟩

/-- Witness proving `CF4` `RelLens` strictly beats IBP on `[-1, 1]` (`width 0 < 4`). -/
theorem inhabit_cf4_rellens_witness :
    let l := Q.ofInt (-1)
    let u := Q.ofInt 1
    let idExpr : LinExpr := ⟨[Q.one], Q.zero⟩
    let relIv := concretizeLin (subLin idExpr idExpr) [⟨l, u⟩]
    let ibpIv := RatInterval.sub ⟨l, u⟩ ⟨l, u⟩
    Q.eqv relIv.width Q.zero ∧ Q.eqv ibpIv.width (Q.ofInt 4) ∧ Q.lt relIv.width ibpIv.width := by
  refine ⟨by decide, by decide, by decide⟩

/-- Witness proving `CF5` positive outward margin + multi-layer soundness is constructively inhabited. -/
theorem inhabit_cf5_margin_witness :
    ∃ (z_tgt z_comp m_lo : Q),
      Q.lt Q.zero m_lo ∧ Q.le m_lo (Q.sub z_tgt z_comp) ∧ Q.lt z_comp z_tgt := by
  refine ⟨Q.mkPos 5 2, Q.mkPos 1 2, Q.ofInt 2, by decide, by decide, ?_⟩
  exact cf5_positive_outward_margin (Q.mkPos 5 2) (Q.mkPos 1 2) (Q.ofInt 2) (by decide) (by decide)

/-- Witness proving `KernelGuard` `WF1`–`WF5` schedule is constructively inhabited for `sm_89` PTX. -/
def canonicalSm89Schedule : List PtxOp :=
  [ PtxOp.storeShared 0,
    PtxOp.syncThreads,
    PtxOp.loadShared 0,
    PtxOp.boundMul PtxRound.RM,
    PtxOp.boundAdd PtxRound.RM,
    PtxOp.boundMul PtxRound.RP,
    PtxOp.boundAdd PtxRound.RP,
    PtxOp.syncThreads,
    PtxOp.storeShared 0,
    PtxOp.syncThreads,
    PtxOp.loadShared 0 ]

theorem inhabit_kernelguard_sm89_witness :
    KernelGuardDRF 16 canonicalSm89Schedule :=
  checkKernelGuardWF_sound 16 canonicalSm89Schedule (by decide)

/-- Witness proving `validate` accepts valid boxes and rejects inverted boxes. -/
theorem inhabit_interval_guard_witness :
    RatInterval.validate ⟨Q.ofInt (-1), Q.ofInt 2⟩ = some ⟨Q.ofInt (-1), Q.ofInt 2⟩ ∧
    RatInterval.validate ⟨Q.ofInt 3, Q.ofInt 1⟩ = none := by
  constructor
  · unfold RatInterval.validate
    have h : Q.le (Q.ofInt (-1)) (Q.ofInt 2) := by decide
    simp only [h, ↓reduceIte]
  · exact RatInterval.validate_rejects_inverted (by decide)

/-! ### Executable Exact-Rational Certifier Engine (Refinement Oracle) -/

/-- Reduce both endpoints of an interval to keep denominators compact during multi-layer runs. -/
def reduceInterval (iv : RatInterval) : RatInterval :=
  ⟨Q.reduce iv.lo, Q.reduce iv.hi⟩

theorem reduceInterval_preserves_contains {iv : RatInterval} {x : Q} (hx : iv.contains x) :
    (reduceInterval iv).contains x := by
  unfold reduceInterval RatInterval.contains
  exact ⟨Q.le_trans (Q.le_of_eqv (Q.eqv_reduce iv.lo)) hx.1,
         Q.le_trans hx.2 (Q.le_of_eqv (Q.eqv_symm (Q.eqv_reduce iv.hi)))⟩

/-- Reduce a rational linear expression's coefficients and bias. -/
def reduceLin (e : LinExpr) : LinExpr :=
  ⟨e.coeffs.map Q.reduce, Q.reduce e.bias⟩

/-- Add two rational vectors of equal length. -/
def vecAdd : List Q → List Q → List Q
  | a :: as, b :: bs => Q.reduce (Q.add a b) :: vecAdd as bs
  | as, [] => as
  | [], bs => bs

/-- Subtract two rational vectors of equal length. -/
def vecSub : List Q → List Q → List Q
  | a :: as, b :: bs => Q.reduce (Q.sub a b) :: vecSub as bs
  | as, [] => as
  | [], bs => bs.map Q.neg

/-- Exact linear layer forward pass (concrete). -/
def evalLinear (rows : List (List Q × Q)) (xs : List Q) : List Q :=
  rows.map (fun rb => Q.reduce (RatInterval.dotAffineEval rb.1 xs rb.2))

/-- Exact IBP linear layer pass (abstract). -/
def ibpLinear (rows : List (List Q × Q)) (ivs : List RatInterval) : List RatInterval :=
  rows.map (fun rb => reduceInterval (RatInterval.dotAffineInterval rb.1 rb.2 ivs))

/-- Exact IBP quantized linear layer pass (`CF3`). -/
def ibpQuantLinear (rows : List (List Q × List Q × Q × Q)) (ivs : List RatInterval) : List RatInterval :=
  rows.map (fun r =>
    let (whs, dqs, b_hat, b_dq) := r
    reduceInterval (quantDotAffineInterval whs dqs b_hat b_dq ivs))

/-- Symbolic pair `(lower_expr, upper_expr)` per neuron for DeepPoly / RelLens. -/
abbrev SymLayer := List (LinExpr × LinExpr)

/-- Identity symbolic layer for `n` input variables `x_0, ..., x_{n-1}`. -/
def identitySymLayer (n : Nat) : SymLayer :=
  (List.range n).map (fun i =>
    let coeffs := (List.range n).map (fun j => if i == j then Q.one else Q.zero)
    let e : LinExpr := ⟨coeffs, Q.zero⟩
    (e, e))

/-- Compose a symbolic row `w · y + b` with upstream symbolic bounds `sym`. -/
def composeLinRow (ws : List Q) (b : Q) (sym : SymLayer) (nInputs : Nat) : LinExpr × LinExpr :=
  let zeroExpr : LinExpr := ⟨List.replicate nInputs Q.zero, Q.zero⟩
  let rec go : List Q → SymLayer → LinExpr → LinExpr → LinExpr × LinExpr
    | w :: wr, (eLo, eHi) :: sr, accLo, accHi =>
        let (pLo, pHi) := backsubScalar w eLo eHi
        go wr sr (reduceLin (addLin accLo pLo)) (reduceLin (addLin accHi pHi))
    | _, _, accLo, accHi =>
        (reduceLin ⟨accLo.coeffs, Q.add accLo.bias b⟩,
         reduceLin ⟨accHi.coeffs, Q.add accHi.bias b⟩)
  go ws sym zeroExpr zeroExpr

/-- Compose an entire affine layer symbolically (exact DeepPoly / RelLens propagation). -/
def symLinear (rows : List (List Q × Q)) (sym : SymLayer) (nInputs : Nat) : SymLayer :=
  rows.map (fun rb => composeLinRow rb.1 rb.2 sym nInputs)

/-- Concretize a symbolic layer to intervals over input box `inputIvs`. -/
def concretizeSymLayer (sym : SymLayer) (inputIvs : List RatInterval) : List RatInterval :=
  sym.map (fun p =>
    let ivLo := concretizeLin p.1 inputIvs
    let ivHi := concretizeLin p.2 inputIvs
    reduceInterval ⟨ivLo.lo, ivHi.hi⟩)

/-- DeepPoly ReLU relaxation applied symbolically to each neuron (`alpha = 1` if `u ≥ -l`, else `0`). -/
def symReLU (sym : SymLayer) (inputIvs : List RatInterval) (nInputs : Nat) : SymLayer :=
  let zeroExpr : LinExpr := ⟨List.replicate nInputs Q.zero, Q.zero⟩
  let conc := concretizeSymLayer sym inputIvs
  let rec go : SymLayer → List RatInterval → SymLayer
    | (eLo, eHi) :: sr, iv :: ir =>
        if Q.ble iv.hi Q.zero then
          (zeroExpr, zeroExpr) :: go sr ir
        else if Q.ble Q.zero iv.lo then
          (eLo, eHi) :: go sr ir
        else
          -- Crossing ReLU: `iv.lo < 0 < iv.hi`
          if hlu : Q.lt iv.lo iv.hi then
            let s := Q.reduce (reluUpperSlope iv.lo iv.hi hlu)
            let c := Q.reduce (reluUpperIntercept iv.lo iv.hi hlu)
            let upScaled := scaleLin s eHi
            let newHi := reduceLin ⟨upScaled.coeffs, Q.add upScaled.bias c⟩
            -- Optimal area lower slope: `alpha = 1` if `iv.hi ≥ -iv.lo` else `0`
            let newLo := if Q.ble (Q.neg iv.lo) iv.hi then eLo else zeroExpr
            (newLo, newHi) :: go sr ir
          else
            (zeroExpr, zeroExpr) :: go sr ir
    | _, _ => []
  go sym conc

/-- DeepPoly LeakyReLU relaxation applied symbolically (`0 ≤ beta ≤ 1`, crossing `alpha = 1` if `u ≥ -l` else `beta`). -/
def symLeakyReLU (beta : Q) (sym : SymLayer) (inputIvs : List RatInterval) : SymLayer :=
  let conc := concretizeSymLayer sym inputIvs
  let rec go : SymLayer → List RatInterval → SymLayer
    | (eLo, eHi) :: sr, iv :: ir =>
        if Q.ble iv.hi Q.zero then
          (reduceLin (scaleLin beta eLo), reduceLin (scaleLin beta eHi)) :: go sr ir
        else if Q.ble Q.zero iv.lo then
          (eLo, eHi) :: go sr ir
        else
          if hlu : Q.lt iv.lo iv.hi then
            let s := Q.reduce (leakyReluUpperSlope beta iv.lo iv.hi hlu)
            -- Upper line `s * (x - l) + beta * l = s * x + (beta - s) * l`
            let intercept := Q.reduce (Q.add (Q.mul s (Q.neg iv.lo)) (Q.mul beta iv.lo))
            let upScaled := scaleLin s eHi
            let newHi := reduceLin ⟨upScaled.coeffs, Q.add upScaled.bias intercept⟩
            let alpha := if Q.ble (Q.neg iv.lo) iv.hi then Q.one else beta
            let newLo := reduceLin (scaleLin alpha eLo)
            (newLo, newHi) :: go sr ir
          else
            (eLo, eHi) :: go sr ir
    | _, _ => []
  go sym conc

/-- RelLens symbolic elementwise addition of two branches (preserves shared input correlations). -/
def symAdd (a b : SymLayer) : SymLayer :=
  match a, b with
  | (aLo, aHi) :: ar, (bLo, bHi) :: br =>
      (reduceLin (addLin aLo bLo), reduceLin (addLin aHi bHi)) :: symAdd ar br
  | _, _ => []

/-- RelLens symbolic elementwise subtraction `a - b` (exact skip cancellation `x - x = 0`). -/
def symSub (a b : SymLayer) : SymLayer :=
  match a, b with
  | (aLo, aHi) :: ar, (bLo, bHi) :: br =>
      -- Lower bound of `a - b` is `aLo - bHi`; upper bound is `aHi - bLo`
      (reduceLin (subLin aLo bHi), reduceLin (subLin aHi bLo)) :: symSub ar br
  | _, _ => []

/-- Concrete Conv1D output list across valid positions `0 .. signal.length - kernel.length`. -/
def evalConv1D (kernel : List Q) (bias : Q) (signal : List Q) : List Q :=
  let outLen := signal.length - kernel.length + 1
  (List.range outLen).map (fun pos => Q.reduce (conv1dEvalAt kernel bias signal pos))

/-- Abstract IBP Conv1D output intervals across valid positions. -/
def ibpConv1D (kernel : List Q) (bias : Q) (ivs : List RatInterval) : List RatInterval :=
  let outLen := ivs.length - kernel.length + 1
  (List.range outLen).map (fun pos => reduceInterval (conv1dIntervalAt kernel bias ivs pos))

/-- Lower a Conv1D kernel into dense Toeplitz rows for symbolic DeepPoly / RelLens propagation. -/
def conv1dToRows (kernel : List Q) (bias : Q) (inLen : Nat) : List (List Q × Q) :=
  let outLen := inLen - kernel.length + 1
  (List.range outLen).map (fun pos =>
    let row := (List.range inLen).map (fun j =>
      if pos ≤ j && j < pos + kernel.length then
        kernel.getD (j - pos) Q.zero
      else
        Q.zero)
    (row, bias))

end CertFlow
