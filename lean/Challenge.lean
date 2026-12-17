import CertFlow

/-!
# The Theorems of CertFlow, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Option`).
- Each theorem `example` restates all 28 audited headline theorems across every core paper
  theorem family (`CF1`–`CF5`, AVX-512F masked non-multiple tails, static `sm_89` PTX
  `KernelGuard` `WF1`–`WF5`, and constructive inhabitation/refinement) with full un-abbreviated
  types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext}` (`3` zero-axiom `[]`, `25` `[propext]`-only;
  `0` `Classical.choice`, `0` `Quot.sound`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open CertFlow

namespace CertFlow.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (a : Q) : a.denInt = (a.den : Int) := rfl
example (n : Int) : Q.ofInt n = ⟨n, 1, Nat.zero_lt_one⟩ := rfl
example : Q.zero = Q.ofInt 0 ∧ Q.one = Q.ofInt 1 := ⟨rfl, rfl⟩
example (a b : Q) : Q.eqv a b = (a.num * b.denInt = b.num * a.denInt) := rfl
example (a b : Q) : Q.le a b = (a.num * b.denInt ≤ b.num * a.denInt) := rfl
example (a b : Q) : Q.lt a b = (a.num * b.denInt < b.num * a.denInt) := rfl
example (a : Q) : Q.neg a = ⟨-a.num, a.den, a.den_pos⟩ := rfl

example (a b : Q) :
    Q.add a b =
      ⟨a.num * b.denInt + b.num * a.denInt, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩ :=
  rfl

example (a b : Q) : Q.sub a b = Q.add a (Q.neg b) := rfl

example (a b : Q) :
    Q.mul a b = ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩ :=
  rfl

example (a b : Q) (hb : 0 < b.num) :
    Q.divPos a b hb =
      ⟨a.num * b.denInt, a.den * b.num.toNat, Nat.mul_pos a.den_pos (Q.toNat_pos_of_pos hb)⟩ :=
  rfl

example (a b : Q) : Q.max a b = (if Q.le b a then a else b) := rfl
example (a : Q) : Q.abs a = (if 0 ≤ a.num then a else Q.neg a) := rfl
example (w : Q) : Q.posPart w = (if 0 ≤ w.num then w else Q.zero) := rfl
example (w : Q) : Q.negPart w = (if 0 ≤ w.num then Q.zero else w) := rfl

example (iv : RatInterval) : iv.valid = Q.le iv.lo iv.hi := rfl
example (iv : RatInterval) (x : Q) : iv.contains x = (Q.le iv.lo x ∧ Q.le x iv.hi) := rfl
example (iv : RatInterval) : iv.width = Q.sub iv.hi iv.lo := rfl
example (x : Q) : RatInterval.singleton x = ⟨x, x⟩ := rfl

example (iv : RatInterval) :
    RatInterval.validate iv = (if Q.le iv.lo iv.hi then some iv else none) :=
  rfl

example (iv : RatInterval) (lo_out hi_out : Q) :
    RatInterval.OutwardEncloses iv lo_out hi_out = (Q.le lo_out iv.lo ∧ Q.le iv.hi hi_out) :=
  rfl

example (a b : RatInterval) : RatInterval.add a b = ⟨Q.add a.lo b.lo, Q.add a.hi b.hi⟩ := rfl
example (a b : RatInterval) : RatInterval.sub a b = ⟨Q.sub a.lo b.hi, Q.sub a.hi b.lo⟩ := rfl

example (w b : Q) (iv : RatInterval) :
    RatInterval.affineStep w b iv =
      ⟨Q.add (Q.add (Q.mul (Q.posPart w) iv.lo) (Q.mul (Q.negPart w) iv.hi)) b,
       Q.add (Q.add (Q.mul (Q.posPart w) iv.hi) (Q.mul (Q.negPart w) iv.lo)) b⟩ :=
  rfl

example (w : Q) (ws : List Q) (x : Q) (xs : List Q) :
    RatInterval.dotProd (w :: ws) (x :: xs) = Q.add (Q.mul w x) (RatInterval.dotProd ws xs) :=
  rfl

example (w : Q) (ws : List Q) (iv : RatInterval) (ivs : List RatInterval) :
    RatInterval.dotProdInterval (w :: ws) (iv :: ivs) =
      RatInterval.add (RatInterval.affineStep w Q.zero iv) (RatInterval.dotProdInterval ws ivs) :=
  rfl

example : RatInterval.allContains [] [] = True := rfl

example (iv : RatInterval) (ivs : List RatInterval) (x : Q) (xs : List Q) :
    RatInterval.allContains (iv :: ivs) (x :: xs) =
      (iv.contains x ∧ RatInterval.allContains ivs xs) :=
  rfl

example (ws xs : List Q) (b : Q) :
    RatInterval.dotAffineEval ws xs b = Q.add (RatInterval.dotProd ws xs) b :=
  rfl

example (ws : List Q) (b : Q) (ivs : List RatInterval) :
    RatInterval.dotAffineInterval ws b ivs =
      RatInterval.add (RatInterval.dotProdInterval ws ivs) (RatInterval.singleton b) :=
  rfl

example (x : Q) : reluQ x = Q.max x Q.zero := rfl
example (beta x : Q) : leakyReluQ beta x = (if 0 ≤ x.num then x else Q.mul beta x) := rfl
example (iv : RatInterval) : reluIBP iv = ⟨reluQ iv.lo, reluQ iv.hi⟩ := rfl
example (beta : Q) (iv : RatInterval) : leakyReluIBP beta iv = ⟨leakyReluQ beta iv.lo, leakyReluQ beta iv.hi⟩ := rfl

example (l u : Q) (hlu : Q.lt l u) :
    reluUpperSlope l u hlu = Q.divPos u (Q.sub u l) (Q.sub_pos_of_lt hlu) :=
  rfl

example (alpha x : Q) : reluLowerLine alpha x = Q.mul alpha x := rfl

example (beta l u : Q) (hlu : Q.lt l u) :
    leakyReluUpperSlope beta l u hlu =
      Q.divPos (Q.sub u (Q.mul beta l)) (Q.sub u l) (Q.sub_pos_of_lt hlu) :=
  rfl

example (beta l u x : Q) (hlu : Q.lt l u) :
    leakyReluUpperLine beta l u x hlu =
      Q.add (Q.mul (leakyReluUpperSlope beta l u hlu) (Q.sub x l)) (Q.mul beta l) :=
  rfl

example (e : LinExpr) (xs : List Q) : evalLin e xs = RatInterval.dotAffineEval e.coeffs xs e.bias := rfl
example (e : LinExpr) (ivs : List RatInterval) : concretizeLin e ivs = RatInterval.dotAffineInterval e.coeffs e.bias ivs := rfl
example (c : Q) (e : LinExpr) : scaleLin c e = ⟨e.coeffs.map (Q.mul c), Q.mul c e.bias⟩ := rfl
example (e1 e2 : LinExpr) : subLin e1 e2 = ⟨zipSub e1.coeffs e2.coeffs, Q.sub e1.bias e2.bias⟩ := rfl

example (w : Q) (e_lo e_hi : LinExpr) :
    backsubScalar w e_lo e_hi =
      (if 0 ≤ w.num then (scaleLin w e_lo, scaleLin w e_hi)
       else (scaleLin w e_hi, scaleLin w e_lo)) :=
  rfl

example (kernel : List Q) (bias : Q) (signal : List Q) (pos : Nat) :
    conv1dEvalAt kernel bias signal pos =
      RatInterval.dotAffineEval kernel ((signal.drop pos).take kernel.length) bias :=
  rfl

example (kernel : List Q) (bias : Q) (ivs : List RatInterval) (pos : Nat) :
    conv1dIntervalAt kernel bias ivs pos =
      RatInterval.dotAffineInterval kernel bias ((ivs.drop pos).take kernel.length) :=
  rfl

example (scale : Q) :
    schemeRadius QuantScheme.Q4_0 scale = Q.mul scale (Q.mkPos 1 2) ∧
    schemeRadius QuantScheme.Q8_0 scale = Q.mul scale (Q.mkPos 1 2) ∧
    schemeRadius QuantScheme.EZ_LATTICE_E8 scale = scale ∧
    schemeRadius QuantScheme.SPHERELUT_K4 scale = Q.mul scale (Q.mkPos 1 2) :=
  ⟨rfl, rfl, rfl, rfl⟩

example (iv : RatInterval) : ivAbsMax iv = Q.max (Q.abs iv.lo) (Q.abs iv.hi) := rfl

example (w_hat dq : Q) (iv : RatInterval) :
    quantMulInterval w_hat dq iv =
      ⟨Q.sub (RatInterval.affineStep w_hat Q.zero iv).lo (Q.mul dq (ivAbsMax iv)),
       Q.add (RatInterval.affineStep w_hat Q.zero iv).hi (Q.mul dq (ivAbsMax iv))⟩ :=
  rfl

example (whs dqs : List Q) (b_hat b_dq : Q) (ivs : List RatInterval) :
    quantDotAffineInterval whs dqs b_hat b_dq ivs =
      RatInterval.add (quantDotProdInterval whs dqs ivs) ⟨Q.sub b_hat b_dq, Q.add b_hat b_dq⟩ :=
  rfl

example (xs : List Q) : evalNet [] xs = xs := rfl
example (l : CertLayer) (ls : List CertLayer) (xs : List Q) : evalNet (l :: ls) xs = evalNet ls (evalLayer l xs) := rfl
example (ivs : List RatInterval) : abstractNet [] ivs = ivs := rfl
example (l : CertLayer) (ls : List CertLayer) (ivs : List RatInterval) : abstractNet (l :: ls) ivs = abstractNet ls (abstractLayer l ivs) := rfl

example (active width : Nat) (xs : List Q) :
    maskzPadded active width xs = maskzList active xs ++ List.replicate (width - active) Q.zero :=
  rfl

example (tileSize : Nat) (sched : List PtxOp) :
    checkKernelGuardWF tileSize sched =
      (wf1DirectedRounding sched &&
       wf2SharedTileBounded tileSize sched &&
       wf34BarrierLoop [] [] sched &&
       wf5UniformControl false sched) :=
  rfl

example (iv : RatInterval) : reduceInterval iv = ⟨Q.reduce iv.lo, Q.reduce iv.hi⟩ := rfl

/-! ## Theorem Family CF1: Fail-Closed Intervals & Outward-Rounded Split-Sign Affine -/

example (iv : RatInterval) (hinv : Q.lt iv.hi iv.lo) :
    RatInterval.validate iv = none :=
  RatInterval.validate_rejects_inverted hinv

example (iv : RatInterval) (lo_out hi_out x : Q)
    (hx : iv.contains x) (hout : RatInterval.OutwardEncloses iv lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains x :=
  RatInterval.outward_preserves_contains hx hout

example (w b x : Q) (iv : RatInterval) (hx : iv.contains x) :
    (RatInterval.affineStep w b iv).contains (Q.add (Q.mul w x) b) :=
  RatInterval.cf1_split_sign_affine_sound w b x iv hx

example (w b x lo_out hi_out : Q) (iv : RatInterval)
    (hx : iv.contains x)
    (hout : RatInterval.OutwardEncloses (RatInterval.affineStep w b iv) lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains (Q.add (Q.mul w x) b) :=
  RatInterval.cf1_outward_affine_sound w b x lo_out hi_out iv hx hout

example (ws : List Q) (b : Q) (ivs : List RatInterval) (xs : List Q)
    (hxs : RatInterval.allContains ivs xs) :
    (RatInterval.dotAffineInterval ws b ivs).contains (RatInterval.dotAffineEval ws xs b) :=
  RatInterval.cf1_dot_affine_sound ws b ivs xs hxs

/-! ## Theorem Families CF2 & CF4: DeepPoly/LeakyReLU Triangles, RelLens Cancellation & Conv1D -/

example (l u x alpha s_hi c_hi : Q)
    (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u)
    (hlx : Q.le l x) (hxu : Q.le x u)
    (ha0 : Q.le Q.zero alpha) (ha1 : Q.le alpha Q.one)
    (hs : Q.le (reluUpperSlope l u (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) s_hi)
    (hc : Q.le (Q.mul s_hi (Q.neg l)) c_hi) :
    Q.le (reluLowerLine alpha x) (reluQ x) ∧
    Q.le (reluQ x) (Q.add (Q.mul s_hi x) c_hi) :=
  cf2_deeppoly_relu_triangle_sound l u x alpha s_hi c_hi hl hu hlx hxu ha0 ha1 hs hc

example (beta alpha l u x : Q)
    (hb1 : Q.le beta Q.one)
    (hba : Q.le beta alpha) (ha1 : Q.le alpha Q.one)
    (hl : Q.lt l Q.zero) (hu : Q.lt Q.zero u)
    (hlx : Q.le l x) (hxu : Q.le x u) :
    Q.le (Q.mul alpha x) (leakyReluQ beta x) ∧
    Q.le (leakyReluQ beta x) (leakyReluUpperLine beta l u x (Q.lt_of_lt_of_le hl (Q.le_of_lt hu))) :=
  leaky_relu_triangle_sound beta alpha l u x hb1 hba ha1 hl hu hlx hxu

example (w y : Q) (e_lo e_hi : LinExpr) (xs : List Q)
    (hlo : Q.le (evalLin e_lo xs) y) (hhi : Q.le y (evalLin e_hi xs)) :
    let (r_lo, r_hi) := backsubScalar w e_lo e_hi
    Q.le (evalLin r_lo xs) (Q.mul w y) ∧ Q.le (Q.mul w y) (evalLin r_hi xs) :=
  backsub_scalar_sound w y e_lo e_hi xs hlo hhi

example (l u x : Q)
    (hlu : Q.lt l u) (hx : (RatInterval.mk l u).contains x) :
    let idExpr : LinExpr := ⟨[Q.one], Q.zero⟩
    let relIv := concretizeLin (subLin idExpr idExpr) [RatInterval.mk l u]
    let ibpIv := RatInterval.sub (RatInterval.mk l u) (RatInterval.mk l u)
    relIv.contains (Q.sub x x) ∧ Q.eqv relIv.width Q.zero ∧ Q.lt relIv.width ibpIv.width :=
  cf4_rellens_skip_cancellation l u x hlu hx

example (kernel : List Q) (bias : Q)
    (ivs : List RatInterval) (signal : List Q) (pos : Nat)
    (hxs : RatInterval.allContains ivs signal) :
    (conv1dIntervalAt kernel bias ivs pos).contains (conv1dEvalAt kernel bias signal pos) :=
  conv1d_lowering_sound kernel bias ivs signal pos hxs

/-! ## Theorem Family CF3: Quantized Bilinear Enclosures (`Q4_0`, `Q8_0`, `EZ_LATTICE_E8`, `SPHERELUT_K4`) -/

example (w w_hat dq x : Q) (iv : RatInterval)
    (hdq : 0 ≤ dq.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) dq)
    (hx : iv.contains x) :
    (quantMulInterval w_hat dq iv).contains (Q.mul w x) :=
  cf3_quantized_bilinear_sound w w_hat dq x iv hdq hw hx

example (w w_hat dq x lo_out hi_out : Q) (iv : RatInterval)
    (hdq : 0 ≤ dq.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) dq)
    (hx : iv.contains x)
    (hout : RatInterval.OutwardEncloses (quantMulInterval w_hat dq iv) lo_out hi_out) :
    (RatInterval.mk lo_out hi_out).contains (Q.mul w x) :=
  cf3_outward_quantized_sound w w_hat dq x lo_out hi_out iv hdq hw hx hout

example (ws whs dqs : List Q) (b b_hat b_dq : Q)
    (ivs : List RatInterval) (xs : List Q)
    (hws : allWeightsWithin ws whs dqs)
    (hb : Q.le (Q.abs (Q.sub b b_hat)) b_dq)
    (hxs : RatInterval.allContains ivs xs) :
    (quantDotAffineInterval whs dqs b_hat b_dq ivs).contains (RatInterval.dotAffineEval ws xs b) :=
  cf3_quant_dot_affine_sound ws whs dqs b b_hat b_dq ivs xs hws hb hxs

example (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.Q4_0 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.Q4_0 scale) iv).contains (Q.mul w x) :=
  cf3_q4_0_sound w w_hat scale x iv hs hw hx

example (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.Q8_0 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.Q8_0 scale) iv).contains (Q.mul w x) :=
  cf3_q8_0_sound w w_hat scale x iv hs hw hx

example (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.EZ_LATTICE_E8 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.EZ_LATTICE_E8 scale) iv).contains (Q.mul w x) :=
  cf3_ez_lattice_e8_sound w w_hat scale x iv hs hw hx

example (w w_hat scale x : Q) (iv : RatInterval)
    (hs : 0 ≤ scale.num)
    (hw : Q.le (Q.abs (Q.sub w w_hat)) (schemeRadius QuantScheme.SPHERELUT_K4 scale))
    (hx : iv.contains x) :
    (quantMulInterval w_hat (schemeRadius QuantScheme.SPHERELUT_K4 scale) iv).contains (Q.mul w x) :=
  cf3_spherelut_k4_sound w w_hat scale x iv hs hw hx

/-! ## Theorem Family CF5: Inductive Safety, Masked AVX-512F Tail & `sm_89` PTX `KernelGuard` DRF -/

example (layers : List CertLayer) (ivs : List RatInterval) (xs : List Q)
    (hxs : RatInterval.allContains ivs xs) :
    RatInterval.allContains (abstractNet layers ivs) (evalNet layers xs) :=
  multi_layer_inductive_sound layers ivs xs hxs

example (z_tgt z_comp m_lo : Q)
    (hpos : Q.lt Q.zero m_lo)
    (hbound : Q.le m_lo (Q.sub z_tgt z_comp)) :
    Q.lt z_comp z_tgt :=
  cf5_positive_outward_margin z_tgt z_comp m_lo hpos hbound

example (z_tgt : Q) (comps : List (Q × Q))
    (hpos : allMarginsPositive comps)
    (hsound : allMarginsSound z_tgt comps) :
    allCompetitorsBeaten z_tgt comps :=
  cf5_all_competitors_safe z_tgt comps hpos hsound

example (active width : Nat)
    (w_active w_garbage x_active x_garbage : List Q)
    (hlen_w : w_active.length = active)
    (hlen_x : x_active.length = active) :
    Q.eqv
      (RatInterval.dotProd (w_active ++ w_garbage) (maskzPadded active width (x_active ++ x_garbage)))
      (RatInterval.dotProd w_active x_active) :=
  avx512_maskz_tail_ignores_garbage active width w_active w_garbage x_active x_garbage hlen_w hlen_x

example : 120 = 7 * 16 + 8 ∧ (1 <<< 8) - 1 = 0x00FF :=
  avx512_h120_chunk_decomp

example (tileSize : Nat) (sched : List PtxOp)
    (h : checkKernelGuardWF tileSize sched = true) :
    KernelGuardDRF tileSize sched :=
  checkKernelGuardWF_sound tileSize sched h

example (tileSize : Nat) (prefixOps suffixOps : List PtxOp) :
    checkKernelGuardWF tileSize (prefixOps ++ PtxOp.boundAdd PtxRound.RN :: suffixOps) = false :=
  wf1_rejects_rn_add tileSize prefixOps suffixOps

example (tileSize s : Nat) :
    checkKernelGuardWF tileSize
      [PtxOp.storeShared s, PtxOp.syncThreads, PtxOp.loadShared s, PtxOp.storeShared s] = false :=
  wf4_rejects_missing_war_barrier tileSize s

/-! ## Non-Vacuity Inhabitation & Executable Refinement Oracle -/

example :
    let l := Q.ofInt (-1)
    let u := Q.ofInt 1
    let idExpr : LinExpr := ⟨[Q.one], Q.zero⟩
    let relIv := concretizeLin (subLin idExpr idExpr) [⟨l, u⟩]
    let ibpIv := RatInterval.sub ⟨l, u⟩ ⟨l, u⟩
    Q.eqv relIv.width Q.zero ∧ Q.eqv ibpIv.width (Q.ofInt 4) ∧ Q.lt relIv.width ibpIv.width :=
  inhabit_cf4_rellens_witness

example : KernelGuardDRF 16 canonicalSm89Schedule :=
  inhabit_kernelguard_sm89_witness

example (iv : RatInterval) (x : Q) (hx : iv.contains x) :
    (reduceInterval iv).contains x :=
  reduceInterval_preserves_contains hx

/-! ## Strict Exact Axiom Pinning (`⊆ {propext}`, `0 Classical.choice`, `0 Quot.sound`, `0 sorryAx`) -/

/-- info: 'CertFlow.RatInterval.validate_rejects_inverted' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.RatInterval.validate_rejects_inverted

/-- info: 'CertFlow.RatInterval.outward_preserves_contains' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.RatInterval.outward_preserves_contains

/-- info: 'CertFlow.RatInterval.cf1_split_sign_affine_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.RatInterval.cf1_split_sign_affine_sound

/-- info: 'CertFlow.RatInterval.cf1_outward_affine_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.RatInterval.cf1_outward_affine_sound

/-- info: 'CertFlow.RatInterval.cf1_dot_affine_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.RatInterval.cf1_dot_affine_sound

/-- info: 'CertFlow.cf2_deeppoly_relu_triangle_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf2_deeppoly_relu_triangle_sound

/-- info: 'CertFlow.leaky_relu_triangle_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.leaky_relu_triangle_sound

/-- info: 'CertFlow.backsub_scalar_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.backsub_scalar_sound

/-- info: 'CertFlow.cf4_rellens_skip_cancellation' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf4_rellens_skip_cancellation

/-- info: 'CertFlow.conv1d_lowering_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.conv1d_lowering_sound

/-- info: 'CertFlow.cf3_quantized_bilinear_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_quantized_bilinear_sound

/-- info: 'CertFlow.cf3_outward_quantized_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_outward_quantized_sound

/-- info: 'CertFlow.cf3_quant_dot_affine_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_quant_dot_affine_sound

/-- info: 'CertFlow.cf3_q4_0_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_q4_0_sound

/-- info: 'CertFlow.cf3_q8_0_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_q8_0_sound

/-- info: 'CertFlow.cf3_ez_lattice_e8_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_ez_lattice_e8_sound

/-- info: 'CertFlow.cf3_spherelut_k4_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf3_spherelut_k4_sound

/-- info: 'CertFlow.multi_layer_inductive_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.multi_layer_inductive_sound

/-- info: 'CertFlow.cf5_positive_outward_margin' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf5_positive_outward_margin

/-- info: 'CertFlow.cf5_all_competitors_safe' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.cf5_all_competitors_safe

/-- info: 'CertFlow.avx512_maskz_tail_ignores_garbage' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.avx512_maskz_tail_ignores_garbage

/-- info: 'CertFlow.avx512_h120_chunk_decomp' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.avx512_h120_chunk_decomp

/-- info: 'CertFlow.checkKernelGuardWF_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.checkKernelGuardWF_sound

/-- info: 'CertFlow.wf1_rejects_rn_add' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.wf1_rejects_rn_add

/-- info: 'CertFlow.wf4_rejects_missing_war_barrier' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.wf4_rejects_missing_war_barrier

/-- info: 'CertFlow.inhabit_cf4_rellens_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.inhabit_cf4_rellens_witness

/-- info: 'CertFlow.inhabit_kernelguard_sm89_witness' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.inhabit_kernelguard_sm89_witness

/-- info: 'CertFlow.reduceInterval_preserves_contains' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms CertFlow.reduceInterval_preserves_contains

end CertFlow.Challenge
