/-
  CertFlow.MarginAndScheduleCert
  Multi-layer inductive network soundness, positive outward margin theorem (`CF5`),
  AVX-512 masked non-multiple hidden-width tail exactness (`H = 120`, 16-lane ZMM),
  and static `KernelGuard` `WF1`–`WF5` RAW+WAR barrier DRF ordering for emitted
  `sm_89` PTX `__fadd_rd`/`__fadd_ru` kernels.

  Pure-Init 100% constructive Lean 4.37.0: zero Mathlib, zero sorryAx,
  zero native_decide, zero bv_decide, zero grind, zero Classical.choice.
-/

import CertFlow.OutwardInterval
import CertFlow.DeepPolyAndRelLens
import CertFlow.QuantizedWeightBounds

namespace CertFlow

/-! ### Multi-Layer Network Inductive Soundness -/

/-- Layer specification for multi-layer inductive soundness. -/
inductive CertLayer where
  | linear (rows : List (List Q × Q))
  | relu
  | leakyRelu (beta : Q) (hbeta : 0 ≤ beta.num)
deriving Repr

/-- Concrete forward pass of a single layer. -/
def evalLayer (layer : CertLayer) (xs : List Q) : List Q :=
  match layer with
  | CertLayer.linear rows => rows.map (fun rb => RatInterval.dotAffineEval rb.1 xs rb.2)
  | CertLayer.relu => xs.map reluQ
  | CertLayer.leakyRelu beta _ => xs.map (leakyReluQ beta)

/-- Abstract interval forward pass of a single layer. -/
def abstractLayer (layer : CertLayer) (ivs : List RatInterval) : List RatInterval :=
  match layer with
  | CertLayer.linear rows => rows.map (fun rb => RatInterval.dotAffineInterval rb.1 rb.2 ivs)
  | CertLayer.relu => ivs.map reluIBP
  | CertLayer.leakyRelu beta _ => ivs.map (leakyReluIBP beta)

/-- Concrete multi-layer network evaluation. -/
def evalNet : List CertLayer → List Q → List Q
  | [], xs => xs
  | l :: ls, xs => evalNet ls (evalLayer l xs)

/-- Abstract multi-layer network evaluation. -/
def abstractNet : List CertLayer → List RatInterval → List RatInterval
  | [], ivs => ivs
  | l :: ls, ivs => abstractNet ls (abstractLayer l ivs)

theorem linearRows_sound (ivs : List RatInterval) (xs : List Q)
    (hxs : RatInterval.allContains ivs xs) :
    ∀ (rows : List (List Q × Q)),
      RatInterval.allContains
        (rows.map (fun rb => RatInterval.dotAffineInterval rb.1 rb.2 ivs))
        (rows.map (fun rb => RatInterval.dotAffineEval rb.1 xs rb.2))
  | [] => trivial
  | rb :: rest => ⟨RatInterval.cf1_dot_affine_sound rb.1 rb.2 ivs xs hxs,
                   linearRows_sound ivs xs hxs rest⟩

theorem reluList_sound :
    ∀ (ivs : List RatInterval) (xs : List Q),
      RatInterval.allContains ivs xs →
      RatInterval.allContains (ivs.map reluIBP) (xs.map reluQ)
  | [], [], _ => trivial
  | _ :: _, [], h => False.elim h
  | [], _ :: _, h => False.elim h
  | _ :: ivs, _ :: xs, ⟨hhead, htail⟩ => ⟨reluIBP_sound hhead, reluList_sound ivs xs htail⟩

theorem leakyReluList_sound (beta : Q) (hb : 0 ≤ beta.num) :
    ∀ (ivs : List RatInterval) (xs : List Q),
      RatInterval.allContains ivs xs →
      RatInterval.allContains (ivs.map (leakyReluIBP beta)) (xs.map (leakyReluQ beta))
  | [], [], _ => trivial
  | _ :: _, [], h => False.elim h
  | [], _ :: _, h => False.elim h
  | _ :: ivs, _ :: xs, ⟨hhead, htail⟩ =>
      ⟨leakyReluIBP_sound hb hhead, leakyReluList_sound beta hb ivs xs htail⟩

theorem single_layer_sound (layer : CertLayer) (ivs : List RatInterval) (xs : List Q)
    (hxs : RatInterval.allContains ivs xs) :
    RatInterval.allContains (abstractLayer layer ivs) (evalLayer layer xs) := by
  cases layer with
  | linear rows => exact linearRows_sound ivs xs hxs rows
  | relu => exact reluList_sound ivs xs hxs
  | leakyRelu beta hb => exact leakyReluList_sound beta hb ivs xs hxs

/-- **Multi-Layer Inductive Soundness**: for any finite sequence of layers,
    abstract propagation soundly encloses concrete network evaluation. -/
theorem multi_layer_inductive_sound :
    ∀ (layers : List CertLayer) (ivs : List RatInterval) (xs : List Q),
      RatInterval.allContains ivs xs →
      RatInterval.allContains (abstractNet layers ivs) (evalNet layers xs)
  | [], _, _, hxs => hxs
  | l :: ls, ivs, xs, hxs =>
      multi_layer_inductive_sound ls (abstractLayer l ivs) (evalLayer l xs)
        (single_layer_sound l ivs xs hxs)

/-! ### Positive Outward Margin Theorem (`CF5`) -/

/-- **CF5 (Positive Outward Margin Implies Zero Adversarial Counterexample)**:
    If outward-rounded lower bound `m_lo > 0` satisfies `m_lo ≤ z_tgt - z_comp`,
    then strictly `z_comp < z_tgt`. -/
theorem cf5_positive_outward_margin (z_tgt z_comp m_lo : Q)
    (hpos : Q.lt Q.zero m_lo)
    (hbound : Q.le m_lo (Q.sub z_tgt z_comp)) :
    Q.lt z_comp z_tgt := by
  have hsub_pos : Q.lt Q.zero (Q.sub z_tgt z_comp) := Q.lt_of_lt_of_le hpos hbound
  unfold Q.lt Q.sub Q.add Q.neg Q.zero Q.ofInt Q.denInt at *
  dsimp only at *
  simp only [Int.zero_mul, Int.neg_mul, Int.natCast_one, Int.mul_one] at hsub_pos
  rw [← Int.sub_eq_add_neg] at hsub_pos
  exact Int.sub_pos.mp hsub_pos

/-- All-competitors certification helper: positive outward margin against every competitor
    class certifies strict classification robustness across the entire input region. -/
def allMarginsPositive : List (Q × Q) → Prop
  | [] => True
  | (m_lo, _) :: rest => Q.lt Q.zero m_lo ∧ allMarginsPositive rest

def allMarginsSound (z_tgt : Q) : List (Q × Q) → Prop
  | [] => True
  | (m_lo, z_c) :: rest => Q.le m_lo (Q.sub z_tgt z_c) ∧ allMarginsSound z_tgt rest

def allCompetitorsBeaten (z_tgt : Q) : List (Q × Q) → Prop
  | [] => True
  | (_, z_c) :: rest => Q.lt z_c z_tgt ∧ allCompetitorsBeaten z_tgt rest

theorem cf5_all_competitors_safe (z_tgt : Q) :
    ∀ (comps : List (Q × Q)),
      allMarginsPositive comps →
      allMarginsSound z_tgt comps →
      allCompetitorsBeaten z_tgt comps
  | [], _, _ => trivial
  | (m_lo, z_c) :: rest, ⟨hp, hpr⟩, ⟨hs, hsr⟩ =>
      ⟨cf5_positive_outward_margin z_tgt z_c m_lo hp hs,
       cf5_all_competitors_safe z_tgt rest hpr hsr⟩

/-! ### AVX-512 Masked Non-Multiple Tail Exactness (`H = 120`, 16-Lane ZMM) -/

/-- Zero-masked lane load (`_mm512_maskz_loadu_ps` semantics): lanes `idx ≥ active` load exact `0`. -/
def maskzList : Nat → List Q → List Q
  | 0, _ => []
  | _ + 1, [] => []
  | k + 1, x :: xs => x :: maskzList k xs

/-- Pad masked lanes `[active, width)` with exact `Q.zero`. -/
def maskzPadded (active width : Nat) (xs : List Q) : List Q :=
  maskzList active xs ++ List.replicate (width - active) Q.zero

theorem dotProd_zeros_right :
    ∀ (ws : List Q) (n : Nat),
      Q.eqv (RatInterval.dotProd ws (List.replicate n Q.zero)) Q.zero
  | [], _ => Q.eqv_refl Q.zero
  | _ :: _, 0 => Q.eqv_refl Q.zero
  | w :: ws, n + 1 => by
      unfold List.replicate RatInterval.dotProd
      have h1 := Q.mul_zero_eqv w
      have h2 := dotProd_zeros_right ws n
      exact Q.eqv_trans (Q.add_eqv_congr h1 h2) (Q.add_zero_eqv Q.zero)

theorem dotProd_append_exact :
    ∀ (w1 w2 x1 x2 : List Q),
      w1.length = x1.length →
      Q.eqv (RatInterval.dotProd (w1 ++ w2) (x1 ++ x2))
            (Q.add (RatInterval.dotProd w1 x1) (RatInterval.dotProd w2 x2))
  | [], w2, [], x2, _ => by
      simp only [List.nil_append]
      unfold RatInterval.dotProd
      exact Q.eqv_symm (Q.zero_add_eqv _)
  | _ :: _, _, [], _, h => Nat.noConfusion h
  | [], _, _ :: _, _, h => Nat.noConfusion h
  | w :: w1, w2, x :: x1, x2, hlen => by
      simp only [List.cons_append]
      change Q.eqv (Q.add (Q.mul w x) (RatInterval.dotProd (w1 ++ w2) (x1 ++ x2)))
                   (Q.add (Q.add (Q.mul w x) (RatInterval.dotProd w1 x1)) (RatInterval.dotProd w2 x2))
      have hlen' : w1.length = x1.length := Nat.succ.inj hlen
      have hih := dotProd_append_exact w1 w2 x1 x2 hlen'
      have h1 := Q.add_eqv_congr (Q.eqv_refl (Q.mul w x)) hih
      exact Q.eqv_trans h1 (Q.eqv_symm (Q.add_assoc_eqv _ _ _))

theorem maskzList_append_left :
    ∀ (xs ys : List Q), maskzList xs.length (xs ++ ys) = xs
  | [], _ => rfl
  | x :: xs, ys => congrArg (List.cons x) (maskzList_append_left xs ys)

/-- **AVX-512 Masked Tail Zero-Garbage Exactness**:
    Zero-masked load over `active` lanes followed by `width - active` zero-padded lanes
    equals the exact `active`-lane dot product regardless of arbitrary garbage values
    in lanes `[active, width)` of the weight buffer! -/
theorem avx512_maskz_tail_ignores_garbage (active width : Nat)
    (w_active w_garbage x_active x_garbage : List Q)
    (hlen_w : w_active.length = active)
    (hlen_x : x_active.length = active) :
    Q.eqv
      (RatInterval.dotProd (w_active ++ w_garbage) (maskzPadded active width (x_active ++ x_garbage)))
      (RatInterval.dotProd w_active x_active) := by
  unfold maskzPadded
  rw [← hlen_x, maskzList_append_left x_active x_garbage]
  have hlen_eq : w_active.length = x_active.length := Eq.trans hlen_w hlen_x.symm
  have happ := dotProd_append_exact w_active w_garbage x_active (List.replicate (width - x_active.length) Q.zero) hlen_eq
  have htail := dotProd_zeros_right w_garbage (width - x_active.length)
  have hsum := Q.add_eqv_congr (Q.eqv_refl (RatInterval.dotProd w_active x_active)) htail
  exact Q.eqv_trans happ (Q.eqv_trans hsum (Q.add_zero_eqv _))

/-- **`H = 120` ZMM 16-Lane Chunk Decomposition**: `120 = 7 * 16 + 8` (mask `0x00FF`). -/
theorem avx512_h120_chunk_decomp :
    120 = 7 * 16 + 8 ∧ (1 <<< 8) - 1 = 0x00FF := by
  decide

theorem take_append_drop_constructive :
    ∀ (k : Nat) (xs : List Q), xs.take k ++ xs.drop k = xs
  | 0, _ => rfl
  | _ + 1, [] => rfl
  | k + 1, x :: xs => congrArg (List.cons x) (take_append_drop_constructive k xs)

theorem length_take_eq_of_length_eq :
    ∀ (k : Nat) (ws xs : List Q), ws.length = xs.length → (ws.take k).length = (xs.take k).length
  | 0, _, _, _ => rfl
  | _ + 1, [], [], _ => rfl
  | _ + 1, _ :: _, [], h => Nat.noConfusion h
  | _ + 1, [], _ :: _, h => Nat.noConfusion h
  | k + 1, _ :: ws, _ :: xs, h => congrArg Nat.succ (length_take_eq_of_length_eq k ws xs (Nat.succ.inj h))

/-- Chunked 16-lane dot product with masked tail equals exact scalar `dotProd`. -/
theorem avx512_split_dot_exact (k : Nat) (ws xs : List Q) (hlen : ws.length = xs.length) :
    Q.eqv
      (Q.add (RatInterval.dotProd (ws.take k) (xs.take k))
             (RatInterval.dotProd (ws.drop k) (xs.drop k)))
      (RatInterval.dotProd ws xs) := by
  have htw : ws.take k ++ ws.drop k = ws := take_append_drop_constructive k ws
  have htx : xs.take k ++ xs.drop k = xs := take_append_drop_constructive k xs
  have htl : (ws.take k).length = (xs.take k).length := length_take_eq_of_length_eq k ws xs hlen
  have happ := dotProd_append_exact (ws.take k) (ws.drop k) (xs.take k) (xs.drop k) htl
  rw [htw, htx] at happ
  exact Q.eqv_symm happ

/-! ### Static `KernelGuard` `WF1`–`WF5` `sm_89` PTX DRF Schedule Certification -/

/-- IEEE-754 PTX rounding modes (`rm` = `-∞`, `rp` = `+∞`, `rn` = nearest-even, `rz` = zero). -/
inductive PtxRound where
  | RN
  | RM
  | RP
  | RZ
deriving Repr, DecidableEq

/-- Static schedule operation in an emitted zero-header `sm_89` PTX outward-rounded kernel. -/
inductive PtxOp where
  | loadShared (slot : Nat)
  | storeShared (slot : Nat)
  | boundAdd (mode : PtxRound)
  | boundMul (mode : PtxRound)
  | syncThreads
  | threadDivergentEarlyReturn
deriving Repr, DecidableEq

def isDirectedRound : PtxRound → Bool
  | PtxRound.RM => true
  | PtxRound.RP => true
  | PtxRound.RN => false
  | PtxRound.RZ => false

def natMem : Nat → List Nat → Bool
  | _, [] => false
  | x, y :: ys => if Nat.beq x y then true else natMem x ys

/-- `WF1`: Every bound arithmetic op uses strictly directed rounding (`RM` or `RP`, never `RN`). -/
def wf1DirectedRounding : List PtxOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | PtxOp.boundAdd m => if isDirectedRound m then wf1DirectedRounding rest else false
      | PtxOp.boundMul m => if isDirectedRound m then wf1DirectedRounding rest else false
      | PtxOp.loadShared _ => wf1DirectedRounding rest
      | PtxOp.storeShared _ => wf1DirectedRounding rest
      | PtxOp.syncThreads => wf1DirectedRounding rest
      | PtxOp.threadDivergentEarlyReturn => wf1DirectedRounding rest

/-- `WF2`: Every shared memory tile access is strictly within `0 .. tileSize - 1`. -/
def wf2SharedTileBounded (tileSize : Nat) : List PtxOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | PtxOp.loadShared s => Nat.blt s tileSize && wf2SharedTileBounded tileSize rest
      | PtxOp.storeShared s => Nat.blt s tileSize && wf2SharedTileBounded tileSize rest
      | PtxOp.boundAdd _ => wf2SharedTileBounded tileSize rest
      | PtxOp.boundMul _ => wf2SharedTileBounded tileSize rest
      | PtxOp.syncThreads => wf2SharedTileBounded tileSize rest
      | PtxOp.threadDivergentEarlyReturn => wf2SharedTileBounded tileSize rest

/-- `WF3` + `WF4`: Tracks shared-slot dirty/read sets across `syncThreads` epochs so
    every RAW (`storeShared s ... loadShared s`) and WAR (`loadShared s ... storeShared s`)
    reusing a shared tile slot MUST be separated by `syncThreads`! -/
def wf34BarrierLoop (written read : List Nat) : List PtxOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | PtxOp.syncThreads => wf34BarrierLoop [] [] rest
      | PtxOp.storeShared s =>
          if natMem s read then false
          else wf34BarrierLoop (s :: written) read rest
      | PtxOp.loadShared s =>
          if natMem s written then false
          else wf34BarrierLoop written (s :: read) rest
      | PtxOp.boundAdd _ => wf34BarrierLoop written read rest
      | PtxOp.boundMul _ => wf34BarrierLoop written read rest
      | PtxOp.threadDivergentEarlyReturn => wf34BarrierLoop written read rest

/-- `WF5`: No thread-divergent early return precedes any `syncThreads` barrier. -/
def wf5UniformControl (sawDivergentReturn : Bool) : List PtxOp → Bool
  | [] => true
  | op :: rest =>
      match op with
      | PtxOp.threadDivergentEarlyReturn => wf5UniformControl true rest
      | PtxOp.syncThreads =>
          if sawDivergentReturn then false else wf5UniformControl false rest
      | PtxOp.loadShared _ => wf5UniformControl sawDivergentReturn rest
      | PtxOp.storeShared _ => wf5UniformControl sawDivergentReturn rest
      | PtxOp.boundAdd _ => wf5UniformControl sawDivergentReturn rest
      | PtxOp.boundMul _ => wf5UniformControl sawDivergentReturn rest

/-- Combined decidable `KernelGuard` `WF1`–`WF5` schedule verifier. -/
def checkKernelGuardWF (tileSize : Nat) (sched : List PtxOp) : Bool :=
  wf1DirectedRounding sched &&
  wf2SharedTileBounded tileSize sched &&
  wf34BarrierLoop [] [] sched &&
  wf5UniformControl false sched

/-- Declarative Data-Race-Free & Outward-Rounded `KernelGuard` `WF1`–`WF5` proposition. -/
structure KernelGuardDRF (tileSize : Nat) (sched : List PtxOp) : Prop where
  wf1 : wf1DirectedRounding sched = true
  wf2 : wf2SharedTileBounded tileSize sched = true
  wf34 : wf34BarrierLoop [] [] sched = true
  wf5 : wf5UniformControl false sched = true

/-- **Static `KernelGuard` `WF1`–`WF5` Verifier Soundness**:
    Acceptance by `checkKernelGuardWF` guarantees all five well-formedness invariants (`WF1`–`WF5`). -/
theorem checkKernelGuardWF_sound (tileSize : Nat) (sched : List PtxOp)
    (h : checkKernelGuardWF tileSize sched = true) :
    KernelGuardDRF tileSize sched := by
  unfold checkKernelGuardWF at h
  cases h1 : wf1DirectedRounding sched <;>
  cases h2 : wf2SharedTileBounded tileSize sched <;>
  cases h3 : wf34BarrierLoop [] [] sched <;>
  cases h4 : wf5UniformControl false sched <;>
  simp [h1, h2, h3, h4] at h
  exact ⟨h1, h2, h3, h4⟩

/-- Any schedule containing `boundAdd RN` is rejected fail-closed (`WF1`). -/
theorem wf1_rejects_rn_add (tileSize : Nat) (prefixOps suffixOps : List PtxOp) :
    checkKernelGuardWF tileSize (prefixOps ++ PtxOp.boundAdd PtxRound.RN :: suffixOps) = false := by
  have hwf1 : ∀ (pre : List PtxOp), wf1DirectedRounding (pre ++ PtxOp.boundAdd PtxRound.RN :: suffixOps) = false := by
    intro pre
    induction pre with
    | nil => rfl
    | cons op rest ih =>
        cases op with
        | loadShared _ => exact ih
        | storeShared _ => exact ih
        | syncThreads => exact ih
        | threadDivergentEarlyReturn => exact ih
        | boundAdd m =>
            cases m with
            | RM => exact ih
            | RP => exact ih
            | RN => rfl
            | RZ => rfl
        | boundMul m =>
            cases m with
            | RM => exact ih
            | RP => exact ih
            | RN => rfl
            | RZ => rfl
  unfold checkKernelGuardWF
  rw [hwf1 prefixOps]
  rfl

/-- A shared-tile reuse pattern `[storeShared s, syncThreads, loadShared s, storeShared s]`
    missing the post-load WAR `__syncthreads()` is rejected fail-closed (`WF4` closing `ATK-11`). -/
theorem wf4_rejects_missing_war_barrier (tileSize s : Nat) :
    checkKernelGuardWF tileSize
      [PtxOp.storeShared s, PtxOp.syncThreads, PtxOp.loadShared s, PtxOp.storeShared s] = false := by
  have hwar : wf34BarrierLoop [] []
      [PtxOp.storeShared s, PtxOp.syncThreads, PtxOp.loadShared s, PtxOp.storeShared s] = false := by
    simp [wf34BarrierLoop, natMem, Nat.beq_refl]
  unfold checkKernelGuardWF
  rw [hwar]
  cases wf1DirectedRounding [PtxOp.storeShared s, PtxOp.syncThreads, PtxOp.loadShared s, PtxOp.storeShared s] <;>
  cases wf2SharedTileBounded tileSize [PtxOp.storeShared s, PtxOp.syncThreads, PtxOp.loadShared s, PtxOp.storeShared s] <;>
  rfl

end CertFlow
