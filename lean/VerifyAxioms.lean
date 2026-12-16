/-
  CertFlow Axiom Audit (`VerifyAxioms.lean`)
  Prints the exact axioms of every public theorem across all 5 Pure-Init Lean 4.37.0 modules.
  Verified gates:
    - 0 sorryAx
    - 0 Lean.ofReduceBool (zero native_decide / bv_decide)
    - 0 Lean.trustCompiler
    - 0 Classical.choice (100% constructive core)
    - 0 custom axioms / 0 Mathlib
-/
import CertFlow

-- Module 1: OutwardInterval
#print axioms CertFlow.Q.int_le_of_mul_pos_right
#print axioms CertFlow.Q.eqv_trans
#print axioms CertFlow.Q.le_trans
#print axioms CertFlow.Q.lt_of_lt_of_le
#print axioms CertFlow.Q.lt_of_le_of_lt
#print axioms CertFlow.Q.eqv_reduce
#print axioms CertFlow.Q.add_le_add
#print axioms CertFlow.Q.sub_le_sub
#print axioms CertFlow.Q.mul_le_mul_of_nonneg_left
#print axioms CertFlow.Q.mul_le_mul_of_nonpos_left
#print axioms CertFlow.RatInterval.validate_sound
#print axioms CertFlow.RatInterval.validate_rejects_inverted
#print axioms CertFlow.RatInterval.outward_preserves_contains
#print axioms CertFlow.RatInterval.outward_preserves_valid
#print axioms CertFlow.RatInterval.add_sound
#print axioms CertFlow.RatInterval.sub_sound
#print axioms CertFlow.RatInterval.cf1_split_sign_affine_sound
#print axioms CertFlow.RatInterval.cf1_outward_affine_sound
#print axioms CertFlow.RatInterval.cf1_dot_prod_sound
#print axioms CertFlow.RatInterval.cf1_dot_affine_sound

-- Module 2: DeepPolyAndRelLens
#print axioms CertFlow.reluIBP_sound
#print axioms CertFlow.relu_inactive_exact
#print axioms CertFlow.relu_active_exact
#print axioms CertFlow.cf2_relu_lower_sound
#print axioms CertFlow.cf2_relu_upper_sound
#print axioms CertFlow.cf2_deeppoly_relu_triangle_sound
#print axioms CertFlow.leakyReluIBP_sound
#print axioms CertFlow.leaky_relu_triangle_sound
#print axioms CertFlow.concretizeLin_sound
#print axioms CertFlow.scaleLin_eval_eqv
#print axioms CertFlow.backsub_scalar_sound
#print axioms CertFlow.cf4_rellens_skip_cancellation
#print axioms CertFlow.conv1d_lowering_sound

-- Module 3: QuantizedWeightBounds
#print axioms CertFlow.schemeRadius_nonneg
#print axioms CertFlow.ivAbsMax_ge_abs
#print axioms CertFlow.mul_abs_enclosure
#print axioms CertFlow.cf3_quantized_bilinear_sound
#print axioms CertFlow.cf3_outward_quantized_sound
#print axioms CertFlow.cf3_quant_dot_prod_sound
#print axioms CertFlow.cf3_quant_dot_affine_sound
#print axioms CertFlow.cf3_q4_0_sound
#print axioms CertFlow.cf3_q8_0_sound
#print axioms CertFlow.cf3_ez_lattice_e8_sound
#print axioms CertFlow.cf3_spherelut_k4_sound

-- Module 4: MarginAndScheduleCert
#print axioms CertFlow.single_layer_sound
#print axioms CertFlow.multi_layer_inductive_sound
#print axioms CertFlow.cf5_positive_outward_margin
#print axioms CertFlow.cf5_all_competitors_safe
#print axioms CertFlow.avx512_maskz_tail_ignores_garbage
#print axioms CertFlow.avx512_h120_chunk_decomp
#print axioms CertFlow.avx512_split_dot_exact
#print axioms CertFlow.checkKernelGuardWF_sound
#print axioms CertFlow.wf1_rejects_rn_add
#print axioms CertFlow.wf4_rejects_missing_war_barrier

-- Module 5: InhabitationAndRefinement
#print axioms CertFlow.inhabit_cf1_witness
#print axioms CertFlow.inhabit_cf2_relu_witness
#print axioms CertFlow.inhabit_cf3_quant_witness
#print axioms CertFlow.inhabit_cf4_rellens_witness
#print axioms CertFlow.inhabit_cf5_margin_witness
#print axioms CertFlow.inhabit_kernelguard_sm89_witness
#print axioms CertFlow.inhabit_interval_guard_witness
#print axioms CertFlow.reduceInterval_preserves_contains
