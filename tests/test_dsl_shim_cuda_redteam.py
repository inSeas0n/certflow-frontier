"""DSL Soundness Validator, Drop-In Shim, Static sm_89 KernelGuard & Red-Team Tests."""

from __future__ import annotations

import numpy as np
import pytest

from bench.cohort_c_redteam_12atk import run_cohort_c
from certflow import (
    CANONICAL_CERTFLOW_DSL,
    BoundedModule,
    BoundedTensor,
    LinearLayer,
    PerturbationLpNorm,
    QuantScheme,
    ReLULayer,
    ResidualSkipSubLayer,
    RobustnessCert,
    SequentialModel,
    TamperedCertificateError,
    UnsoundDSLError,
    UnsoundScheduleError,
    certify,
    emit_affine_sm89_kernel,
    emit_quant_affine_sm89_kernel,
    parse_dsl,
    verify_cuda_source_static,
)


def test_canonical_dsl_and_unsound_rejections() -> None:
    prog = parse_dsl(CANONICAL_CERTFLOW_DSL)
    assert prog.soundness_checked is True
    assert len(prog.rules) == 7

    bad_specs = [
        "transformer Linear domain=IBP round_lo=RNE round_hi=RU",
        "transformer Linear domain=IBP round_lo=RD round_hi=RN",
        "transformer Linear domain=DeepPoly round_lo=RD round_hi=RU split_sign=false",
        "transformer ReLU domain=DeepPoly round_lo=RD round_hi=RU intercept=false",
        "transformer ReLU domain=DeepPoly round_lo=RD round_hi=RU alpha=1.25",
        "transformer QuantLinear domain=QuantIBP round_lo=RD round_hi=RU quant_dq=false",
        "transformer ResidualSub domain=RelLens round_lo=RD round_hi=RU relational=false",
    ]
    for bad in bad_specs:
        with pytest.raises(UnsoundDSLError):
            parse_dsl(bad)


def test_auto_lirpa_compatible_bounded_module_shim() -> None:
    model = SequentialModel(
        layers=(
            LinearLayer.from_arrays(W=[[1.0, 0.5], [-0.5, 1.0], [0.5, -0.5]], b=[0.25, 0.25, 0.0]),
            ReLULayer(),
            LinearLayer.from_arrays(W=[[1.0, 0.5, 0.5], [-0.5, -0.25, 0.25]], b=[1.0, -0.5]),
        ),
        name="lirpa_shim_net",
    )
    bm = BoundedModule(model, backend="avx512")
    ptb = PerturbationLpNorm(eps=0.125)
    bt = BoundedTensor([0.5, 0.25], ptb)
    lb_ibp, ub_ibp = bm.compute_bounds(x=(bt,), method="IBP", target_class=0)
    lb_crown, ub_crown = bm.compute_bounds(x=(bt,), method="CROWN", target_class=0)
    assert np.all(lb_ibp <= ub_ibp)
    assert np.all(lb_crown <= ub_crown)
    assert bm.last_cert is not None
    assert bm.last_cert.is_certified is True
    assert bm.last_cert.verify_integrity() is True

    # JSON round-trip and tamper check
    raw = bm.last_cert.to_json()
    reloaded = RobustnessCert.from_json(raw)
    assert reloaded.sha256 == bm.last_cert.sha256
    with pytest.raises(TamperedCertificateError):
        RobustnessCert.from_json(raw.replace('"model_name": "lirpa_shim_net"', '"model_name": "x"'))

    # Quantized shim path
    q_cert = certify(
        model,
        bt.x_lo,
        bt.x_hi,
        target_class=0,
        quant_scheme=QuantScheme.Q8_0,
        backend="avx512",
    )
    assert q_cert.is_certified is True

    # RelLens skip cancellation via shim
    skip = SequentialModel(layers=(ResidualSkipSubLayer(),), name="skip_shim")
    s_cert = certify(skip, [-2.0, -1.0], [2.0, 1.0], method="RelLens", backend="avx512")
    assert s_cert.bounds_lo == [0.0, 0.0] and s_cert.bounds_hi == [0.0, 0.0]


def test_static_sm89_ptx_emission_and_kernelguard_wf1_to_wf5() -> None:
    cu_aff, cert_aff = emit_affine_sm89_kernel()
    assert cert_aff.all_wf_passed is True
    assert cert_aff.gpu_launches_executed == 0
    assert "#include" not in cu_aff

    cu_q, cert_q = emit_quant_affine_sm89_kernel()
    assert cert_q.all_wf_passed is True
    assert cert_q.gpu_launches_executed == 0
    assert "add.rm.f32" in cu_q and "add.rp.f32" in cu_q

    # Inject #include -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(
            "#include <cuda_fp16.h>\n" + cu_aff, "bad_inc", 256, 256, cert_aff.schedule_ops
        )

    # Inject inward add.rn.f32 -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(
            cu_aff.replace("add.rm.f32", "add.rn.f32", 1),
            "bad_rn",
            256,
            256,
            cert_aff.schedule_ops,
        )

    # Inject WF2 out-of-bounds shared slot -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(cu_aff, "bad_wf2", 16, 16, [{"op": "storeShared", "slot": 16}])

    # Inject WF3 RAW race (store then load without sync) -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(
            cu_aff,
            "bad_wf3",
            16,
            16,
            [{"op": "storeShared", "slot": 0}, {"op": "loadShared", "slot": 0}],
        )

    # Inject WF4 WAR race -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(
            cu_aff,
            "bad_wf4",
            16,
            16,
            [
                {"op": "storeShared", "slot": 0},
                {"op": "syncThreads"},
                {"op": "loadShared", "slot": 0},
                {"op": "storeShared", "slot": 0},
            ],
        )

    # Inject WF5 divergent early return before barrier -> rejected
    with pytest.raises(UnsoundScheduleError):
        verify_cuda_source_static(
            cu_aff,
            "bad_wf5",
            16,
            16,
            [{"op": "threadDivergentEarlyReturn"}, {"op": "syncThreads"}],
        )


def test_cohort_c_redteam_12_of_12_attacks_blocked() -> None:
    report = run_cohort_c()
    assert report["all_blocked"] is True
    assert report["attacks_blocked"] == 12
    assert report["attacks_total"] == 12
