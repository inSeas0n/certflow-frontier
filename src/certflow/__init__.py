"""CertFlow v1.0.0 — Proof-Carrying Outward-Rounded & Quantized DNN Certifier Compiler."""

from certflow.codegen_avx512 import (
    CertFlowError,
    InvertedIntervalError,
    NegativeRadiusError,
    NonFiniteInputError,
    TamperedCertificateError,
    UnsoundDSLError,
    UnsoundScheduleError,
    has_avx512f,
)
from certflow.codegen_cuda import (
    KernelGuardScheduleCert,
    emit_affine_sm89_kernel,
    emit_all_sm89_artifacts,
    emit_quant_affine_sm89_kernel,
    verify_cuda_source_static,
)
from certflow.dsl import (
    CANONICAL_CERTFLOW_DSL,
    CertFlowProgram,
    TransformerRule,
    parse_dsl,
    validate_program,
    validate_transformer_rule,
)
from certflow.quant_bounds import QuantizedWeights, QuantScheme, quantize_weights
from certflow.shim import (
    BoundedModule,
    BoundedTensor,
    Conv1DLayer,
    LeakyReLULayer,
    LinearLayer,
    PerturbationLpNorm,
    ReLULayer,
    ResidualMLPLayer,
    ResidualSkipSubLayer,
    RobustnessCert,
    SequentialModel,
    certify,
)
from certflow.verify import verify_golden_sha256, verify_three_way_enclosure

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BoundedModule",
    "BoundedTensor",
    "CANONICAL_CERTFLOW_DSL",
    "CertFlowError",
    "CertFlowProgram",
    "Conv1DLayer",
    "InvertedIntervalError",
    "KernelGuardScheduleCert",
    "LeakyReLULayer",
    "LinearLayer",
    "NegativeRadiusError",
    "NonFiniteInputError",
    "PerturbationLpNorm",
    "QuantScheme",
    "QuantizedWeights",
    "ReLULayer",
    "ResidualMLPLayer",
    "ResidualSkipSubLayer",
    "RobustnessCert",
    "SequentialModel",
    "TamperedCertificateError",
    "TransformerRule",
    "UnsoundDSLError",
    "UnsoundScheduleError",
    "certify",
    "emit_affine_sm89_kernel",
    "emit_all_sm89_artifacts",
    "emit_quant_affine_sm89_kernel",
    "has_avx512f",
    "parse_dsl",
    "quantize_weights",
    "validate_program",
    "validate_transformer_rule",
    "verify_cuda_source_static",
    "verify_golden_sha256",
    "verify_three_way_enclosure",
]
