"""CertFlow v1.0.0 — ctypes Bridge & Reproducible MSVC AVX-512F EVEX DLL Builder.

Caches the loaded DLL handle at module level before calling Path.resolve()
to avoid the Windows GetFinalPathNameByHandleW (~300 us/call) hot-path cliff.
All ctypes entrypoints bind explicit argtypes and restype (never default c_int).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Return codes mirrored from csrc/certflow_kernels.h
CERTFLOW_OK = 0
CERTFLOW_ERR_INVALID_ARGS = -1
CERTFLOW_ERR_NON_FINITE_IN = -2
CERTFLOW_ERR_INVERTED_BOX = -3
CERTFLOW_ERR_NON_FINITE_OUT = -4
CERTFLOW_ERR_NO_AVX512F = -5
CERTFLOW_ERR_NEG_RADIUS = -6

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DLL_PATH = _REPO_ROOT / "artifacts" / "build" / "certflow_kernels.dll"
DEFAULT_CPP_PATH = _REPO_ROOT / "csrc" / "certflow_kernels.cpp"
DEFAULT_VCVARS_BAT = (
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools")
    / "VC"
    / "Auxiliary"
    / "Build"
    / "vcvars64.bat"
)


class CertFlowError(ValueError):
    """Base fail-closed certification error."""


class NonFiniteInputError(CertFlowError):
    """Raised when NaN or ±Inf is detected in inputs, weights, biases, or outputs."""


class InvertedIntervalError(CertFlowError):
    """Raised when an interval violates l <= u."""


class NegativeRadiusError(CertFlowError):
    """Raised when a quantization perturbation radius delta_q < 0."""


class TamperedCertificateError(CertFlowError):
    """Raised when SHA-256 verification fails on golden vectors or RobustnessCert."""


class UnsoundDSLError(CertFlowError):
    """Raised when a declarative DSL abstract transformer violates soundness invariants."""


class UnsoundScheduleError(CertFlowError):
    """Raised when an emitted sm_89 PTX kernel violates KernelGuard WF1-WF5."""


def _check_rc(rc: int, op_name: str) -> None:
    if rc == CERTFLOW_OK:
        return
    if rc == CERTFLOW_ERR_NON_FINITE_IN:
        raise NonFiniteInputError(f"{op_name}: non-finite (NaN/Inf) input rejected fail-closed")
    if rc == CERTFLOW_ERR_INVERTED_BOX:
        raise InvertedIntervalError(f"{op_name}: inverted interval (lo > hi) rejected fail-closed")
    if rc == CERTFLOW_ERR_NON_FINITE_OUT:
        raise NonFiniteInputError(f"{op_name}: non-finite or inverted output rejected fail-closed")
    if rc == CERTFLOW_ERR_NEG_RADIUS:
        raise NegativeRadiusError(f"{op_name}: negative quantization radius rejected fail-closed")
    if rc == CERTFLOW_ERR_NO_AVX512F:
        raise CertFlowError(f"{op_name}: host CPU lacks AVX-512F OSXSAVE support")
    raise CertFlowError(f"{op_name}: invalid arguments or native error (rc={rc})")


def build_avx512_dll(
    cpp_path: Path = DEFAULT_CPP_PATH,
    dll_path: Path = DEFAULT_DLL_PATH,
    vcvars_bat: Path = DEFAULT_VCVARS_BAT,
) -> Path:
    """Compile csrc/certflow_kernels.cpp -> artifacts/build/certflow_kernels.dll (MSVC or g++)."""
    dll_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("No C++20 compiler found (g++/clang++)")
        proc = subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++20",
                "-ffp-contract=off",
                "-frounding-math",
                "-shared",
                "-fPIC",
                str(cpp_path),
                "-o",
                str(dll_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(_REPO_ROOT),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"POSIX C++20 build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        return dll_path
    obj_path = dll_path.with_suffix(".obj")
    if not vcvars_bat.exists():
        raise FileNotFoundError(f"VS 2022 BuildTools vcvars64.bat not found: {vcvars_bat}")

    # Write a tiny temp .bat so cmd /c quoting never strips outer quotes on Windows
    with tempfile.TemporaryDirectory(prefix="certflow_msvc_") as tmp:
        bat = Path(tmp) / "build_certflow.bat"
        bat.write_text(
            "@echo off\n"
            f'call "{vcvars_bat}" >nul\n'
            "if errorlevel 1 exit /b %errorlevel%\n"
            "cl /nologo /O2 /arch:AVX512 /fp:strict /std:c++20 /LD /W3 "
            f'"{cpp_path}" /Fo:"{obj_path}" /Fe:"{dll_path}"\n',
            encoding="utf-8",
            newline="\n",
        )
        proc = subprocess.run(
            ["cmd", "/c", str(bat)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(_REPO_ROOT),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"MSVC build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
    return dll_path


_C_F32_P = ctypes.POINTER(ctypes.c_float)


class _CertFlowLib:
    """Typed ctypes bindings for certflow_kernels.dll."""

    def __init__(self, dll_path: Path) -> None:
        self._lib = ctypes.CDLL(str(dll_path))
        self.dll_path = dll_path

        self._lib.certflow_has_avx512f.argtypes = []
        self._lib.certflow_has_avx512f.restype = ctypes.c_int32

        self._lib.certflow_affine_evex_f32.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_affine_evex_f32.restype = ctypes.c_int32

        self._lib.certflow_quant_affine_evex_f32.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_quant_affine_evex_f32.restype = ctypes.c_int32

        self._lib.certflow_deeppoly_concretize_evex_f32.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_deeppoly_concretize_evex_f32.restype = ctypes.c_int32

        self._lib.certflow_relu_ibp_evex_f32.argtypes = [
            ctypes.c_int32,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_relu_ibp_evex_f32.restype = ctypes.c_int32

        self._lib.certflow_leaky_relu_ibp_evex_f32.argtypes = [
            ctypes.c_int32,
            ctypes.c_float,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_leaky_relu_ibp_evex_f32.restype = ctypes.c_int32

        self._lib.certflow_evex_add_probe_f32.argtypes = [
            ctypes.c_float,
            ctypes.c_float,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_evex_add_probe_f32.restype = ctypes.c_int32

        self._lib.certflow_evex_mul_probe_f32.argtypes = [
            ctypes.c_float,
            ctypes.c_float,
            _C_F32_P,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_evex_mul_probe_f32.restype = ctypes.c_int32

        self._lib.certflow_evex_div_probe_f32.argtypes = [
            ctypes.c_float,
            ctypes.c_float,
            _C_F32_P,
            _C_F32_P,
        ]
        self._lib.certflow_evex_div_probe_f32.restype = ctypes.c_int32

        self._lib.certflow_affine_fesetround_f32.argtypes = (
            self._lib.certflow_affine_evex_f32.argtypes
        )
        self._lib.certflow_affine_fesetround_f32.restype = ctypes.c_int32

        self._lib.certflow_affine_fesetround_batched_f32.argtypes = (
            self._lib.certflow_affine_evex_f32.argtypes
        )
        self._lib.certflow_affine_fesetround_batched_f32.restype = ctypes.c_int32

        self._lib.certflow_quant_affine_fesetround_f32.argtypes = (
            self._lib.certflow_quant_affine_evex_f32.argtypes
        )
        self._lib.certflow_quant_affine_fesetround_f32.restype = ctypes.c_int32


_DEFAULT_LIB: _CertFlowLib | None = None


def load_avx512_lib(dll_path: Path | None = None, auto_build: bool = True) -> _CertFlowLib:
    """Return cached native AVX-512F EVEX DLL handle (avoiding per-call Path.resolve())."""
    global _DEFAULT_LIB
    if dll_path is None and _DEFAULT_LIB is not None:
        return _DEFAULT_LIB
    target = DEFAULT_DLL_PATH if dll_path is None else dll_path
    if not target.exists():
        if auto_build:
            build_avx512_dll(dll_path=target)
        else:
            raise FileNotFoundError(f"CertFlow AVX-512 DLL missing: {target}")
    lib = _CertFlowLib(target)
    if dll_path is None:
        _DEFAULT_LIB = lib
    return lib


def _f32_ptr(arr: NDArray[np.float32]) -> ctypes._Pointer[ctypes.c_float]:
    return arr.ctypes.data_as(_C_F32_P)


def _as_f32_1d(x: NDArray[np.floating] | list[float]) -> NDArray[np.float32]:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise CertFlowError(f"Expected 1D float32 array, got shape {arr.shape}")
    return arr


def _as_f32_2d(x: NDArray[np.floating] | list[list[float]]) -> NDArray[np.float32]:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise CertFlowError(f"Expected 2D float32 array, got shape {arr.shape}")
    return arr


def has_avx512f() -> bool:
    return bool(load_avx512_lib()._lib.certflow_has_avx512f())


def affine_evex_f32(
    W: NDArray[np.float32],
    b: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Zero-flush AVX-512F EVEX {rd-sae}/{ru-sae} outward-rounded affine step."""
    lib = load_avx512_lib()._lib
    W2 = _as_f32_2d(W)
    b1 = _as_f32_1d(b)
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    out_dim, in_dim = W2.shape
    if b1.shape[0] != out_dim or xl.shape[0] != in_dim or xh.shape[0] != in_dim:
        raise CertFlowError(
            f"Shape mismatch: W={W2.shape}, b={b1.shape}, x_lo={xl.shape}, x_hi={xh.shape}"
        )
    y_lo = np.empty(out_dim, dtype=np.float32)
    y_hi = np.empty(out_dim, dtype=np.float32)
    rc = int(
        lib.certflow_affine_evex_f32(
            out_dim,
            in_dim,
            _f32_ptr(W2),
            _f32_ptr(b1),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_affine_evex_f32")
    return y_lo, y_hi


def quant_affine_evex_f32(
    W_hat: NDArray[np.float32],
    delta_q: NDArray[np.float32],
    b: NDArray[np.float32],
    b_dq: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Zero-flush AVX-512F EVEX quantized bilinear weight-perturbation affine step (CF3)."""
    lib = load_avx512_lib()._lib
    W2 = _as_f32_2d(W_hat)
    dq2 = _as_f32_2d(delta_q)
    b1 = _as_f32_1d(b)
    bdq1 = _as_f32_1d(b_dq)
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    out_dim, in_dim = W2.shape
    if (
        dq2.shape != W2.shape
        or b1.shape[0] != out_dim
        or bdq1.shape[0] != out_dim
        or xl.shape[0] != in_dim
        or xh.shape[0] != in_dim
    ):
        raise CertFlowError("Shape mismatch in quant_affine_evex_f32")
    y_lo = np.empty(out_dim, dtype=np.float32)
    y_hi = np.empty(out_dim, dtype=np.float32)
    rc = int(
        lib.certflow_quant_affine_evex_f32(
            out_dim,
            in_dim,
            _f32_ptr(W2),
            _f32_ptr(dq2),
            _f32_ptr(b1),
            _f32_ptr(bdq1),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_quant_affine_evex_f32")
    return y_lo, y_hi


def deeppoly_concretize_evex_f32(
    A_lo: NDArray[np.float32],
    b_lo: NDArray[np.float32],
    A_hi: NDArray[np.float32],
    b_hi: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Zero-flush AVX-512F EVEX symbolic DeepPoly/RelLens concretizer."""
    lib = load_avx512_lib()._lib
    Al = _as_f32_2d(A_lo)
    Ah = _as_f32_2d(A_hi)
    bl = _as_f32_1d(b_lo)
    bh = _as_f32_1d(b_hi)
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    out_dim, in_dim = Al.shape
    if (
        Ah.shape != Al.shape
        or bl.shape[0] != out_dim
        or bh.shape[0] != out_dim
        or xl.shape[0] != in_dim
        or xh.shape[0] != in_dim
    ):
        raise CertFlowError("Shape mismatch in deeppoly_concretize_evex_f32")
    y_lo = np.empty(out_dim, dtype=np.float32)
    y_hi = np.empty(out_dim, dtype=np.float32)
    rc = int(
        lib.certflow_deeppoly_concretize_evex_f32(
            out_dim,
            in_dim,
            _f32_ptr(Al),
            _f32_ptr(bl),
            _f32_ptr(Ah),
            _f32_ptr(bh),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_deeppoly_concretize_evex_f32")
    return y_lo, y_hi


def relu_ibp_evex_f32(
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    lib = load_avx512_lib()._lib
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    if xl.shape != xh.shape:
        raise CertFlowError("Shape mismatch in relu_ibp_evex_f32")
    y_lo = np.empty_like(xl)
    y_hi = np.empty_like(xh)
    rc = int(
        lib.certflow_relu_ibp_evex_f32(
            xl.shape[0], _f32_ptr(xl), _f32_ptr(xh), _f32_ptr(y_lo), _f32_ptr(y_hi)
        )
    )
    _check_rc(rc, "certflow_relu_ibp_evex_f32")
    return y_lo, y_hi


def leaky_relu_ibp_evex_f32(
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
    beta: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    lib = load_avx512_lib()._lib
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    if xl.shape != xh.shape:
        raise CertFlowError("Shape mismatch in leaky_relu_ibp_evex_f32")
    y_lo = np.empty_like(xl)
    y_hi = np.empty_like(xh)
    rc = int(
        lib.certflow_leaky_relu_ibp_evex_f32(
            xl.shape[0],
            ctypes.c_float(beta),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_leaky_relu_ibp_evex_f32")
    return y_lo, y_hi


def evex_add_probe_f32(a: float, b: float) -> tuple[float, float, float]:
    lib = load_avx512_lib()._lib
    rd, ru, rne = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    rc = int(
        lib.certflow_evex_add_probe_f32(
            ctypes.c_float(a),
            ctypes.c_float(b),
            ctypes.byref(rd),
            ctypes.byref(ru),
            ctypes.byref(rne),
        )
    )
    _check_rc(rc, "certflow_evex_add_probe_f32")
    return float(rd.value), float(ru.value), float(rne.value)


def evex_mul_probe_f32(a: float, b: float) -> tuple[float, float, float]:
    lib = load_avx512_lib()._lib
    rd, ru, rne = ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
    rc = int(
        lib.certflow_evex_mul_probe_f32(
            ctypes.c_float(a),
            ctypes.c_float(b),
            ctypes.byref(rd),
            ctypes.byref(ru),
            ctypes.byref(rne),
        )
    )
    _check_rc(rc, "certflow_evex_mul_probe_f32")
    return float(rd.value), float(ru.value), float(rne.value)


def evex_div_probe_f32(a: float, b: float) -> tuple[float, float]:
    lib = load_avx512_lib()._lib
    rd, ru = ctypes.c_float(), ctypes.c_float()
    rc = int(
        lib.certflow_evex_div_probe_f32(
            ctypes.c_float(a), ctypes.c_float(b), ctypes.byref(rd), ctypes.byref(ru)
        )
    )
    _check_rc(rc, "certflow_evex_div_probe_f32")
    return float(rd.value), float(ru.value)


def affine_fesetround_f32(
    W: NDArray[np.float32],
    b: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
    batched: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Scalar fesetround(FE_DOWNWARD/FE_UPWARD) baseline for Cohort B comparison."""
    lib = load_avx512_lib()._lib
    W2 = _as_f32_2d(W)
    b1 = _as_f32_1d(b)
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    out_dim, in_dim = W2.shape
    y_lo = np.empty(out_dim, dtype=np.float32)
    y_hi = np.empty(out_dim, dtype=np.float32)
    fn = (
        lib.certflow_affine_fesetround_batched_f32
        if batched
        else lib.certflow_affine_fesetround_f32
    )
    rc = int(
        fn(
            out_dim,
            in_dim,
            _f32_ptr(W2),
            _f32_ptr(b1),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_affine_fesetround_f32")
    return y_lo, y_hi


def quant_affine_fesetround_f32(
    W_hat: NDArray[np.float32],
    delta_q: NDArray[np.float32],
    b: NDArray[np.float32],
    b_dq: NDArray[np.float32],
    x_lo: NDArray[np.float32],
    x_hi: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Scalar fesetround quantized affine baseline for Cohort B comparison."""
    lib = load_avx512_lib()._lib
    W2 = _as_f32_2d(W_hat)
    dq2 = _as_f32_2d(delta_q)
    b1 = _as_f32_1d(b)
    bdq1 = _as_f32_1d(b_dq)
    xl = _as_f32_1d(x_lo)
    xh = _as_f32_1d(x_hi)
    out_dim, in_dim = W2.shape
    y_lo = np.empty(out_dim, dtype=np.float32)
    y_hi = np.empty(out_dim, dtype=np.float32)
    rc = int(
        lib.certflow_quant_affine_fesetround_f32(
            out_dim,
            in_dim,
            _f32_ptr(W2),
            _f32_ptr(dq2),
            _f32_ptr(b1),
            _f32_ptr(bdq1),
            _f32_ptr(xl),
            _f32_ptr(xh),
            _f32_ptr(y_lo),
            _f32_ptr(y_hi),
        )
    )
    _check_rc(rc, "certflow_quant_affine_fesetround_f32")
    return y_lo, y_hi
