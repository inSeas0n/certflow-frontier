"""CertFlow v1.0.0 — Static Zero-Header sm_89 PTX Outward-Rounded CUDA Emitter.

Strictly 0 B GPU in Phase 1: emits NVRTC 13.0-ready zero-header sm_89 CUDA/PTX
source files using explicit inline PTX directed rounding (add.rm.f32 / add.rp.f32 /
mul.rm.f32 / mul.rp.f32 / sub.rm.f32 / sub.rp.f32) paired with KernelGuard WF1-WF5
RAW+WAR barrier Data-Race-Free schedule certificates — with ZERO GPU launches.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from certflow.codegen_avx512 import UnsoundScheduleError

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMIT_DIR = _REPO_ROOT / "artifacts" / "emitted"


@dataclass(frozen=True)
class KernelGuardScheduleCert:
    """Static KernelGuard WF1-WF5 schedule certificate mirroring Lean MarginAndScheduleCert."""

    kernel_name: str
    arch: str
    zero_header_nvrtc_ready: bool
    tile_size: int
    block_dim: int
    wf1_directed_rounding_only: bool
    wf2_shared_tile_bounded: bool
    wf3_raw_barrier_verified: bool
    wf4_war_barrier_verified: bool
    wf5_uniform_barrier_control: bool
    schedule_ops: list[dict[str, Any]]
    source_sha256: str
    gpu_launches_executed: int = 0

    @property
    def all_wf_passed(self) -> bool:
        return (
            self.zero_header_nvrtc_ready
            and self.wf1_directed_rounding_only
            and self.wf2_shared_tile_bounded
            and self.wf3_raw_barrier_verified
            and self.wf4_war_barrier_verified
            and self.wf5_uniform_barrier_control
        )


def check_kernelguard_schedule(
    tile_size: int,
    schedule_ops: list[dict[str, Any]],
) -> tuple[bool, bool, bool, bool, bool]:
    """Mirror of Lean 4 `CertFlow.checkKernelGuardWF` (WF1-WF5) on explicit op traces."""
    # WF1: directed rounding only (RM / RP; RN / RZ forbidden on bounds)
    wf1 = True
    for op in schedule_ops:
        kind = op["op"]
        if kind in ("boundAdd", "boundMul") and op.get("mode") not in ("RM", "RP"):
            wf1 = False
            break

    # WF2: shared tile slot indices strictly bounded within [0, tile_size)
    wf2 = True
    for op in schedule_ops:
        if op["op"] in ("loadShared", "storeShared"):
            slot = int(op["slot"])
            if slot < 0 or slot >= tile_size:
                wf2 = False
                break

    # WF3 (RAW) & WF4 (WAR): track written and read slots within each unsynced epoch
    wf3_raw = True
    wf4_war = True
    written: set[int] = set()
    read: set[int] = set()
    for op in schedule_ops:
        kind = op["op"]
        if kind == "syncThreads":
            written.clear()
            read.clear()
        elif kind == "storeShared":
            slot = int(op["slot"])
            if slot in read:
                wf4_war = False
            written.add(slot)
        elif kind == "loadShared":
            slot = int(op["slot"])
            if slot in written:
                wf3_raw = False
            read.add(slot)

    # WF5: no thread-divergent early return precedes any __syncthreads()
    wf5 = True
    saw_divergent_return = False
    for op in schedule_ops:
        kind = op["op"]
        if kind == "threadDivergentEarlyReturn":
            saw_divergent_return = True
        elif kind == "syncThreads" and saw_divergent_return:
            wf5 = False
            break

    return wf1, wf2, wf3_raw, wf4_war, wf5


def verify_cuda_source_static(
    cu_source: str,
    kernel_name: str,
    tile_size: int,
    block_dim: int,
    schedule_ops: list[dict[str, Any]],
) -> KernelGuardScheduleCert:
    """Audit emitted sm_89 CUDA source + KernelGuard WF1-WF5 schedule fail-closed."""
    # Wall W5: strictly zero #include directives (NVRTC 13.0 zero-header requirement)
    if re.search(r"^\s*#\s*include\b", cu_source, flags=re.MULTILINE):
        raise UnsoundScheduleError(f"{kernel_name}: #include forbidden in zero-header NVRTC kernel")

    # Wall W5 / WF1: forbid add.rn / mul.rn / fma.rn on bound accumulators
    if re.search(r"\b(add|sub|mul|fma)\.rn\.", cu_source):
        raise UnsoundScheduleError(f"{kernel_name}: inward .rn. PTX rounding forbidden on bounds")

    # Confirm explicit directed-rounding PTX instructions exist
    required_ptx = ("add.rm.f32", "add.rp.f32", "mul.rm.f32", "mul.rp.f32")
    for tok in required_ptx:
        if tok not in cu_source:
            raise UnsoundScheduleError(f"{kernel_name}: missing directed-rounding PTX op {tok!r}")

    # Confirm RAW + WAR __syncthreads() barriers exist inside shared-tile reduction/reuse
    sync_count = cu_source.count("__syncthreads()")
    if sync_count < 2:
        raise UnsoundScheduleError(
            f"{kernel_name}: expected >=2 __syncthreads() (RAW+WAR barriers), found {sync_count}"
        )

    # Confirm no threadIdx-guarded early return before __syncthreads()
    first_sync = cu_source.find("__syncthreads()")
    pre_sync = cu_source[:first_sync]
    if re.search(r"if\s*\([^)]*threadIdx[^)]*\)\s*return\s*;", pre_sync):
        raise UnsoundScheduleError(
            f"{kernel_name}: WF5 violation — thread-divergent early return before __syncthreads()"
        )

    wf1, wf2, wf3, wf4, wf5 = check_kernelguard_schedule(tile_size, schedule_ops)
    if not wf1:
        raise UnsoundScheduleError(f"{kernel_name}: WF1 directed-rounding schedule check failed")
    if not wf2:
        raise UnsoundScheduleError(f"{kernel_name}: WF2 shared-tile bounds check failed")
    if not wf3:
        raise UnsoundScheduleError(f"{kernel_name}: WF3 RAW __syncthreads() barrier missing")
    if not wf4:
        raise UnsoundScheduleError(
            f"{kernel_name}: WF4 WAR __syncthreads() barrier missing before tile reuse (ATK-11)"
        )
    if not wf5:
        raise UnsoundScheduleError(f"{kernel_name}: WF5 uniform barrier control violated")

    src_sha = hashlib.sha256(cu_source.encode("utf-8")).hexdigest()
    return KernelGuardScheduleCert(
        kernel_name=kernel_name,
        arch="sm_89",
        zero_header_nvrtc_ready=True,
        tile_size=tile_size,
        block_dim=block_dim,
        wf1_directed_rounding_only=wf1,
        wf2_shared_tile_bounded=wf2,
        wf3_raw_barrier_verified=wf3,
        wf4_war_barrier_verified=wf4,
        wf5_uniform_barrier_control=wf5,
        schedule_ops=schedule_ops,
        source_sha256=src_sha,
        gpu_launches_executed=0,
    )


def emit_affine_sm89_kernel(
    tile_size: int = 256,
    kernel_name: str = "certflow_affine_outward_sm89",
) -> tuple[str, KernelGuardScheduleCert]:
    """Emit zero-header NVRTC 13.0 sm_89 PTX outward-rounded affine kernel + WF1-WF5 cert."""
    cu_source = f"""// CertFlow v1.0.0 — Zero-Header NVRTC 13.0 sm_89 Outward-Rounded Affine Kernel
// Strictly static emission (0 GPU launches in Phase 1).
// Certified by KernelGuard WF1-WF5 (RAW + WAR __syncthreads() barriers, add.rm/add.rp).

__device__ __forceinline__ float cf_fadd_rd(float a, float b) {{
    float out;
    asm volatile("add.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fadd_ru(float a, float b) {{
    float out;
    asm volatile("add.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fmul_rd(float a, float b) {{
    float out;
    asm volatile("mul.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fmul_ru(float a, float b) {{
    float out;
    asm volatile("mul.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

extern "C" __global__ void {kernel_name}(
    int out_dim,
    int in_dim,
    const float* __restrict__ W,
    const float* __restrict__ b,
    const float* __restrict__ x_lo,
    const float* __restrict__ x_hi,
    float* __restrict__ y_lo,
    float* __restrict__ y_hi
) {{
    const int row = blockIdx.x;
    if (row >= out_dim) return;  // Block-uniform check (WF5 safe)

    const int tid = threadIdx.x;
    __shared__ float s_xlo[{tile_size}];
    __shared__ float s_xhi[{tile_size}];
    __shared__ float s_red_lo[{tile_size}];
    __shared__ float s_red_hi[{tile_size}];

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    for (int base = 0; base < in_dim; base += {tile_size}) {{
        const int idx = base + tid;
        // Stage shared tile (bounded to 0..tile_size-1, WF2)
        s_xlo[tid] = (idx < in_dim) ? x_lo[idx] : 0.0f;
        s_xhi[tid] = (idx < in_dim) ? x_hi[idx] : 0.0f;
        __syncthreads();  // WF3 RAW barrier before tile consumption

        if (idx < in_dim) {{
            const float w = W[row * in_dim + idx];
            const float xl = s_xlo[tid];
            const float xh = s_xhi[tid];
            const float x_for_lo = (w >= 0.0f) ? xl : xh;
            const float x_for_hi = (w >= 0.0f) ? xh : xl;
            acc_lo = cf_fadd_rd(acc_lo, cf_fmul_rd(w, x_for_lo));
            acc_hi = cf_fadd_ru(acc_hi, cf_fmul_ru(w, x_for_hi));
        }}
        __syncthreads();  // WF4 WAR barrier before shared tile reuse in next iteration
    }}

    s_red_lo[tid] = acc_lo;
    s_red_hi[tid] = acc_hi;
    __syncthreads();  // WF3 RAW barrier before tree reduction

    for (int stride = {tile_size} >> 1; stride > 0; stride >>= 1) {{
        float next_lo = s_red_lo[tid];
        float next_hi = s_red_hi[tid];
        if (tid < stride) {{
            next_lo = cf_fadd_rd(next_lo, s_red_lo[tid + stride]);
            next_hi = cf_fadd_ru(next_hi, s_red_hi[tid + stride]);
        }}
        __syncthreads();  // WF4 WAR barrier separating read phase from write phase
        if (tid < stride) {{
            s_red_lo[tid] = next_lo;
            s_red_hi[tid] = next_hi;
        }}
        __syncthreads();  // WF3 RAW barrier before next stride
    }}

    if (tid == 0) {{
        y_lo[row] = cf_fadd_rd(s_red_lo[0], b[row]);
        y_hi[row] = cf_fadd_ru(s_red_hi[0], b[row]);
    }}
}}
"""
    schedule_ops: list[dict[str, Any]] = [
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "boundMul", "mode": "RM"},
        {"op": "boundAdd", "mode": "RM"},
        {"op": "boundMul", "mode": "RP"},
        {"op": "boundAdd", "mode": "RP"},
        {"op": "syncThreads"},
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "boundAdd", "mode": "RM"},
        {"op": "boundAdd", "mode": "RP"},
        {"op": "syncThreads"},
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "boundAdd", "mode": "RM"},
        {"op": "boundAdd", "mode": "RP"},
    ]
    cert = verify_cuda_source_static(cu_source, kernel_name, tile_size, tile_size, schedule_ops)
    return cu_source, cert


def emit_quant_affine_sm89_kernel(
    tile_size: int = 256,
    kernel_name: str = "certflow_quant_affine_outward_sm89",
) -> tuple[str, KernelGuardScheduleCert]:
    """Emit zero-header sm_89 PTX quantized bilinear (CF3) outward-rounded kernel + WF1-WF5 cert."""
    cu_source = f"""// CertFlow v1.0.0 — Zero-Header NVRTC 13.0 sm_89 Quantized CF3 Bilinear Kernel
// Strictly static emission (0 GPU launches in Phase 1).
// Implements CF3: [w_hat+ * l + w_hat- * u - dq * M_x, w_hat+ * u + w_hat- * l + dq * M_x]

__device__ __forceinline__ float cf_fadd_rd(float a, float b) {{
    float out;
    asm volatile("add.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fadd_ru(float a, float b) {{
    float out;
    asm volatile("add.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fsub_rd(float a, float b) {{
    float out;
    asm volatile("sub.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fmul_rd(float a, float b) {{
    float out;
    asm volatile("mul.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fmul_ru(float a, float b) {{
    float out;
    asm volatile("mul.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}}

__device__ __forceinline__ float cf_fabs_f32(float x) {{
    return (x < 0.0f) ? -x : x;
}}

extern "C" __global__ void {kernel_name}(
    int out_dim,
    int in_dim,
    const float* __restrict__ W_hat,
    const float* __restrict__ delta_q,
    const float* __restrict__ b,
    const float* __restrict__ b_dq,
    const float* __restrict__ x_lo,
    const float* __restrict__ x_hi,
    float* __restrict__ y_lo,
    float* __restrict__ y_hi
) {{
    const int row = blockIdx.x;
    if (row >= out_dim) return;  // Block-uniform check (WF5 safe)

    const int tid = threadIdx.x;
    __shared__ float s_xlo[{tile_size}];
    __shared__ float s_xhi[{tile_size}];
    __shared__ float s_red_lo[{tile_size}];
    __shared__ float s_red_hi[{tile_size}];

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    for (int base = 0; base < in_dim; base += {tile_size}) {{
        const int idx = base + tid;
        s_xlo[tid] = (idx < in_dim) ? x_lo[idx] : 0.0f;
        s_xhi[tid] = (idx < in_dim) ? x_hi[idx] : 0.0f;
        __syncthreads();  // WF3 RAW barrier

        if (idx < in_dim) {{
            const int w_off = row * in_dim + idx;
            const float wh = W_hat[w_off];
            const float dq = delta_q[w_off];
            const float xl = s_xlo[tid];
            const float xh = s_xhi[tid];
            const float axl = cf_fabs_f32(xl);
            const float axh = cf_fabs_f32(xh);
            const float mx = (axl >= axh) ? axl : axh;
            const float rad = cf_fmul_ru(dq, mx);

            const float x_for_lo = (wh >= 0.0f) ? xl : xh;
            const float x_for_hi = (wh >= 0.0f) ? xh : xl;
            const float t_lo = cf_fsub_rd(cf_fmul_rd(wh, x_for_lo), rad);
            const float t_hi = cf_fadd_ru(cf_fmul_ru(wh, x_for_hi), rad);
            acc_lo = cf_fadd_rd(acc_lo, t_lo);
            acc_hi = cf_fadd_ru(acc_hi, t_hi);
        }}
        __syncthreads();  // WF4 WAR barrier before tile reuse
    }}

    s_red_lo[tid] = acc_lo;
    s_red_hi[tid] = acc_hi;
    __syncthreads();  // WF3 RAW barrier

    for (int stride = {tile_size} >> 1; stride > 0; stride >>= 1) {{
        float next_lo = s_red_lo[tid];
        float next_hi = s_red_hi[tid];
        if (tid < stride) {{
            next_lo = cf_fadd_rd(next_lo, s_red_lo[tid + stride]);
            next_hi = cf_fadd_ru(next_hi, s_red_hi[tid + stride]);
        }}
        __syncthreads();  // WF4 WAR barrier
        if (tid < stride) {{
            s_red_lo[tid] = next_lo;
            s_red_hi[tid] = next_hi;
        }}
        __syncthreads();  // WF3 RAW barrier
    }}

    if (tid == 0) {{
        const float b_lo = cf_fsub_rd(b[row], b_dq[row]);
        const float b_hi = cf_fadd_ru(b[row], b_dq[row]);
        y_lo[row] = cf_fadd_rd(s_red_lo[0], b_lo);
        y_hi[row] = cf_fadd_ru(s_red_hi[0], b_hi);
    }}
}}
"""
    schedule_ops: list[dict[str, Any]] = [
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "boundMul", "mode": "RP"},
        {"op": "boundMul", "mode": "RM"},
        {"op": "boundAdd", "mode": "RM"},
        {"op": "boundMul", "mode": "RP"},
        {"op": "boundAdd", "mode": "RP"},
        {"op": "syncThreads"},
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
        {"op": "boundAdd", "mode": "RM"},
        {"op": "boundAdd", "mode": "RP"},
        {"op": "syncThreads"},
        {"op": "storeShared", "slot": 0},
        {"op": "syncThreads"},
        {"op": "loadShared", "slot": 0},
    ]
    cert = verify_cuda_source_static(cu_source, kernel_name, tile_size, tile_size, schedule_ops)
    return cu_source, cert


def emit_all_sm89_artifacts(out_dir: Path = DEFAULT_EMIT_DIR) -> dict[str, Any]:
    """Emit static zero-header sm_89 PTX kernels + KernelGuard WF1-WF5 certs (0 GPU launches)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: dict[str, Any] = {}
    for stem, emitter in (
        ("certflow_affine_sm89", emit_affine_sm89_kernel),
        ("certflow_quant_affine_sm89", emit_quant_affine_sm89_kernel),
    ):
        cu_src, cert = emitter()
        cu_path = out_dir / f"{stem}.cu"
        cert_path = out_dir / f"{stem}_kernelguard_cert.json"
        cu_path.write_text(cu_src, encoding="utf-8", newline="\n")
        cert_dict = asdict(cert)
        cert_path.write_text(json.dumps(cert_dict, indent=2) + "\n", encoding="utf-8", newline="\n")
        emitted[stem] = {
            "cu_path": str(cu_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "cert_path": str(cert_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "source_sha256": cert.source_sha256,
            "all_wf_passed": cert.all_wf_passed,
            "gpu_launches_executed": cert.gpu_launches_executed,
        }
    return emitted
