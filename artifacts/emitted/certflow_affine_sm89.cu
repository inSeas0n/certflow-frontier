// CertFlow v1.0.0 — Zero-Header NVRTC 13.0 sm_89 Outward-Rounded Affine Kernel
// Strictly static emission (0 GPU launches in Phase 1).
// Certified by KernelGuard WF1-WF5 (RAW + WAR __syncthreads() barriers, add.rm/add.rp).

__device__ __forceinline__ float cf_fadd_rd(float a, float b) {
    float out;
    asm volatile("add.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float cf_fadd_ru(float a, float b) {
    float out;
    asm volatile("add.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float cf_fmul_rd(float a, float b) {
    float out;
    asm volatile("mul.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float cf_fmul_ru(float a, float b) {
    float out;
    asm volatile("mul.rp.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}

extern "C" __global__ void certflow_affine_outward_sm89(
    int out_dim,
    int in_dim,
    const float* __restrict__ W,
    const float* __restrict__ b,
    const float* __restrict__ x_lo,
    const float* __restrict__ x_hi,
    float* __restrict__ y_lo,
    float* __restrict__ y_hi
) {
    const int row = blockIdx.x;
    if (row >= out_dim) return;  // Block-uniform check (WF5 safe)

    const int tid = threadIdx.x;
    __shared__ float s_xlo[256];
    __shared__ float s_xhi[256];
    __shared__ float s_red_lo[256];
    __shared__ float s_red_hi[256];

    float acc_lo = 0.0f;
    float acc_hi = 0.0f;

    for (int base = 0; base < in_dim; base += 256) {
        const int idx = base + tid;
        // Stage shared tile (bounded to 0..tile_size-1, WF2)
        s_xlo[tid] = (idx < in_dim) ? x_lo[idx] : 0.0f;
        s_xhi[tid] = (idx < in_dim) ? x_hi[idx] : 0.0f;
        __syncthreads();  // WF3 RAW barrier before tile consumption

        if (idx < in_dim) {
            const float w = W[row * in_dim + idx];
            const float xl = s_xlo[tid];
            const float xh = s_xhi[tid];
            const float x_for_lo = (w >= 0.0f) ? xl : xh;
            const float x_for_hi = (w >= 0.0f) ? xh : xl;
            acc_lo = cf_fadd_rd(acc_lo, cf_fmul_rd(w, x_for_lo));
            acc_hi = cf_fadd_ru(acc_hi, cf_fmul_ru(w, x_for_hi));
        }
        __syncthreads();  // WF4 WAR barrier before shared tile reuse in next iteration
    }

    s_red_lo[tid] = acc_lo;
    s_red_hi[tid] = acc_hi;
    __syncthreads();  // WF3 RAW barrier before tree reduction

    for (int stride = 256 >> 1; stride > 0; stride >>= 1) {
        float next_lo = s_red_lo[tid];
        float next_hi = s_red_hi[tid];
        if (tid < stride) {
            next_lo = cf_fadd_rd(next_lo, s_red_lo[tid + stride]);
            next_hi = cf_fadd_ru(next_hi, s_red_hi[tid + stride]);
        }
        __syncthreads();  // WF4 WAR barrier separating read phase from write phase
        if (tid < stride) {
            s_red_lo[tid] = next_lo;
            s_red_hi[tid] = next_hi;
        }
        __syncthreads();  // WF3 RAW barrier before next stride
    }

    if (tid == 0) {
        y_lo[row] = cf_fadd_rd(s_red_lo[0], b[row]);
        y_hi[row] = cf_fadd_ru(s_red_hi[0], b[row]);
    }
}
