// CertFlow v1.0.0 — Zero-Header NVRTC 13.0 sm_89 Quantized CF3 Bilinear Kernel
// Strictly static emission (0 GPU launches in Phase 1).
// Implements CF3: [w_hat+ * l + w_hat- * u - dq * M_x, w_hat+ * u + w_hat- * l + dq * M_x]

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

__device__ __forceinline__ float cf_fsub_rd(float a, float b) {
    float out;
    asm volatile("sub.rm.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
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

__device__ __forceinline__ float cf_fabs_f32(float x) {
    return (x < 0.0f) ? -x : x;
}

extern "C" __global__ void certflow_quant_affine_outward_sm89(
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
        s_xlo[tid] = (idx < in_dim) ? x_lo[idx] : 0.0f;
        s_xhi[tid] = (idx < in_dim) ? x_hi[idx] : 0.0f;
        __syncthreads();  // WF3 RAW barrier

        if (idx < in_dim) {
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
        }
        __syncthreads();  // WF4 WAR barrier before tile reuse
    }

    s_red_lo[tid] = acc_lo;
    s_red_hi[tid] = acc_hi;
    __syncthreads();  // WF3 RAW barrier

    for (int stride = 256 >> 1; stride > 0; stride >>= 1) {
        float next_lo = s_red_lo[tid];
        float next_hi = s_red_hi[tid];
        if (tid < stride) {
            next_lo = cf_fadd_rd(next_lo, s_red_lo[tid + stride]);
            next_hi = cf_fadd_ru(next_hi, s_red_hi[tid + stride]);
        }
        __syncthreads();  // WF4 WAR barrier
        if (tid < stride) {
            s_red_lo[tid] = next_lo;
            s_red_hi[tid] = next_hi;
        }
        __syncthreads();  // WF3 RAW barrier
    }

    if (tid == 0) {
        const float b_lo = cf_fsub_rd(b[row], b_dq[row]);
        const float b_hi = cf_fadd_ru(b[row], b_dq[row]);
        y_lo[row] = cf_fadd_rd(s_red_lo[0], b_lo);
        y_hi[row] = cf_fadd_ru(s_red_hi[0], b_hi);
    }
}
