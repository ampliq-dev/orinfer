// stub_attn.cuh — stand-ins for gdn.cuh / mla.cuh: the block output is injected from reference dumps
// (lin_gated-<il> / mla_gated-<il>, [T][4096], row = position), so the rest of the layer stack can be verified
// before the real blocks arrive. Same signatures as iface.h; launch shapes static, position read on the device.
#pragma once
#include "iface.h"

namespace g4 {

struct StubRef { const float* d = nullptr; int T = 0; };
inline StubRef g_stub[NL + 1];   // per layer, filled by the driver before the first token

__global__ void __launch_bounds__(1024) k_stub(const float* __restrict__ base, const int* pos, int T, int8_t* act, float* vf) {
    const int p = *pos;
    const float* src = base + (size_t) (p < T ? p : T - 1) * GDN_VD;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = threadIdx.x + 1024 * k;
        const float v = src[i];
        if (vf) vf[i] = v;
        // q8_1 group (as q8_group in g4_kernels.cuh)
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.f;
        const int q = amax == 0.f ? 0 : (int) roundf(v / d);
        float sum = (float) q;
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        act[i] = (int8_t) q;
        if ((threadIdx.x & 31) == 0) reinterpret_cast<half2*>(act + GDN_VD)[i / 32] = __floats2half2_rn(d, d * sum);
    }
}
inline void stub_enqueue(int layer, const int* pos, int8_t* out_q8, float* out_f32, cudaStream_t s) {
    StubRef r = g_stub[layer];
    if (!r.d) {  // no reference loaded (plumbing tests only): the block contributes zeros
        static float* zero = nullptr;
        if (!zero) { CK(cudaMalloc(&zero, GDN_VD * 4)); CK(cudaMemset(zero, 0, GDN_VD * 4)); CK(cudaDeviceSynchronize()); fprintf(stderr, "attention stub: zero output (no reference dumps)\n"); }
        r = {zero, 1};
    }
    k_stub<<<1, 1024, 0, s>>>(r.d, pos, r.T, out_q8, out_f32);
    CK(cudaGetLastError());
}


}  // namespace g4
