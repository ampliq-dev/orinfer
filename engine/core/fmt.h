// fmt.h — device weight formats shared by every model module: the CK() error macro, the format enum, WQ (a matrix in
// some format as up to four device planes) and plane sizes. Plane layouts per format: mv.cuh. Moved here unchanged
// from Inkling's model.h; Inkling's namespace `ink` still sees these names through `using namespace core`.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace core {

// device weight formats (planes: see mv.cuh). The GGUF type of each tensor picks one; blocks are moved, never
// re-quantized. BF16 also holds F32 tensors whose values are exactly bf16 (checked at load).
enum Fmt { F_NONE = -1, F_Q8_0 = 0, F_Q4_K, F_Q5_0, F_NVFP4, F_Q5_K, F_Q6_K, F_IQ4_XS, F_IQ4_NL, F_BF16 };
inline const char* fmt_name(int f) {
    static const char* n[] = {"Q8_0", "Q4_K", "Q5_0", "NVFP4", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "BF16"};
    return f >= 0 && f <= F_BF16 ? n[f] : "none";
}
// a matrix (or a row range of one) in some format: up to 4 plane pointers, already offset to its first row
struct WQ {
    int fmt = F_NONE;
    const void* p[4] = {nullptr, nullptr, nullptr, nullptr};
    int rows = 0;
    const float* es = nullptr;  // per-expert output scale (NVFP4 experts) or nullptr
};
// plane sizes of an R x K matrix in a device format
inline void plane_bytes(int fmt, size_t R, size_t K, size_t (&b)[4]) {
    b[0] = b[1] = b[2] = b[3] = 0;
    switch (fmt) {
        case F_Q8_0: b[0] = R * K; b[1] = R * K / 32 * 2; break;
        case F_Q4_K: b[0] = R * K / 2; b[1] = R * K / 256 * 16; break;
        case F_Q5_0: b[0] = R * K / 2; b[1] = R * K / 32 * 4; b[2] = R * K / 32 * 2; break;
        case F_NVFP4: b[0] = R * K / 2; b[1] = R * K / 16; break;
        case F_Q5_K: b[0] = R * K / 2; b[1] = R * K / 32 * 4; b[2] = R * K / 256 * 16; break;
        case F_Q6_K: b[0] = R * K / 2; b[1] = R * K / 4; b[2] = R * K / 16; b[3] = R * K / 256 * 2; break;
        case F_IQ4_XS: b[0] = R * K / 2; b[1] = R * K / 256 * 8; break;
        case F_IQ4_NL: b[0] = R * K / 2; b[1] = R * K / 32 * 2; break;
        case F_BF16: b[0] = R * K * 2; break;
        default: fprintf(stderr, "plane_bytes: bad format %d\n", fmt); exit(1);
    }
}

// the same matrix starting at row r0 (all planes are row-major)
inline WQ wq_rows(const WQ& w, size_t K, long r0) {
    WQ o = w;
    size_t b[4]; plane_bytes(w.fmt, 1, K, b);
    for (int i = 0; i < 4; ++i) if (o.p[i]) o.p[i] = (const uint8_t*) o.p[i] + r0 * b[i];
    o.rows = w.rows - (int) r0;
    return o;
}

}  // namespace core
