// g4_mla_test.cu — unit test and microbenchmark of engine/gigachat4/mla.cuh (GigaChat4 sparse MLA block).
//
//   g4_mla_test tile [trials]                       mma.m16n8k16 tile-independence experiment (see MLA.md)
//   g4_mla_test unit <gguf> <dumpdir> <projdir> [layers]
//                                                   every MLA layer, every token of a reference sequence, decode
//                                                   steps (R = 1), each stage against the FP64 reference dumps
//   g4_mla_test deep <gguf> <casedir>               synthetic deep cache (bench/g4_mla_ref.py deep): selection vs the
//                                                   FP64 reference, kernel-exactness check against a CPU FP64 rescoring
//                                                   of the kernel's own inputs, forced-selection output shift, and the
//                                                   verify-row identity (R rows in one call vs R one-row calls)
//   g4_mla_test topk                                top-k exactness (spec tie rule) and run-to-run determinism
//   g4_mla_test verify <gguf> <projfile> [depths]   verify-row identity on random caches at several depths, R = 2..8
//   g4_mla_test bench <gguf> <projfile> [depths]    ms per call (8 layers) and per stage vs depth
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "../engine/gigachat4/base/gguf.h"
#include "../engine/gigachat4/mla.cuh"

#undef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

using namespace g4;

// ================================================================================================ tile test
namespace tt {
__device__ __forceinline__ uint32_t hsh(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du ^ (d + 0x27D4EB2Fu) * 0x94D049BBu;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}
// element value: dist 0 normal-ish, 1 wide exponents (2^-24 .. 2^15), 2 = 0 for kept data, adversarial for replaced,
// 3 = 1 with C = 0. m: 0 A, 1 B, 2 C
__device__ __forceinline__ float val(int dist, uint32_t seed, int m, int r, int c, bool adv) {
    const uint32_t h = hsh(seed, m, r, c);
    if (m == 2 && dist == 3) return 0.f;
    if (dist == 0 || (dist == 2 && !adv)) {
        const float u = (float) (h & 0xFFFFFF) / 16777216.f, v = (float) (h >> 24) / 256.f;
        return (u - 0.5f) * 4.f + (v - 0.5f) * 0.01f;
    }
    if (dist == 1 || dist == 3) {
        const int e = (int) (h % 40) - 24;
        const float mant = 1.f + (float) ((h >> 8) & 1023) / 1024.f;
        return ((h >> 31) ? -1.f : 1.f) * ldexpf(mant, e) * (e == 15 ? 0.99f : 1.f);
    }
    switch (h % 8) {
        case 0: return 65504.f;
        case 1: return -65504.f;
        case 2: return 5.96e-8f;
        case 3: return 0.f;
        case 4: return __int_as_float(0x7f800000);
        case 5: return __int_as_float(0xff800000);
        case 6: return __int_as_float(0x7fc00000);
        default: return (float) ((int) (h >> 8) % 60000);
    }
}
template <bool BF> __device__ __forceinline__ uint32_t pk(float a, float b) {
    if constexpr (BF) { __nv_bfloat162 x = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&x); }
    else { half2 x = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&x); }
}
template <bool BF>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    if constexpr (BF)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
struct Var { int kind, keep; uint8_t pr[16], pc[8], pk[16]; };  // 0 base, 1 rows, 2 cols, 3 rperm, 4 cperm, 5 kperm
template <bool BF>
__device__ __forceinline__ void run(int dist, uint32_t seed, const Var& v, float (&d)[4]) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int rd = dist == 2 ? 2 : dist;
    auto A = [&](int r, int k) -> float {
        if (v.kind == 1 && r != v.keep) return val(rd, seed ^ 0xA5A5A5u, 0, r, k, true);
        if (v.kind == 3) r = v.pr[r];
        if (v.kind == 5) k = v.pk[k];
        return val(dist, seed, 0, r, k, false);
    };
    auto B = [&](int k, int n) -> float {
        if (v.kind == 2 && n != v.keep) return val(rd, seed ^ 0x5A5A5Au, 1, k, n, true);
        if (v.kind == 4) n = v.pc[n];
        if (v.kind == 5) k = v.pk[k];
        return val(dist, seed, 1, k, n, false);
    };
    auto C = [&](int r, int n) -> float {
        if (v.kind == 1 && r != v.keep) return val(rd, seed ^ 0x3C3C3Cu, 2, r, n, true);
        if (v.kind == 2 && n != v.keep) return val(rd, seed ^ 0xC3C3C3u, 2, r, n, true);
        if (v.kind == 3) r = v.pr[r];
        if (v.kind == 4) n = v.pc[n];
        return val(dist, seed, 2, r, n, false);
    };
    uint32_t a[4];
    a[0] = pk<BF>(A(gid, tig * 2), A(gid, tig * 2 + 1));
    a[1] = pk<BF>(A(gid + 8, tig * 2), A(gid + 8, tig * 2 + 1));
    a[2] = pk<BF>(A(gid, tig * 2 + 8), A(gid, tig * 2 + 9));
    a[3] = pk<BF>(A(gid + 8, tig * 2 + 8), A(gid + 8, tig * 2 + 9));
    const uint32_t b0 = pk<BF>(B(tig * 2, gid), B(tig * 2 + 1, gid)), b1 = pk<BF>(B(tig * 2 + 8, gid), B(tig * 2 + 9, gid));
    float c[4] = {C(gid, tig * 2), C(gid, tig * 2 + 1), C(gid + 8, tig * 2), C(gid + 8, tig * 2 + 1)};
    mma<BF>(d, a, b0, b1, c);
}
template <bool BF>
__global__ void __launch_bounds__(128) k_tile(int dist, uint32_t salt, int tpw, unsigned long long* cnt) {
    const int lane = threadIdx.x & 31, wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, w = threadIdx.x >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    __shared__ float D0[4][16][8], D1[4][16][8];
    unsigned long long bad[6] = {}, cmp[6] = {};
    for (int t = 0; t < tpw; ++t) {
        const uint32_t seed = hsh(salt, wid, t, dist);
        Var v; v.kind = 0; v.keep = 0;
        for (int i = 0; i < 16; ++i) { v.pr[i] = i; v.pk[i] = i; }
        for (int i = 0; i < 8; ++i) v.pc[i] = i;
        for (int i = 15; i > 0; --i) { int j = hsh(seed, 77, i, 0) % (i + 1); uint8_t x = v.pr[i]; v.pr[i] = v.pr[j]; v.pr[j] = x; }
        for (int i = 15; i > 0; --i) { int j = hsh(seed, 78, i, 0) % (i + 1); uint8_t x = v.pk[i]; v.pk[i] = v.pk[j]; v.pk[j] = x; }
        for (int i = 7; i > 0; --i) { int j = hsh(seed, 79, i, 0) % (i + 1); uint8_t x = v.pc[i]; v.pc[i] = v.pc[j]; v.pc[j] = x; }
        float d[4];
        run<BF>(dist, seed, v, d);
        __syncwarp();
        D0[w][gid][tig * 2] = d[0]; D0[w][gid][tig * 2 + 1] = d[1]; D0[w][gid + 8][tig * 2] = d[2]; D0[w][gid + 8][tig * 2 + 1] = d[3];
        for (int kind = 1; kind <= 5; ++kind) {
            v.kind = kind;
            v.keep = kind == 1 ? hsh(seed, 80, 0, 0) % 16 : hsh(seed, 81, 0, 0) % 8;
            run<BF>(dist, seed, v, d);
            __syncwarp();
            D1[w][gid][tig * 2] = d[0]; D1[w][gid][tig * 2 + 1] = d[1]; D1[w][gid + 8][tig * 2] = d[2]; D1[w][gid + 8][tig * 2 + 1] = d[3];
            __syncwarp();
            const int r = lane & 15, c0 = 4 * (lane >> 4);
            for (int c = c0; c < c0 + 4; ++c) {
                bool use = true; int rr = r, cc = c;
                if (kind == 1) use = r == v.keep;
                if (kind == 2) use = c == v.keep;
                if (kind == 3) rr = v.pr[r];
                if (kind == 4) cc = v.pc[c];
                if (!use) continue;
                const uint32_t x = __float_as_uint(D1[w][r][c]), y = __float_as_uint(D0[w][rr][cc]);
                const bool same = x == y || ((x & 0x7fffffffu) > 0x7f800000u && (y & 0x7fffffffu) > 0x7f800000u);
                cmp[kind] += 1; bad[kind] += !same;
            }
        }
    }
    for (int k = 1; k <= 5; ++k) {
        unsigned long long b = bad[k], c = cmp[k];
        for (int o = 16; o; o >>= 1) { b += __shfl_xor_sync(0xffffffffu, b, o); c += __shfl_xor_sync(0xffffffffu, c, o); }
        if (lane == 0) { atomicAdd(cnt + 2 * k, b); atomicAdd(cnt + 2 * k + 1, c); }
    }
}
static int run_tile(long trials) {
    unsigned long long* d; CK(cudaMalloc(&d, 16 * 8));
    const char* kn[6] = {"", "rows", "cols", "rperm", "cperm", "kperm"};
    const char* dn[4] = {"normal", "wide-exp", "adversarial", "wide-exp,C=0"};
    int fail = 0;
    for (int bf = 0; bf < 2; ++bf)
        for (int dist = 0; dist < 4; ++dist) {
            CK(cudaMemset(d, 0, 16 * 8));
            const int tpw = 64, warps = (int) (trials / tpw), blocks = (warps + 3) / 4;
            if (bf) k_tile<true><<<blocks, 128>>>(dist, 12345u + dist, tpw, d);
            else k_tile<false><<<blocks, 128>>>(dist, 12345u + dist, tpw, d);
            unsigned long long h[16];
            CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
            printf("tile %-4s %-13s trials %ld:", bf ? "bf16" : "f16", dn[dist], (long) blocks * 4 * tpw);
            for (int k = 1; k <= 5; ++k) { printf("  %s %llu/%llu", kn[k], h[2 * k], h[2 * k + 1]); if (k <= 4 && h[2 * k]) fail = 1; }
            printf("\n");
        }
    cudaFree(d);
    printf("tile-independence (rows, cols, row/col position): %s\n", fail ? "FAILED" : "PASS (bit-identical in every trial)");
    return fail;
}
}  // namespace tt

// ================================================================================================ host helpers
static std::vector<uint8_t> read_tensor(const gguf::File& g, const char* path, const std::string& name, gguf::Tensor* out = nullptr) {
    const gguf::Tensor& t = g.get(name);
    if (out) *out = t;
    std::vector<uint8_t> b(t.bytes);
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseeko(f, (off_t) t.offset, SEEK_SET);
    if (fread(b.data(), 1, b.size(), f) != b.size()) { fprintf(stderr, "short read %s\n", name.c_str()); exit(1); }
    fclose(f);
    return b;
}
template <class T> static std::vector<T> read_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { perror(p.c_str()); exit(1); }
    fseeko(f, 0, SEEK_END); const size_t n = (size_t) ftello(f); fseeko(f, 0, SEEK_SET);
    std::vector<T> v(n / sizeof(T));
    if (fread(v.data(), 1, n, f) != n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}
template <class T> static T* dput(const void* h, size_t bytes) { void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); return (T*) d; }
template <class T> static T* dalloc(size_t bytes) { void* d; CK(cudaMalloc(&d, bytes)); CK(cudaMemset(d, 0, bytes)); return (T*) d; }

static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }

struct Layer {
    MlaW w;
    std::vector<void*> mem;
    double wbytes = 0;   // bytes of the weights the block reads
};
static void q4k_planes(const uint8_t* src, long rows, int K, uint8_t* qs, uint8_t* meta) {
    const int nb = K / 256;
    for (long r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (r * nb + b) * 144;
            memcpy(meta + (r * nb + b) * 16, blk, 16);
            memcpy(qs + (r * nb + b) * 128, blk + 16, 128);
        }
}
static void q50_planes(const uint8_t* src, long rows, int K, uint8_t* qs, uint32_t* qh, uint16_t* d) {
    const int nb = K / 32;
    for (long r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (r * nb + b) * 22;
            memcpy(d + r * nb + b, blk, 2);
            memcpy(qh + r * nb + b, blk + 2, 4);
            memcpy(qs + (r * nb + b) * 16, blk + 6, 16);
        }
}
static std::vector<double> rope_freqs() {   // spec §6.1, FP64
    const double base = 1e5, factor = 32, orig = 32768, dim = 64;
    auto corr = [&](double nrot) { return dim * std::log(orig / (nrot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(corr(32)), 0.0), high = std::min(std::ceil(corr(1)), dim - 1);
    std::vector<double> f(32);
    for (int i = 0; i < 32; ++i) {
        const double extra = 1.0 / std::pow(base, 2.0 * i / dim), inter = extra / factor;
        const double ramp = std::min(1.0, std::max(0.0, (i - low) / (high - low)));
        f[i] = inter * ramp + extra * (1 - ramp);
    }
    return f;
}
static Layer load_layer(const char* path, int L) {
    gguf::File g(path);
    Layer ly;
    const std::string b = "blk." + std::to_string(L) + ".";
    auto keep = [&](void* p) { ly.mem.push_back(p); return p; };
    auto gn = [&](const std::string& p, int d) {
        GNW o; o.d = d;
        auto w = read_tensor(g, path, p + ".weight"), up = read_tensor(g, path, p + "_gate_up.weight"), dn = read_tensor(g, path, p + "_gate_down.weight");
        std::vector<uint16_t> ub(16 * d), db(16 * d);
        auto cv = [&](const std::vector<uint8_t>& s, std::vector<uint16_t>& o) {
            const uint32_t* u = (const uint32_t*) s.data();
            for (size_t i = 0; i < o.size(); ++i) {
                if (u[i] & 0xFFFF) { fprintf(stderr, "%s: gate weight %zu not bf16-exact\n", p.c_str(), i); exit(1); }
                o[i] = (uint16_t) (u[i] >> 16);
            }
        };
        cv(up, ub); cv(dn, db);
        o.w = (const float*) keep(dput<float>(w.data(), w.size()));
        o.up = (const uint16_t*) keep(dput<uint16_t>(ub.data(), ub.size() * 2));
        o.down = (const uint16_t*) keep(dput<uint16_t>(db.data(), db.size() * 2));
        ly.wbytes += 4.0 * d + 2 * 32.0 * d;
        return o;
    };
    ly.w.q_a_norm = gn(b + "attn_q_a_norm", MLA_QR);
    ly.w.kv_a_norm = gn(b + "attn_kv_a_norm", MLA_KVR);
    {   // q_b | iq_b in one allocation
        auto qb = read_tensor(g, path, b + "attn_q_b.weight"), iqb = read_tensor(g, path, b + "indexer.attn_q_b.weight");
        const long R1 = MLA_H * MLA_QHD, R2 = IDX_H * IDX_D, K = MLA_QR;
        std::vector<uint8_t> qs((R1 + R2) * K / 2), meta((R1 + R2) * K / 256 * 16);
        q4k_planes(qb.data(), R1, K, qs.data(), meta.data());
        q4k_planes(iqb.data(), R2, K, qs.data() + R1 * K / 2, meta.data() + R1 * K / 256 * 16);
        uint8_t* dqs = (uint8_t*) keep(dput<uint8_t>(qs.data(), qs.size()));
        uint8_t* dmeta = (uint8_t*) keep(dput<uint8_t>(meta.data(), meta.size()));
        ly.w.qb_cat.fmt = ink::F_Q4_K; ly.w.qb_cat.p[0] = dqs; ly.w.qb_cat.p[1] = dmeta; ly.w.qb_cat.rows = R1 + R2;
        ly.w.q_b = ly.w.qb_cat; ly.w.q_b.rows = R1;
        ly.w.iq_b = ly.w.qb_cat; ly.w.iq_b.rows = R2; ly.w.iq_b.p[0] = dqs + R1 * K / 2; ly.w.iq_b.p[1] = dmeta + R1 * K / 256 * 16;
        ly.wbytes += (double) qb.size() + iqb.size();
    }
    {
        auto kb = read_tensor(g, path, b + "attn_k_b.weight");
        const long R = MLA_H * MLA_KVR; const int K = MLA_DN;
        std::vector<uint8_t> qs(R * K / 2); std::vector<uint32_t> qh(R * K / 32); std::vector<uint16_t> d(R * K / 32);
        q50_planes(kb.data(), R, K, qs.data(), qh.data(), d.data());
        ly.w.k_b.fmt = ink::F_Q5_0; ly.w.k_b.rows = R;
        ly.w.k_b.p[0] = keep(dput<uint8_t>(qs.data(), qs.size()));
        ly.w.k_b.p[1] = keep(dput<uint32_t>(qh.data(), qh.size() * 4));
        ly.w.k_b.p[2] = keep(dput<uint16_t>(d.data(), d.size() * 2));
        ly.wbytes += kb.size();
    }
    {
        auto vb = read_tensor(g, path, b + "attn_v_b.weight");
        const long R = MLA_H * MLA_DV; const int K = MLA_KVR;
        std::vector<uint8_t> qs(R * K / 2), meta(R * K / 256 * 16);
        q4k_planes(vb.data(), R, K, qs.data(), meta.data());
        ly.w.v_b.fmt = ink::F_Q4_K; ly.w.v_b.rows = R;
        ly.w.v_b.p[0] = keep(dput<uint8_t>(qs.data(), qs.size()));
        ly.w.v_b.p[1] = keep(dput<uint8_t>(meta.data(), meta.size()));
        ly.wbytes += vb.size();
    }
    {
        auto ikn = read_tensor(g, path, b + "indexer.k_norm.weight");
        ly.w.ik_norm = (const float*) keep(dput<float>(ikn.data(), ikn.size()));
        auto fr = rope_freqs();
        ly.w.rope_freq = (const double*) keep(dput<double>(fr.data(), fr.size() * 8));
    }
    return ly;
}

struct Ctx {   // one layer's state + IO + scratch for R rows
    MlaState st; MlaIO io; mla::Scr sc; int max_ctx = 0, R = 1;
    int* dpos = nullptr; float* dproj = nullptr; int8_t* dq8 = nullptr; float* dout = nullptr; int* dsel = nullptr; int* dforce = nullptr;
    void* scratch = nullptr;
};
static Ctx make_ctx(int max_ctx, int R, void* shared_scratch = nullptr) {
    Ctx c; c.max_ctx = max_ctx; c.R = R;
    c.st.max_ctx = max_ctx;
    c.st.kv = dalloc<half>((size_t) max_ctx * MLA_KV * 2);
    c.st.ik = dalloc<half>((size_t) max_ctx * IDX_D * 2);
    c.dpos = dalloc<int>(4);
    c.dproj = dalloc<float>((size_t) MLA_RMAX * MLA_PROJ * 4);
    c.dq8 = dalloc<int8_t>((size_t) MLA_RMAX * q8_bytes(4096));
    c.dout = dalloc<float>((size_t) MLA_RMAX * 4096 * 4);
    c.dsel = dalloc<int>((size_t) MLA_RMAX * IDX_TOPK * 4);
    c.dforce = dalloc<int>((size_t) MLA_RMAX * IDX_TOPK * 4);
    c.scratch = shared_scratch ? shared_scratch : dalloc<char>(mla_scratch_bytes(max_ctx));
    c.io.pos = c.dpos; c.io.proj = c.dproj; c.io.out_q8 = c.dq8; c.io.out_f32 = c.dout; c.io.sel_out = c.dsel;
    c.io.scratch = c.scratch;
    return c;
}
static void free_ctx(Ctx& c, bool scratch = true) {
    cudaFree(c.st.kv); cudaFree(c.st.ik); cudaFree(c.dpos); cudaFree(c.dproj); cudaFree(c.dq8); cudaFree(c.dout); cudaFree(c.dsel); cudaFree(c.dforce);
    if (scratch) cudaFree(c.scratch);
}
// run R rows at pos (proj: R x 6400 host floats); optional forced selection (R x 2048)
static void step(const Layer& L, Ctx& c, int pos, const float* proj, int R, const int* force = nullptr, cudaStream_t s = 0) {
    CK(cudaMemcpyAsync(c.dpos, &pos, 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(c.dproj, proj, (size_t) R * MLA_PROJ * 4, cudaMemcpyHostToDevice, s));
    MlaIO io = c.io;
    if (force) { CK(cudaMemcpyAsync(c.dforce, force, (size_t) R * IDX_TOPK * 4, cudaMemcpyHostToDevice, s)); io.force_sel = c.dforce; }
    mla_enqueue_rows(L.w, c.st, io, R, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    mla::scr_layout(c.max_ctx, R, (char*) c.scratch, &c.sc);
}
template <class T> static std::vector<T> dget(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

struct Err {   // accumulated relative RMS and max abs error / max |ref|
    double se = 0, sr = 0, me = 0, mr = 0; long n = 0;
    void add(double a, double r) { const double e = a - r; se += e * e; sr += r * r; me = std::max(me, std::fabs(e)); mr = std::max(mr, std::fabs(r)); ++n; }
    double rel() const { return sr > 0 ? std::sqrt(se / sr) : 0; }
    double mx() const { return mr > 0 ? me / mr : 0; }
};
static void q8_deq(const int8_t* q, int K, float* out) {
    const uint16_t* ds = (const uint16_t*) (q + K);
    for (int i = 0; i < K; ++i) out[i] = h2f(ds[2 * (i / 32)]) * (float) q[i];
}

// ================================================================================================ unit
static int cmd_unit(const char* gg, const char* dumpdir, const char* projdir, std::vector<int> layers) {
    printf("unit: reference %s, inputs %s\n", dumpdir, projdir);
    printf("%-5s %-6s | %-17s %-17s %-17s %-17s %-17s %-17s %-17s %-17s %-17s %-17s %-17s | sel\n", "layer", "tokens", "c (cache)", "k_rope (cache)",
           "ik (cache)", "iw", "q_nope", "q_abs", "q_rope", "iq", "scores", "out f32", "out q8");
    const double sc = MLA_SCALE;
    int worst_fail = 0;
    for (int L : layers) {
        auto x = read_file<double>(std::string(dumpdir) + "/attn_norm-" + std::to_string(L) + ".f64");
        const int T = (int) (x.size() / E);
        auto proj = read_file<float>(std::string(projdir) + "/proj-" + std::to_string(L) + ".f32");
        auto rd = [&](const char* nm) { return read_file<double>(std::string(dumpdir) + "/" + nm + "-" + std::to_string(L) + ".f64"); };
        auto r_c = rd("mla_kv_cmpr"), r_kr = rd("mla_k_rope"), r_ik = rd("idx_k"), r_iw = rd("idx_w"), r_qn = rd("mla_q_nope"),
             r_qr = rd("mla_q_rope"), r_iq = rd("idx_q"), r_sc = rd("idx_score"), r_out = rd("mla_gated");
        auto r_qa = read_file<double>(std::string(projdir) + "/mla_q_abs-" + std::to_string(L) + ".f64");
        auto r_sel = read_file<int>(std::string(dumpdir) + "/sel-" + std::to_string(L) + ".i32");
        const int KS = (int) (r_sel.size() / T), NS = (int) (r_sc.size() / T);
        Layer ly = load_layer(gg, L);
        Ctx c = make_ctx(std::max(256, T + 8), 1);
        mla::mla_scan_threshold() = 0;   // score every row (debug: below 2048 positions the scan normally does not run)
        Err e_c, e_kr, e_ik, e_iw, e_qn, e_qa, e_qr, e_iq, e_sc, e_o, e_o8;
        long sel_bad = 0;
        for (int t = 0; t < T; ++t) {
            step(ly, c, t, proj.data() + (size_t) t * MLA_PROJ, 1);
            auto kv = dget(c.st.kv + (size_t) t * MLA_KV, MLA_KV);
            auto ik = dget(c.st.ik + (size_t) t * IDX_D, IDX_D);
            auto iw = dget(c.sc.iw, IDX_H);
            auto qb = dget(c.sc.qb, MLA_QBROWS);
            auto Q = dget(c.sc.Q, MLA_H * MLA_KV);
            auto iq = dget(c.sc.iq, IDX_H * IDX_D);
            auto scr = dget(c.sc.scores, t + 1);
            auto out = dget(c.dout, 4096);
            auto q8 = dget(c.dq8, q8_bytes(4096));
            auto sel = dget(c.dsel, IDX_TOPK);
            std::vector<float> o8(4096); q8_deq(q8.data(), 4096, o8.data());
            for (int i = 0; i < 512; ++i) e_c.add(h2f(*(uint16_t*) &kv[i]), r_c[(size_t) t * 512 + i]);
            for (int i = 0; i < 64; ++i) e_kr.add(h2f(*(uint16_t*) &kv[512 + i]), r_kr[(size_t) t * 64 + i]);
            for (int i = 0; i < 128; ++i) e_ik.add(h2f(*(uint16_t*) &ik[i]), r_ik[(size_t) t * 128 + i]);
            for (int i = 0; i < 64; ++i) e_iw.add(iw[i], r_iw[(size_t) t * 64 + i]);
            for (int h = 0; h < 32; ++h) {
                for (int d = 0; d < 128; ++d) e_qn.add(qb[h * 192 + d], r_qn[((size_t) t * 32 + h) * 128 + d]);
                for (int cc = 0; cc < 512; ++cc) e_qa.add(h2f(*(uint16_t*) &Q[h * 576 + cc]) / sc, r_qa[((size_t) t * 32 + h) * 512 + cc]);
                for (int d = 0; d < 64; ++d) e_qr.add(h2f(*(uint16_t*) &Q[h * 576 + 512 + d]) / sc, r_qr[((size_t) t * 32 + h) * 64 + d]);
            }
            for (int i = 0; i < 64 * 128; ++i) e_iq.add(h2f(*(uint16_t*) &iq[i]), r_iq[(size_t) t * 8192 + i]);
            for (int s = 0; s <= t; ++s) e_sc.add(scr[s], r_sc[(size_t) t * NS + s]);
            for (int i = 0; i < 4096; ++i) { e_o.add(out[i], r_out[(size_t) t * 4096 + i]); e_o8.add(o8[i], r_out[(size_t) t * 4096 + i]); }
            // selection: ascending list vs the reference's (both all of 0..t here)
            std::vector<int> rs; for (int k = 0; k < KS; ++k) if (r_sel[(size_t) t * KS + k] >= 0) rs.push_back(r_sel[(size_t) t * KS + k]);
            std::sort(rs.begin(), rs.end());
            std::vector<int> gs; for (int k = 0; k < IDX_TOPK; ++k) if (sel[k] >= 0) gs.push_back(sel[k]);
            if (gs != rs) ++sel_bad;
        }
        mla::mla_scan_threshold() = IDX_TOPK;
        auto pr = [](const Err& e) { printf("%8.2e/%8.2e ", e.rel(), e.mx()); };
        printf("%-5d %-6d | ", L, T);
        pr(e_c); pr(e_kr); pr(e_ik); pr(e_iw); pr(e_qn); pr(e_qa); pr(e_qr); pr(e_iq); pr(e_sc); pr(e_o); pr(e_o8);
        printf("| %ld/%d differ\n", sel_bad, T);
        // bars (MLA.md): f16 rounding 2.8e-4 rms; q8_1 of the q latent ~0.5 %; output q8_1 another ~0.5 %
        const bool ok = e_c.rel() < 1e-3 && e_kr.rel() < 1e-3 && e_ik.rel() < 1e-3 && e_iw.rel() < 1e-5 && e_qn.rel() < 1.5e-2 &&
                        e_qa.rel() < 1.5e-2 && e_qr.rel() < 1.5e-2 && e_iq.rel() < 1.5e-2 && e_sc.rel() < 2e-2 && e_o.rel() < 2e-2 &&
                        e_o8.rel() < 2.5e-2 && sel_bad == 0;
        if (!ok) worst_fail = 1;
        free_ctx(c);
        for (void* p : ly.mem) cudaFree(p);
    }
    printf("columns: relative RMS error / max abs error over max |ref|, all tokens. unit: %s\n", worst_fail ? "FAIL (a bar exceeded)" : "PASS (all bars)");
    return worst_fail;
}

// ================================================================================================ CPU selection rule
static std::vector<int> cpu_select(const std::vector<double>& s, int n) {   // spec: top min(2048, n), ties -> lower position
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    if (n <= IDX_TOPK) return idx;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return s[a] > s[b]; });
    idx.resize(IDX_TOPK);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// ================================================================================================ deep
static int cmd_deep(const char* gg, const char* dir) {
    int L, n, R;
    { FILE* f = fopen((std::string(dir) + "/meta.txt").c_str(), "r"); if (!f || fscanf(f, "%d %d %d", &L, &n, &R) != 3) { fprintf(stderr, "meta\n"); return 1; } fclose(f); }
    const int N = n + R;
    auto kv16 = read_file<uint16_t>(std::string(dir) + "/kv16.bin");
    auto ik16 = read_file<uint16_t>(std::string(dir) + "/ik16.bin");
    auto proj = read_file<float>(std::string(dir) + "/proj.f32");
    auto rsc = read_file<double>(std::string(dir) + "/ref_scores.f64");
    auto rsel = read_file<int>(std::string(dir) + "/ref_sel.i32");
    auto rout = read_file<double>(std::string(dir) + "/ref_gated.f64");
    printf("deep: layer %d, %d cached positions, %d query rows (positions %d..%d), case %s\n", L, n, R, n, n + R - 1, dir);
    Layer ly = load_layer(gg, L);
    Ctx c = make_ctx(N + 64, R);
    CK(cudaMemcpy(c.st.kv, kv16.data(), (size_t) n * MLA_KV * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.st.ik, ik16.data(), (size_t) n * IDX_D * 2, cudaMemcpyHostToDevice));
    std::vector<std::vector<int8_t>> q8s(R); std::vector<std::vector<float>> outs(R), scs(R); std::vector<std::vector<int>> sels(R);
    int fail = 0;
    for (int r = 0; r < R; ++r) {
        const int p = n + r, np = p + 1;
        step(ly, c, p, proj.data() + (size_t) r * MLA_PROJ, 1);
        q8s[r] = dget(c.dq8, q8_bytes(4096)); outs[r] = dget(c.dout, 4096); sels[r] = dget(c.dsel, IDX_TOPK);
        scs[r] = dget(c.sc.scores, np);
        auto iq = dget(c.sc.iq, IDX_H * IDX_D); auto iw = dget(c.sc.iw, IDX_H);
        auto ikd = dget(c.st.ik, (size_t) np * IDX_D);   // includes the rows written by the kernels at n..p
        auto kvrow = dget(c.st.kv + (size_t) p * MLA_KV, MLA_KV);
        // cache rows written by the kernels vs the reference's (f16-rounded FP64)
        Err e_row; for (int i = 0; i < MLA_KV; ++i) e_row.add(h2f(*(uint16_t*) &kvrow[i]), h2f(kv16[(size_t) p * MLA_KV + i]));
        Err e_ikr; for (int i = 0; i < IDX_D; ++i) e_ikr.add(h2f(*(uint16_t*) &ikd[(size_t) p * IDX_D + i]), h2f(ik16[(size_t) p * IDX_D + i]));
        // (a) kernel exactness: CPU FP64 scores from the kernel's own f16 inputs
        std::vector<double> cpu(np), ref(rsc.begin() + (size_t) r * N, rsc.begin() + (size_t) r * N + np);
        std::vector<double> qf(IDX_H * IDX_D); for (int i = 0; i < IDX_H * IDX_D; ++i) qf[i] = h2f(*(uint16_t*) &iq[i]);
        for (int s = 0; s < np; ++s) {
            double k[IDX_D]; for (int d = 0; d < IDX_D; ++d) k[d] = h2f(*(uint16_t*) &ikd[(size_t) s * IDX_D + d]);
            double acc = 0;
            for (int j = 0; j < IDX_H; ++j) { double dt = 0; for (int d = 0; d < IDX_D; ++d) dt += qf[j * IDX_D + d] * k[d]; acc += (double) iw[j] * std::max(dt, 0.0); }
            cpu[s] = acc;
        }
        double mxs = 0, mxe = 0; Err e_ref;
        for (int s = 0; s < np; ++s) { mxs = std::max(mxs, std::fabs(cpu[s])); mxe = std::max(mxe, std::fabs(scs[r][s] - cpu[s])); e_ref.add(scs[r][s], ref[s]); }
        std::vector<double> gsd(scs[r].begin(), scs[r].end());
        auto csel = cpu_select(cpu, np), gsel = cpu_select(gsd, np);
        std::vector<int> gl(sels[r].begin(), sels[r].end()); gl.erase(std::remove(gl.begin(), gl.end(), -1), gl.end());
        const bool sel_rule = gl == gsel;          // kernel top-k == spec rule applied to the kernel's own scores
        int d_cpu = 0; { std::vector<int> x; std::set_symmetric_difference(gl.begin(), gl.end(), csel.begin(), csel.end(), std::back_inserter(x)); d_cpu = (int) x.size() / 2; }
        // (b) vs the FP64 reference selection
        std::vector<int> rl; for (int k = 0; k < IDX_TOPK; ++k) if (rsel[(size_t) r * IDX_TOPK + k] >= 0) rl.push_back(rsel[(size_t) r * IDX_TOPK + k]);
        std::vector<int> dif; std::set_symmetric_difference(gl.begin(), gl.end(), rl.begin(), rl.end(), std::back_inserter(dif));
        std::vector<double> sr = ref; std::nth_element(sr.begin(), sr.begin() + (IDX_TOPK - 1), sr.end(), std::greater<double>());
        const double thr = sr[IDX_TOPK - 1];
        double gmax = 0, emed = 0; std::vector<double> errs;
        for (int s : dif) gmax = std::max(gmax, std::fabs(ref[s] - thr) / std::fabs(thr));
        for (int s = 0; s < np; ++s) errs.push_back(std::fabs(scs[r][s] - ref[s]) / std::fabs(thr));
        std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end()); emed = errs[errs.size() / 2];
        std::nth_element(errs.begin(), errs.begin() + (size_t) (errs.size() * 0.999), errs.end()); const double e999 = errs[(size_t) (errs.size() * 0.999)];
        // (c) output vs reference; forced reference selection
        Err e_out; for (int i = 0; i < 4096; ++i) e_out.add(outs[r][i], rout[(size_t) r * 4096 + i]);
        std::vector<int> force(IDX_TOPK, -1); for (size_t k = 0; k < rl.size(); ++k) force[k] = rl[k];
        step(ly, c, p, proj.data() + (size_t) r * MLA_PROJ, 1, force.data());
        auto fo = dget(c.dout, 4096);
        Err e_f, e_shift; for (int i = 0; i < 4096; ++i) { e_f.add(fo[i], rout[(size_t) r * 4096 + i]); e_shift.add(outs[r][i], fo[i]); }
        printf(" row %d pos %d: rows written c|kr %.1e ik %.1e | scores vs FP64 ref %.2e rel, vs CPU-FP64 of own inputs max %.1e of max|s|; "
               "top-k == rule on own scores: %s, != CPU-FP64 selection: %d | vs ref selection: %zu of 2048 differ, max |s_ref - thr|/|thr| "
               "of those %.1e (score error / |thr|: median %.1e, 99.9%% %.1e) | out vs ref %.2e (forced ref sel %.2e), shift by selection %.2e\n",
               r, p, e_row.rel(), e_ikr.rel(), e_ref.rel(), mxe / mxs, sel_rule ? "yes" : "NO", d_cpu, dif.size() / 2, gmax, emed, e999,
               e_out.rel(), e_f.rel(), e_shift.rel());
        if (!sel_rule) fail = 1;
        (void) np;
    }
    // verify rows: one call with R rows vs the R one-row calls above
    for (int RR = 2; RR <= R; RR *= 2) {
        step(ly, c, n, proj.data(), RR);
        auto q8 = dget(c.dq8, (size_t) RR * q8_bytes(4096)); auto out = dget(c.dout, (size_t) RR * 4096); auto sel = dget(c.dsel, (size_t) RR * IDX_TOPK);
        int bad = 0;
        for (int r = 0; r < RR; ++r) {
            auto scr = dget(c.sc.scores + (size_t) r * c.max_ctx, n + r + 1);
            bad += memcmp(q8.data() + (size_t) r * q8_bytes(4096), q8s[r].data(), q8_bytes(4096)) != 0;
            bad += memcmp(out.data() + (size_t) r * 4096, outs[r].data(), 4096 * 4) != 0;
            bad += memcmp(sel.data() + (size_t) r * IDX_TOPK, sels[r].data(), IDX_TOPK * 4) != 0;
            bad += memcmp(scr.data(), scs[r].data(), (n + r + 1) * 4) != 0;
        }
        printf(" verify R=%d at pos %d: %s\n", RR, n, bad ? "MISMATCH" : "every row bit-identical to its one-row call (out q8, out f32, selection, scores)");
        if (bad) fail = 1;
    }
    free_ctx(c);
    for (void* p : ly.mem) cudaFree(p);
    return fail;
}

// ================================================================================================ top-k
__global__ void k_hist1(const float* s, int n, unsigned* h) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) atomicAdd(h + (mla::fkey(s[i]) >> 21), 1u);
}
static int cmd_topk() {
    const int sizes[] = {1, 100, 2047, 2048, 2049, 3000, 4096, 10000, 65536, 65537, 131072, 262144};
    const int maxn = 262144;
    void* scratch = dalloc<char>(mla_scratch_bytes_rows(maxn, 1));
    mla::Scr sc; mla::scr_layout(maxn, 1, (char*) scratch, &sc);
    int* dpos = dalloc<int>(4); int* dso = dalloc<int>(IDX_TOPK * 4);
    int fail = 0;
    uint64_t rs = 0x1234567;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    auto gauss = [&]() { double u = ((rnd() >> 11) + 0.5) / 9007199254740992.0, v = ((rnd() >> 11) + 0.5) / 9007199254740992.0; return std::sqrt(-2 * std::log(u)) * std::cos(2 * M_PI * v); };
    const char* dn[5] = {"gaussian", "ties (quarter steps)", "all equal (+0/-0)", "few levels, negative", "near-tied (1 ulp)"};
    for (int dist = 0; dist < 5; ++dist)
        for (int n : sizes) {
            std::vector<float> s(n);
            for (int i = 0; i < n; ++i) {
                const double g = gauss();
                switch (dist) {
                    case 0: s[i] = (float) g; break;
                    case 1: s[i] = (float) (std::round(g * 4) / 4); break;
                    case 2: s[i] = (rnd() & 1) ? 0.f : -0.f; break;
                    case 3: s[i] = (float) -(double) (rnd() % 5) * 0.5f; break;
                    case 4: s[i] = std::nextafter(1.0f, (rnd() & 1) ? 2.f : 0.f) + (float) ((rnd() % 3) * 1.1920929e-7); break;
                }
            }
            CK(cudaMemcpy(sc.scores, s.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            const int pos = n - 1;
            CK(cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice));
            mla::TkP tp{dpos, maxn, nullptr, dso, sc};
            std::vector<int> first;
            int nondet = 0;
            float ms_tot = 0;
            for (int rep = 0; rep < 20; ++rep) {
                CK(cudaMemset(sc.hist1, 0, 2048 * 4)); CK(cudaMemset(sc.hist2, 0, 2048 * 4)); CK(cudaMemset(sc.tk, 0, sizeof(mla::TkState)));
                CK(cudaMemset(sc.sel, 0xff, IDX_TOPK * 4));
                k_hist1<<<64, 256>>>(sc.scores, n > IDX_TOPK ? n : 0, sc.hist1);
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0);
                mla::k_topk_a<<<dim3(TK_G, 1), mla::TK_T>>>(tp);
                mla::k_topk_b<<<dim3(TK_G, 1), mla::TK_T>>>(tp);
                mla::k_topk_c<<<dim3(TK_G, 1), mla::TK_T>>>(tp);
                cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
                float ms; cudaEventElapsedTime(&ms, e0, e1); if (rep) ms_tot += ms;
                cudaEventDestroy(e0); cudaEventDestroy(e1);
                CK(cudaGetLastError());
                auto sel = dget(sc.sel, IDX_TOPK);
                if (rep == 0) first = sel; else nondet += memcmp(sel.data(), first.data(), IDX_TOPK * 4) != 0;
            }
            // exact spec rule (float scores, ties -> lower position, -0 == +0), ascending, -1 padded
            std::vector<double> sd(s.begin(), s.end());
            auto ref = cpu_select(sd, n);
            ref.resize(IDX_TOPK, -1);
            const bool ok = first == ref;
            printf("topk %-22s n %7d: %s, 20 runs %s, %.1f us\n", dn[dist], n, ok ? "== spec rule" : "WRONG", nondet ? "DIFFER" : "identical", 1000.f * ms_tot / 19);
            if (!ok || nondet) fail = 1;
        }
    printf("topk: %s\n", fail ? "FAIL" : "PASS");
    cudaFree(scratch); cudaFree(dpos); cudaFree(dso);
    return fail;
}

// ================================================================================================ random caches
__global__ void k_fill(half* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint32_t h1 = tt::hsh(seed, (uint32_t) i, (uint32_t) (i >> 32), 1), h2 = tt::hsh(seed, (uint32_t) i, (uint32_t) (i >> 32), 2);
        const float u = ((h1 >> 8) + 0.5f) / 16777216.f, v = (h2 >> 8) / 16777216.f;
        p[i] = __float2half_rn(scale * sqrtf(-2.f * logf(u)) * cospif(2.f * v));
    }
}
static void fill_cache(Ctx& c, int upto, uint32_t seed) {
    k_fill<<<256, 256>>>(c.st.kv, (size_t) upto * MLA_KV, seed, 1.f);
    k_fill<<<256, 256>>>(c.st.ik, (size_t) upto * IDX_D, seed + 7, 1.f);
    CK(cudaDeviceSynchronize());
}

// ================================================================================================ verify
static int cmd_verify(const char* gg, const char* projfile, std::vector<int> depths) {
    auto pj = read_file<float>(projfile);
    const int T = (int) (pj.size() / MLA_PROJ);
    Layer ly = load_layer(gg, 3);
    int fail = 0;
    for (int d : depths) {
        const int max_ctx = d + 64;
        Ctx c = make_ctx(max_ctx, MLA_RMAX);
        fill_cache(c, max_ctx, 99 + d);
        std::vector<float> proj((size_t) MLA_RMAX * MLA_PROJ);
        for (int r = 0; r < MLA_RMAX; ++r) memcpy(&proj[(size_t) r * MLA_PROJ], &pj[(size_t) ((r + 17) % T) * MLA_PROJ], MLA_PROJ * 4);
        // one-row reference results
        std::vector<std::vector<int8_t>> q8s; std::vector<std::vector<float>> outs, scs; std::vector<std::vector<int>> sels;
        std::vector<std::vector<half>> kvr, ikr;
        for (int r = 0; r < MLA_RMAX; ++r) {
            step(ly, c, d + r, &proj[(size_t) r * MLA_PROJ], 1);
            q8s.push_back(dget(c.dq8, q8_bytes(4096))); outs.push_back(dget(c.dout, 4096)); sels.push_back(dget(c.dsel, IDX_TOPK));
            scs.push_back(d + r + 1 > IDX_TOPK ? dget(c.sc.scores, d + r + 1) : std::vector<float>());
            kvr.push_back(dget(c.st.kv + (size_t) (d + r) * MLA_KV, MLA_KV)); ikr.push_back(dget(c.st.ik + (size_t) (d + r) * IDX_D, IDX_D));
        }
        for (int R = 2; R <= MLA_RMAX; ++R) {
            // clobber the rows the call writes so it must produce them itself
            k_fill<<<64, 256>>>(c.st.kv + (size_t) d * MLA_KV, (size_t) R * MLA_KV, 5 + R, 3.f);
            k_fill<<<64, 256>>>(c.st.ik + (size_t) d * IDX_D, (size_t) R * IDX_D, 6 + R, 3.f);
            step(ly, c, d, proj.data(), R);
            auto q8 = dget(c.dq8, (size_t) R * q8_bytes(4096)); auto out = dget(c.dout, (size_t) R * 4096); auto sel = dget(c.dsel, (size_t) R * IDX_TOPK);
            int bad = 0;
            for (int r = 0; r < R; ++r) {
                bad += memcmp(q8.data() + (size_t) r * q8_bytes(4096), q8s[r].data(), q8_bytes(4096)) != 0;
                bad += memcmp(out.data() + (size_t) r * 4096, outs[r].data(), 4096 * 4) != 0;
                bad += memcmp(sel.data() + (size_t) r * IDX_TOPK, sels[r].data(), IDX_TOPK * 4) != 0;
                if (!scs[r].empty()) { auto s = dget(c.sc.scores + (size_t) r * c.max_ctx, d + r + 1); bad += memcmp(s.data(), scs[r].data(), s.size() * 4) != 0; }
                auto kv = dget(c.st.kv + (size_t) (d + r) * MLA_KV, MLA_KV); auto ik = dget(c.st.ik + (size_t) (d + r) * IDX_D, IDX_D);
                bad += memcmp(kv.data(), kvr[r].data(), MLA_KV * 2) != 0;
                bad += memcmp(ik.data(), ikr[r].data(), IDX_D * 2) != 0;
            }
            printf("verify depth %6d (rows at %d..%d) R=%d: %s\n", d, d, d + R - 1, R, bad ? "MISMATCH" : "bit-identical (out q8, out f32, selection, scores, cache rows)");
            if (bad) fail = 1;
        }
        free_ctx(c);
    }
    for (void* p : ly.mem) cudaFree(p);
    printf("verify: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}

// ================================================================================================ bench
static int cmd_bench(const char* gg, const char* projfile, std::vector<int> depths, int R) {
    auto pj = read_file<float>(projfile);
    const int T = (int) (pj.size() / MLA_PROJ);
    constexpr int NLAY = 8;
    std::vector<Layer> lys;
    for (int i = 0; i < NLAY; ++i) lys.push_back(load_layer(gg, 3 + 4 * i));   // the 8 real MLA layers
    const double wb = lys[0].wbytes;
    printf("bench: 8 MLA layers (real weights, %.2f MB read per layer), R = %d, synthetic random caches, graph of 8 calls\n", wb / 1e6, R);
    printf("%8s | %9s %8s | %s\n", "depth", "ms/token", "ms/layer", "per stage (us per layer): glue1 qb glue2 scan topk_a topk_b topk_c attn out");
    const char* names[9] = {"glue1", "qb", "glue2", "scan", "topk_a", "topk_b", "topk_c", "attn", "out"};
    for (int d : depths) {
        const int max_ctx = d + 64;
        void* scratch = dalloc<char>(mla_scratch_bytes_rows(max_ctx, R));
        std::vector<Ctx> cs;
        for (int i = 0; i < NLAY; ++i) { cs.push_back(make_ctx(max_ctx, R, scratch)); fill_cache(cs.back(), max_ctx, 1000 + 31 * i + d); }
        std::vector<float> proj((size_t) R * MLA_PROJ);
        for (int r = 0; r < R; ++r) memcpy(&proj[(size_t) r * MLA_PROJ], &pj[(size_t) ((60 + r) % T) * MLA_PROJ], MLA_PROJ * 4);
        cudaStream_t s; CK(cudaStreamCreate(&s));
        for (int i = 0; i < NLAY; ++i) {
            CK(cudaMemcpy(cs[i].dpos, &d, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(cs[i].dproj, proj.data(), proj.size() * 4, cudaMemcpyHostToDevice));
        }
        // whole 8-layer call sequence as one graph
        cudaGraph_t g; cudaGraphExec_t ge;
        for (int i = 0; i < NLAY; ++i) mla_enqueue_rows(lys[i].w, cs[i].st, cs[i].io, R, s);   // warm-up, sets attributes
        CK(cudaStreamSynchronize(s));
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < NLAY; ++i) mla_enqueue_rows(lys[i].w, cs[i].st, cs[i].io, R, s);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int reps = d >= 65536 ? 20 : 50;
        std::vector<float> ts;
        for (int k = 0; k < reps; ++k) {
            cudaEventRecord(e0, s); CK(cudaGraphLaunch(ge, s)); cudaEventRecord(e1, s); CK(cudaEventSynchronize(e1));
            float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        const float med = ts[ts.size() / 2];
        // per-stage: the graph's kernel nodes timed one by one (each node replayed alone as its own graph is not
        // possible for the dependent ones), so: events around each kernel in a plain stream, 8 layers, median of reps
        std::vector<std::vector<float>> st(9);
        cudaEvent_t ev[10]; for (auto& e : ev) cudaEventCreate(&e);
        for (int k = 0; k < reps; ++k) {
            std::vector<float> acc(9, 0.f);
            for (int i = 0; i < NLAY; ++i) {
                mla::g_stage_events = ev;    // mla_enqueue_rows records ev[j] before kernel j and ev[9] at the end
                mla_enqueue_rows(lys[i].w, cs[i].st, cs[i].io, R, s);
                mla::g_stage_events = nullptr;
                CK(cudaStreamSynchronize(s));
                for (int j = 0; j < 9; ++j) { float ms; cudaEventElapsedTime(&ms, ev[j], ev[j + 1]); acc[j] += ms; }
            }
            for (int j = 0; j < 9; ++j) st[j].push_back(acc[j] / NLAY);
        }
        printf("%8d | %9.3f %8.3f |", d, med, med / NLAY);
        for (int j = 0; j < 9; ++j) { std::sort(st[j].begin(), st[j].end()); printf(" %s %.1f", names[j], 1000.f * st[j][st[j].size() / 2]); }
        printf("\n");
        // bytes per layer per stage (DRAM-relevant): weights, cache rows, scores
        const double n = d + 1, nsel = std::min(n, (double) IDX_TOPK);
        const double scanb = n > IDX_TOPK ? n * 256 : 0, scorew = n > IDX_TOPK ? n * 4 : 0;
        printf("%8s   bytes/layer: qb %.2f MB (%.0f GB/s), scan %.2f MB keys (%.0f GB/s) + %.2f MB scores, topk 3 x %.2f MB scores (mostly L2), "
               "attn %.2f MB rows (%.0f GB/s), out+glue2 %.2f MB weights\n", "",
               12.386e-6 * 1e6 * 1.0, 12.386e6 / (st[1][st[1].size() / 2] * 1e-3) / 1e9, scanb / 1e6,
               scanb > 0 ? scanb / (st[3][st[3].size() / 2] * 1e-3) / 1e9 : 0, scorew / 1e6, scorew / 1e6,
               nsel * 1152 / 1e6, nsel * 1152 / (st[7][st[7].size() / 2] * 1e-3) / 1e9, (1.442e6 + 1.180e6) / 1e6);
        for (auto& e : ev) cudaEventDestroy(e);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s);
        for (auto& c : cs) free_ctx(c, false);
        cudaFree(scratch);
    }
    return 0;
}


// ================================================================================================ micro (tuning)
// one layer at depth d: every kernel of the block launched alone 200 times back to back (inputs from one full call)
static int cmd_micro(const char* gg, const char* projfile, int d) {
    auto pj = read_file<float>(projfile);
    Layer ly = load_layer(gg, 3);
    Ctx c = make_ctx(d + 64, 1);
    fill_cache(c, d + 64, 4242);
    step(ly, c, d, pj.data(), 1);
    using namespace mla;
    Scr sc = c.sc;
    G1P g1{c.dpos, c.dproj, ly.w.q_a_norm, ly.w.kv_a_norm, ly.w.ik_norm, ly.w.rope_freq, mla_rope_mode(), powf(1e5f, -2.0f / 64.0f), c.st.kv, c.st.ik, c.max_ctx, sc};
    G2P g2{(const uint8_t*) ly.w.k_b.p[0], (const uint32_t*) ly.w.k_b.p[1], (const half*) ly.w.k_b.p[2], sc};
    AtP ap{c.dpos, c.st.kv, sc};
    OutP op{c.dproj, (const uint8_t*) ly.w.v_b.p[0], (const uint8_t*) ly.w.v_b.p[1], c.dq8, c.dout, sc};
    constexpr int qb_blocks = (MLA_QBROWS / mv::rpw_for(MLA_QR / 32) + QB_NW - 1) / QB_NW;
    auto timeit = [&](const char* nm, auto launch) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 10; ++i) launch();
        cudaEventRecord(e0);
        for (int i = 0; i < 200; ++i) launch();
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("  %-8s %7.2f us per launch (back to back, L2-warm weights)\n", nm, ms * 1000 / 200);
    };
    printf("micro: depth %d\n", d);
    timeit("glue1", [&] { k_mla_glue1<<<dim3(G1_NB, 1), G1_T>>>(g1); });
    timeit("qb", [&] { k_mla_qb<<<qb_blocks, QB_NW * 32>>>((const uint8_t*) ly.w.qb_cat.p[0], (const uint8_t*) ly.w.qb_cat.p[1], sc.qa_q8, 1, sc.qb); });
    timeit("glue2", [&] { k_mla_glue2<<<dim3(G2_NB, 1), 128>>>(g2); });
    timeit("attn", [&] { k_mla_attn<<<dim3(1, MLA_NSPLIT), AT_T, AT_SMEM>>>(ap); });
    timeit("out", [&] { k_mla_out<<<dim3(MLA_H * OUT_Q, 1), 256>>>(op); });
    timeit("empty", [&] { k_hist1<<<1, 32>>>(sc.scores, 0, sc.hist1); });
    free_ctx(c);
    for (void* p : ly.mem) cudaFree(p);
    return 0;
}

static std::vector<int> parse_list(const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; }

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: see the header of bench/g4_mla_test.cu\n"); return 2; }
    const std::string cmd = argv[1];
    if (const char* rm = getenv("G4_ROPE")) {   // hf32 (default) | f64 | ggml32
        const std::string m = rm;
        mla::mla_rope_mode() = m == "f64" ? 1 : m == "ggml32" ? 2 : 0;
    }
    { const char* nm[3] = {"hf32", "f64", "ggml32"}; fprintf(stderr, "rope convention: %s\n", nm[mla::mla_rope_mode()]); }
    if (cmd == "tile") return tt::run_tile(argc > 2 ? atol(argv[2]) : (1L << 22));
    if (cmd == "unit" && argc >= 5) return cmd_unit(argv[2], argv[3], argv[4], parse_list(argc > 5 ? argv[5] : "3,7,11,15,19,23,27,31"));
    if (cmd == "deep" && argc >= 4) return cmd_deep(argv[2], argv[3]);
    if (cmd == "topk") return cmd_topk();
    if (cmd == "micro" && argc >= 4) return cmd_micro(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 2048);
    if (cmd == "verify" && argc >= 4) return cmd_verify(argv[2], argv[3], parse_list(argc > 4 ? argv[4] : "40,1300,2044,3000,65536"));
    if (cmd == "bench" && argc >= 4) return cmd_bench(argv[2], argv[3], parse_list(argc > 4 ? argv[4] : "0,2048,8192,32768,131072"), argc > 5 ? atoi(argv[5]) : 1);
    fprintf(stderr, "bad arguments\n");
    return 2;
}
