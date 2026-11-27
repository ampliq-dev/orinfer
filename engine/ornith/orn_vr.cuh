// orn_vr.cuh — verify rows for speculative decoding (R <= RMAX consecutive tokens of one sequence in one pass).
//
// Bar: every row's result is bit-identical to the decode step of the same token at the same position. Weight tiles
// are loaded once per call and dotted against each row's activation with exactly the decode kernels' arithmetic:
// `tile_dot_rows` = mv::tile_dot for several activations (the per-chunk weight decoding is shared, the float
// expression per row is token for token the format's own `dot`, same chunk order, same masked adds, same butterfly).
// This file starts with the routed experts: the union of the rows' experts is built once; each expert's tiles are
// loaded once and dotted against every (row, slot) that picked it; the down projection keeps decode's slot-order sum
// per row. `orn routes` records the trunk's routing on a token file; `orn xbench` times and memcmp-checks the expert
// path against R decode calls on that routing.
#pragma once

namespace orn {
namespace vr {

constexpr int RMAX = 4;
constexpr int UMAX = RMAX * TOPK + 1;   // union entries (routed + the shared expert)

// ------------------------------------------------------------------------------------------ prepared dots
// PD<F>: f.dot(r, a, kc) split into prep (weight decoding, once per chunk) and dot (per activation); the float
// expression of dot() is the format's own, so dot(prep(r)) == f.dot(r) bit for bit. (Inkling verify path, ink_verify.cuh.)
template <class F> struct PD {
    using P = typename F::R;
    static __device__ __forceinline__ P prep(const F&, const typename F::R& r, int) { return r; }
    template <int K> static __device__ __forceinline__ float dot(const F& f, const P& p, mv::Act<K> a, int kc) { return f.dot(p, a, kc); }
};
template <int K0> struct PD<mv::FQ4K<K0>> {
    struct P { int wl[4], wh[4]; int sc0, m0, sc1, m1; float dx, dy; };
    static __device__ __forceinline__ P prep(const mv::FQ4K<K0>&, const typename mv::FQ4K<K0>::R& r, int kc) {
        P p;
        const int g = (kc & 7) >> 1;
        const unsigned A = (unsigned) r.m.y, B = (unsigned) r.m.z, C = (unsigned) r.m.w;
        const int t0 = (2 * g) & 3, sh0 = 8 * t0, sh1 = sh0 + 8;
        const unsigned a0 = (A >> sh0) & 0xFF, b0 = (B >> sh0) & 0xFF, c0 = (C >> sh0) & 0xFF;
        const unsigned a1 = (A >> sh1) & 0xFF, b1 = (B >> sh1) & 0xFF, c1 = (C >> sh1) & 0xFF;
        const bool lo = g < 2;
        p.sc0 = lo ? (a0 & 63) : ((c0 & 0xF) | ((a0 >> 6) << 4));
        p.m0  = lo ? (b0 & 63) : ((c0 >> 4) | ((b0 >> 6) << 4));
        p.sc1 = lo ? (a1 & 63) : ((c1 & 0xF) | ((a1 >> 6) << 4));
        p.m1  = lo ? (b1 & 63) : ((c1 >> 4) | ((b1 >> 6) << 4));
        const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&r.m.x));
        p.dx = dmf.x; p.dy = dmf.y;
        const int w[4] = {r.c.x, r.c.y, r.c.z, r.c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { p.wl[i] = w[i] & 0x0F0F0F0F; p.wh[i] = (w[i] >> 4) & 0x0F0F0F0F; }
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ4K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int sb = kc >> 3, g = (kc & 7) >> 1, h = kc & 1;
        const int blo = sb * 8 + 2 * g;
        const int4* ap = reinterpret_cast<const int4*>(a.qs + blo * 32 + h * 16);
        const int4 xl = ap[0], xh = ap[2];
        const int al[4] = {xl.x, xl.y, xl.z, xl.w}, ah[4] = {xh.x, xh.y, xh.z, xh.w};
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dl = __dp4a(p.wl[i], al[i], dl); dh = __dp4a(p.wh[i], ah[i], dh);
            sl = __dp4a(0x01010101, al[i], sl); sh = __dp4a(0x01010101, ah[i], sh);
        }
        const float d8l = __low2float(a.ds()[blo]), d8h = __low2float(a.ds()[blo + 1]);
        return p.dx * (d8l * (float) (dl * p.sc0) + d8h * (float) (dh * p.sc1)) -
               p.dy * (d8l * (float) (sl * p.m0) + d8h * (float) (sh * p.m1));
    }
};
template <int K0> struct PD<mv::FQ6K<K0>> {
    struct P { int v[8]; int sc0, sc1; float d; };
    static __device__ __forceinline__ P prep(const mv::FQ6K<K0>&, const typename mv::FQ6K<K0>::R& r, int) {
        P p;
#pragma unroll
        for (int i = 0; i < 4; ++i) mv::FQ6K<K0>::codes(r, i, p.v[i], p.v[4 + i]);
        p.sc0 = (int8_t) (r.s & 0xFF); p.sc1 = (int8_t) ((r.s >> 8) & 0xFF); p.d = __half2float(r.d);
        return p;
    }
    template <int K> static __device__ __forceinline__ float dot(const mv::FQ6K<K0>&, const P& p, mv::Act<K> a, int kc) {
        const int4* ap = reinterpret_cast<const int4*>(a.qs + kc * 32);
        const int4 x0 = ap[0], x1 = ap[1];
        const int lo[4] = {x0.x, x0.y, x0.z, x0.w}, hi[4] = {x1.x, x1.y, x1.z, x1.w};
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s0 = __dp4a(p.v[i], lo[i], s0); s1 = __dp4a(p.v[4 + i], hi[i], s1); }
        return p.d * __low2float(a.ds()[kc]) * (float) (p.sc0 * s0 + p.sc1 * s1);
    }
};

// mv::tile_dot for NR activations (the first nr used); row r accumulates exactly as tile_dot does
template <class F, int K, int RPW, int NR>
__device__ __forceinline__ void tile_dot_rows(const F& f, const mv::Tile<F, RPW>& t, const int8_t* const (&a)[NR], int nr, float (&out)[RPW][NR]) {
    constexpr int CPR = F::CPR;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r) out[i][r] = 0.f;
#pragma unroll
    for (int it = 0; it < mv::Tile<F, RPW>::ITER; ++it) {
        const int c = lane + 32 * it;
        const int rl = c / CPR;
        const int lo = (32 * it) / CPR, hi = (32 * it + 31) / CPR;
        const typename PD<F>::P pp = PD<F>::prep(f, t.r[it], c % CPR);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (r < nr) {
                const float v = PD<F>::template dot<K>(f, pp, mv::Act<K>{a[r]}, c % CPR);
#pragma unroll
                for (int i = 0; i < RPW; ++i)
                    if (i >= lo && i <= hi) out[i][r] += (rl == i) ? v : 0.f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int r = 0; r < NR; ++r)
            if (r < nr) {
#pragma unroll
                for (int o = 16; o; o >>= 1) out[i][r] += __shfl_xor_sync(0xffffffffu, out[i][r], o);
            }
}

// ------------------------------------------------------------------------------------------ expert union
// built from the rows' top-8 ids: entry u = expert e[u] (-1: the shared expert, used by every row in slot 8) with
// cnt[u] (row, slot) pairs pair[u][p] = row * NSLOT + slot; order of first appearance (row-major), shared last
struct Union {
    int n;
    int e[UMAX];
    int cnt[UMAX];
    int pair[UMAX][RMAX];
};
// ids: row r's ids at ids0 + r * ids_stride (ints)
__global__ void k_vr_union(const int* ids0, long ids_stride, int R, Union* U) {
    if (threadIdx.x) return;
    int n = 0;
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < TOPK; ++k) {
            const int ex = ids0[r * ids_stride + k];
            int u = 0;
            while (u < n && U->e[u] != ex) ++u;
            if (u == n) { U->e[n] = ex; U->cnt[n] = 0; ++n; }
            U->pair[u][U->cnt[u]++] = r * NSLOT + k;
        }
    U->e[n] = -1; U->cnt[n] = R;
    for (int r = 0; r < R; ++r) U->pair[n][r] = r * NSLOT + TOPK;
    U->n = n + 1;
}

// gate/up: block (32-row group of FF, union entry u); 16 warps x 2 rows; tiles loaded once, dotted for every pair of
// u; SwiGLU and q8_1 of each pair's 32 down inputs exactly as k_ffn_gu. Per-row buffers: act (q8_1 of the FFN input)
// at act0 + r * act_stride, down inputs at actD0 + r * actD_stride + slot * ACT_D.
template <class F, int NR>
__global__ void __launch_bounds__(GU_NW * 32, 2) k_vr_gu(F g, F u, F gs, F us, const int8_t* act0, long act_stride, const Union* U,
                                                        int8_t* actD0, long actD_stride) {
    constexpr int RPW = 2;
    const int ue = blockIdx.y;
    if (ue >= U->n) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ex = U->e[ue], np = U->cnt[ue];
    const bool sh = ex < 0;
    const long row0 = (sh ? 0 : (long) ex * FF) + blockIdx.x * 32 + warp * RPW;
    const F fg = sh ? gs : g;
    const F fu = sh ? us : u;
    mv::Tile<F, RPW> tg, tu;
    mv::tile_load<F, E, RPW>(fg, row0, tg);
    mv::tile_load<F, E, RPW>(fu, row0, tu);
    const int8_t* ar[NR];
#pragma unroll
    for (int p = 0; p < NR; ++p) ar[p] = act0 + (long) (U->pair[ue][p < np ? p : 0] / NSLOT) * act_stride;
    float og[RPW][NR], ou[RPW][NR];
    tile_dot_rows<F, E, RPW, NR>(fg, tg, ar, np, og);
    tile_dot_rows<F, E, RPW, NR>(fu, tu, ar, np, ou);
    __shared__ float v[NR][32];
#pragma unroll
    for (int p = 0; p < NR; ++p)
        if (p < np && lane < RPW) v[p][warp * RPW + lane] = silu(lane ? og[1][p] : og[0][p]) * (lane ? ou[1][p] : ou[0][p]);
    __syncthreads();
    for (int p = warp; p < np; p += GU_NW) {
        const int pr = U->pair[ue][p];
        q8_group(actD0 + (long) (pr / NSLOT) * actD_stride + (pr % NSLOT) * ACT_D, FF, blockIdx.x, v[p][lane]);
    }
}

// down: decode's grid (E / (NW * RPW) blocks); each warp walks the union (one tile load per expert), keeps every
// pair's dot in shared memory, then sums each row's 9 slots in slot order with its weights exactly as k_ffn_dn
// (acc += wt * out), adds into the row's residual and writes the row's partials of x^2.
template <class F, int NW, int R>
__global__ void __launch_bounds__(NW * 32) k_vr_dn(F d, F ds, const int8_t* actD0, long actD_stride, const Union* U, const float* wts0,
                                                   long wts_stride, float* m0, float* x0, long x_stride, float* parts0, long parts_stride) {
    constexpr int RPW = mv::rpw_for(F::CPR);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * NW + warp) * RPW;
    __shared__ float dn[NW][R * NSLOT][RPW];
    const int n = U->n;
    for (int ue = 0; ue < n; ++ue) {
        const int ex = U->e[ue], np = U->cnt[ue];
        const bool sh = ex < 0;
        mv::Tile<F, RPW> t;
        mv::tile_load<F, FF, RPW>(sh ? ds : d, (sh ? 0 : (long) ex * E) + row0, t);
        const int8_t* ar[R];
#pragma unroll
        for (int p = 0; p < R; ++p) { const int pr = U->pair[ue][p < np ? p : 0]; ar[p] = actD0 + (long) (pr / NSLOT) * actD_stride + (pr % NSLOT) * ACT_D; }
        float out[RPW][R];
        tile_dot_rows<F, FF, RPW, R>(sh ? ds : d, t, ar, np, out);
        if (lane == 0)
#pragma unroll
            for (int p = 0; p < R; ++p)
                if (p < np)
#pragma unroll
                    for (int i = 0; i < RPW; ++i) dn[warp][U->pair[ue][p]][i] = out[i][p];
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float* wts = wts0 + r * wts_stride;
        float acc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) acc[i] = 0.f;
        for (int sl = 0; sl < NSLOT; ++sl) {
            const float wt = wts[sl];
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[i] += wt * dn[warp][r * NSLOT + sl][i];
        }
        float* m = m0 + r * x_stride; float* x = x0 + r * x_stride;
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < RPW; ++i)
            if (lane == i) { m[row0 + i] = acc[i]; const float xn = x[row0 + i] + acc[i]; x[row0 + i] = xn; p = xn * xn; }
        p = block_sum<NW>(p);
        if (threadIdx.x == 0) parts0[r * parts_stride + blockIdx.x] = p;
        __syncthreads();
    }
}

}  // namespace vr

// enqueue the routed + shared experts of R rows (Q4_K / Q6_K / Q8_0 banks, q8_1 activations): union, gate/up, down.
// Row buffers: act (q8_1 [ACT_E]), ids [TOPK], wts [NSLOT], actD [NSLOT][ACT_D], m / x [E], parts — each at base + r * stride.
struct VrExpIO {
    const int8_t* act; long act_s;
    const int* ids; long ids_s;
    const float* wts; long wts_s;
    int8_t* actD; long actD_s;
    float *m, *x; long x_s;
    float* parts; long parts_s;
    vr::Union* U;
};
template <int R>
inline int vr_experts_q(const Layer& L, const VrExpIO& io, cudaStream_t st) {
    vr::k_vr_union<<<1, 32, 0, st>>>(io.ids, io.ids_s, R, io.U);
    CK(cudaGetLastError());
    with_fmt<E>(L.gate, [&](auto g) {
        using F = decltype(g);
        const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
        const F gs = F::mk(L.sh_gate.p[0], L.sh_gate.p[1], L.sh_gate.p[2], L.sh_gate.p[3]);
        const F us = F::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
        vr::k_vr_gu<F, R><<<dim3(FF / 32, R * TOPK + 1), GU_NW * 32, 0, st>>>(g, u, gs, us, io.act, io.act_s, io.U, io.actD, io.actD_s);
    });
    CK(cudaGetLastError());
    int nparts = 0;
    const WQ& ds = L.sh_down;
    with_fmt<FF>(L.down, [&](auto d) {
        using F = decltype(d);
        constexpr int RPW = mv::rpw_for(F::CPR);
        nparts = E / (8 * RPW);
        const F dsh = F::mk(ds.p[0], ds.p[1], ds.p[2], ds.p[3]);
        vr::k_vr_dn<F, 8, R><<<nparts, 256, 0, st>>>(d, dsh, io.actD, io.actD_s, io.U, io.wts, io.wts_s, io.m, io.x, io.x_s, io.parts, io.parts_s);
    });
    CK(cudaGetLastError());
    return nparts;
}
inline int vr_experts(int R, const Layer& L, const VrExpIO& io, cudaStream_t st) {
    switch (R) {
        case 1: return vr_experts_q<1>(L, io, st);
        case 2: return vr_experts_q<2>(L, io, st);
        case 3: return vr_experts_q<3>(L, io, st);
        default: return vr_experts_q<4>(L, io, st);
    }
}

// ------------------------------------------------------------------------------------------ orn routes
// the trunk's expert ids [T][NL][TOPK] on a token file (eager decode steps through enqueue_layer, the trunk's kernels)
static int cmd_routes(const Args& a) {
    apply_flags(a);
    Engine e; e.out_q8 = g_out_q8;
    std::vector<std::string> files;
    { std::string v = a.str("tokens"); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); files.push_back(v.substr(q, z - q)); q = z + 1; } }
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("ctx", 2048));
    for (const auto& f : files) {
        auto tv = read_file(f);
        std::vector<int> toks(tv.size() / 4); memcpy(toks.data(), tv.data(), tv.size());
        const int T = (int) toks.size();
        int* d = zalloc<int>((size_t) T * NL * TOPK);
        e.reset();
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpyAsync(e.s.tok, &toks[t], 4, cudaMemcpyHostToDevice, e.st));
            if (e.m.tok_embd.fmt == F_BF16) k_embed_bf16<<<N_B, NT_N, 0, e.st>>>(e.s, (const uint16_t*) e.m.tok_embd.p[0]);
            else k_embed<<<N_B, NT_N, 0, e.st>>>(e.s, e.m.tok_embd);
            const float* parts = e.s.partA; int nparts = N_B;
            for (int il = 0; il < NL; ++il) {
                LayerCtx c{&e.m.L[il], il, &e.s, &e.gst[il], &e.ast[il], e.gdn_scr, e.att_scr, e.out_q8, e.st};
                enqueue_layer(c, parts, nparts, nullptr, [&]() { CK(cudaMemcpyAsync(d + ((size_t) t * NL + il) * TOPK, e.s.ids, TOPK * 4, cudaMemcpyDeviceToDevice, e.st)); });
            }
            k_advance<<<1, 1, 0, e.st>>>(e.s.pos, e.s.rpos);
        }
        std::vector<int> h((size_t) T * NL * TOPK);
        CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
        const std::string out = f.substr(0, f.size() - 4) + ".routes.i32";
        FILE* o = fopen(out.c_str(), "wb"); fwrite(h.data(), 4, h.size(), o); fclose(o);
        printf("%s: %d tokens -> %s\n", f.c_str(), T, out.c_str());
        CK(cudaFree(d));
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ orn xbench
// Unit level, one model process with layers --layers A-B loaded (no globals needed): for each routes file and each
// width R, windows of R consecutive tokens (every --stride tokens) at every loaded layer:
//   single: R decode calls (k_ffn_gu + k_ffn_dn) with each row's ids; multi: vr_experts on the union.
// Inputs: random q8_1 activations per row (fixed seed), the routing from the file, softmax-like weights. Checks: the
// multi-row path's down inputs (actD), m, x and partials of every row equal the single-row ones byte for byte.
// Timing: both sequences captured as graphs, cudaEvents; bytes = expert tiles touched.
__global__ void k_fill_act(int8_t* act, int K, uint32_t seed) {   // q8_1-shaped random activation
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) { uint32_t h = (i + 1) * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; act[i] = (int8_t) ((int) (h & 0xFF) - 128) / 2; }
    if (i < K / 32) reinterpret_cast<half2*>(act + K)[i] = __floats2half2_rn(0.01f + 0.001f * (i % 7), 0.f);
}
static int cmd_xbench(const Args& a) {
    apply_flags(a);
    int l0 = 0, l1 = 7;
    { std::string v = a.str("layers", "0-7"); sscanf(v.c_str(), "%d-%d", &l0, &l1); }
    uint64_t mask = 0; for (int il = l0; il <= l1; ++il) mask |= 1ull << il;
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, mask, false);
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<std::string> files;
    { std::string v = a.str("routes"); size_t q = 0; while (q < v.size()) { size_t z = v.find(',', q); if (z == std::string::npos) z = v.size(); files.push_back(v.substr(q, z - q)); q = z + 1; } }
    const int stride = (int) a.num("stride", 4), maxw = (int) a.num("windows", 64);
    // per-row buffers (RMAX rows), single-row path writes into a second set
    const long xs = E, ps = MAX_PARTS, ds_ = NSLOT * ACT_D;
    int8_t* act = zalloc<int8_t>((size_t) vr::RMAX * ACT_E);
    float* wts = zalloc<float>((size_t) vr::RMAX * NSLOT);
    float *x1 = zalloc<float>(vr::RMAX * xs), *m1 = zalloc<float>(vr::RMAX * xs), *p1 = zalloc<float>(vr::RMAX * ps);
    float *x2 = zalloc<float>(vr::RMAX * xs), *m2 = zalloc<float>(vr::RMAX * xs), *p2 = zalloc<float>(vr::RMAX * ps);
    int8_t *d1 = zalloc<int8_t>(vr::RMAX * ds_), *d2 = zalloc<int8_t>(vr::RMAX * ds_);
    vr::Union* U = zalloc<vr::Union>(1);
    for (int r = 0; r < vr::RMAX; ++r) k_fill_act<<<(ACT_E + 255) / 256, 256, 0, st>>>(act + (size_t) r * ACT_E, E, 1234u + 77u * r);
    { std::vector<float> w((size_t) vr::RMAX * NSLOT); for (size_t i = 0; i < w.size(); ++i) w[i] = (i % NSLOT == TOPK) ? 0.4f : 0.3f / (1 + i % NSLOT); CK(cudaMemcpy(wts, w.data(), w.size() * 4, cudaMemcpyHostToDevice)); }
    Scr s1{}; alloc_scr(s1);   // decode kernels' scratch (one row at a time)
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (const auto& f : files) {
        auto rv = read_file(f);
        const int T = (int) (rv.size() / 4 / (NL * TOPK));
        const int* rt = (const int*) rv.data();
        int* dids = zalloc<int>((size_t) T * NL * TOPK);
        CK(cudaMemcpy(dids, rt, rv.size(), cudaMemcpyHostToDevice));
        for (int R = 1; R <= vr::RMAX; ++R) {
            std::vector<int> starts;
            for (int t = 0; t + R <= T && (int) starts.size() < maxw; t += stride) starts.push_back(t);
            double bytes1 = 0, bytesR = 0, uni = 0;
            long mism = 0, checked = 0;
            float ms1 = 0, msR = 0;
            auto enq = [&](int path, int t0, int il) {
                const Layer& L = m.L[il];
                if (path == 0) {
                    for (int r = 0; r < R; ++r) {
                        const int* ids = dids + ((size_t) (t0 + r) * NL + il) * TOPK;
                        with_fmt<E>(L.gate, [&](auto gg) {
                            using F = decltype(gg);
                            const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
                            const F gs = F::mk(L.sh_gate.p[0], L.sh_gate.p[1], L.sh_gate.p[2], L.sh_gate.p[3]);
                            const F us = F::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
                            k_ffn_gu<F, FF><<<dim3(FF / 32, NSLOT), GU_NW * 32, 0, st>>>(gg, u, gs, us, act + (size_t) r * ACT_E, ids, d1 + r * ds_);
                        });
                        with_fmt<FF>(L.down, [&](auto dd) {
                            using F = decltype(dd);
                            constexpr int RPW = mv::rpw_for(F::CPR);
                            const F dsh = F::mk(L.sh_down.p[0], L.sh_down.p[1], L.sh_down.p[2], L.sh_down.p[3]);
                            k_ffn_dn<F, FF, 8><<<E / (8 * RPW), 256, 0, st>>>(dd, dsh, d1 + r * ds_, ids, wts + r * NSLOT, m1 + r * xs, x1 + r * xs, p1 + r * ps);
                        });
                    }
                } else {
                    VrExpIO io{act, ACT_E, dids + ((size_t) t0 * NL + il) * TOPK, (long) NL * TOPK, wts, NSLOT, d2, ds_, m2, x2, xs, p2, ps, U};
                    vr_experts(R, L, io, st);
                }
                CK(cudaGetLastError());
            };
            auto cmpb = [&](const void* p, const void* q, size_t n) {
                std::vector<char> u1(n), u2(n);
                CK(cudaMemcpy(u1.data(), p, n, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(u2.data(), q, n, cudaMemcpyDeviceToHost));
                ++checked; if (memcmp(u1.data(), u2.data(), n)) ++mism;
            };
            // correctness: every (window, layer), fresh residuals, single then multi, compare each row
            for (int t0 : starts)
                for (int il = l0; il <= l1; ++il) {
                    for (float* z : {x1, x2}) CK(cudaMemsetAsync(z, 0, vr::RMAX * xs * 4, st));
                    enq(0, t0, il); enq(1, t0, il);
                    CK(cudaStreamSynchronize(st));
                    for (int r = 0; r < R; ++r) {
                        cmpb(d1 + r * ds_, d2 + r * ds_, ds_);
                        cmpb(m1 + r * xs, m2 + r * xs, E * 4);
                        cmpb(x1 + r * xs, x2 + r * xs, E * 4);
                        cmpb(p1 + r * ps, p2 + r * ps, (E / 16) * 4);
                    }
                }
            // timing: each path over all (window, layer) captured as one graph
            for (int path = 0; path < 2; ++path) {
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int t0 : starts) for (int il = l0; il <= l1; ++il) enq(path, t0, il);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                CK(cudaGraphLaunch(ge, st));   // warm
                CK(cudaEventRecord(e0, st));
                for (int k = 0; k < 3; ++k) CK(cudaGraphLaunch(ge, st));
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                (path ? msR : ms1) = ms / 3;
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
            }
            // bytes: expert tiles touched per (window, layer)
            for (int t0 : starts)
                for (int il = l0; il <= l1; ++il) {
                    const Layer& L = m.L[il];
                    auto pb = [](int fmt, size_t Rr, size_t K) { size_t b[4]; ink::plane_bytes(fmt, Rr, K, b); return (double) (b[0] + b[1] + b[2] + b[3]); };
                    const double eb = pb(L.gate.fmt, FF, E) * 2 + pb(L.down.fmt, E, FF);
                    std::vector<int> v;
                    for (int r = 0; r < R; ++r) for (int k = 0; k < TOPK; ++k) v.push_back(rt[((size_t) (t0 + r) * NL + il) * TOPK + k]);
                    std::sort(v.begin(), v.end()); const int un = (int) (std::unique(v.begin(), v.end()) - v.begin());
                    bytes1 += eb * (R * TOPK + R);   // decode: 8 routed + shared per row
                    bytesR += eb * (un + 1);
                    uni += un;
                }
            const double nwl = (double) starts.size() * (l1 - l0 + 1);
            printf("%-48s R=%d: union %.2f experts (x%.2f), single %.3f ms, multi %.3f ms per (window, layer): ratio %.3f (bytes ratio %.3f); "
                   "multi vs one decode call %.2fx; %.1f / %.1f GB/s; byte-identical %ld / %ld\n",
                   f.c_str() + (f.rfind('/') == std::string::npos ? 0 : f.rfind('/') + 1), R, uni / nwl, uni / nwl / 8, ms1 / nwl, msR / nwl,
                   msR / ms1, bytesR / bytes1, msR / (ms1 / R), bytes1 / (ms1 / 1e3) / 1e9 / 1.0, bytesR / (msR / 1e3) / 1e9, checked - mism, checked);
            fflush(stdout);
        }
        CK(cudaFree(dids));
    }
    return 0;
}

}  // namespace orn
