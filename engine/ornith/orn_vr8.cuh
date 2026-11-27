// orn_vr8.cuh — verify rows on the FP8-derived files: BF16 matvec for up to 4 tokens at the 24-bit split.
//
// wf8::mv_block_bf16 (shared header, unchanged) puts the activation of NT tokens into the 8 columns of one
// mma.m16n8k16 B fragment, SPLIT columns per token (column c = token c / SPLIT, part c % SPLIT); with SPLIT 3 (the
// decode setting) at most 2 tokens fit. mv_block_bf16_nc runs NC column groups (NC mma per k-step sharing the A
// fragment, i.e. one weight read), column c of group q = global column 8q + c. A column's accumulation depends only on
// its own B column and C element (the header's premise), so token t's three parts are computed exactly as in a
// one-token call, and the reduction over warps and parts is the header's, in the same order: every token's result is
// bit-identical to wf8::mv_block_bf16<K, NW, RT, 1, 3> on that token alone (`orn vtest8` checks it byte for byte).
#pragma once

namespace orn {
namespace vr8 {

template <int K, int NW, int RT, int NT, int SPLIT>
__device__ __forceinline__ void mv_block_bf16_nc(const wf8::BFW* wt, const long* row0, const float* X, long ldx, float* red, float* out) {
    constexpr int NC = (NT * SPLIT + 7) / 8;
    static_assert(K % 64 == 0 && NC >= 1 && NC <= 2, "BF16 matvec: K % 64, at most 16 columns");
    constexpr int KU = K / 64;
    constexpr int KUW = (KU + NW - 1) / NW;
    constexpr int PD = KUW < (4 / RT) ? KUW : (4 / RT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    int tok[NC], part[NC];
    const float* xt[NC];
#pragma unroll
    for (int q = 0; q < NC; ++q) {
        const int c = 8 * q + g;
        tok[q] = min(c / SPLIT, NT - 1); part[q] = c % SPLIT;
        xt[q] = X + (long) tok[q] * ldx + 8 * t4;
    }
    float acc[NC][RT][4];
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
        for (int i = 0; i < RT; ++i) acc[q][i][0] = acc[q][i][1] = acc[q][i][2] = acc[q][i][3] = 0.f;
    for (int u0 = 0; u0 < KUW; u0 += PD) {
        int4 wr[PD][RT][2][2];
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (u0 + i < KUW && ku < KU) {
#pragma unroll
                for (int rt = 0; rt < RT; ++rt)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int rr = 0; rr < 2; ++rr)
                            wr[i][rt][h][rr] = wf8::ld_stream(wt[rt].w + (row0[rt] + g + 8 * rr) * K + ku * 64 + h * 32 + 8 * t4);
            }
        }
#pragma unroll
        for (int i = 0; i < PD; ++i) {
            const int ku = warp + (u0 + i) * NW;
            if (!(u0 + i < KUW && ku < KU)) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < NC; ++q) {
                    const float4* xp = reinterpret_cast<const float4*>(xt[q] + ku * 64 + h * 32);
                    const float4 f0 = xp[0], f1 = xp[1];
                    const unsigned b00 = wf8::split_b2(f0.x, f0.y, part[q]), b01 = wf8::split_b2(f0.z, f0.w, part[q]);
                    const unsigned b10 = wf8::split_b2(f1.x, f1.y, part[q]), b11 = wf8::split_b2(f1.z, f1.w, part[q]);
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        const int4 A = wr[i][rt][h][0], B = wr[i][rt][h][1];
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.x, (unsigned) B.x, (unsigned) A.y, (unsigned) B.y, b00, b01);
                        wf8::mma_bf16(acc[q][rt], (unsigned) A.z, (unsigned) B.z, (unsigned) A.w, (unsigned) B.w, b10, b11);
                    }
                }
            }
        }
    }
    // red[warp][rt][row 16][col 8 * NC]
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            float* rw = red + ((warp * RT + rt) * 16) * (8 * NC) + 8 * q;
            rw[g * 8 * NC + 2 * t4] = acc[q][rt][0];
            rw[g * 8 * NC + 2 * t4 + 1] = acc[q][rt][1];
            rw[(g + 8) * 8 * NC + 2 * t4] = acc[q][rt][2];
            rw[(g + 8) * 8 * NC + 2 * t4 + 1] = acc[q][rt][3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) {
        const int r = o / NT, t = o % NT;
        float s = 0.f;
        for (int wi = 0; wi < NW; ++wi) {
            const float* p = red + (wi * RT * 16 + r) * (8 * NC) + t * SPLIT;
            float v = p[0];
            if (SPLIT >= 2) v = __fadd_rn(v, p[1]);
            if (SPLIT >= 3) v = __fadd_rn(v, p[2]);
            s = __fadd_rn(s, v);
        }
        out[o] = s;
    }
    __syncthreads();
}
template <int NW, int RT, int NT, int SPLIT> __host__ __device__ constexpr int red_floats_nc() { return NW * RT * 16 * 8 * ((NT * SPLIT + 7) / 8); }

// y[t * ldy + r] = W x_t for NT tokens, BF16 W (rows multiple of 16 RT), the 24-bit split
template <int K, int NW, int RT, int NT>
__global__ void __launch_bounds__(NW * 32) k_mv_bf16_nt(wf8::BFW w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[red_floats_nc<NW, RT, NT, BF_SPLIT>()];
    __shared__ float out[RT * 16 * NT];
    const long row0 = (long) blockIdx.x * RT * 16;
    wf8::BFW wt[RT]; long r0[RT];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { wt[rt] = w; r0[rt] = row0 + 16 * rt; }
    mv_block_bf16_nc<K, NW, RT, NT, BF_SPLIT>(wt, r0, X, ldx, red, out);
    for (int o = threadIdx.x; o < RT * 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}

}  // namespace vr8


// ========================================================================================== verify pass, native FP8 file
// Decode on this file (orn_f8k.cuh): F8 / BF16 tensor-core matvecs with F32 activations; one row's arithmetic is that of
// wf8::mv_block_f8 / mv_block_bf16 at NT = 1 (8 chains for K = 2048 / 4096, 4 for the expert down K = 512), whether run
// by the block kernels or the warp-streaming ones (bit-identical by their construction). Here every weight tile is
// multiplied for all R rows at once (NT = R columns of the same mma; F8 split 2: R <= 4; BF16 split 3: vr8 two column
// groups), so a row's result is that of NT = 1. Experts: for each distinct expert of the union, all R rows are computed
// (free columns) and only the (row, slot) pairs that picked it are kept; the down projection stages each entry's
// activation rows in shared memory (zero rows for rows that did not pick it) and sums each row's 9 slots in slot order
// with __fmaf_rn as k_ffn_dn_ws does.
namespace vr8 {
// F8 / BF16 matvec for NT tokens, plain output (projections, head)
template <int K, int NW, int NT>
__global__ void __launch_bounds__(NW * 32) k_mv_f8_nt(wf8::F8W w, const float* __restrict__ X, long ldx, float* __restrict__ Y, long ldy) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16 * NT];
    const long row0 = (long) blockIdx.x * 16;
    wf8::mv_block_f8<K, NW, 1, NT, F8_SPLIT, wf8::SC_ROWF>(w, row0, X, ldx, red, out);
    for (int o = threadIdx.x; o < 16 * NT; o += NW * 32) Y[(long) (o % NT) * ldy + row0 + o / NT] = out[o];
}
// output projection (E rows, K = 4096) for NT rows + residual + partials per row (k_out_w / k_out_ws arithmetic)
template <int NW, bool BF, int NT>
__global__ void __launch_bounds__(NW * 32) k_out_nt(WQ w, const float* __restrict__ X, long ldx, float* m0, float* x0, long xs, float* parts0, long ps) {
    constexpr int K = GDN_VD;
    __shared__ __align__(16) float red[BF ? red_floats_nc<NW, 1, NT, BF_SPLIT>() : wf8::red_floats<NW, 1>()];
    __shared__ float out[16 * NT];
    const long row0 = (long) blockIdx.x * 16;
    if constexpr (BF) { const wf8::BFW wt[1] = {bfw(w)}; const long r0[1] = {row0}; mv_block_bf16_nc<K, NW, 1, NT, BF_SPLIT>(wt, r0, X, ldx, red, out); }
    else wf8::mv_block_f8<K, NW, 1, NT, F8_SPLIT, wf8::SC_ROWF>(f8w(w), row0, X, ldx, red, out);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float p = 0.f;
        if (threadIdx.x < 16) {
            const long r = row0 + threadIdx.x;
            const float v = out[threadIdx.x * NT + t];
            m0[t * xs + r] = v;
            const float xn = x0[t * xs + r] + v;
            x0[t * xs + r] = xn; p = xn * xn;
        }
        p = block_sum<NW>(p);
        if (threadIdx.x == 0) parts0[t * ps + blockIdx.x] = p;
        __syncthreads();
    }
}
// expert gate/up: block (16-row tile of FF, union entry u): gate and up tiles of the entry's expert for all NT rows;
// pairs (row, slot) of u get SiLU(g) * u into actDf[row][slot]
template <int NW, int NT>
__global__ void __launch_bounds__(NW * 32) k_gu_nt(WQ g, WQ u, WQ gs, WQ us, const float* __restrict__ X, long ldx, const vr::Union* U, float* actDf0, long ads) {
    const int ue = blockIdx.y;
    if (ue >= U->n) return;
    __shared__ __align__(16) float red[wf8::red_floats<NW, 2>()];
    __shared__ float out[32 * NT];
    const int ex = U->e[ue], np = U->cnt[ue];
    const bool sh = ex < 0;
    const long r0 = (sh ? 0 : (long) ex * FF) + blockIdx.x * 16;
    const wf8::F8W wt[2] = {f8w(sh ? gs : g), f8w(sh ? us : u)};
    const long rr[2] = {r0, r0};
    wf8::mv_block_f8<E, NW, 2, NT, F8_SPLIT, wf8::SC_ROWF>(wt, rr, X, ldx, red, out);
    for (int o = threadIdx.x; o < 16 * np; o += NW * 32) {
        const int p = o / 16, i = o % 16, pr = U->pair[ue][p], t = pr / NSLOT, slot = pr % NSLOT;
        actDf0[t * ads + slot * FF + blockIdx.x * 16 + i] = silu(out[i * NT + t]) * out[(16 + i) * NT + t];
    }
}
// expert down: block = 16-row tile of E; loop over the union: stage the entry's activation rows (zeros for rows not
// using it), one mv_block_f8 for all NT rows, keep each pair's 16 values; then per row the 9 slots in slot order
// (__fmaf_rn(w, v, acc), as k_ffn_dn_ws), residual, partials
template <int NW, int NT>
__global__ void __launch_bounds__(NW * 32) k_dn_nt(WQ d, WQ ds, const float* __restrict__ actDf0, long ads, const vr::Union* U, const float* wts0,
                                                  long ws_, float* m0, float* x0, long xs, float* parts0, long ps) {
    __shared__ __align__(16) float red[wf8::red_floats<NW, 1>()];
    __shared__ float out[16 * NT];
    __shared__ __align__(16) float xa[NT][FF];
    __shared__ float dn[NT][NSLOT][16];
    const long row0 = (long) blockIdx.x * 16;
    const int n = U->n;
    for (int ue = 0; ue < n; ++ue) {
        const int ex = U->e[ue], np = U->cnt[ue];
        const bool sh = ex < 0;
        for (int i = threadIdx.x; i < NT * FF; i += NW * 32) (&xa[0][0])[i] = 0.f;
        __syncthreads();
        for (int p = 0; p < np; ++p) {
            const int pr = U->pair[ue][p], t = pr / NSLOT, slot = pr % NSLOT;
            for (int i = threadIdx.x; i < FF; i += NW * 32) xa[t][i] = actDf0[t * ads + slot * FF + i];
        }
        __syncthreads();
        wf8::mv_block_f8<FF, NW, 1, NT, F8_SPLIT, wf8::SC_ROWF>(f8w(sh ? ds : d), (sh ? 0 : (long) ex * E) + row0, &xa[0][0], FF, red, out);
        for (int o = threadIdx.x; o < 16 * np; o += NW * 32) {
            const int p = o / 16, i = o % 16, pr = U->pair[ue][p], t = pr / NSLOT, slot = pr % NSLOT;
            dn[t][slot][i] = out[i * NT + t];
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float p = 0.f;
        if (threadIdx.x < 16) {
            const float* w = wts0 + t * ws_;
            float acc = 0.f;
            for (int sl = 0; sl < NSLOT; ++sl) acc = __fmaf_rn(w[sl], dn[t][sl][threadIdx.x], acc);
            const long r = row0 + threadIdx.x;
            m0[t * xs + r] = acc;
            const float xn = x0[t * xs + r] + acc;
            x0[t * xs + r] = xn; p = xn * xn;
        }
        p = block_sum<NW>(p);
        if (threadIdx.x == 0) parts0[t * ps + blockIdx.x] = p;
        __syncthreads();
    }
}

// scratch of the union kernels (orn_vws.cuh): actE [RM][UM][FF], outS [RM][UM][E], the union
struct VBuf { float* actE = nullptr; float* outS = nullptr; vws::Uni* U = nullptr; };
inline VBuf& vbuf() {
    static VBuf b;
    if (!b.actE) { b.actE = zalloc<float>((size_t) vws::RM * vws::UM * FF); b.outS = zalloc<float>((size_t) vws::RM * vws::UM * E); b.U = zalloc<vws::Uni>(1); }
    return b;
}
constexpr int V_LDE = vws::UM * FF, V_LDS = vws::UM * E;
// head of the verify rows: the screened head (orn_hs.cuh, exact K largest per row) while set, else the full head
inline bool& vr_screen() { static bool v = false; return v; }
constexpr int VMV_GRID_PROJ = 16, VMV_GRID_HEAD = 48;

template <int NT>
inline void enqueue_rows(Engine& e, VScr& v) {
    cudaStream_t st = e.st;
    const Scr& b = v.row[0];
    VBuf& vb = vbuf();
    for (int r = 0; r < NT; ++r) k_embed_bf16<<<N_B, NT_N, 0, st>>>(v.row[r], (const uint16_t*) e.m.tok_embd.p[0]);
    const float* parts = b.partA; int nparts = N_B;
    for (int il = 0; il < NL; ++il) {
        const Layer& L = e.m.L[il];
        for (int r = 0; r < NT; ++r) k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, parts + r * VScr::SP, nparts, L.attn_norm, v.row[r].actE, v.row[r].xnf);
        for (int k = 0; k < L.nproj; ++k) {
            const WQ& w = L.proj[k].w;
            if (w.fmt == F_F8) vws::launch_vmv<false, 8, 4, 1, NT>(w, VMV_GRID_PROJ, b.xnf, VScr::SX, b.proj + L.proj[k].row0, VScr::SPJ, st);
            else vws::launch_vmv<true, 8, 4, 1, NT>(w, VMV_GRID_PROJ, b.xnf, VScr::SX, b.proj + L.proj[k].row0, VScr::SPJ, st);
        }
        CK(cudaGetLastError());
        if (!L.attn) gdn_enqueue_spec(L.gdn, e.gst[il], vr::RMAX, b.proj, (int) VScr::SPJ, NT, v.pos, b.actV, b.vf, st);
        else for (int r = 0; r < NT; ++r) {
            AttIO io; io.pos = v.pos + r; io.rpos = v.rpos + r; io.proj = v.row[r].proj; io.out_q8 = v.row[r].actV; io.out_f32 = v.row[r].vf;
            io.scratch = e.att_scr; io.layer = il;
            attn_enqueue(L.att, e.ast[il], io, st);
        }
        CK(cudaGetLastError());
        if (L.out.fmt == F_BF16) vws::launch_vout<true, 8, 8, 1, NT>(L.out, b.vf, VScr::SVF, b.m, b.x, VScr::SX, b.partB, VScr::SP, st);
        else vws::launch_vout<false, 4, 4, 2, NT>(L.out, b.vf, VScr::SVF, b.m, b.x, VScr::SX, b.partB, VScr::SP, st);
        CK(cudaGetLastError());
        for (int r = 0; r < NT; ++r) {
            k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, v.row[r].partB, OUTW_BLOCKS, L.ffn_norm, v.row[r].actE, v.row[r].xnf);
            k_router<<<RT_BLOCKS, RT_NW * 32, 0, st>>>(v.row[r], L.router, L.sh_gate_inp, il);
        }
        vws::k_vuni<<<1, 32, 0, st>>>(b.ids, TOPK, NT, vb.U);
        vws::launch_vgu<6, 2, 3, NT>(L.gate, L.up, L.sh_gate, L.sh_up, b.xnf, VScr::SX, vb.U, vb.actE, V_LDE, st);
        vws::launch_vdn<8, 1, 1, NT, 3>(L.down, L.sh_down, vb.actE, V_LDE, vb.U, vb.outS, V_LDS, st);
        vws::k_vdn_sum<<<dim3(E / 16, NT), 32, 0, st>>>(vb.outS, V_LDS, vb.U, b.wts, NSLOT, b.m, b.x, VScr::SX, b.partA, VScr::SP);
        CK(cudaGetLastError());
        parts = b.partA; nparts = E / 16;
    }
    for (int r = 0; r < NT; ++r) k_norm<<<N_B, NT_N, 0, st>>>(v.row[r].x, parts + r * VScr::SP, nparts, e.m.out_norm, v.row[r].actE, v.row[r].hout);
    if (vr_screen() && e.hs_on) hs::enqueue(e.hsc, e.m.head.p[0], b.hout, VScr::SX, NT, b.logits, VOCAB, st);
    else vws::launch_vmv<true, 8, 4, 1, NT>(e.m.head, VMV_GRID_HEAD, b.hout, VScr::SX, b.logits, VOCAB, st);
    for (int r = 0; r < NT; ++r) k_argmax<<<AM_BLOCKS, 256, 0, st>>>(v.row[r], 0, 0);
    CK(cudaGetLastError());
}
}  // namespace vr8

inline void vr_enqueue_f8(Engine& e, VScr& v, int R) {
    vr::k_vr_setpos<<<1, 32, 0, e.st>>>(e.s.pos, e.s.rpos, v.pos, v.rpos, R);
    switch (R) {
        case 1: vr8::enqueue_rows<1>(e, v); break;
        case 2: vr8::enqueue_rows<2>(e, v); break;
        case 3: vr8::enqueue_rows<3>(e, v); break;
        default: vr8::enqueue_rows<4>(e, v); break;
    }
}

// ------------------------------------------------------------------------------------------ orn bf16test
// Unit test: the BF16 head (or any BF16 matrix of the file: --tensor head|embd) times NT = 1..4 random f32 rows with
// k_mv_bf16_nt vs wf8::k_mv_bf16<.., NT 1, SPLIT 3> per row (the decode kernel at its setting): memcmp per row; and
// timing of both. Globals only.
__global__ void k_fill_f32(float* x, int n, uint32_t seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { uint32_t h = (i + 1) * 2654435761u ^ seed; h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; x[i] = ((int) (h & 0xFFFF) - 32768) * (1.f / 65536.f); }
}
static int cmd_bf16test(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, 0, true);
    if (m.head.fmt != F_BF16) { fprintf(stderr, "bf16test: head is %s, not BF16\n", fmt_name(m.head.fmt)); return 1; }
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const int N = VOCAB;
    float* X = zalloc<float>(4 * E);
    float* Y1 = zalloc<float>((size_t) 4 * N);
    float* Y2 = zalloc<float>((size_t) 4 * N);
    for (int t = 0; t < 4; ++t) k_fill_f32<<<E / 256, 256, 0, st>>>(X + t * E, E, 99u + 13u * t);
    const wf8::BFW w = bfw(m.head);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto&& fn) { fn(); CK(cudaEventRecord(e0, st)); for (int k = 0; k < 10; ++k) fn(); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); return ms / 10; };
    int bad = 0;
    for (int NT = 1; NT <= 4; ++NT) {
        auto one = [&]() { for (int t = 0; t < NT; ++t) wf8::k_mv_bf16<E, NW_HEAD, 1, 1, BF_SPLIT><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X + t * E, E, Y1 + (size_t) t * N, 0); };
        auto multi = [&]() {
            if (NT == 1) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 1><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else if (NT == 2) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 2><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else if (NT == 3) vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 3><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
            else vr8::k_mv_bf16_nt<E, NW_HEAD, 1, 4><<<N / 16, NW_HEAD * 32, 0, st>>>(w, X, E, Y2, N);
        };
        const float t1 = timeit(one), t2 = timeit(multi);
        CK(cudaStreamSynchronize(st));
        std::vector<float> h1((size_t) NT * N), h2((size_t) NT * N);
        CK(cudaMemcpy(h1.data(), Y1, h1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2.data(), Y2, h2.size() * 4, cudaMemcpyDeviceToHost));
        int rows_bad = 0;
        for (int t = 0; t < NT; ++t) rows_bad += memcmp(h1.data() + (size_t) t * N, h2.data() + (size_t) t * N, (size_t) N * 4) != 0;
        bad += rows_bad;
        printf("BF16 head x %d tokens: %d single-token calls %.3f ms, one %d-token call %.3f ms (%.2fx one call); rows differing %d / %d\n", NT, NT, t1, NT, t2,
               t2 / (t1 / NT), rows_bad, NT);
    }
    return bad ? 1 : 0;
}

}  // namespace orn
