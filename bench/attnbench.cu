// attnbench: the verify-row attention kernels in isolation (no model): k_vr_attn (one block per row, bit-identical to
// decode by vtest), k_vr_attn_s and k_vr_attn_x (shared read) on random K/V at a given depth. Checks that s and x give
// the same bits as the per-row kernel (partials and the quantized output of every row) and times them.
//   nvcc -O3 -arch=sm_87 -std=c++17 -Iengine bench/attnbench.cu -o build/attnbench
//   build/attnbench DEPTH [swa 0|1] [reps]
#include "inkling/ink_kernels.cuh"
#include "inkling/ink_verify.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

using namespace ink;

template <class T> T* dmal(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dmal<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

int main(int argc, char** argv) {
    const int D = argc > 1 ? atoi(argv[1]) : 32768;
    const int swa = argc > 2 ? atoi(argv[2]) : 0;
    const int reps = argc > 3 ? atoi(argv[3]) : 20;
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const size_t cap = swa ? SWA_RING : (size_t) D + 16;
    std::vector<half> hk(cap * KVD), hv(cap * KVD);
    for (auto& x : hk) x = __float2half(0.2f * U(rng));
    for (auto& x : hv) x = __float2half(U(rng));
    std::vector<float> table((EXT + 1) * NREL), qclip(QD), relclip(H * NREL);
    for (auto& x : table) x = 0.5f * U(rng);
    for (int i = 0; i < EXT * NREL; ++i) table[i] = table[i];
    for (int i = 0; i < NREL; ++i) table[EXT * NREL + i] = 0.f;
    for (auto& x : qclip) x = 1.f + 0.1f * U(rng);
    for (auto& x : relclip) x = 1.f + 0.1f * U(rng);
    AttnL a{};
    a.K = up(hk); a.V = up(hv); a.table = up(table); a.q_clip = up(qclip); a.rel_clip = up(relclip); a.swa = swa;
    // per-row arena: proj, part, actO, ticket
    const size_t o_proj = 0, o_part = 8704 * 4, o_actO = o_part + (size_t) NSPLIT * H * PART * 4, o_tick = (o_actO + ACT_O + 255) & ~(size_t) 255;
    const long rs = (long) ((o_tick + 64 + 255) & ~(size_t) 255);
    char* arena = dmal<char>((size_t) vr::RMAX * rs);
    std::vector<float> proj(8704);
    for (int r = 0; r < vr::RMAX; ++r) {
        for (auto& x : proj) x = U(rng);
        CK(cudaMemcpy(arena + r * rs + o_proj, proj.data(), proj.size() * 4, cudaMemcpyHostToDevice));
    }
    int* d_pos = dmal<int>(1);
    const int pos0 = swa ? D : D;   // rows at positions pos0 .. pos0 + R - 1 (their own keys at those positions)
    CK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
    if (swa && D + vr::RMAX > 0) {}  // ring index j % SWA_RING is used for every position
    vr::VP V{};
    V.b.proj = (float*) (arena + o_proj); V.b.part = (float*) (arena + o_part); V.b.actO = (int8_t*) (arena + o_actO);
    V.b.ticket = (int*) (arena + o_tick); V.b.pos = d_pos; V.rs = rs;
    auto setattr = [](auto nr) {
        constexpr int NR = decltype(nr)::value;
        CK(cudaFuncSetAttribute(vr::k_vr_attn_s<NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vr::attn_s_smem(NR)));
        CK(cudaFuncSetAttribute(vr::k_vr_attn_x<NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vr::attn_x_smem(NR)));
    };
    setattr(std::integral_constant<int, 2>{}); setattr(std::integral_constant<int, 4>{}); setattr(std::integral_constant<int, 8>{});
    auto launch = [&](int kind, int R) {
        V.R = R;
        if (kind == 0) { vr::k_vr_attn<<<dim3(HKV, NSPLIT, R), 128>>>(V, a); return; }
        auto go = [&](auto nr) {
            constexpr int NR = decltype(nr)::value;
            if (kind == 1) vr::k_vr_attn_s<NR><<<dim3(HKV, NSPLIT), 128 * R, vr::attn_s_smem(R)>>>(V, a);
            else vr::k_vr_attn_x<NR><<<dim3(HKV, NSPLIT), 128 * R, vr::attn_x_smem(R)>>>(V, a);
        };
        if (R <= 2) go(std::integral_constant<int, 2>{}); else if (R <= 4) go(std::integral_constant<int, 4>{}); else go(std::integral_constant<int, 8>{});
    };
    const size_t cmp = o_tick;   // proj + part + actO
    std::vector<char> ref((size_t) vr::RMAX * rs), got((size_t) vr::RMAX * rs);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const char* nm[3] = {"row", "s", "x"};
    printf("depth %d swa %d: bytes per call %.1f MB (one read of this visit's keys)\n", D, swa, (swa ? NSWA : D) * 512.0 * HKV / 1e6);
    for (int R = 1; R <= 4; ++R) {
        float ms[3] = {};
        for (int kind = 0; kind < 3; ++kind) {
            if (R == 1 && kind > 0) continue;
            CK(cudaMemset(arena + o_part, 0, 4));
            launch(kind, R);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy((kind ? got : ref).data(), arena, (size_t) vr::RMAX * rs, cudaMemcpyDeviceToHost));
            if (kind) {
                int bad = 0;
                for (int r = 0; r < R; ++r)
                    if (memcmp(ref.data() + r * rs, got.data() + r * rs, cmp) != 0) ++bad;
                if (bad) printf("  R=%d %s: %d rows DIFFER from the per-row kernel\n", R, nm[kind], bad);
            }
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) launch(kind, R);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms[kind], e0, e1));
            ms[kind] /= reps;
        }
        printf("  R=%d: row %.3f ms  s %.3f ms  x %.3f ms\n", R, ms[0], ms[1], ms[2]);
    }
    CK(cudaGetLastError());
    return 0;
}
