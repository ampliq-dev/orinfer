// model.cu — GGUF -> one cudaMalloc arena in the engine's layout.
//
// The file is read with O_DIRECT (no page-cache copy) tensor by tensor into a pinned staging buffer,
// copied to a device staging buffer and re-laid-out on the GPU into the arena. Both staging buffers are
// freed after load, so the only resident copy of the weights is the arena. Quantized blocks are only
// moved (planes / row order), never re-quantized.
#include "gguf.h"
#include "model.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <functional>
#include <string>
#include <vector>

namespace ink {

namespace {

// ---------------------------------------------------------------- relayout kernels
// Q8_0 rows -> planes. dst row = row_map(src row). src: nrows x (K/32) blocks of 34 B.
__global__ void k_q8_planes(const uint8_t* __restrict__ src, int nrows, int K, int8_t* codes, half* scales, int dst_row0,
                            int map_mode, int map_arg) {
    const long nb = (long) nrows * (K / 32);
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < nb; i += (long) gridDim.x * blockDim.x) {
        const int r = (int) (i / (K / 32)), b = (int) (i % (K / 32));
        int dr = r;
        if (map_mode == 1) dr = 2 * r + map_arg;  // gain/forget interleave: map_arg 0 = gain, 1 = forget
        dr += dst_row0;
        const uint8_t* s = src + i * 34;
        scales[(long) dr * (K / 32) + b] = *reinterpret_cast<const half*>(s);  // 2-byte aligned (34*i)
        int8_t* c = codes + (long) dr * K + b * 32;
        for (int j = 0; j < 32; ++j) c[j] = (int8_t) s[2 + j];
    }
}

// Q4_K expert bank -> qs/meta planes with gate/up row interleave per expert
__global__ void k_q4k_planes(const uint8_t* __restrict__ src, long nsb_total, int rows_per_exp, uint8_t* qs, uint8_t* meta) {
    constexpr int NSB = 9;  // K = 2304
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < nsb_total; i += (long) gridDim.x * blockDim.x) {
        const long row = i / NSB; const int sb = (int) (i % NSB);
        const long e = row / rows_per_exp; const int r = (int) (row % rows_per_exp);
        const int half_rows = rows_per_exp / 2;
        const int nr = r < half_rows ? (r / 2) * 4 + (r % 2) : ((r - half_rows) / 2) * 4 + 2 + ((r - half_rows) % 2);
        const long dr = e * rows_per_exp + nr;
        const uint8_t* s = src + i * 144;
        uint8_t* m = meta + (dr * NSB + sb) * 16;
        for (int j = 0; j < 16; ++j) m[j] = s[j];
        uint8_t* q = qs + (dr * NSB + sb) * 128;
        for (int j = 0; j < 128; ++j) q[j] = s[16 + j];
    }
}

// Q5_0 -> qs/qh/d planes
__global__ void k_q50_planes(const uint8_t* __restrict__ src, long nb, uint8_t* qs, uint32_t* qh, half* d) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < nb; i += (long) gridDim.x * blockDim.x) {
        const uint8_t* s = src + i * 22;
        d[i] = *reinterpret_cast<const half*>(s);
        qh[i] = (uint32_t) s[2] | ((uint32_t) s[3] << 8) | ((uint32_t) s[4] << 16) | ((uint32_t) s[5] << 24);
        for (int j = 0; j < 16; ++j) qs[i * 16 + j] = s[6 + j];
    }
}

struct Loader {
    const gguf::File& g;
    int fd;
    uint8_t* host = nullptr;   // pinned, 4 KiB aligned
    uint8_t* dev = nullptr;    // device staging
    size_t cap = 0;
    double read_s = 0, gpu_s = 0;
    size_t total = 0;

    Loader(const gguf::File& g_, const char* path, size_t cap_) : g(g_), cap(cap_) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) { perror("open O_DIRECT"); exit(1); }
        CK(cudaMallocHost(&host, cap + 8192));
        CK(cudaMalloc(&dev, cap + 8192));
    }
    ~Loader() { close(fd); CK(cudaFreeHost(host)); CK(cudaFree(dev)); }

    // read tensor bytes [off, off+len) of tensor t into dev staging; returns device pointer to its first byte
    const uint8_t* fetch(const gguf::Tensor& t, uint64_t off = 0, uint64_t len = 0) {
        if (!len) len = t.bytes - off;
        const uint64_t a0 = (t.offset + off) & ~4095ull;
        const uint64_t a1 = (t.offset + off + len + 4095) & ~4095ull;
        if (a1 - a0 > cap + 8192) { fprintf(stderr, "staging too small for %s\n", t.name.c_str()); exit(1); }
        auto t0 = std::chrono::steady_clock::now();
        uint64_t done = 0;
        while (done < a1 - a0) {
            ssize_t r = pread(fd, host + done, a1 - a0 - done, a0 + done);
            if (r < 0) { perror("pread"); exit(1); }
            if (r == 0) break;  // EOF (last tensor): the tail is beyond the file
            done += r;
        }
        auto t1 = std::chrono::steady_clock::now();
        const uint64_t skip = t.offset + off - a0;
        CK(cudaMemcpy(dev, host + skip, len, cudaMemcpyHostToDevice));
        auto t2 = std::chrono::steady_clock::now();
        read_s += std::chrono::duration<double>(t1 - t0).count();
        gpu_s += std::chrono::duration<double>(t2 - t1).count();
        total += len;
        return dev;
    }
};

struct Arena {
    uint8_t* base = nullptr; size_t off = 0, cap = 0;
    template <class T> T* take(size_t bytes) {
        off = (off + 255) & ~size_t(255);
        T* p = reinterpret_cast<T*>(base + off);
        off += bytes;
        if (base && off > cap) { fprintf(stderr, "arena overflow\n"); exit(1); }
        return p;
    }
};

}  // namespace

void load_model(const char* path, Model& m) {
    auto T0 = std::chrono::steady_clock::now();
    gguf::File g(path);
    auto name = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };

    // pass 0 sizes the arena, pass 1 assigns pointers (same sequence of takes)
    Arena A;
    auto plan = [&](Arena& a) {
        for (int il = 0; il < NPHYS; ++il) {
            Layer& L = m.L[il];
            const CatLayout cl = cat_layout(il);
            L.cat = {a.take<int8_t>((size_t) cl.rows * E), nullptr, cl.rows}; L.cat.scales = a.take<half>((size_t) cl.rows * (E / 32) * 2);
            L.o = {a.take<int8_t>((size_t) E * QD), nullptr, E}; L.o.scales = a.take<half>((size_t) E * (QD / 32) * 2);
            const bool loop = il >= CORE0 && il < CORE1;
            if (loop) {
                L.ctrl_down = {a.take<int8_t>((size_t) 256 * 2 * E), nullptr, 256}; L.ctrl_down.scales = a.take<half>((size_t) 256 * (2 * E / 32) * 2);
                L.ctrl_gf = {a.take<int8_t>((size_t) 4 * 2 * E * CTRL_R), nullptr, 4 * 2 * E}; L.ctrl_gf.scales = a.take<half>((size_t) 4 * 2 * E * (CTRL_R / 32) * 2);
                L.msg_query = a.take<float>((size_t) 4 * E * 4);
            } else { L.ctrl_down = {}; L.ctrl_gf = {}; L.msg_query = nullptr; }
            const size_t gurows = (size_t) NEXP * 2 * FF;
            L.gu.qs = a.take<uint8_t>(gurows * E / 2); L.gu.meta = a.take<uint8_t>(gurows * (E / 256) * 16);
            const size_t dnrows = (size_t) NEXP * E;
            L.dn.qs = a.take<uint8_t>(dnrows * FF / 2); L.dn.qh = a.take<uint32_t>(dnrows * (FF / 32) * 4); L.dn.d = a.take<half>(dnrows * (FF / 32) * 2);
            L.q_clip = a.take<float>(QD * 4); L.rel_clip = a.take<float>(H * NREL * 4);
            L.rel_bias = a.take<float>((size_t) (EXT + 1) * NREL * 4);  // + zero row at EXT
            L.k_conv = a.take<float>(KVD * 4 * 4); L.v_conv = a.take<float>(KVD * 4 * 4);
            L.attn_post_conv = a.take<float>(E * 4 * 4); L.ffn_post_conv = a.take<float>(E * 4 * 4);
            if (is_swa(il)) { L.attn_norm = a.take<float>(E * 4); L.q_norm = L.k_norm = L.v_norm = nullptr; }
            else { L.attn_norm = nullptr; L.q_norm = a.take<float>(E * 4); L.k_norm = a.take<float>(E * 4); L.v_norm = a.take<float>(E * 4); }
            L.attn_res_query = il > 0 ? a.take<float>((size_t) (is_swa(il) ? 1 : 3) * E * 4) : nullptr;
            L.ffn_res_query = a.take<float>(E * 4); L.ffn_norm = a.take<float>(E * 4);
            L.router = a.take<float>((size_t) NEXP * E * 4); L.exp_b = a.take<float>(NEXP * 4);
        }
        m.tok_embd = a.take<uint8_t>((size_t) 201024 * (E / 32) * 34);
        m.tok_norm = a.take<float>(E * 4);
        m.head = {a.take<int8_t>((size_t) VOCAB_ROWS * E), nullptr, VOCAB_ROWS}; m.head.scales = a.take<half>((size_t) VOCAB_ROWS * (E / 32) * 2);
        m.out_norm = a.take<float>(E * 4); m.out_res_query = a.take<float>(E * 4);
    };
    plan(A);
    const size_t need = A.off + 256;
    CK(cudaMalloc(&m.arena, need));
    m.arena_bytes = need;
    A.base = (uint8_t*) m.arena; A.off = 0; A.cap = need;
    plan(A);
    printf("arena: %.3f GiB\n", need / 1073741824.0);

    size_t maxb = 0;
    for (auto& kv : g.tensors) maxb = std::max<size_t>(maxb, kv.second.bytes);
    maxb = std::min<size_t>(maxb, (size_t) 512 << 20);  // big tensors are fetched in slices below
    Loader ld(g, path, maxb);

    auto f32 = [&](const std::string& n, float* dst, size_t count) {
        const auto& t = g.get(n);
        if (t.type != gguf::F32 || t.bytes != count * 4) { fprintf(stderr, "bad f32 tensor %s\n", n.c_str()); exit(1); }
        CK(cudaMemcpy(dst, ld.fetch(t), count * 4, cudaMemcpyDeviceToDevice));
    };
    auto q8 = [&](const std::string& n, Q8M dst, int K, int row0, int nrows_expect, int map_mode = 0, int map_arg = 0, int nrows_take = -1) {
        const auto& t = g.get(n);
        if (t.type != gguf::Q8_0 || (int) t.ne[0] != K || (int) t.ne[1] != nrows_expect) { fprintf(stderr, "bad q8 tensor %s\n", n.c_str()); exit(1); }
        const int nr = nrows_take < 0 ? nrows_expect : nrows_take;
        const size_t rowb = (size_t) K / 32 * 34;
        const int slice = (int) std::max<size_t>(1, ld.cap / rowb);
        for (int r = 0; r < nr; r += slice) {
            const int n_ = std::min(slice, nr - r);
            const uint8_t* src = ld.fetch(t, (uint64_t) r * rowb, (uint64_t) n_ * rowb);
            // map_mode 1 maps source row r -> 2r+arg, so slicing must offset by 2r
            k_q8_planes<<<512, 256>>>(src, n_, K, dst.codes, dst.scales, row0 + (map_mode == 1 ? 2 * r : r), map_mode, map_arg);
            CK(cudaGetLastError());
        }
        CK(cudaDeviceSynchronize());
    };

    for (int il = 0; il < NPHYS; ++il) {
        Layer& L = m.L[il];
        const CatLayout cl = cat_layout(il);
        q8(name(il, "attn_q.weight"), L.cat, E, CAT_Q, QD);
        q8(name(il, "attn_gate.weight"), L.cat, E, CAT_G, QD);
        q8(name(il, "attn_rel.weight"), L.cat, E, CAT_R, H * NREL);
        q8(name(il, "attn_sink_proj.weight"), L.cat, E, CAT_S, H);
        q8(name(il, "attn_k.weight"), L.cat, E, cl.k, KVD);
        q8(name(il, "attn_v.weight"), L.cat, E, cl.v, KVD);
        if (!is_swa(il)) {
            q8(name(il, "attn_k_conv_proj.weight"), L.cat, E, cl.kconv, 32);
            q8(name(il, "attn_v_conv_proj.weight"), L.cat, E, cl.vconv, 32);
        }
        q8(name(il, "attn_output.weight"), L.o, QD, 0, E);
        if (il >= CORE0 && il < CORE1) {
            const char* cn[4] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; ++c) {
                q8(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_down.weight").c_str()), L.ctrl_down, 2 * E, c * CTRL_R, CTRL_R);
                q8(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_gain.weight").c_str()), L.ctrl_gf, CTRL_R, c * 2 * E, E, 1, 0);
                q8(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_forget.weight").c_str()), L.ctrl_gf, CTRL_R, c * 2 * E, E, 1, 1);
            }
            f32(name(il, "loop_msg_query.weight"), L.msg_query, 4 * E);
        }
        {   // experts gate_up Q4_K, sliced by whole experts
            const auto& t = g.get(name(il, "ffn_gate_up_exps.weight"));
            if (t.type != gguf::Q4_K || t.ne[0] != E || t.ne[1] != 2 * FF || t.ne[2] != NEXP) { fprintf(stderr, "bad gate_up\n"); exit(1); }
            const size_t eb = (size_t) 2 * FF * (E / 256) * 144;
            const int per = (int) std::max<size_t>(1, ld.cap / eb);
            for (int e = 0; e < NEXP; e += per) {
                const int n_ = std::min(per, NEXP - e);
                const uint8_t* src = ld.fetch(t, (uint64_t) e * eb, (uint64_t) n_ * eb);
                const size_t row0 = (size_t) e * 2 * FF;
                k_q4k_planes<<<512, 256>>>(src, (long) n_ * 2 * FF * 9, 2 * FF, L.gu.qs + row0 * (E / 2), L.gu.meta + row0 * 9 * 16);
                CK(cudaGetLastError());
            }
            CK(cudaDeviceSynchronize());
        }
        {   // experts down Q5_0
            const auto& t = g.get(name(il, "ffn_down_exps.weight"));
            if (t.type != gguf::Q5_0 || t.ne[0] != FF || t.ne[1] != E || t.ne[2] != NEXP) { fprintf(stderr, "bad down\n"); exit(1); }
            const size_t eb = (size_t) E * (FF / 32) * 22;
            const int per = (int) std::max<size_t>(1, ld.cap / eb);
            for (int e = 0; e < NEXP; e += per) {
                const int n_ = std::min(per, NEXP - e);
                const uint8_t* src = ld.fetch(t, (uint64_t) e * eb, (uint64_t) n_ * eb);
                const size_t b0 = (size_t) e * E * (FF / 32);
                k_q50_planes<<<512, 256>>>(src, (long) n_ * E * (FF / 32), L.dn.qs + b0 * 16, L.dn.qh + b0, L.dn.d + b0);
                CK(cudaGetLastError());
            }
            CK(cudaDeviceSynchronize());
        }
        f32(name(il, "attn_q_clip.weight"), L.q_clip, QD);
        f32(name(il, "attn_rel_clip.weight"), L.rel_clip, H * NREL);
        f32(name(il, "attn_rel_bias.weight"), L.rel_bias, EXT * NREL);
        CK(cudaMemset(L.rel_bias + EXT * NREL, 0, NREL * 4));
        f32(name(il, "attn_k_conv.weight"), L.k_conv, KVD * 4);
        f32(name(il, "attn_v_conv.weight"), L.v_conv, KVD * 4);
        f32(name(il, "attn_post_conv.weight"), L.attn_post_conv, E * 4);
        f32(name(il, "ffn_post_conv.weight"), L.ffn_post_conv, E * 4);
        if (is_swa(il)) f32(name(il, "attn_norm.weight"), L.attn_norm, E);
        else {
            f32(name(il, "attn_q_inp_norm.weight"), L.q_norm, E);
            f32(name(il, "attn_k_inp_norm.weight"), L.k_norm, E);
            f32(name(il, "attn_v_inp_norm.weight"), L.v_norm, E);
        }
        if (il > 0) f32(name(il, "attn_res_query.weight"), L.attn_res_query, (is_swa(il) ? 1 : 3) * E);
        f32(name(il, "ffn_res_query.weight"), L.ffn_res_query, E);
        f32(name(il, "ffn_norm.weight"), L.ffn_norm, E);
        f32(name(il, "ffn_gate_inp.weight"), L.router, (size_t) NEXP * E);
        f32(name(il, "exp_probs_b.bias"), L.exp_b, NEXP);
        printf("\rloaded layer %2d", il); fflush(stdout);
    }
    {
        const auto& t = g.get("token_embd.weight");
        const size_t rowb = (size_t) (E / 32) * 34;
        const int slice = (int) (ld.cap / rowb);
        for (int r = 0; r < 201024; r += slice) {
            const int n_ = std::min(slice, 201024 - r);
            CK(cudaMemcpy(m.tok_embd + (size_t) r * rowb, ld.fetch(t, (uint64_t) r * rowb, (uint64_t) n_ * rowb), (size_t) n_ * rowb, cudaMemcpyDeviceToDevice));
        }
    }
    f32("token_embd_norm.weight", m.tok_norm, E);
    q8("output.weight", m.head, E, 0, 201024, 0, 0, VOCAB_ROWS);
    f32("output_norm.weight", m.out_norm, E);
    f32("output_res_query.weight", m.out_res_query, E);
    CK(cudaDeviceSynchronize());
    auto T1 = std::chrono::steady_clock::now();
    printf("\rloaded %.2f GB in %.1f s (read %.1f s, copy %.1f s)\n", ld.total / 1e9, std::chrono::duration<double>(T1 - T0).count(),
           ld.read_s, ld.gpu_s);
}

}  // namespace ink
