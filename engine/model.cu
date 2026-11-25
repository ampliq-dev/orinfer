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
#include <map>
#include <string>
#include <vector>

namespace ink {

namespace {

// ---------------------------------------------------------------- relayout kernels
// Destination row of absolute source row r: mode 0 identity, mode 1 gain/forget interleave (2r + arg),
// mode 2 expert gate/up interleave (rows per expert = arg): [g0 g1 u0 u1 g2 g3 u2 u3 ...]. Plus dst_row0.
__device__ __forceinline__ long map_row(long r, int mode, int arg, long dst_row0) {
    if (mode == 1) return dst_row0 + 2 * r + arg;
    if (mode == 2) {
        const long e = r / arg; const int rr = (int) (r % arg), hr = arg / 2;
        const int nr = rr < hr ? (rr / 2) * 4 + (rr % 2) : ((rr - hr) / 2) * 4 + 2 + ((rr - hr) % 2);
        return dst_row0 + e * arg + nr;
    }
    return dst_row0 + r;
}

struct RelP {
    int fmt, src_type;  // device format, GGUF type of the source
    int K; long nrows, src_row0, dst_row0; int mode, arg;
    uint8_t* p[4];      // destination planes (base of the whole matrix)
    int* bad;           // F32 -> BF16: count of values that are not exactly bf16
};

__device__ __forceinline__ uint16_t rd16(const uint8_t* s) { return (uint16_t) (s[0] | (s[1] << 8)); }

// one thread per GGUF block (BF16 / F32 sources: per 32 values)
__global__ void k_relayout(const uint8_t* __restrict__ src, RelP P) {
    const int K = P.K;
    int bvals, bbytes;
    switch (P.fmt) {
        case F_Q8_0: bvals = 32; bbytes = 34; break;
        case F_Q4_K: bvals = 256; bbytes = 144; break;
        case F_Q5_0: bvals = 32; bbytes = 22; break;
        case F_NVFP4: bvals = 64; bbytes = 36; break;
        case F_Q5_K: bvals = 256; bbytes = 176; break;
        case F_Q6_K: bvals = 256; bbytes = 210; break;
        case F_IQ4_XS: bvals = 256; bbytes = 136; break;
        case F_IQ4_NL: bvals = 32; bbytes = 18; break;
        default: bvals = 32; bbytes = P.src_type == gguf::F32 ? 128 : 64; break;  // BF16 from BF16 / F32
    }
    const int nb = K / bvals;
    const long tot = P.nrows * nb;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < tot; i += (long) gridDim.x * blockDim.x) {
        const long r = i / nb; const int b = (int) (i % nb);
        const long dr = map_row(P.src_row0 + r, P.mode, P.arg, P.dst_row0);
        const uint8_t* s = src + i * bbytes;
        switch (P.fmt) {
            case F_Q8_0: {
                reinterpret_cast<uint16_t*>(P.p[1])[dr * (K / 32) + b] = rd16(s);
                int8_t* c = reinterpret_cast<int8_t*>(P.p[0]) + dr * K + b * 32;
                for (int j = 0; j < 32; ++j) c[j] = (int8_t) s[2 + j];
            } break;
            case F_Q4_K: {
                uint8_t* m = P.p[1] + (dr * nb + b) * 16;
                for (int j = 0; j < 16; ++j) m[j] = s[j];
                uint8_t* q = P.p[0] + (dr * nb + b) * 128;
                for (int j = 0; j < 128; ++j) q[j] = s[16 + j];
            } break;
            case F_Q5_0: {
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[2])[o] = rd16(s);
                reinterpret_cast<uint32_t*>(P.p[1])[o] = (uint32_t) s[2] | ((uint32_t) s[3] << 8) | ((uint32_t) s[4] << 16) | ((uint32_t) s[5] << 24);
                for (int j = 0; j < 16; ++j) P.p[0][o * 16 + j] = s[6 + j];
            } break;
            case F_NVFP4: {  // 4 scale bytes, then 4 sub-blocks of 16 values: byte j of sub-block = (elem j, elem j+8)
                for (int j = 0; j < 4; ++j) P.p[1][dr * (K / 16) + b * 4 + j] = s[j];
                const uint8_t* q = s + 4;
                for (int c = 0; c < 2; ++c) {  // chunk = sub-blocks 2c (values 0..15) and 2c+1 (values 16..31)
                    // code of chunk value v (ggml: byte j of a sub-block = elements j and j+8)
                    auto code = [&](int v) { const int sb = 2 * c + (v >> 4), e = v & 15; return (q[sb * 8 + (e & 7)] >> (e >= 8 ? 4 : 0)) & 0xF; };
                    uint8_t* d = P.p[0] + dr * (K / 2) + (2 * b + c) * 16;
                    for (int i = 0; i < 4; ++i) {  // word i: values 4i..4i+3 (low half-word), 16+4i..16+4i+3 (high)
                        d[4 * i + 0] = (uint8_t) (code(4 * i) | (code(4 * i + 1) << 4));
                        d[4 * i + 1] = (uint8_t) (code(4 * i + 2) | (code(4 * i + 3) << 4));
                        d[4 * i + 2] = (uint8_t) (code(16 + 4 * i) | (code(16 + 4 * i + 1) << 4));
                        d[4 * i + 3] = (uint8_t) (code(16 + 4 * i + 2) | (code(16 + 4 * i + 3) << 4));
                    }
                }
            } break;
            case F_Q5_K: {  // d dmin scales[12] | qh[32] | qs[128]
                uint8_t* m = P.p[2] + (dr * nb + b) * 16;
                for (int j = 0; j < 16; ++j) m[j] = s[j];
                const uint8_t *qh = s + 16, *ql = s + 48;
                for (int j = 0; j < 8; ++j) {  // sub-block j = chunk
                    const long ch = dr * (K / 32) + b * 8 + j;
                    uint32_t h = 0;
                    uint8_t* d = P.p[0] + ch * 16;
                    for (int l = 0; l < 32; ++l) h |= (uint32_t) ((qh[l] >> j) & 1) << l;
                    for (int l = 0; l < 16; ++l) {
                        const int n0 = (ql[32 * (j / 2) + l] >> (4 * (j & 1))) & 0xF, n1 = (ql[32 * (j / 2) + l + 16] >> (4 * (j & 1))) & 0xF;
                        d[l] = (uint8_t) (n0 | (n1 << 4));
                    }
                    reinterpret_cast<uint32_t*>(P.p[1])[ch] = h;
                }
            } break;
            case F_Q6_K: {  // ql[128] | qh[64] | sc[16] | d
                const uint8_t *ql = s, *qh = s + 128, *sc = s + 192;
                for (int q = 0; q < 8; ++q) {
                    const int n = q >> 2, g = q & 3;
                    const long ch = dr * (K / 32) + b * 8 + q;
                    uint8_t* d = P.p[0] + ch * 16;
                    uint32_t h[2] = {0, 0};
                    for (int l = 0; l < 32; ++l) {
                        const int q4 = (ql[64 * n + 32 * (g & 1) + l] >> (4 * (g >> 1))) & 0xF;
                        const int h2 = (qh[32 * n + l] >> (2 * g)) & 3;
                        const int v = l & 15;
                        if (l < 16) d[l] = (uint8_t) q4; else d[l - 16] |= (uint8_t) (q4 << 4);
                        h[l >> 4] |= (uint32_t) h2 << (8 * (v & 3) + 2 * (v >> 2));
                    }
                    reinterpret_cast<uint32_t*>(P.p[1])[ch * 2] = h[0];
                    reinterpret_cast<uint32_t*>(P.p[1])[ch * 2 + 1] = h[1];
                }
                for (int j = 0; j < 16; ++j) P.p[2][dr * (K / 16) + b * 16 + j] = sc[j];
                reinterpret_cast<uint16_t*>(P.p[3])[dr * nb + b] = rd16(s + 208);
            } break;
            case F_IQ4_XS: {
                for (int j = 0; j < 8; ++j) P.p[1][(dr * nb + b) * 8 + j] = s[j];
                for (int j = 0; j < 128; ++j) P.p[0][(dr * nb + b) * 128 + j] = s[8 + j];
            } break;
            case F_IQ4_NL: {
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[1])[o] = rd16(s);
                for (int j = 0; j < 16; ++j) P.p[0][o * 16 + j] = s[2 + j];
            } break;
            default: {  // BF16
                uint16_t* d = reinterpret_cast<uint16_t*>(P.p[0]) + dr * K + b * 32;
                if (P.src_type == gguf::F32) {
                    int nbad = 0;
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t u = (uint32_t) s[4 * j] | ((uint32_t) s[4 * j + 1] << 8) | ((uint32_t) s[4 * j + 2] << 16) | ((uint32_t) s[4 * j + 3] << 24);
                        nbad += (u & 0xFFFF) != 0;
                        d[j] = (uint16_t) (u >> 16);
                    }
                    if (nbad) atomicAdd(P.bad, nbad);
                } else
                    for (int j = 0; j < 32; ++j) d[j] = rd16(s + 2 * j);
            } break;
        }
    }
}

inline int fmt_of_type(uint32_t t, bool allow_f32) {
    switch (t) {
        case gguf::Q8_0: return F_Q8_0;
        case gguf::Q4_K: return F_Q4_K;
        case gguf::Q5_0: return F_Q5_0;
        case gguf::NVFP4: return F_NVFP4;
        case gguf::Q5_K: return F_Q5_K;
        case gguf::Q6_K: return F_Q6_K;
        case gguf::IQ4_XS: return F_IQ4_XS;
        case gguf::IQ4_NL: return F_IQ4_NL;
        case gguf::BF16: return F_BF16;
        case gguf::F32: if (allow_f32) return F_BF16; break;
    }
    fprintf(stderr, "unsupported GGUF type %u\n", t);
    exit(1);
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

const char* fmt_name(int f) {
    static const char* n[] = {"Q8_0", "Q4_K", "Q5_0", "NVFP4", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "BF16"};
    return f >= 0 && f <= F_BF16 ? n[f] : "none";
}

namespace {
struct CatT { const char* name; int row0, rows, act; };
std::vector<CatT> cat_tensors(int il) {
    const CatLayout cl = cat_layout(il);
    std::vector<CatT> v = {{"attn_q.weight", CAT_Q, QD, 0}, {"attn_gate.weight", CAT_G, QD, 0}, {"attn_rel.weight", CAT_R, H * NREL, 0},
                           {"attn_sink_proj.weight", CAT_S, H, 0}, {"attn_k.weight", cl.k, KVD, 1}};
    if (!is_swa(il)) v.push_back({"attn_k_conv_proj.weight", cl.kconv, 32, 1});
    v.push_back({"attn_v.weight", cl.v, KVD, 2});
    if (!is_swa(il)) v.push_back({"attn_v_conv_proj.weight", cl.vconv, 32, 2});
    return v;
}
}  // namespace

void load_model(const char* path, Model& m) {
    auto T0 = std::chrono::steady_clock::now();
    gguf::File g(path);
    auto name = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    auto fmt = [&](const std::string& n, bool allow_f32 = false) { return fmt_of_type(g.get(n).type, allow_f32); };
    // non-Q8_0 cat tensors get their own planes (index into this per layer, same order in both plan passes)
    WQ catx[NPHYS][MAX_SEG];

    // pass 0 sizes the arena, pass 1 assigns pointers (same sequence of takes)
    Arena A;
    auto take_wq = [&](Arena& a, int f, size_t R, size_t K) {
        WQ w; w.fmt = f; w.rows = (int) R;
        size_t b[4]; plane_bytes(f, R, K, b);
        for (int i = 0; i < 4; ++i) w.p[i] = b[i] ? a.take<uint8_t>(b[i]) : nullptr;
        return w;
    };
    auto plan = [&](Arena& a) {
        for (int il = 0; il < NPHYS; ++il) {
            Layer& L = m.L[il];
            const CatLayout cl = cat_layout(il);
            L.cat = {a.take<int8_t>((size_t) cl.rows * E), nullptr, cl.rows}; L.cat.scales = a.take<half>((size_t) cl.rows * (E / 32) * 2);
            const auto ct = cat_tensors(il);
            for (size_t i = 0; i < ct.size(); ++i) {
                const int f = fmt(name(il, ct[i].name));
                catx[il][i] = f == F_Q8_0 ? WQ{} : take_wq(a, f, ct[i].rows, E);
            }
            L.o = {a.take<int8_t>((size_t) E * QD), nullptr, E}; L.o.scales = a.take<half>((size_t) E * (QD / 32) * 2);
            const bool loop = il >= CORE0 && il < CORE1;
            if (loop) {
                L.ctrl_down = take_wq(a, fmt(name(il, "loop_q_ctrl_down.weight"), true), 256, 2 * E);
                L.ctrl_gf = take_wq(a, fmt(name(il, "loop_q_ctrl_gain.weight"), true), 4 * 2 * E, CTRL_R);
                L.msg_query = a.take<float>((size_t) 4 * E * 4);
            } else { L.ctrl_down = {}; L.ctrl_gf = {}; L.msg_query = nullptr; }
            L.gu = take_wq(a, fmt(name(il, "ffn_gate_up_exps.weight")), (size_t) NEXP * 2 * FF, E);
            L.gu.es = g.has(name(il, "ffn_gate_up_exps.scale")) ? a.take<float>(NEXP * 4) : nullptr;
            L.dn = take_wq(a, fmt(name(il, "ffn_down_exps.weight")), (size_t) NEXP * E, FF);
            L.dn.es = g.has(name(il, "ffn_down_exps.scale")) ? a.take<float>(NEXP * 4) : nullptr;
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
        m.head = take_wq(a, fmt("output.weight"), VOCAB_ROWS, E);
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
    int* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 4)); CK(cudaMemset(d_bad, 0, 4));

    auto f32 = [&](const std::string& n, float* dst, size_t count) {
        const auto& t = g.get(n);
        if (t.type != gguf::F32 || t.bytes != count * 4) { fprintf(stderr, "bad f32 tensor %s\n", n.c_str()); exit(1); }
        CK(cudaMemcpy(dst, ld.fetch(t), count * 4, cudaMemcpyDeviceToDevice));
    };
    // tensor n ([K] x nrows_expect rows, 2-D or 3-D flattened) -> planes of dst (format must match the tensor)
    auto mat = [&](const std::string& n, const WQ& dst, int K, long nrows_expect, long dst_row0, int map_mode = 0, int map_arg = 0,
                   long nrows_take = -1) {
        const auto& t = g.get(n);
        long nr_file = 1;
        for (size_t d = 1; d < t.ne.size(); ++d) nr_file *= (long) t.ne[d];
        const int f = fmt_of_type(t.type, true);
        if ((int) t.ne[0] != K || nr_file != nrows_expect || f != dst.fmt) {
            fprintf(stderr, "bad tensor %s (type %u, K %ld, rows %ld; expected fmt %s K %d rows %ld)\n", n.c_str(), t.type, (long) t.ne[0], nr_file,
                    fmt_name(dst.fmt), K, nrows_expect);
            exit(1);
        }
        const long nr = nrows_take < 0 ? nrows_expect : nrows_take;
        const size_t rowb = gguf::type_bytes(t.type, K);
        const long slice = (long) std::max<size_t>(1, ld.cap / rowb);
        RelP P{};
        P.fmt = f; P.src_type = (int) t.type; P.K = K; P.dst_row0 = dst_row0; P.mode = map_mode; P.arg = map_arg; P.bad = d_bad;
        for (int i = 0; i < 4; ++i) P.p[i] = (uint8_t*) dst.p[i];
        for (long r = 0; r < nr; r += slice) {
            const long n_ = std::min(slice, nr - r);
            const uint8_t* src = ld.fetch(t, (uint64_t) r * rowb, (uint64_t) n_ * rowb);
            P.nrows = n_; P.src_row0 = r;
            k_relayout<<<1024, 256>>>(src, P);
            CK(cudaGetLastError());
        }
        CK(cudaDeviceSynchronize());
        int bad = 0; CK(cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost));
        if (bad) { fprintf(stderr, "%s: %d F32 values are not exactly bf16; refusing to round\n", n.c_str(), bad); exit(1); }
    };
    auto q8wq = [](const Q8M& q, int K, long row0) {
        WQ w; w.fmt = F_Q8_0; w.p[0] = q.codes + row0 * K; w.p[1] = q.scales + row0 * (K / 32); w.rows = q.rows; return w;
    };

    std::map<std::string, int> fmt_count;
    for (int il = 0; il < NPHYS; ++il) {
        Layer& L = m.L[il];
        const auto ct = cat_tensors(il);
        L.nseg = 0;
        for (size_t i = 0; i < ct.size(); ++i) {
            const CatT& c = ct[i];
            const std::string n = name(il, c.name);
            if (catx[il][i].fmt == F_NONE) {  // Q8_0: into the cat planes at its row offset
                mat(n, q8wq(L.cat, E, 0), E, c.rows, c.row0);
                CatSeg& last = L.seg[L.nseg > 0 ? L.nseg - 1 : 0];
                if (L.nseg > 0 && last.w.fmt == F_Q8_0 && last.act == c.act && last.row0 + last.rows == c.row0) last.rows += c.rows;
                else { L.seg[L.nseg] = {c.row0, c.rows, c.act, q8wq(L.cat, E, c.row0)}; ++L.nseg; }
            } else {
                mat(n, catx[il][i], E, c.rows, 0);
                L.seg[L.nseg++] = {c.row0, c.rows, c.act, catx[il][i]};
            }
            ++fmt_count[std::string("attn ") + fmt_name(L.seg[L.nseg - 1].w.fmt)];
        }
        for (int i = 0; i < L.nseg; ++i) L.seg[i].w.rows = L.seg[i].rows;
        mat(name(il, "attn_output.weight"), q8wq(L.o, QD, 0), QD, E, 0);
        if (il >= CORE0 && il < CORE1) {
            const char* cn[4] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; ++c) {
                mat(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_down.weight").c_str()), L.ctrl_down, 2 * E, CTRL_R, c * CTRL_R);
                mat(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_gain.weight").c_str()), L.ctrl_gf, CTRL_R, E, (long) c * 2 * E, 1, 0);
                mat(name(il, ("loop_" + std::string(cn[c]) + "_ctrl_forget.weight").c_str()), L.ctrl_gf, CTRL_R, E, (long) c * 2 * E, 1, 1);
            }
            f32(name(il, "loop_msg_query.weight"), L.msg_query, 4 * E);
            ++fmt_count[std::string("ctrl ") + fmt_name(L.ctrl_down.fmt)];
        }
        mat(name(il, "ffn_gate_up_exps.weight"), L.gu, E, (long) NEXP * 2 * FF, 0, 2, 2 * FF);
        mat(name(il, "ffn_down_exps.weight"), L.dn, FF, (long) NEXP * E, 0);
        if (L.gu.es) f32(name(il, "ffn_gate_up_exps.scale"), (float*) L.gu.es, NEXP);
        if (L.dn.es) f32(name(il, "ffn_down_exps.scale"), (float*) L.dn.es, NEXP);
        ++fmt_count[std::string("experts gate_up ") + fmt_name(L.gu.fmt) + (L.gu.es ? "+scale" : "")];
        ++fmt_count[std::string("experts down ") + fmt_name(L.dn.fmt) + (L.dn.es ? "+scale" : "")];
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
        if (t.type != gguf::Q8_0) { fprintf(stderr, "token_embd must be Q8_0\n"); exit(1); }
        const size_t rowb = (size_t) (E / 32) * 34;
        const int slice = (int) (ld.cap / rowb);
        for (int r = 0; r < 201024; r += slice) {
            const int n_ = std::min(slice, 201024 - r);
            CK(cudaMemcpy(m.tok_embd + (size_t) r * rowb, ld.fetch(t, (uint64_t) r * rowb, (uint64_t) n_ * rowb), (size_t) n_ * rowb, cudaMemcpyDeviceToDevice));
        }
    }
    f32("token_embd_norm.weight", m.tok_norm, E);
    mat("output.weight", m.head, E, 201024, 0, 0, 0, VOCAB_ROWS);
    ++fmt_count[std::string("head ") + fmt_name(m.head.fmt)];
    f32("output_norm.weight", m.out_norm, E);
    f32("output_res_query.weight", m.out_res_query, E);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(d_bad));
    auto T1 = std::chrono::steady_clock::now();
    printf("\rloaded %.2f GB in %.1f s (read %.1f s, copy %.1f s)\n", ld.total / 1e9, std::chrono::duration<double>(T1 - T0).count(),
           ld.read_s, ld.gpu_s);
    printf("formats:");
    for (auto& kv : fmt_count) printf(" [%s x%d]", kv.first.c_str(), kv.second);
    printf("\n");
}

}  // namespace ink
