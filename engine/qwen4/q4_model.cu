// q4_model.cu — Qwen4-35B-A3B GGUF (split 1: the model; the PLE table of split 2 is read by q4_ple.h) -> one
// cudaMalloc arena in the decode layout. Copied from the Ornith module (relayout kernel, staging reader, arena planner,
// dequantization hash) with the Q5_K / IQ4_NL relayout of the Inkling loader and the Qwen4 tensor map.
//
// Tensors are read with O_DIRECT into a pinned staging buffer, copied to a device staging buffer and re-laid-out
// on the GPU. Quantized blocks are only moved into planes (mv.cuh layouts), never re-quantized; F32 matrices whose
// values are all exactly bf16 (the routers) are stored as BF16 (every value is checked; a non-exact value stops the
// load). Projections that share an input and a format are placed in one allocation (concatenated rows).
#include "base/gguf.h"
#include "q4_model.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <map>
#include <set>

namespace qw {

using namespace ink;  // F_* formats, plane_bytes, wq_rows

namespace {

// ---------------------------------------------------------------- relayout (copied from engine/model.cu,
// k_relayout, reduced to the identity row map and the formats of this file: Q4_K, Q5_0, Q6_K, BF16 <- F32)
struct RelP {
    int fmt, src_type;
    int K; long nrows;
    uint8_t* p[4];      // destination planes, already offset to the tensor's first row
    int* bad;           // F32 -> BF16: count of values that are not exactly bf16
};
__device__ __forceinline__ uint16_t rd16(const uint8_t* s) { return (uint16_t) (s[0] | (s[1] << 8)); }

__global__ void k_relayout(const uint8_t* __restrict__ src, RelP P) {
    const int K = P.K;
    int bvals, bbytes;
    switch (P.fmt) {
        case F_Q4_K: bvals = 256; bbytes = 144; break;
        case F_Q5_0: bvals = 32; bbytes = 22; break;
        case F_Q6_K: bvals = 256; bbytes = 210; break;
        case F_Q8_0: bvals = 32; bbytes = 34; break;
        case F_Q5_K: bvals = 256; bbytes = 176; break;
        case F_IQ4_NL: bvals = 32; bbytes = 18; break;
        default: bvals = 32; bbytes = 128; break;  // BF16 from F32
    }
    // BF16 <- F32 is row-major in both: done over the flat values (K = 16 rows of GatedNorm gate_down are
    // shorter than one 32-value group)
    const bool flat = P.fmt == F_BF16;
    const int nb = flat ? 1 : K / bvals;
    const long tot = flat ? P.nrows * K / 32 : P.nrows * nb;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < tot; i += (long) gridDim.x * blockDim.x) {
        const long dr = i / nb; const int b = (int) (i % nb);
        const uint8_t* s = src + i * bbytes;
        switch (P.fmt) {
            case F_Q4_K: {
                uint8_t* m = P.p[1] + (dr * nb + b) * 16;
                for (int j = 0; j < 16; ++j) m[j] = s[j];
                uint8_t* q = P.p[0] + (dr * nb + b) * 128;
                for (int j = 0; j < 128; ++j) q[j] = s[16 + j];
            } break;
            case F_Q8_0: {  // half d | int8 qs[32] -> codes [row][K], scales half [row][K/32]
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[1])[o] = rd16(s);
                for (int j = 0; j < 32; ++j) P.p[0][o * 32 + j] = s[2 + j];
            } break;
            case F_Q5_0: {
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[2])[o] = rd16(s);
                reinterpret_cast<uint32_t*>(P.p[1])[o] = (uint32_t) s[2] | ((uint32_t) s[3] << 8) | ((uint32_t) s[4] << 16) | ((uint32_t) s[5] << 24);
                for (int j = 0; j < 16; ++j) P.p[0][o * 16 + j] = s[6 + j];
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
            case F_Q5_K: {  // d dmin scales[12] | qh[32] | qs[128] (Inkling loader)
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
            case F_IQ4_NL: {
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[1])[o] = rd16(s);
                for (int j = 0; j < 16; ++j) P.p[0][o * 16 + j] = s[2 + j];
            } break;
            default: {  // BF16 from F32, exactness counted
                uint16_t* d = reinterpret_cast<uint16_t*>(P.p[0]) + i * 32;
                int nbad = 0;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t u = (uint32_t) s[4 * j] | ((uint32_t) s[4 * j + 1] << 8) | ((uint32_t) s[4 * j + 2] << 16) | ((uint32_t) s[4 * j + 3] << 24);
                    nbad += (u & 0xFFFF) != 0;
                    d[j] = (uint16_t) (u >> 16);
                }
                if (nbad) atomicAdd(P.bad, nbad);
            } break;
        }
    }
}

// identity copy of n bytes (BF16 matrices, E4M3 codes, F32 scale rows); e4m3: count NaN codes (0x7F / 0xFF)
__global__ void k_ident(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, long n, int e4m3, int* bad) {
    int nbad = 0;
    const long n16 = n / 16;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n16; i += (long) gridDim.x * blockDim.x) {
        const uint4 v = reinterpret_cast<const uint4*>(src)[i];
        reinterpret_cast<uint4*>(dst)[i] = v;
        if (e4m3) {
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) nbad += ((w[k] >> (8 * j)) & 0x7F) == 0x7F;
        }
    }
    for (long i = n16 * 16 + blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) {
        dst[i] = src[i];
        if (e4m3) nbad += (src[i] & 0x7F) == 0x7F;
    }
    if (nbad) atomicAdd(bad, nbad);
}
// F16 vector -> F32 (exact)
__global__ void k_f16_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        dst[i] = __half2float(__ushort_as_half(src[i]));
}
// BF16 vector -> F32 (exact)
__global__ void k_bf16_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}

// ---------------------------------------------------------------- staging reader (copied from engine/model.cu)
struct Loader {
    const gguf::File& g;
    int fd;
    uint8_t* host = nullptr;
    uint8_t* dev = nullptr;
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
            if (r == 0) break;
            done += r;
        }
        auto t1 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(dev, host + (t.offset + off - a0), len, cudaMemcpyHostToDevice));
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

long rows_of(const gguf::Tensor& t) { long r = 1; for (size_t d = 1; d < t.ne.size(); ++d) r *= (long) t.ne[d]; return r; }

// builds the layout; run twice (sizing with base = nullptr, then for real), same sequence of takes
struct Planner {
    const gguf::File& g; Arena& A; std::vector<TensorRec>& recs;
    const gguf::File* gm = nullptr;   // optional MTP source: blk.40.* tensors come from here instead of g
    WQ take_wq(int f, size_t R, size_t K) {
        WQ w; w.fmt = f; w.rows = (int) R;
        size_t b[4]; plane_bytes(f, R, K, b);
        for (int i = 0; i < 4; ++i) w.p[i] = b[i] ? A.take<uint8_t>(b[i]) : nullptr;
        return w;
    }
    const gguf::Tensor& T(const std::string& n) {
        if (gm && n.rfind("blk.40.", 0) == 0) return gm->get(n);
        return g.get(n);
    }
    // F8_E4M3 weight `<base>.weight` -> its per-row scale `<base>.weight_scale_blk` (F32, ne0 = 1, one per row),
    // loaded as an F32 vector into the scale plane of the weight's rows
    static std::string scale_name(const std::string& n) {
        const size_t k = n.rfind(".weight");
        if (k == std::string::npos || k + 7 != n.size()) { fprintf(stderr, "%s: FP8 tensor without a .weight suffix\n", n.c_str()); exit(1); }
        return n.substr(0, k) + ".weight_scale_blk";
    }
    void scale_rec(const std::string& n, long rows, const float* dst) {
        const std::string sn = scale_name(n);
        if (!g.tensors.count(sn)) { fprintf(stderr, "%s: no scale tensor %s\n", n.c_str(), sn.c_str()); exit(1); }
        const auto& t = T(sn);
        if (t.type != gguf::F32 || t.ne[0] != 1 || rows_of(t) != rows) {
            fprintf(stderr, "%s: type %u ne0 %ld rows %ld; expected F32, ne0 1 (one scale per row), %ld rows\n", sn.c_str(), t.type,
                    (long) t.ne[0], rows_of(t), rows);
            exit(1);
        }
        TensorRec r; r.name = sn; r.type = (int) t.type; r.K = 1; r.rows = rows; r.store = 1; r.f32 = dst; r.file_bytes = t.bytes;
        recs.push_back(r);
    }
    void rec(const std::string& n, int store, const WQ& w, const float* f, const uint16_t* bf) {
        const auto& t = T(n);
        TensorRec r; r.name = n; r.type = (int) t.type; r.K = (int) t.ne[0]; r.rows = rows_of(t); r.store = store;
        r.w = w; r.f32 = f; r.bf = bf; r.file_bytes = t.bytes;
        recs.push_back(r);
    }
    // a run of tensors with one format and one K in one allocation; returns each tensor's view
    std::vector<WQ> group(const std::vector<std::string>& names, int K_expect, const std::vector<long>& rows_expect) {
        const int f = fmt_of_type((int) T(names[0]).type);
        long tot = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const auto& t = T(names[i]);
            if (fmt_of_type((int) t.type) != f || (int) t.ne[0] != K_expect || rows_of(t) != rows_expect[i]) {
                fprintf(stderr, "tensor %s: type %u K %ld rows %ld, expected fmt %s K %d rows %ld\n", names[i].c_str(), t.type, (long) t.ne[0],
                        rows_of(t), fmt_name(f), K_expect, rows_expect[i]);
                exit(1);
            }
            tot += rows_expect[i];
        }
        WQ all = take_wq(f, tot, K_expect);
        std::vector<WQ> out;
        long r0 = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            WQ v = wq_rows(all, K_expect, r0); v.rows = (int) rows_expect[i];
            rec(names[i], f == F_BF16 && T(names[i]).type == gguf::F32 ? 2 : 0, v, nullptr, (const uint16_t*) v.p[0]);
            if (f == F_F8) scale_rec(names[i], rows_expect[i], (const float*) v.p[1]);
            out.push_back(v);
            r0 += rows_expect[i];
        }
        return out;
    }
    WQ mat(const std::string& n, int K, long rows) { return group({n}, K, {rows})[0]; }
    // concatenated projection: consecutive tensors of one format share an allocation and a segment
    int cat(const std::vector<std::string>& names, const std::vector<long>& rows, Seg* seg) {
        int ns = 0; long row0 = 0;
        for (size_t i = 0; i < names.size();) {
            size_t j = i + 1;
            const int f = fmt_of_type((int) T(names[i]).type);
            while (j < names.size() && fmt_of_type((int) T(names[j]).type) == f) ++j;
            std::vector<std::string> nn(names.begin() + i, names.begin() + j);
            std::vector<long> rr(rows.begin() + i, rows.begin() + j);
            auto v = group(nn, E, rr);
            WQ s = v[0]; long r = 0; for (long x : rr) r += x; s.rows = (int) r;
            if (ns >= MAX_SEG) { fprintf(stderr, "too many segments\n"); exit(1); }
            seg[ns++] = {(int) row0, s};
            row0 += r; i = j;
        }
        return ns;
    }
    // F32 vector (store 1), or a BF16 / F16 one widened to F32 (store 4 / 5)
    const float* vec(const std::string& n, long count) {
        const auto& t = T(n);
        long cnt = 1; for (auto d : t.ne) cnt *= (long) d;
        if ((t.type != gguf::F32 && t.type != gguf::BF16 && t.type != gguf::F16) || cnt != count) { fprintf(stderr, "bad f32/bf16/f16 vector %s\n", n.c_str()); exit(1); }
        float* p = A.take<float>(count * 4);
        rec(n, t.type == gguf::F32 ? 1 : t.type == gguf::BF16 ? 4 : 5, WQ{}, p, nullptr);
        return p;
    }
    const uint16_t* bf(const std::string& n, int K, long rows) {
        const auto& t = T(n);
        if (t.type != gguf::F32 && t.type != gguf::BF16) { fprintf(stderr, "%s: expected F32 or BF16\n", n.c_str()); exit(1); }
        return (const uint16_t*) group({n}, K, {rows})[0].p[0];
    }
};

}  // namespace

const char* fmt_name(int f) {
    static const char* n[] = {"Q8_0", "Q4_K", "Q5_0", "NVFP4", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "BF16", "F8_E4M3"};
    return f >= 0 && f <= F_F8 ? n[f] : "none";
}
int fmt_of_type(int t) {
    switch (t) {
        case gguf::Q4_K: return F_Q4_K;
        case gguf::Q5_0: return F_Q5_0;
        case gguf::Q6_K: return F_Q6_K;
        case gguf::Q8_0: return F_Q8_0;
        case gguf::Q5_K: return F_Q5_K;
        case gguf::IQ4_NL: return F_IQ4_NL;
        case gguf::BF16: return F_BF16;
        case gguf::F8_E4M3: return F_F8;
        case gguf::F32: return F_BF16;   // matrices only (vectors go through vec()); exactness checked at load
    }
    fprintf(stderr, "unsupported GGUF type %d\n", t);
    exit(1);
}

static void plan_model(Planner& P, Model& m, uint64_t mask, bool globals) {
    auto nm = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    auto hc = [&](int il, const char* pre, bool inject) {
        HcW h;
        const std::string b = il < 0 ? std::string(pre) : nm(il, pre);
        h.norm = P.vec(b + "_norm.weight", HCD);
        h.di = inject ? P.mat(b + "_down_inject.weight", HCD, HC_DI) : P.mat(b + "_down.weight", HCD, HC_LR);
        h.up = P.mat(b + "_up.weight", HC_LR, HCD);
        return h;
    };
    for (int il = 0; il <= NL; ++il) {
        if (!((mask >> il) & 1)) continue;
        Layer& L = m.L[il];
        L.attn = is_attn(il);
        L.hca = hc(il, "hc_attn", true);
        L.hcf = hc(il, "hc_ffn", true);
        if (!L.attn) {
            L.nproj = P.cat({nm(il, "attn_qkv_gate.weight"), nm(il, "ssm_beta_alpha.weight")}, {GDN_QKV + GDN_VD, 2 * GDN_NV}, L.proj);
            L.proj_rows = GDN_PROJ;
            L.gdn.conv = P.vec(nm(il, "ssm_conv1d.weight"), GDN_QKV * 4);
            L.gdn.dt_bias = P.vec(nm(il, "ssm_dt.bias"), GDN_NV);
            L.gdn.a = P.vec(nm(il, "ssm_a"), GDN_NV);
            L.gdn.norm = P.vec(nm(il, "ssm_norm.weight"), GDN_D);
            L.out = P.mat(nm(il, "ssm_out.weight"), GDN_VD, E);
        } else {
            L.nproj = P.cat({nm(il, "attn_q.weight"), nm(il, "attn_k.weight"), nm(il, "attn_v.weight")},
                            {ATT_H * 2 * ATT_D, ATT_KV * ATT_D, ATT_KV * ATT_D}, L.proj);
            L.proj_rows = ATT_PROJ;
            L.att.q_norm = P.vec(nm(il, "attn_q_norm.weight"), ATT_D);
            L.att.k_norm = P.vec(nm(il, "attn_k_norm.weight"), ATT_D);
            L.att.inv_freq = m.inv_freq;
            L.att.iq_norm = P.vec(nm(il, "indexer.q_norm.weight"), IDX_D);
            L.att.ik_norm = P.vec(nm(il, "indexer.k_norm.weight"), IDX_D);
            {
                auto v = P.group({nm(il, "indexer.q_proj.weight"), nm(il, "indexer.k_proj.weight")}, E, {IDX_H * IDX_D, IDX_D});
                L.idx = v[0]; L.idx.rows = IDX_PROJ;
            }
            L.out = P.mat(nm(il, "attn_output.weight"), ATT_OD, E);
        }
        if (il == PLE_LAYER && globals) {
            auto v = P.group({nm(il, "ple_key.weight"), nm(il, "ple_value.weight")}, PLE_IN, {HCD, E});
            m.ple.kv = v[0]; m.ple.kv.rows = HCD + E;
            m.ple.norm_key = P.vec(nm(il, "ple_norm_key.weight"), HCD);
            m.ple.norm_query = P.vec(nm(il, "ple_norm_query.weight"), HCD);
            m.ple.norm_conv = P.vec(nm(il, "ple_norm_conv.weight"), HCD);
            m.ple.conv = P.vec(nm(il, "ple_conv1d.weight"), HCD * PLE_K);
        }
        L.router = P.bf(nm(il, "ffn_gate_inp.weight"), E, NEXP);
        L.sh_gate_inp = P.vec(nm(il, "ffn_gate_inp_shexp.weight"), E);
        L.gate = P.mat(nm(il, "ffn_gate_exps.weight"), E, (long) NEXP * FF);
        L.up = P.mat(nm(il, "ffn_up_exps.weight"), E, (long) NEXP * FF);
        L.down = P.mat(nm(il, "ffn_down_exps.weight"), FF, (long) NEXP * E);
        L.sh_gate = P.mat(nm(il, "ffn_gate_shexp.weight"), E, FF);
        L.sh_up = P.mat(nm(il, "ffn_up_shexp.weight"), E, FF);
        L.sh_down = P.mat(nm(il, "ffn_down_shexp.weight"), FF, E);
    }
    if (globals) {
        m.tok_embd = P.mat("token_embd.weight", E, VOCAB);
        m.out_hc = hc(-1, "output_hc", false);
        m.head = P.mat("output.weight", E, VOCAB);
    }
    if (globals && ((mask >> MTP_LAYER) & 1)) {
        const std::string b = "blk.40.nextn.";
        m.mtp_eh = P.mat(b + "eh_proj.weight", 2 * E, E);
        m.mtp_enorm = P.vec(b + "enorm.weight", E);
        m.mtp_hnorm = P.vec(b + "hnorm.weight", HCD);
        m.mtp_hc = hc(-1, (b + "hc_head").c_str(), false);
    }
}

void load_model(const char* path, Model& m, uint64_t mask, bool globals, int verbose, const char* mtp_path) {
    auto T0 = std::chrono::steady_clock::now();
    gguf::File g(path);
    if (!g.str.count("general.architecture") || g.str["general.architecture"] != "qwen4exp") {
        fprintf(stderr, "not a qwen4exp GGUF\n"); exit(1);
    }
    std::unique_ptr<gguf::File> gmtp;
    if (mtp_path && mtp_path[0]) {
        gmtp = std::make_unique<gguf::File>(mtp_path);
        if (!gmtp->str.count("general.architecture") || gmtp->str["general.architecture"] != "qwen4exp") {
            fprintf(stderr, "%s: not a qwen4exp GGUF (--mtp-from)\n", mtp_path); exit(1);
        }
        if (verbose) printf("MTP block (blk.40.*): from %s\n", mtp_path);
    }
    {   // native FP8 file: the scale layout must be one scale per output row
        bool f8 = false;
        for (auto& kv : g.tensors) f8 |= kv.second.type == gguf::F8_E4M3;
        if (f8) {
            auto kv = [&](const char* k) { return g.num.count(k) ? (long) g.num[k] : -1L; };
            if (kv("orinfer.fp8.block_rows") != 1 || kv("orinfer.fp8.block_cols") != 0) {
                fprintf(stderr, "F8_E4M3 tensors with orinfer.fp8.block_rows %ld / block_cols %ld; this loader takes 1 / 0 (per-row scales)\n",
                        kv("orinfer.fp8.block_rows"), kv("orinfer.fp8.block_cols"));
                exit(1);
            }
        }
    }
    Arena A;
    std::vector<TensorRec> recs;
    Planner P{g, A, recs};
    P.gm = gmtp.get();
    // sizing pass
    m.inv_freq = A.take<double>(32);
    plan_model(P, m, mask, globals);
    const size_t need = A.off + 256;
    CK(cudaMalloc(&m.arena, need));
    m.arena_bytes = need;
    A.base = (uint8_t*) m.arena; A.off = 0; A.cap = need;
    recs.clear();
    m.inv_freq = A.take<double>(32);
    plan_model(P, m, mask, globals);
    m.recs = recs;
    if (verbose) printf("arena: %.3f GiB\n", need / 1073741824.0);

    // every tensor of the file must be placed (the MTP block's only when requested)
    {
        std::set<std::string> placed;
        for (auto& r : recs) placed.insert(r.name);
        int missing = 0; size_t fb = 0;
        for (auto& kv : g.tensors) {
            if (placed.count(kv.first)) { fb += kv.second.bytes; continue; }
            if (gmtp && kv.first.rfind("blk.40.", 0) == 0) continue;  // MTP block from --mtp-from
            if (mask != ALL_LAYERS || !globals) continue;  // partial load (unit tests)
            if (kv.first == "per_layer_token_embd.weight") continue;  // split 2 (PLE table, q4_ple.h)
            fprintf(stderr, "tensor not placed: %s\n", kv.first.c_str()); ++missing;
        }
        if (gmtp && mask == ALL_LAYERS && globals) {
            for (auto& kv : gmtp->tensors) {
                if (kv.first.rfind("blk.40.", 0) != 0) continue;   // output.weight / token_embd.weight are not taken
                if (placed.count(kv.first)) fb += kv.second.bytes;
                else { fprintf(stderr, "MTP tensor not placed: %s (from %s)\n", kv.first.c_str(), mtp_path); ++missing; }
            }
        }
        if (missing) exit(1);
        m.file_tensor_bytes = fb;
    }

    // RoPE frequencies theta^(-2i/64), i < 32, in FP64 (spec §6.1; no scaling)
    {
        double f[32];
        for (int i = 0; i < 32; ++i) f[i] = std::pow(ROPE_THETA, -(2.0 * i) / ATT_ROT);
        CK(cudaMemcpy(m.inv_freq, f, sizeof f, cudaMemcpyHostToDevice));
    }

    size_t maxb = 0, maxb2 = 0;
    for (auto& r : recs) {
        if (gmtp && r.name.rfind("blk.40.", 0) == 0) maxb2 = std::max(maxb2, r.file_bytes);
        else maxb = std::max(maxb, r.file_bytes);
    }
    maxb = std::min<size_t>(maxb, (size_t) 512 << 20);
    maxb2 = std::min<size_t>(maxb2, (size_t) 512 << 20);
    Loader ld(g, path, maxb);
    std::unique_ptr<Loader> ld2;
    if (gmtp && maxb2) ld2 = std::make_unique<Loader>(*gmtp, mtp_path, maxb2);
    int* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 4));
    std::map<std::string, int> fmt_count;
    for (auto& r : recs) {
        const bool from_mtp = gmtp && r.name.rfind("blk.40.", 0) == 0;
        const auto& t = (from_mtp ? *gmtp : g).get(r.name);
        Loader& ldr = from_mtp ? *ld2 : ld;
        if (r.store == 1) {
            CK(cudaMemcpy((void*) r.f32, ldr.fetch(t), t.bytes, cudaMemcpyDeviceToDevice));
            ++fmt_count["F32"];
            continue;
        }
        if (r.store == 4) {
            const long n = (long) (t.bytes / 2);
            k_bf16_f32<<<64, 256>>>((const uint16_t*) ldr.fetch(t), (float*) r.f32, n);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            ++fmt_count["F32(bf16)"];
            continue;
        }
        if (r.store == 5) {
            const long n = (long) (t.bytes / 2);
            k_f16_f32<<<64, 256>>>((const uint16_t*) ldr.fetch(t), (float*) r.f32, n);
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            ++fmt_count["F32(f16)"];
            continue;
        }
        CK(cudaMemset(d_bad, 0, 4));
        const size_t rowb = gguf::type_bytes(t.type, r.K);
        const long slice = (long) std::max<size_t>(32, ldr.cap / rowb / 32 * 32);
        const bool ident = r.w.fmt == F_F8 || (r.w.fmt == F_BF16 && t.type == gguf::BF16);
        const int blk = r.w.fmt == F_Q5_0 || r.w.fmt == F_Q8_0 || r.w.fmt == F_IQ4_NL ? 32 : r.w.fmt == F_F8 ? 16 : 256;
        if (ident ? false : r.w.fmt == F_BF16 ? (r.rows * r.K) % 32 != 0 : r.K % blk != 0) {
            fprintf(stderr, "%s: K %d does not fit the block size of %s\n", r.name.c_str(), r.K, fmt_name(r.w.fmt)); exit(1);
        }
        RelP R{};
        R.fmt = r.w.fmt; R.src_type = (int) t.type; R.K = r.K; R.bad = d_bad;
        size_t pb[4]; plane_bytes(r.w.fmt, 1, r.K, pb);
        for (long r0 = 0; r0 < r.rows; r0 += slice) {
            const long n = std::min(slice, r.rows - r0);
            const uint8_t* src = ldr.fetch(t, (uint64_t) r0 * rowb, (uint64_t) n * rowb);
            for (int i = 0; i < 4; ++i) R.p[i] = r.w.p[i] ? (uint8_t*) r.w.p[i] + r0 * pb[i] : nullptr;
            R.nrows = n;
            if (ident) k_ident<<<1024, 256>>>(src, R.p[0], (long) (n * rowb), r.w.fmt == F_F8, d_bad);
            else k_relayout<<<1024, 256>>>(src, R);
            CK(cudaGetLastError());
        }
        CK(cudaDeviceSynchronize());
        int bad = 0; CK(cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost));
        if (bad && r.w.fmt == F_F8) { fprintf(stderr, "%s: %d E4M3 NaN codes (0x7F / 0xFF)\n", r.name.c_str(), bad); exit(1); }
        if (bad) { fprintf(stderr, "%s: %d F32 values are not exactly bf16; refusing to round\n", r.name.c_str(), bad); exit(1); }
        ++fmt_count[std::string(fmt_name(r.w.fmt)) + (r.store == 2 ? "(f32)" : "")];
    }
    // the vector copies above (cudaMemcpy device to device) do not block the host, and the engine's kernels run on a
    // non-blocking stream: finish every copy before returning
    CK(cudaDeviceSynchronize());
    CK(cudaFree(d_bad));
    auto T1 = std::chrono::steady_clock::now();
    if (verbose) {
        const double tot = ld.total + (ld2 ? ld2->total : 0);
        const double rs = ld.read_s + (ld2 ? ld2->read_s : 0);
        const double gs = ld.gpu_s + (ld2 ? ld2->gpu_s : 0);
        printf("loaded %zu tensors, %.2f GB in %.1f s (read %.1f s, copy %.1f s)\nformats:", recs.size(), tot / 1e9,
               std::chrono::duration<double>(T1 - T0).count(), rs, gs);
        for (auto& kv : fmt_count) printf(" [%s x%d]", kv.first.c_str(), kv.second);
        printf("\n");
    }
}

// ---------------------------------------------------------------- dequantization check
// Hash of the tensor as f32 values in GGUF element order n = row * K + k:
//   H = sum_n (bits(v_n) ^ 0xA5A5A5A5) * ((n * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) | 1)   (mod 2^64)
// Each value is dequantized from the arena planes with the operation order of gguf-py's dequantizers (every
// product rounded to f32, no fused multiply-add), so equal hashes mean bit-identical dequantization.
__device__ __forceinline__ unsigned long long hterm(float v, unsigned long long n) {
    return (unsigned long long) (__float_as_uint(v) ^ 0xA5A5A5A5u) * ((n * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) | 1ull);
}

// OCP E4M3FN code -> f32 (exact): bias 7, exponent 0 = subnormal m * 2^-9 (NaN codes are refused at load)
__device__ __forceinline__ float e4m3_f32(uint8_t c) {
    const uint32_t s = (uint32_t) (c >> 7) << 31, e = (c >> 3) & 15, m = c & 7;
    if (e == 0) return __uint_as_float(s | __float_as_uint((float) m * 0.001953125f));
    return __uint_as_float(s | ((e + 120) << 23) | (m << 20));
}

__device__ void deq_chunk(const WQ& w, int K, long row, int kc, float (&v)[32]) {
    switch (w.fmt) {
        case F_Q4_K: {
            const int sb = kc >> 3, j = kc & 7;  // superblock, sub-block (32 values)
            const uint8_t* meta = (const uint8_t*) w.p[1] + (row * (K / 256) + sb) * 16;
            const uint8_t* qs = (const uint8_t*) w.p[0] + (row * (K / 256) + sb) * 128 + (j >> 1) * 32;
            const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
            const uint8_t* q = meta + 4;
            int sc, m;
            if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
            else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
            const float ds = __fmul_rn(d, (float) sc), dm = __fmul_rn(dmin, (float) m);
            for (int l = 0; l < 32; ++l) {
                const int c = (j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF);
                v[l] = __fsub_rn(__fmul_rn(ds, (float) c), dm);
            }
        } break;
        case F_Q6_K: {
            const long ch = row * (K / 32) + kc;
            const uint8_t* ql = (const uint8_t*) w.p[0] + ch * 16;
            const uint32_t* qh = (const uint32_t*) w.p[1] + ch * 2;
            const int8_t* sc = (const int8_t*) w.p[2] + row * (K / 16) + kc * 2;
            const float d = __half2float(((const half*) w.p[3])[row * (K / 256) + (kc >> 3)]);
            for (int l = 0; l < 32; ++l) {
                const int vv = l & 15;
                const int q4 = l < 16 ? (ql[l] & 0xF) : (ql[l - 16] >> 4);
                const int h2 = (qh[l >> 4] >> (8 * (vv & 3) + 2 * (vv >> 2))) & 3;
                const float dd = __fmul_rn(d, (float) sc[l >> 4]);
                v[l] = __fmul_rn(dd, (float) ((q4 | (h2 << 4)) - 32));
            }
        } break;
        case F_Q5_0: {
            const long o = row * (K / 32) + kc;
            const uint8_t* qs = (const uint8_t*) w.p[0] + o * 16;
            const uint32_t qh = ((const uint32_t*) w.p[1])[o];
            const float d = __half2float(((const half*) w.p[2])[o]);
            for (int l = 0; l < 32; ++l) {
                const int lo = l < 16 ? (qs[l] & 0xF) : (qs[l - 16] >> 4);
                v[l] = __fmul_rn(d, (float) ((lo | (int) (((qh >> l) & 1u) << 4)) - 16));  // int: an unsigned qh term would wrap
            }
        } break;
        case F_Q5_K: {
            const int sb = kc >> 3, j = kc & 7;
            const uint8_t* meta = (const uint8_t*) w.p[2] + (row * (K / 256) + sb) * 16;
            const long ch = row * (K / 32) + kc;
            const uint8_t* qs = (const uint8_t*) w.p[0] + ch * 16;
            const uint32_t qh = ((const uint32_t*) w.p[1])[ch];
            const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
            const uint8_t* q = meta + 4;
            int sc, m;
            if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
            else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
            const float ds = __fmul_rn(d, (float) sc), dm = __fmul_rn(dmin, (float) m);
            for (int l = 0; l < 32; ++l) {
                const int c = (l < 16 ? (qs[l] & 0xF) : (qs[l - 16] >> 4)) | (int) (((qh >> l) & 1u) << 4);
                v[l] = __fsub_rn(__fmul_rn(ds, (float) c), dm);
            }
        } break;
        case F_IQ4_NL: {
            const long o = row * (K / 32) + kc;
            const uint8_t* qs = (const uint8_t*) w.p[0] + o * 16;
            const float d = __half2float(((const half*) w.p[1])[o]);
            const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            for (int l = 0; l < 32; ++l) v[l] = __fmul_rn(d, (float) kv[l < 16 ? (qs[l] & 0xF) : (qs[l - 16] >> 4)]);
        } break;
        case F_Q8_0: {
            const long o = row * (K / 32) + kc;
            const int8_t* q = (const int8_t*) w.p[0] + o * 32;
            const float d = __half2float(((const half*) w.p[1])[o]);
            for (int l = 0; l < 32; ++l) v[l] = __fmul_rn(d, (float) q[l]);
        } break;
        case F_F8: {
            const uint8_t* q = (const uint8_t*) w.p[0] + row * K + kc * 32;
            const float sc = ((const float*) w.p[1])[row];
            for (int l = 0; l < 32; ++l) v[l] = __fmul_rn(e4m3_f32(q[l]), sc);
        } break;
        default: {  // BF16
            const uint16_t* p = (const uint16_t*) w.p[0] + row * K + kc * 32;
            for (int l = 0; l < 32; ++l) v[l] = __uint_as_float((uint32_t) p[l] << 16);
        } break;
    }
}

__global__ void k_deq_hash(WQ w, int K, long rows, unsigned long long* out) {
    const long nch = rows * (K / 32);
    unsigned long long h = 0;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < nch; i += (long) gridDim.x * blockDim.x) {
        const long row = i / (K / 32); const int kc = (int) (i % (K / 32));
        float v[32];
        deq_chunk(w, K, row, kc, v);
        for (int l = 0; l < 32; ++l) h += hterm(v[l], (unsigned long long) row * K + kc * 32 + l);
    }
    atomicAdd(out, h);  // modular sum: order-independent
}
__global__ void k_f32_hash(const float* p, long n, unsigned long long* out) {
    unsigned long long h = 0;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x) h += hterm(p[i], i);
    atomicAdd(out, h);
}

__global__ void k_bf16_hash(const uint16_t* p, long n, unsigned long long* out) {
    unsigned long long h = 0;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        h += hterm(__uint_as_float((uint32_t) p[i] << 16), i);
    atomicAdd(out, h);
}

__global__ void k_deq_row(WQ w, int K, long row, float* out) {
    const int kc = threadIdx.x;
    if (kc >= K / 32) return;
    float v[32];
    deq_chunk(w, K, row, kc, v);
    for (int l = 0; l < 32; ++l) out[kc * 32 + l] = v[l];
}
void deq_row(const TensorRec& r, long row, float* host) {
    float* d; CK(cudaMalloc(&d, r.K * 4));
    k_deq_row<<<1, 1024>>>(r.w, r.K, row, d);
    CK(cudaMemcpy(host, d, r.K * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(d));
}

uint64_t deq_hash(const TensorRec& r) {
    static unsigned long long* d = nullptr;
    if (!d) CK(cudaMalloc(&d, 8));
    CK(cudaMemset(d, 0, 8));
    if (r.store == 1 || r.store == 4 || r.store == 5) k_f32_hash<<<64, 256>>>(r.f32, (long) r.K * r.rows, d);
    else if (r.w.fmt == F_BF16) k_bf16_hash<<<64, 256>>>((const uint16_t*) r.w.p[0], (long) r.K * r.rows, d);
    else k_deq_hash<<<512, 256>>>(r.w, r.K, r.rows, d);
    CK(cudaGetLastError());
    unsigned long long h = 0;
    CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace qw
