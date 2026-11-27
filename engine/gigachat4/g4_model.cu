// g4_model.cu — GigaChat4 GGUF -> one cudaMalloc arena in the decode layout.
//
// As engine/model.cu: tensors are read with O_DIRECT into a pinned staging buffer, copied to a device staging
// buffer and re-laid-out on the GPU. Quantized blocks are only moved into planes (mv.cuh layouts), never
// re-quantized; F32 matrices whose values are all exactly bf16 (GatedNorm gates, router) are stored as BF16
// (every value is checked; a non-exact value stops the load). Projections that share an input and a format
// are placed in one allocation, one after the other (concatenated rows), so a single matvec covers them.
#include "base/gguf.h"
#include "g4_model.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <map>
#include <set>

namespace g4 {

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
            case F_Q5_0: {
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[2])[o] = rd16(s);
                reinterpret_cast<uint32_t*>(P.p[1])[o] = (uint32_t) s[2] | ((uint32_t) s[3] << 8) | ((uint32_t) s[4] << 16) | ((uint32_t) s[5] << 24);
                for (int j = 0; j < 16; ++j) P.p[0][o * 16 + j] = s[6 + j];
            } break;
            case F_Q8_0: {  // half d | int8 qs[32] -> codes plane, scales plane
                const long o = dr * nb + b;
                reinterpret_cast<uint16_t*>(P.p[1])[o] = rd16(s);
                for (int j = 0; j < 32; ++j) P.p[0][o * 32 + j] = s[2 + j];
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
    WQ take_wq(int f, size_t R, size_t K) {
        WQ w; w.fmt = f; w.rows = (int) R;
        size_t b[4]; fplanes(f, R, K, b);
        for (int i = 0; i < 4; ++i) w.p[i] = b[i] ? A.take<uint8_t>(b[i]) : nullptr;
        return w;
    }
    const gguf::Tensor& T(const std::string& n) { return g.get(n); }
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
            if (f == F_F8 && (r0 % 128) != 0) {
                fprintf(stderr, "%s: FP8 tensor at row %ld of its allocation (not a multiple of 128)\n", names[i].c_str(), r0); exit(1);
            }
            WQ v = frows(all, K_expect, r0); v.rows = (int) rows_expect[i];
            rec(names[i], f == F_BF16 && T(names[i]).type == gguf::F32 ? 2 : 0, v, nullptr, (const uint16_t*) v.p[0]);
            if (f == F_F8) {   // block scales: <base>.weight_scale_blk into the scale plane of this view
                const std::string sn = names[i].substr(0, names[i].size() - 7) + ".weight_scale_blk";
                const auto& st = T(sn);
                const long nsc = (rows_expect[i] + 127) / 128 * (K_expect / 128);
                if (st.type != gguf::F32 || (long) (st.bytes / 4) != nsc) { fprintf(stderr, "bad block-scale tensor %s\n", sn.c_str()); exit(1); }
                rec(sn, 1, WQ{}, (const float*) v.p[1], nullptr);
            }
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
    const float* vec(const std::string& n, long count) {
        const auto& t = T(n);
        if (t.type != gguf::F32 || (long) (t.bytes / 4) != count) { fprintf(stderr, "bad f32 tensor %s\n", n.c_str()); exit(1); }
        float* p = A.take<float>(count * 4);
        rec(n, 1, WQ{}, p, nullptr);
        return p;
    }
    const uint16_t* bf(const std::string& n, int K, long rows) {
        const auto& t = T(n);
        if (t.type != gguf::F32 && t.type != gguf::BF16) { fprintf(stderr, "%s: expected F32 or BF16\n", n.c_str()); exit(1); }
        return (const uint16_t*) group({n}, K, {rows})[0].p[0];
    }
    GNW gn(const std::string& p, int d) {
        GNW r; r.d = d;
        r.w = vec(p + ".weight", d);
        r.up = bf(p + "_gate_up.weight", d, 16);
        r.down = bf(p + "_gate_down.weight", 16, d);
        return r;
    }
};

}  // namespace

const char* fmt_name(int f) {
    static const char* n[] = {"Q8_0", "Q4_K", "Q5_0", "NVFP4", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "BF16"};
    if (f == F_F8) return "F8_E4M3";
    return f >= 0 && f <= F_BF16 ? n[f] : "none";
}
void fplanes(int fmt, size_t R, size_t K, size_t (&b)[4]) {
    if (fmt == F_F8) { b[0] = R * K; b[1] = (R + 127) / 128 * (K / 128) * 4; b[2] = b[3] = 0; return; }
    plane_bytes(fmt, R, K, b);
}
WQ frows(const WQ& w, size_t K, long r0) {
    if (w.fmt != F_F8) return wq_rows(w, K, r0);
    WQ o = w;
    o.p[0] = (const uint8_t*) w.p[0] + r0 * K;
    o.p[1] = (const uint8_t*) w.p[1] + (r0 / 128) * (K / 128) * 4;
    o.rows = w.rows - (int) r0;
    return o;
}
int fmt_of_type(int t) {
    switch (t) {
        case gguf::F8_E4M3: return F_F8;
        case gguf::BF16: return F_BF16;
        case gguf::Q8_0: return F_Q8_0;
        case gguf::Q4_K: return F_Q4_K;
        case gguf::Q5_0: return F_Q5_0;
        case gguf::Q6_K: return F_Q6_K;
        case gguf::F32: return F_BF16;   // matrices only (vectors go through vec())
    }
    fprintf(stderr, "unsupported GGUF type %d\n", t);
    exit(1);
}

static void plan_model(Planner& P, Model& m, uint64_t mask, bool globals) {
    auto nm = [](int il, const char* s) { return "blk." + std::to_string(il) + "." + s; };
    for (int il = 0; il <= NL; ++il) {
        if (!((mask >> il) & 1)) continue;
        Layer& L = m.L[il];
        L.mla = is_mla(il);
        L.attn_norm = P.gn(nm(il, "attn_norm"), E);
        if (!L.mla) {
            L.nproj = P.cat({nm(il, "attn_qkv.weight"), nm(il, "attn_gate.weight"), nm(il, "ssm_beta.weight"), nm(il, "ssm_alpha.weight")},
                            {GDN_QKV, GDN_VD, GDN_NV, GDN_NV}, L.proj);
            L.proj_rows = GDN_PROJ;
            L.gdn.conv = P.vec(nm(il, "ssm_conv1d.weight"), GDN_QKV * 4);
            L.gdn.dt_bias = P.vec(nm(il, "ssm_dt.bias"), GDN_NV);
            L.gdn.a = P.vec(nm(il, "ssm_a"), GDN_NV);
            L.gdn.norm = P.vec(nm(il, "ssm_norm.weight"), GDN_D);
            L.out = P.mat(nm(il, "ssm_out.weight"), GDN_VD, E);
        } else {
            L.nproj = P.cat({nm(il, "attn_q_a.weight"), nm(il, "attn_kv_a_mqa.weight"), nm(il, "attn_gate.weight"), nm(il, "indexer.attn_k.weight"),
                             nm(il, "indexer.proj.weight")},
                            {MLA_QR, MLA_KV, MLA_H * MLA_DV, IDX_D, IDX_H}, L.proj);
            L.proj_rows = MLA_PROJ;
            MlaW& w = L.mla_w;
            w.q_a_norm = P.gn(nm(il, "attn_q_a_norm"), MLA_QR);
            w.kv_a_norm = P.gn(nm(il, "attn_kv_a_norm"), MLA_KVR);
            auto qb = P.group({nm(il, "attn_q_b.weight"), nm(il, "indexer.attn_q_b.weight")}, MLA_QR, {MLA_H * MLA_QHD, IDX_H * IDX_D});
            w.q_b = qb[0]; w.iq_b = qb[1];
            w.qb_cat = qb[0]; w.qb_cat.rows = qb[0].rows + qb[1].rows;
            w.k_b = P.mat(nm(il, "attn_k_b.weight"), MLA_DN, (long) MLA_H * MLA_KVR);
            w.v_b = P.mat(nm(il, "attn_v_b.weight"), MLA_KVR, (long) MLA_H * MLA_DV);
            w.ik_norm = P.vec(nm(il, "indexer.k_norm.weight"), IDX_D);
            w.rope_freq = m.rope_freq;
            L.out = P.mat(nm(il, "attn_output.weight"), MLA_H * MLA_DV, E);
        }
        L.post_attn_norm = P.gn(nm(il, "post_attention_norm"), E);
        L.ffn_norm = P.gn(nm(il, "ffn_norm"), E);
        L.dense = il == 0 || il == MTP_LAYER;
        if (L.dense) {
            L.gate = P.mat(nm(il, "ffn_gate.weight"), E, FF0);
            L.up = P.mat(nm(il, "ffn_up.weight"), E, FF0);
            L.down = P.mat(nm(il, "ffn_down.weight"), FF0, E);
        } else {
            L.router = P.bf(nm(il, "ffn_gate_inp.weight"), E, NEXP);
            L.exp_b = P.vec(nm(il, "exp_probs_b.bias"), NEXP);
            L.gate = P.mat(nm(il, "ffn_gate_exps.weight"), E, (long) NEXP * FF);
            L.up = P.mat(nm(il, "ffn_up_exps.weight"), E, (long) NEXP * FF);
            L.down = P.mat(nm(il, "ffn_down_exps.weight"), FF, (long) NEXP * E);
            L.sh_gate = P.mat(nm(il, "ffn_gate_shexp.weight"), E, FF);
            L.sh_up = P.mat(nm(il, "ffn_up_shexp.weight"), E, FF);
            L.sh_down = P.mat(nm(il, "ffn_down_shexp.weight"), FF, E);
        }
        L.post_ffw_norm = P.gn(nm(il, "post_ffw_norm"), E);
    }
    if (globals) {
        m.tok_embd = P.mat("token_embd.weight", E, VOCAB);
        m.out_norm = P.gn("output_norm", E);
        m.head = P.mat("output.weight", E, VOCAB);
    }
    if (globals && ((mask >> MTP_LAYER) & 1)) {
        const std::string b = "blk.32.nextn.";
        m.mtp_eh = P.mat(b + "eh_proj.weight", 2 * E, E);
        m.mtp_enorm = P.gn(b + "enorm", E);
        m.mtp_hnorm = P.gn(b + "hnorm", E);
        m.mtp_shead_norm = P.gn(b + "shared_head_norm", E);
        m.mtp_head = P.mat(b + "shared_head_head.weight", E, VOCAB);
        m.mtp_embd = P.mat(b + "embed_tokens.weight", E, VOCAB);
    }
}

void load_model(const char* path, Model& m, uint64_t mask, bool globals, int verbose) {
    auto T0 = std::chrono::steady_clock::now();
    gguf::File g(path);
    if (!g.str.count("general.architecture") || g.str["general.architecture"] != "gigachat4") {
        fprintf(stderr, "not a gigachat4 GGUF\n"); exit(1);
    }
    if (g.num.count("orinfer.fp8.block_rows") && (g.num["orinfer.fp8.block_rows"] != 128 || g.num["orinfer.fp8.block_cols"] != 128)) {
        fprintf(stderr, "FP8 block %g x %g: only 128 x 128 is supported\n", g.num["orinfer.fp8.block_rows"], g.num["orinfer.fp8.block_cols"]); exit(1);
    }
    Arena A;
    std::vector<TensorRec> recs;
    Planner P{g, A, recs};
    // sizing pass
    m.rope_freq = A.take<double>(32 * 8);
    plan_model(P, m, mask, globals);
    const size_t need = A.off + 256;
    CK(cudaMalloc(&m.arena, need));
    m.arena_bytes = need;
    A.base = (uint8_t*) m.arena; A.off = 0; A.cap = need;
    recs.clear();
    m.rope_freq = A.take<double>(32 * 8);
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
            if (mask != ALL_LAYERS || !globals) continue;  // partial load (unit tests)
            fprintf(stderr, "tensor not placed: %s\n", kv.first.c_str()); ++missing;
        }
        if (missing) exit(1);
        m.file_tensor_bytes = fb;
    }

    // YaRN frequencies (spec §6.1, transformers _compute_yarn_parameters, truncate), FP64 -> f32
    {
        const double base = 1e5, factor = 32, orig = 32768, dim = 64;
        auto corr = [&](double nrot) { return dim * std::log(orig / (nrot * 2 * M_PI)) / (2 * std::log(base)); };
        const double low = std::max(std::floor(corr(32.0)), 0.0), high = std::min(std::ceil(corr(1.0)), dim - 1);
        double f[32];
        for (int i = 0; i < 32; ++i) {
            const double pf = std::pow(base, (2.0 * i) / dim);
            const double extra = 1.0 / pf, inter = 1.0 / (factor * pf);
            double ramp = (i - low) / (high - low); ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
            const double ext = 1 - ramp;
            f[i] = inter * (1 - ext) + extra * ext;
        }
        CK(cudaMemcpy(m.rope_freq, f, sizeof f, cudaMemcpyHostToDevice));
    }

    size_t maxb = 0;
    for (auto& r : recs) maxb = std::max(maxb, r.file_bytes);
    maxb = std::min<size_t>(maxb, (size_t) 512 << 20);
    Loader ld(g, path, maxb);
    int* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 4));
    std::map<std::string, int> fmt_count;
    for (auto& r : recs) {
        const auto& t = g.get(r.name);
        if (r.store == 1) {
            CK(cudaMemcpy((void*) r.f32, ld.fetch(t), t.bytes, cudaMemcpyDeviceToDevice));
            ++fmt_count["F32"];
            continue;
        }
        CK(cudaMemset(d_bad, 0, 4));
        const size_t rowb = gguf::type_bytes(t.type, r.K);
        const long slice = (long) std::max<size_t>(32, ld.cap / rowb / 32 * 32);
        if (t.type == gguf::F8_E4M3 || t.type == gguf::BF16) {   // stored as in the file: row-major copy
            if (r.w.fmt != (t.type == gguf::BF16 ? F_BF16 : F_F8) || (t.type == gguf::F8_E4M3 && r.K % 128)) {
                fprintf(stderr, "%s: bad format / K\n", r.name.c_str()); exit(1);
            }
            for (long r0 = 0; r0 < r.rows; r0 += slice) {
                const long n = std::min(slice, r.rows - r0);
                const uint8_t* src = ld.fetch(t, (uint64_t) r0 * rowb, (uint64_t) n * rowb);
                CK(cudaMemcpy((uint8_t*) r.w.p[0] + r0 * rowb, src, n * rowb, cudaMemcpyDeviceToDevice));
            }
            ++fmt_count[fmt_name(r.w.fmt)];
            continue;
        }
        if ((r.w.fmt == F_BF16 ? (r.rows * r.K) % 32 : r.K % (r.w.fmt == F_Q5_0 || r.w.fmt == F_Q8_0 ? 32 : 256)) != 0) {
            fprintf(stderr, "%s: K %d does not fit the block size of %s\n", r.name.c_str(), r.K, fmt_name(r.w.fmt)); exit(1);
        }
        RelP R{};
        R.fmt = r.w.fmt; R.src_type = (int) t.type; R.K = r.K; R.bad = d_bad;
        size_t pb[4]; fplanes(r.w.fmt, 1, r.K, pb);
        for (long r0 = 0; r0 < r.rows; r0 += slice) {
            const long n = std::min(slice, r.rows - r0);
            const uint8_t* src = ld.fetch(t, (uint64_t) r0 * rowb, (uint64_t) n * rowb);
            for (int i = 0; i < 4; ++i) R.p[i] = r.w.p[i] ? (uint8_t*) r.w.p[i] + r0 * pb[i] : nullptr;
            R.nrows = n;
            k_relayout<<<1024, 256>>>(src, R);
            CK(cudaGetLastError());
        }
        CK(cudaDeviceSynchronize());
        int bad = 0; CK(cudaMemcpy(&bad, d_bad, 4, cudaMemcpyDeviceToHost));
        if (bad) { fprintf(stderr, "%s: %d F32 values are not exactly bf16; refusing to round\n", r.name.c_str(), bad); exit(1); }
        ++fmt_count[std::string(fmt_name(r.w.fmt)) + (r.store == 2 ? "(f32)" : "")];
    }
    // the device-to-device copies above do not block the host: finish them before kernels on other (non-blocking)
    // streams read the weights (an MTP check that launched right after the load read half-copied norm weights)
    CK(cudaDeviceSynchronize());
    CK(cudaFree(d_bad));
    auto T1 = std::chrono::steady_clock::now();
    if (verbose) {
        printf("loaded %zu tensors, %.2f GB in %.1f s (read %.1f s, copy %.1f s)\nformats:", recs.size(), ld.total / 1e9,
               std::chrono::duration<double>(T1 - T0).count(), ld.read_s, ld.gpu_s);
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
        case F_F8: {   // the code's value (gguf-py dequantizes F8_E4M3 without the scale; the scale tensor is hashed as F32)
            const uint8_t* p = (const uint8_t*) w.p[0] + row * K + kc * 32;
            for (int l = 0; l < 32; ++l) {
                const int cb = p[l], e = (cb >> 3) & 15, mm = cb & 7;
                const float a = e == 0 ? ldexpf((float) mm, -9) : ldexpf(1.f + mm / 8.f, e - 7);
                v[l] = (cb & 0x80) ? -a : a;
            }
        } break;
        case F_Q8_0: {
            const long o = row * (K / 32) + kc;
            const float d = __half2float(((const half*) w.p[1])[o]);
            for (int l = 0; l < 32; ++l) v[l] = __fmul_rn(d, (float) ((const int8_t*) w.p[0])[o * 32 + l]);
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
    if (r.store == 1) k_f32_hash<<<64, 256>>>(r.f32, (long) r.K * r.rows, d);
    else if (r.w.fmt == F_BF16) k_bf16_hash<<<64, 256>>>((const uint16_t*) r.w.p[0], (long) r.K * r.rows, d);
    else k_deq_hash<<<512, 256>>>(r.w, r.K, r.rows, d);
    CK(cudaGetLastError());
    unsigned long long h = 0;
    CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace g4
