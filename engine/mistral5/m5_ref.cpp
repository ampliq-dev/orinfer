// m5_ref.cpp — CPU float reference for Mistral 5 Nano from the packed M5PK weights.
// Independent host implementation of the documented forward math (double accumulation for matvecs),
// used to check the GPU engine logits and as an oracle for the MTP block.
#include "m5_hf.h"
#include "m5_pack.h"
#include "m5_quant.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace m5;

namespace {

struct Entry { PackEntry e; const uint8_t* p0; const uint8_t* p1; };

struct Pack {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, Entry> map;
    bool open(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) return false;
        size = (size_t) st.st_size;
        base = (uint8_t*) mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) return false;
        PackHeader h;
        memcpy(&h, base, sizeof h);
        if (memcmp(h.magic, M5PK_MAGIC, 8) != 0 || h.version != M5PK_VERSION) return false;
        size_t off = sizeof h;
        for (uint32_t i = 0; i < h.n_tensors; ++i) {
            const uint8_t* q = base + off;
            uint16_t nl; memcpy(&nl, q, 2);
            Entry en; memcpy(&en.e.fmt, q + 2, 1); memcpy(&en.e.flags, q + 3, 1); memcpy(&en.e.pad, q + 4, 2);
            memcpy(&en.e.K, q + 6, 4); memcpy(&en.e.rows, q + 10, 8);
            memcpy(&en.e.off0, q + 18, 8); memcpy(&en.e.bytes0, q + 26, 8);
            memcpy(&en.e.off1, q + 34, 8); memcpy(&en.e.bytes1, q + 42, 8);
            std::string name((const char*) (q + 50), nl);
            en.p0 = base + en.e.off0; en.p1 = en.e.bytes1 ? base + en.e.off1 : nullptr;
            map.emplace(name, en);
            off += 50 + nl;
        }
        return true;
    }
    int fd2 = -1;
    uint8_t* base2 = nullptr;
    bool open_patch(const char* path) {
        fd2 = ::open(path, O_RDONLY);
        if (fd2 < 0) return false;
        struct stat st;
        if (fstat(fd2, &st) != 0) return false;
        base2 = (uint8_t*) mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd2, 0);
        if (base2 == MAP_FAILED) return false;
        PackHeader h;
        memcpy(&h, base2, sizeof h);
        if (memcmp(h.magic, M5PK_MAGIC, 8) != 0 || h.version != M5PK_VERSION) return false;
        size_t off = sizeof h;
        for (uint32_t i = 0; i < h.n_tensors; ++i) {
            const uint8_t* q = base2 + off;
            uint16_t nl; memcpy(&nl, q, 2);
            Entry en; memcpy(&en.e.fmt, q + 2, 1); memcpy(&en.e.flags, q + 3, 1); memcpy(&en.e.pad, q + 4, 2);
            memcpy(&en.e.K, q + 6, 4); memcpy(&en.e.rows, q + 10, 8);
            memcpy(&en.e.off0, q + 18, 8); memcpy(&en.e.bytes0, q + 26, 8);
            memcpy(&en.e.off1, q + 34, 8); memcpy(&en.e.bytes1, q + 42, 8);
            std::string name((const char*) (q + 50), nl);
            en.p0 = base2 + en.e.off0; en.p1 = en.e.bytes1 ? base2 + en.e.off1 : nullptr;
            map[name] = en;
            off += 50 + nl;
        }
        return true;
    }
};

inline bool ref_group_match(const std::string& n, const char* groups) {
    if (!groups || !*groups) return false;
    auto has = [&](const char* tag) {
        std::string t = std::string(",") + groups + ",";
        return t.find(std::string(",") + tag + ",") != std::string::npos;
    };
    const bool mtp = n.rfind("mtp.", 0) == 0;
    if (n == "token_embd.weight") return has("embed");
    if (n == "output.weight") return has("head");
    if (mtp) return has("mtp");
    if (n.find(".gdp_q.") != std::string::npos) return has("gdn") || has("gdn_q");
    if (n.find(".gdp_k.") != std::string::npos) return has("gdn") || has("gdn_k");
    if (n.find(".gdp_v.") != std::string::npos) return has("gdn") || has("gdn_v");
    if (n.find(".gdp_out.") != std::string::npos) return has("gdn") || has("gdn_out");
    if (n.find(".gdp_gate.") != std::string::npos) return has("gdn") || has("gdn_gate");
    if (n.find(".gdp_decay.") != std::string::npos || n.find(".gdp_beta.") != std::string::npos) return has("gdn");
    if (n.find(".idx_") != std::string::npos) return has("idx");
    if (n.find(".attn_") != std::string::npos) {
        if (n.find(".attn_q.") != std::string::npos) return has("attn") || has("attn_q");
        if (n.find(".attn_output.") != std::string::npos) return has("attn") || has("attn_out");
        if (n.find(".attn_k.") != std::string::npos || n.find(".attn_v.") != std::string::npos) return has("attn") || has("attn_kv");
        return has("attn");
    }
    if (n.find(".ffn_gate_inp.") != std::string::npos) return has("moe") || has("moe_gate");
    if (n.find(".moe_down_proj.") != std::string::npos || n.find(".moe_up_proj.") != std::string::npos) return has("moe") || has("moe_latent");
    if (n.find(".ffn_up_shexp.") != std::string::npos || n.find(".ffn_down_shexp.") != std::string::npos) return has("moe") || has("moe_shared");
    if ((n.size() > 14 && n.compare(n.size() - 14, 14, ".ffn_up.weight") == 0) ||
        (n.size() > 16 && n.compare(n.size() - 16, 16, ".ffn_down.weight") == 0)) return has("ffn");
    return false;
}

struct RModel {
    Pack pk;
    Pack pk2;
    Model m;
    std::unordered_map<std::string, const Entry*> byname;
    WQ mat(const std::string& n, int fmt, int K, long rows) {
        auto it = pk.map.find(n);
        if (it == pk.map.end()) { fprintf(stderr, "ref: missing %s\n", n.c_str()); exit(1); }
        const Entry& e = it->second;
        int use = fmt;
        if (fmt == F_BF16 && ((int) e.e.fmt == F_FP8 || (int) e.e.fmt == F_Q8_0 || (int) e.e.fmt == F_Q6_0)) use = (int) e.e.fmt;
        if ((int) e.e.fmt != use || (int) e.e.K != K || (int) e.e.rows != rows) { fprintf(stderr, "ref: bad shape %s\n", n.c_str()); exit(1); }
        WQ w; w.fmt = use; w.rows = (int) rows; w.p[0] = e.p0; w.p[1] = e.p1;
        return w;
    }
    const float* vec(const std::string& n, int count) {
        auto it = pk.map.find(n);
        if (it == pk.map.end()) { fprintf(stderr, "ref: missing %s\n", n.c_str()); exit(1); }
        const Entry& e = it->second;
        if ((int) e.e.fmt != F_F32 || (int) e.e.K != count) { fprintf(stderr, "ref: bad vec %s\n", n.c_str()); exit(1); }
        return (const float*) e.p0;
    }
    void load(const char* path) {
        if (!pk.open(path)) { fprintf(stderr, "ref: cannot open %s\n", path); exit(1); }
        const char* pp = getenv("M5_PATCH");
        if (pp && *pp && !pk.open_patch(pp)) { fprintf(stderr, "ref: cannot open patch %s\n", pp); exit(1); }
        const char* pp2 = getenv("M5_PATCH2");
        const char* grp = getenv("M5_UPGRADE");
        if (pp2 && *pp2 && grp && *grp) {
            if (!pk2.open(pp2)) { fprintf(stderr, "ref: cannot open patch2 %s\n", pp2); exit(1); }
            int nu = 0;
            for (auto& kv : pk2.map) {
                if (ref_group_match(kv.first, grp)) { pk.map[kv.first] = kv.second; ++nu; }
            }
            fprintf(stderr, "ref: upgraded %d tensors to patch2 groups [%s]\n", nu, grp);
        }
        Model& M = m;
        M.tok_embd = mat("token_embd.weight", F_BF16, E, VOCAB);
        M.head = mat("output.weight", F_BF16, E, VOCAB);
        M.out_norm = vec("output_norm.weight", E);
        M.out_hc.read = vec("output_wide_read.weight", HC);
        // MTP presence by entries
        if (pk.map.count("mtp.eh_proj.weight")) {
            M.has_mtp = true;
            Mtp& T = M.mtp;
            T.present = true;
            T.eh_proj = mat("mtp.eh_proj.weight", F_BF16, 2 * E, E);
            T.enorm = vec("mtp.enorm.weight", E);
            T.hnorm = vec("mtp.hnorm.weight", E);
            T.shared_head_norm = vec("mtp.shared_head_norm.weight", E);
            T.attn_norm = vec("mtp.attn_norm.weight", E);
            T.ffn_norm = vec("mtp.ffn_norm.weight", E);
            T.pre_exp_norm = vec("mtp.moe_sc_norm.weight", E);
            T.att.q = mat("mtp.attn_q.weight", F_BF16, E, ATT_QD);
            T.att.k = mat("mtp.attn_k.weight", F_BF16, E, ATT_KVD);
            T.att.v = mat("mtp.attn_v.weight", F_BF16, E, ATT_KVD);
            T.att.out = mat("mtp.attn_output.weight", F_BF16, ATT_QD, E);
            T.att.idx_q_norm = vec("mtp.idx_q_norm.weight", E);
            T.att.idx_q_norm_b = vec("mtp.idx_q_norm.bias", E);
            T.att.idx_wq = mat("mtp.idx_wq_b.weight", F_BF16, E, IDX_H * IDX_D);
            T.att.idx_wk = mat("mtp.idx_wk.weight", F_BF16, E, IDX_D);
            T.att.idx_k_norm = vec("mtp.idx_k_norm.weight", IDX_D);
            T.att.idx_k_norm_b = vec("mtp.idx_k_norm.bias", IDX_D);
            T.att.idx_w = mat("mtp.idx_weights.weight", F_BF16, E, IDX_H);
            T.moe.gate_inp = mat("mtp.ffn_gate_inp.weight", F_BF16, E, NEXP);
            T.moe.exp_b = vec("mtp.ffn_exp_probs_b", NEXP);
            T.moe.latent_down = mat("mtp.moe_down_proj.weight", F_BF16, E, LD);
            T.moe.latent_up = mat("mtp.moe_up_proj.weight", F_BF16, LD, E);
            T.moe.routed_norm = vec("mtp.moe_up_norm.weight", LD);
            T.moe.up_exps = mat("mtp.ffn_up_exps.weight", F_MXFP4, LD, (long) NEXP * FF_EXP);
            T.moe.down_exps = mat("mtp.ffn_down_exps.weight", F_MXFP4, FF_EXP, (long) NEXP * LD);
            T.moe.up_shexp = mat("mtp.ffn_up_shexp.weight", F_BF16, E, FF_EXP);
            T.moe.down_shexp = mat("mtp.ffn_down_shexp.weight", F_BF16, FF_EXP, E);
        }
        for (int il = 0; il < NL; ++il) {
            Layer& l = M.L[il];
            bool attn = false, has_ffn = false, moe = false, dense = false;
            std::string bp = "blk." + std::to_string(il) + ".";
            (void) attn; (void) has_ffn; (void) moe; (void) dense;
            // infer from entries
            if (pk.map.count(bp + "attn_q.weight")) attn = true;
            if (pk.map.count(bp + "ffn_up.weight")) { dense = true; has_ffn = true; }
            if (pk.map.count(bp + "ffn_up_exps.weight")) { moe = true; has_ffn = true; }
            l.attn = attn; l.ffn = dense ? 1 : (moe ? 2 : 0);
            l.hc_attn.read = vec(bp + "attn_read.weight", HC);
            l.hc_attn.write = vec(bp + "attn_write.weight", HC);
            l.hc_attn.retain = vec(bp + "attn_retain.weight", HC);
            l.attn_norm = vec(bp + "attn_norm.weight", E);
            if (attn) {
                AttW& A = l.att;
                A.q = mat(bp + "attn_q.weight", F_BF16, E, ATT_QD);
                A.k = mat(bp + "attn_k.weight", F_BF16, E, ATT_KVD);
                A.v = mat(bp + "attn_v.weight", F_BF16, E, ATT_KVD);
                A.out = mat(bp + "attn_output.weight", F_BF16, ATT_QD, E);
                A.idx_q_norm = vec(bp + "idx_q_norm.weight", E);
                A.idx_q_norm_b = vec(bp + "idx_q_norm.bias", E);
                A.idx_wq = mat(bp + "idx_wq_b.weight", F_BF16, E, IDX_H * IDX_D);
                A.idx_wk = mat(bp + "idx_wk.weight", F_BF16, E, IDX_D);
                A.idx_k_norm = vec(bp + "idx_k_norm.weight", IDX_D);
                A.idx_k_norm_b = vec(bp + "idx_k_norm.bias", IDX_D);
                A.idx_w = mat(bp + "idx_weights.weight", F_BF16, E, IDX_H);
            } else {
                GdnW& g = l.gdn;
                g.q = mat(bp + "gdp_q.weight", F_BF16, E, GDN_QD);
                g.k = mat(bp + "gdp_k.weight", F_BF16, E, GDN_KD);
                g.v = mat(bp + "gdp_v.weight", F_BF16, E, GDN_VD);
                g.decay = mat(bp + "gdp_decay.weight", F_BF16, E, GDN_H);
                g.beta = mat(bp + "gdp_beta.weight", F_BF16, E, GDN_BETA);
                g.gate = mat(bp + "gdp_gate.weight", F_BF16, E, GDN_OUT);
                g.out = mat(bp + "gdp_out.weight", F_BF16, GDN_OUT, E);
                g.q_conv = vec(bp + "gdp_q_conv.weight", GDN_QD * 4);
                g.k_conv = vec(bp + "gdp_k_conv.weight", GDN_KD * 4);
                g.v_conv = vec(bp + "gdp_v_conv.weight", GDN_VD * 4);
                g.a = vec(bp + "gdp_a_log.weight", GDN_H);
                g.dt_bias = vec(bp + "gdp_dt_bias.weight", GDN_H);
                g.o_norm = vec(bp + "gdp_o_norm.weight", GDN_OUT);
            }
            if (has_ffn) {
                l.hc_ffn.read = vec(bp + "ffn_read.weight", HC);
                l.hc_ffn.write = vec(bp + "ffn_write.weight", HC);
                l.hc_ffn.retain = vec(bp + "ffn_retain.weight", HC);
                l.ffn_norm = vec(bp + "ffn_norm.weight", E);
                if (dense) {
                    l.ffn_up = mat(bp + "ffn_up.weight", F_BF16, E, FF_DENSE);
                    l.ffn_down = mat(bp + "ffn_down.weight", F_BF16, FF_DENSE, E);
                } else {
                    l.hc_moe.read = vec(bp + "moe_sc_read.weight", HC);
                    l.pre_exp_norm = vec(bp + "moe_sc_norm.weight", E);
                    MoeW& W = l.moe;
                    W.gate_inp = mat(bp + "ffn_gate_inp.weight", F_BF16, E, NEXP);
                    W.exp_b = vec(bp + "ffn_exp_probs_b", NEXP);
                    W.latent_down = mat(bp + "moe_down_proj.weight", F_BF16, E, LD);
                    W.latent_up = mat(bp + "moe_up_proj.weight", F_BF16, LD, E);
                    W.routed_norm = vec(bp + "moe_up_norm.weight", LD);
                    W.up_exps = mat(bp + "ffn_up_exps.weight", F_MXFP4, LD, (long) NEXP * FF_EXP);
                    W.down_exps = mat(bp + "ffn_down_exps.weight", F_MXFP4, FF_EXP, (long) NEXP * LD);
                    W.up_shexp = mat(bp + "ffn_up_shexp.weight", F_BF16, E, FF_EXP);
                    W.down_shexp = mat(bp + "ffn_down_shexp.weight", F_BF16, FF_EXP, E);
                }
            }
        }
    }
};

// ---------------------------------------------------------------- math helpers
inline float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
inline float siluf(float x) { return x * sigmoidf(x); }
inline float softplusf(float x) { return x > 20.f ? x : log1pf(expf(x)); }
inline float logsigf(float x) { return x >= 0.f ? -log1pf(expf(-x)) : x - log1pf(expf(x)); }
inline float sqrelu(float v) { v = SQRELU_CLAMP * tanhf(v / SQRELU_CLAMP); return v > 0.f ? v * v : 0.f; }
inline float bf2f(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }
inline float e8m0(uint32_t e) { if (e == 0) { uint32_t u = 0x00400000u; float f; memcpy(&f, &u, 4); return f; } uint32_t u = e << 23; float f; memcpy(&f, &u, 4); return f; }
static const float E2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// y[rows] = W @ x, double accumulation for matrices; vectors
void matvec(const WQ& w, const float* x, float* y, long row0, long nrows) {
    const int K = (w.fmt == F_F32) ? (int) w.rows /*unused*/ : 0;
    (void) K;
    if (nrows < 0) nrows = w.rows - row0;
    if (w.fmt == F_BF16) {
        const uint16_t* base = (const uint16_t*) w.p[0];
        const int KK = (int) (w.rows > 0 ? 0 : 0);
        (void) KK;
        // K is passed via w_ K? callers pass concrete K through wrapper below
        (void) base;
    }
    (void) y;
}

struct Ctx {
    RModel& R;
    int max_len = 0;
    struct GState { std::vector<float> S, hist; };
    struct AState { std::vector<float> k, v, idx, qsel; };
    std::vector<GState> gs;
    std::vector<AState> as;
    struct MState { std::vector<float> k, v, idx; int pos = 0; float last_h[E]; } ms;
    std::vector<float> last_h;
    explicit Ctx(RModel& r) : R(r) {
        gs.resize(NL); as.resize(NL); last_h.assign(E, 0.f);
        memset(ms.last_h, 0, sizeof ms.last_h);
    }
    void init(int len) {
        max_len = len;
        for (int il = 0; il < NL; ++il) {
            if (!R.m.L[il].attn) {
                gs[il].S.assign(GDN_H * GDN_QK_D * GDN_V_D, 0.f);
                gs[il].hist.assign(GDN_CH * 3, 0.f);
            } else {
                as[il].k.assign((size_t) len * ATT_KVD, 0.f);
                as[il].v.assign((size_t) len * ATT_KVD, 0.f);
                as[il].idx.assign((size_t) len * IDX_D, 0.f);
            }
        }
        if (R.m.has_mtp) {
            ms.k.assign((size_t) len * ATT_KVD, 0.f);
            ms.v.assign((size_t) len * ATT_KVD, 0.f);
            ms.idx.assign((size_t) len * IDX_D, 0.f);
            ms.pos = 0;
        }
    }
};

// matrix-vector with K explicit (works for BF16 / MXFP4 / F32 / Q8_0)
void mv(const WQ& w, int K, const float* x, float* y, long row0 = 0, long nr = -1) {
    if (nr < 0) nr = w.rows - row0;
    if (w.fmt == F_BF16) {
        const uint16_t* base = (const uint16_t*) w.p[0] + (size_t) row0 * K;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            const uint16_t* wr = base + (size_t) r * K;
            double acc = 0.0;
            long k = 0;
            for (; k + 8 <= K; k += 8) {
                acc += (double) bf2f(wr[k + 0]) * x[k + 0] + (double) bf2f(wr[k + 1]) * x[k + 1]
                     + (double) bf2f(wr[k + 2]) * x[k + 2] + (double) bf2f(wr[k + 3]) * x[k + 3]
                     + (double) bf2f(wr[k + 4]) * x[k + 4] + (double) bf2f(wr[k + 5]) * x[k + 5]
                     + (double) bf2f(wr[k + 6]) * x[k + 6] + (double) bf2f(wr[k + 7]) * x[k + 7];
            }
            for (; k < K; ++k) acc += (double) bf2f(wr[k]) * x[k];
            y[r] = (float) acc;
        }
    } else if (w.fmt == F_MXFP4) {
        const uint8_t* cp = (const uint8_t*) w.p[0] + (size_t) row0 * (K / 2);
        const uint8_t* sp = (const uint8_t*) w.p[1] + (size_t) row0 * (K / 32);
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            const uint8_t* cr = cp + (size_t) r * (K / 2);
            const uint8_t* sr = sp + (size_t) r * (K / 32);
            double acc = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double sc = e8m0(sr[b]);
                double s = 0.0;
                const uint8_t* q = cr + b * 16;
                const float* xb = x + b * 32;
                for (int j = 0; j < 16; ++j) {
                    s += (double) E2M1[q[j] & 15] * xb[2 * j] + (double) E2M1[q[j] >> 4] * xb[2 * j + 1];
                }
                acc += sc * s;
            }
            y[r] = (float) acc;
        }
    } else if (w.fmt == F_Q8_0) {
        const int8_t* cp = (const int8_t*) w.p[0] + (size_t) row0 * K;
        const uint16_t* sp = (const uint16_t*) w.p[1] + (size_t) row0 * (K / 32);
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            const int8_t* cr = cp + (size_t) r * K;
            const uint16_t* sr = sp + (size_t) r * (K / 32);
            double acc = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double sc = m5q::f16_to_f32(sr[b]);
                double s = 0.0;
                const int8_t* c = cr + (size_t) b * 32;
                const float* xb = x + b * 32;
                for (int j = 0; j < 32; ++j) s += (double) c[j] * xb[j];
                acc += sc * s;
            }
            y[r] = (float) acc;
        }
    } else if (w.fmt == F_Q6_0) {
        const uint8_t* cp = (const uint8_t*) w.p[0] + (size_t) row0 * (K / 32) * 24;
        const uint16_t* sp = (const uint16_t*) w.p[1] + (size_t) row0 * (K / 32);
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            const uint8_t* cr = cp + (size_t) r * (K / 32) * 24;
            const uint16_t* sr = sp + (size_t) r * (K / 32);
            double acc = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double sc = m5q::f16_to_f32(sr[b]);
                double s = 0.0;
                const uint8_t* grp = cr + (size_t) b * 24;
                const float* xb = x + b * 32;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t pk = (uint32_t) grp[3 * g] | ((uint32_t) grp[3 * g + 1] << 8) | ((uint32_t) grp[3 * g + 2] << 16);
                    for (int j = 0; j < 4; ++j) {
                        int v = (int) ((pk >> (6 * j)) & 63u);
                        if (v >= 32) v -= 64;
                        s += (double) v * xb[g * 4 + j];
                    }
                }
                acc += sc * s;
            }
            y[r] = (float) acc;
        }
    } else if (w.fmt == F_FP8) {
        const uint8_t* cp = (const uint8_t*) w.p[0] + (size_t) row0 * K;
        const uint16_t* sp = (const uint16_t*) w.p[1] + (size_t) row0 * (K / 32);
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            const uint8_t* cr = cp + (size_t) r * K;
            const uint16_t* sr = sp + (size_t) r * (K / 32);
            double acc = 0.0;
            for (int b = 0; b < K / 32; ++b) {
                const double sc = m5q::f16_to_f32(sr[b]);
                double s = 0.0;
                const uint8_t* c = cr + (size_t) b * 32;
                const float* xb = x + b * 32;
                for (int j = 0; j < 32; ++j) s += (double) m5q::fp8_decode(c[j]) * xb[j];
                acc += sc * s;
            }
            y[r] = (float) acc;
        }
    } else if (w.fmt == F_F32) {
        const float* base = (const float*) w.p[0] + (size_t) row0 * K;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (long r = 0; r < nr; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double) base[(size_t) r * K + k] * x[k];
            y[r] = (float) acc;
        }
    } else { fprintf(stderr, "mv: unsupported fmt %d\n", w.fmt); exit(1); }
}

void rmsnorm(const float* x, int n, const float* w, float eps, float* y) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float inv = 1.f / sqrtf((float) (ss / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.f);
}
void layernorm_wb(const float* x, int n, const float* w, const float* b, float eps, float* y) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) { double d = x[i] - mean; var += d * d; }
    const float inv = 1.f / sqrtf((float) (var / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = (float) (((x[i] - (float) mean) * inv) * w[i] + b[i]);
}

void wr_read(const float* R, const float* rlog, const float* norm, float* out) {
    const float wk[3] = {sigmoidf(rlog[0]), sigmoidf(rlog[1]), sigmoidf(rlog[2])};
    float tmp[E];
    for (int e = 0; e < E; ++e) tmp[e] = wk[0] * R[e] + wk[1] * R[E + e] + wk[2] * R[2 * E + e];
    rmsnorm(tmp, E, norm, EPS, out);
}
void wr_write(float* R, const float* u, const float* wlog, const float* tlog) {
    const float wk[3] = {2.f * sigmoidf(wlog[0]), 2.f * sigmoidf(wlog[1]), 2.f * sigmoidf(wlog[2])};
    const float g[3] = {1.f - MAX_FORGET * sigmoidf(-tlog[0]), 1.f - MAX_FORGET * sigmoidf(-tlog[1]), 1.f - MAX_FORGET * sigmoidf(-tlog[2])};
    for (int k = 0; k < 3; ++k)
        for (int e = 0; e < E; ++e) R[k * E + e] = g[k] * R[k * E + e] + wk[k] * u[e];
}

void embed_row(const WQ& emb, int tok, float* out) {
    if (emb.fmt == F_Q8_0) {
        const int8_t* cr = (const int8_t*) emb.p[0] + (size_t) tok * E;
        const uint16_t* sr = (const uint16_t*) emb.p[1] + (size_t) tok * (E / 32);
        for (int e = 0; e < E; ++e) out[e] = (float) cr[e] * m5q::f16_to_f32(sr[e >> 5]);
    } else if (emb.fmt == F_Q6_0) {
        const uint8_t* cr = (const uint8_t*) emb.p[0] + (size_t) tok * (E / 32) * 24;
        const uint16_t* sr = (const uint16_t*) emb.p[1] + (size_t) tok * (E / 32);
        for (int b = 0; b < E / 32; ++b) {
            const float sc = m5q::f16_to_f32(sr[b]);
            const uint8_t* grp = cr + (size_t) b * 24;
            for (int g = 0; g < 8; ++g) {
                const uint32_t pk = (uint32_t) grp[3 * g] | ((uint32_t) grp[3 * g + 1] << 8) | ((uint32_t) grp[3 * g + 2] << 16);
                for (int j = 0; j < 4; ++j) {
                    int v = (int) ((pk >> (6 * j)) & 63u);
                    if (v >= 32) v -= 64;
                    out[b * 32 + g * 4 + j] = (float) v * sc;
                }
            }
        }
    } else if (emb.fmt == F_FP8) {
        const uint8_t* cr = (const uint8_t*) emb.p[0] + (size_t) tok * E;
        const uint16_t* sr = (const uint16_t*) emb.p[1] + (size_t) tok * (E / 32);
        for (int e = 0; e < E; ++e) out[e] = m5q::fp8_decode(cr[e]) * m5q::f16_to_f32(sr[e >> 5]);
    } else {
        const uint16_t* row = (const uint16_t*) emb.p[0] + (size_t) tok * E;
        for (int e = 0; e < E; ++e) out[e] = bf2f(row[e]);
    }
}

void moe_forward(const MoeW& W, const float* rx, const float* x, float* out) {
    float logits[NEXP];
    mv(W.gate_inp, E, rx, logits);
    std::vector<int> idx(NEXP);
    for (int e = 0; e < NEXP; ++e) idx[e] = e;
    std::vector<float> sc(NEXP);
    for (int e = 0; e < NEXP; ++e) sc[e] = sigmoidf(logits[e]) + W.exp_b[e];
    std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) {
        if (sc[a] != sc[b]) return sc[a] > sc[b];
        return a < b;
    });
    int sel[TOPK]; float ls[TOPK], mx = -INFINITY;
    for (int k = 0; k < TOPK; ++k) { sel[k] = idx[k]; ls[k] = logsigf(logits[sel[k]]); if (ls[k] > mx) mx = ls[k]; }
    double denom = 0.0; double ev[TOPK];
    for (int k = 0; k < TOPK; ++k) { ev[k] = expf(ls[k] - mx); denom += ev[k]; }
    float wts[TOPK];
    for (int k = 0; k < TOPK; ++k) wts[k] = (float) ((double) ROUTED_SCALE * ev[k] / denom);
    float latent[LD];
    mv(W.latent_down, E, rx, latent);
    float acc[LD] = {0};
    for (int k = 0; k < TOPK; ++k) {
        const long e = sel[k];
        float h[FF_EXP], y[LD];
        mv(W.up_exps, LD, latent, h, e * FF_EXP, FF_EXP);
        for (int i = 0; i < FF_EXP; ++i) h[i] = sqrelu(h[i]);
        mv(W.down_exps, FF_EXP, h, y, e * LD, LD);
        for (int i = 0; i < LD; ++i) acc[i] += wts[k] * y[i];
    }
    float rn[LD], routed[E], shh[FF_EXP], sh[E];
    rmsnorm(acc, LD, W.routed_norm, EPS, rn);
    mv(W.latent_up, LD, rn, routed);
    mv(W.up_shexp, E, x, shh);
    for (int i = 0; i < FF_EXP; ++i) shh[i] = sqrelu(shh[i]);
    mv(W.down_shexp, FF_EXP, shh, sh);
    for (int i = 0; i < E; ++i) out[i] = routed[i] + sh[i];
}

// attention for one row; returns after updating KV/idx cache at pos; if want_out compute output
void attn_layer(const AttW& A, std::vector<float>& kvk, std::vector<float>& kvv, std::vector<float>& idxk,
                int pos, const float* x, float* out, bool want_out) {
    float q[ATT_QD], k[ATT_KVD], v[ATT_KVD];
    float qin[E], idx_q[IDX_H * IDX_D], idx_kr[IDX_D], idx_k[IDX_D], idx_w[IDX_H];
    mv(A.q, E, x, q);
    mv(A.k, E, x, k);
    mv(A.v, E, x, v);
    layernorm_wb(x, E, A.idx_q_norm, A.idx_q_norm_b, IDX_EPS, qin);
    mv(A.idx_wq, E, qin, idx_q);
    mv(A.idx_wk, E, x, idx_kr);
    mv(A.idx_w, E, x, idx_w);
    layernorm_wb(idx_kr, IDX_D, A.idx_k_norm, A.idx_k_norm_b, IDX_EPS, idx_k);
    for (int i = 0; i < ATT_KVD; ++i) { kvk[(size_t) pos * ATT_KVD + i] = k[i]; kvv[(size_t) pos * ATT_KVD + i] = v[i]; }
    for (int i = 0; i < IDX_D; ++i) idxk[(size_t) pos * IDX_D + i] = idx_k[i];
    if (!want_out) return;
    std::vector<int> sel;
    const int nvis = pos + 1;
    if (nvis > IDX_TOPK) {
        const float wscale = 1.f / sqrtf((float) (IDX_D * IDX_H));
        std::vector<std::pair<float, int>> scores(nvis);
        for (int j = 0; j < nvis; ++j) {
            const float* kj = idxk.data() + (size_t) j * IDX_D;
            float sc = 0.f;
            for (int h = 0; h < IDX_H; ++h) {
                double dot = 0.0;
                const float* qh = idx_q + h * IDX_D;
                for (int d = 0; d < IDX_D; ++d) dot += (double) qh[d] * kj[d];
                if (dot > 0.0) sc += idx_w[h] * wscale * (float) dot;
            }
            scores[j] = {sc, j};
        }
        std::partial_sort(scores.begin(), scores.begin() + IDX_TOPK, scores.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        sel.resize(IDX_TOPK);
        for (int i = 0; i < IDX_TOPK; ++i) sel[i] = scores[i].second;
    } else {
        sel.resize(nvis);
        for (int j = 0; j < nvis; ++j) sel[j] = j;
    }
    float o[ATT_QD];
    const int nsel = (int) sel.size();
    std::vector<float> scores(nsel);
    const float scale = 1.f / 16.f;
    for (int h = 0; h < ATT_H; ++h) {
        const float* qh = q + h * ATT_D;
        float mx = -INFINITY;
        for (int s = 0; s < nsel; ++s) {
            const float* kj = kvk.data() + (size_t) sel[s] * ATT_KVD;
            double dot = 0.0;
            for (int d = 0; d < ATT_D; ++d) dot += (double) qh[d] * kj[d];
            scores[s] = (float) dot * scale;
            if (scores[s] > mx) mx = scores[s];
        }
        double denom = 0.0;
        for (int s = 0; s < nsel; ++s) { scores[s] = expf(scores[s] - mx); denom += scores[s]; }
        float* oh = o + h * ATT_D;
        for (int d = 0; d < ATT_D; ++d) oh[d] = 0.f;
        for (int s = 0; s < nsel; ++s) {
            const float p = (float) ((double) scores[s] / denom);
            const float* vj = kvv.data() + (size_t) sel[s] * ATT_KVD;
            for (int d = 0; d < ATT_D; ++d) oh[d] += p * vj[d];
        }
    }
    mv(A.out, ATT_QD, o, out);
}

void gdn_layer(const GdnW& g, Ctx::GState& st, const float* x, float* out) {
    float qraw[GDN_QD], kraw[GDN_KD], vraw[GDN_VD], dec[GDN_H], bet[GDN_BETA], gate[GDN_OUT];
    mv(g.q, E, x, qraw);
    mv(g.k, E, x, kraw);
    mv(g.v, E, x, vraw);
    mv(g.decay, E, x, dec);
    mv(g.beta, E, x, bet);
    mv(g.gate, E, x, gate);
    float* conv = new float[GDN_CH];
    float* q = conv; float* k = conv + GDN_QD; float* v = conv + GDN_QD + GDN_KD;
    auto step_conv = [&](const float* raw, const float* w, float* dst, int C) {
        for (int c = 0; c < C; ++c) {
            const float* wc = w + c * 4;
            float* h = st.hist.data() + (size_t) (conv - (conv)) * 0 + 0; // placeholder
            (void) h;
            (void) wc; (void) dst; (void) raw;
        }
    };
    (void) step_conv;
    // conv per channel over one row (history is per channel in st.hist[c*3..])
    for (int c = 0; c < GDN_CH; ++c) {
        const float* wc;
        float xv;
        if (c < GDN_QD) { wc = g.q_conv + c * 4; xv = qraw[c]; }
        else if (c < GDN_QD + GDN_KD) { wc = g.k_conv + (c - GDN_QD) * 4; xv = kraw[c - GDN_QD]; }
        else { wc = g.v_conv + (c - GDN_QD - GDN_KD) * 4; xv = vraw[c - GDN_QD - GDN_KD]; }
        float* h = st.hist.data() + c * 3;
        const float s = wc[0] * h[0] + wc[1] * h[1] + wc[2] * h[2] + wc[3] * xv;
        conv[c] = siluf(s);
        h[0] = h[1]; h[1] = h[2]; h[2] = xv;
    }
    // l2 normalise q/k
    for (int h = 0; h < 24; ++h) {
        float* qh = q + h * 128;
        double ss = 0.0; for (int d = 0; d < 128; ++d) ss += (double) qh[d] * qh[d];
        const float inv = (1.f / sqrtf((float) ss + 1e-6f)) * (1.f / sqrtf(128.f));
        for (int d = 0; d < 128; ++d) qh[d] *= inv;
        for (int u = 0; u < 3; ++u) {
            float* kh = k + (h * 3 + u) * 128;
            double ks = 0.0; for (int d = 0; d < 128; ++d) ks += (double) kh[d] * kh[d];
            const float kinv = 1.f / sqrtf((float) ks + 1e-6f);
            for (int d = 0; d < 128; ++d) kh[d] *= kinv;
        }
    }
    float o[GDN_OUT];
    for (int h = 0; h < 24; ++h) {
        const float ld = -(float) expf(g.a[h]) * softplusf(dec[h] + g.dt_bias[h]);
        const float gd = expf(ld);
        float* S = st.S.data() + (size_t) h * 128 * 64;
        for (int i = 0; i < 128 * 64; ++i) S[i] *= gd;
        for (int u = 0; u < 3; ++u) {
            const float bu = sigmoidf(bet[h * 3 + u]);
            const float* ku = k + (h * 3 + u) * 128;
            const float* vu = v + (h * 3 + u) * 64;
            for (int j = 0; j < 64; ++j) {
                double vp = 0.0;
                for (int i = 0; i < 128; ++i) vp += (double) S[i * 64 + j] * ku[i];
                const float diff = bu * (vu[j] - (float) vp);
                for (int i = 0; i < 128; ++i) S[i * 64 + j] += ku[i] * diff;
            }
        }
        const float* qh = q + h * 128;
        for (int j = 0; j < 64; ++j) {
            double acc = 0.0;
            for (int i = 0; i < 128; ++i) acc += (double) S[i * 64 + j] * qh[i];
            o[h * 64 + j] = (float) acc * siluf(gate[h * 64 + j]);
        }
        double ss = 0.0;
        for (int j = 0; j < 64; ++j) ss += (double) o[h * 64 + j] * o[h * 64 + j];
        const float inv = 1.f / sqrtf((float) (ss / 64.0) + EPS);
        for (int j = 0; j < 64; ++j) o[h * 64 + j] = o[h * 64 + j] * inv * g.o_norm[h * 64 + j];
    }
    delete[] conv;
    mv(g.out, GDN_OUT, o, out);
}

// returns logits (allocated V,) and stores final normalized hidden h
void forward_token(Ctx& C, int tok, int pos, float* logits, float* hout) {
    RModel& R = C.R;
    Model& M = R.m;
    float stream[HC * E];
    float e0[E];
    embed_row(M.tok_embd, tok, e0);
    for (int k = 0; k < HC; ++k) memcpy(stream + k * E, e0, sizeof e0);
    for (int il = 0; il < NL; ++il) {
        const Layer& l = M.L[il];
        float R_in[HC * E];
        if (l.ffn == 2) memcpy(R_in, stream, sizeof stream);
        float xn[E], u[E];
        wr_read(stream, l.hc_attn.read, l.attn_norm, xn);
        if (!l.attn) {
            gdn_layer(l.gdn, C.gs[il], xn, u);
        } else {
            attn_layer(l.att, C.as[il].k, C.as[il].v, C.as[il].idx, pos, xn, u, true);
        }
        wr_write(stream, u, l.hc_attn.write, l.hc_attn.retain);
        if (l.ffn > 0) {
            float xf[E];
            wr_read(stream, l.hc_ffn.read, l.ffn_norm, xf);
            if (l.ffn == 1) {
                float h[FF_DENSE];
                mv(l.ffn_up, E, xf, h);
                for (int i = 0; i < FF_DENSE; ++i) h[i] = sqrelu(h[i]);
                mv(l.ffn_down, FF_DENSE, h, u);
            } else {
                float rx[E];
                wr_read(R_in, l.hc_moe.read, l.pre_exp_norm, rx);
                moe_forward(l.moe, rx, xf, u);
            }
            wr_write(stream, u, l.hc_ffn.write, l.hc_ffn.retain);
        }
    }
    float h[E];
    wr_read(stream, M.out_hc.read, M.out_norm, h);
    if (hout) memcpy(hout, h, sizeof h);
    mv(M.head, E, h, logits);
    C.last_h.assign(h, h + E);
}

// MTP draft: given trunk hidden h at pos-1 and token tok, write MTP KV at ms.pos and return logits
void mtp_forward(Ctx& C, const float* h_trunk, int tok, float* logits, bool head, bool append_only) {
    RModel& R = C.R;
    const Mtp& T = R.m.mtp;
    if (!T.present) { fprintf(stderr, "ref: no MTP\n"); exit(1); }
    float e[E], hn[E], cat[2 * E], x[E], rx[E], xn[E];
    embed_row(R.m.tok_embd, tok, e);
    rmsnorm(e, E, T.enorm, EPS, e);
    rmsnorm(h_trunk, E, T.hnorm, EPS, hn);
    for (int i = 0; i < E; ++i) { cat[i] = e[i]; cat[E + i] = hn[i]; }
    mv(T.eh_proj, 2 * E, cat, x);
    rmsnorm(x, E, T.attn_norm, EPS, xn);
    if (!append_only) rmsnorm(x, E, T.pre_exp_norm, EPS, rx);
    float q[ATT_QD], k[ATT_KVD], v[ATT_KVD];
    mv(T.att.k, E, xn, k);
    mv(T.att.v, E, xn, v);
    float idx_kr[IDX_D], idx_k[IDX_D];
    mv(T.att.idx_wk, E, xn, idx_kr);
    layernorm_wb(idx_kr, IDX_D, T.att.idx_k_norm, T.att.idx_k_norm_b, IDX_EPS, idx_k);
    const int mp = C.ms.pos;
    for (int i = 0; i < ATT_KVD; ++i) { C.ms.k[(size_t) mp * ATT_KVD + i] = k[i]; C.ms.v[(size_t) mp * ATT_KVD + i] = v[i]; }
    for (int i = 0; i < IDX_D; ++i) C.ms.idx[(size_t) mp * IDX_D + i] = idx_k[i];
    if (append_only) { C.ms.pos++; return; }
    float qin[E], idx_q[IDX_H * IDX_D], idx_w[IDX_H];
    mv(T.att.q, E, xn, q);
    layernorm_wb(xn, E, T.att.idx_q_norm, T.att.idx_q_norm_b, IDX_EPS, qin);
    mv(T.att.idx_wq, E, qin, idx_q);
    mv(T.att.idx_w, E, xn, idx_w);
    // attention over 0..mp (dense or sparse top-k)
    std::vector<int> sel;
    const int nvis = mp + 1;
    if (nvis > IDX_TOPK) {
        const float wscale = 1.f / sqrtf((float) (IDX_D * IDX_H));
        std::vector<std::pair<float, int>> scores(nvis);
        for (int j = 0; j < nvis; ++j) {
            const float* kj = C.ms.idx.data() + (size_t) j * IDX_D;
            float sc = 0.f;
            for (int h = 0; h < IDX_H; ++h) {
                double dot = 0.0;
                const float* qh = idx_q + h * IDX_D;
                for (int d = 0; d < IDX_D; ++d) dot += (double) qh[d] * kj[d];
                if (dot > 0.0) sc += idx_w[h] * wscale * (float) dot;
            }
            scores[j] = {sc, j};
        }
        std::partial_sort(scores.begin(), scores.begin() + IDX_TOPK, scores.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        sel.resize(IDX_TOPK);
        for (int i = 0; i < IDX_TOPK; ++i) sel[i] = scores[i].second;
    } else { sel.resize(nvis); for (int j = 0; j < nvis; ++j) sel[j] = j; }
    float o[ATT_QD];
    const int nsel = (int) sel.size();
    std::vector<float> scv(nsel);
    for (int h = 0; h < ATT_H; ++h) {
        const float* qh = q + h * ATT_D;
        float mx = -INFINITY;
        for (int s = 0; s < nsel; ++s) {
            const float* kj = C.ms.k.data() + (size_t) sel[s] * ATT_KVD;
            double dot = 0.0;
            for (int d = 0; d < ATT_D; ++d) dot += (double) qh[d] * kj[d];
            scv[s] = (float) dot / 16.f;
            if (scv[s] > mx) mx = scv[s];
        }
        double denom = 0.0;
        for (int s = 0; s < nsel; ++s) { scv[s] = expf(scv[s] - mx); denom += scv[s]; }
        float* oh = o + h * ATT_D;
        for (int d = 0; d < ATT_D; ++d) oh[d] = 0.f;
        for (int s = 0; s < nsel; ++s) {
            const float p = (float) ((double) scv[s] / denom);
            const float* vj = C.ms.v.data() + (size_t) sel[s] * ATT_KVD;
            for (int d = 0; d < ATT_D; ++d) oh[d] += p * vj[d];
        }
    }
    float y[E];
    mv(T.att.out, ATT_QD, o, y);
    for (int i = 0; i < E; ++i) x[i] += y[i];
    if (head) {
        rmsnorm(x, E, T.ffn_norm, EPS, xn);
        float mo[E];
        moe_forward(T.moe, rx, xn, mo);
        for (int i = 0; i < E; ++i) x[i] += mo[i];
    }
    C.ms.pos++;
    if (head) {
        rmsnorm(x, E, T.shared_head_norm, EPS, xn);
        mv(R.m.head, E, xn, logits);
    }
}

std::vector<int> parse_csv(const char* s) {
    std::vector<int> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e; long x = strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int) x); s = e;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <packed.m5pk> [--tokens-csv LIST | --tokens FILE] [--logits-out F] [--gen N] [--mtp-test] [--mtp-ref-out F]\n", argv[0]); return 1; }
    const char* path = argv[1];
    std::vector<int> prompt;
    std::string logits_out, mtp_out;
    int gen = 0; bool mtp_test = false; int mtp_tok = -1; int mtp_hpos = -1;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--tokens-csv")) prompt = parse_csv(argv[++i]);
        else if (!strcmp(argv[i], "--tokens")) {
            FILE* f = fopen(argv[++i], "rb");
            if (!f) { perror("tokens"); return 1; }
            fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
            prompt.resize((size_t) n / 4); fread(prompt.data(), 4, prompt.size(), f); fclose(f);
        } else if (!strcmp(argv[i], "--logits-out")) logits_out = argv[++i];
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp-test")) mtp_test = true;
        else if (!strcmp(argv[i], "--mtp-tok")) mtp_tok = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp-ref-out")) mtp_out = argv[++i];
    }
    auto t0 = std::chrono::steady_clock::now();
    RModel R;
    R.load(path);
    fprintf(stderr, "ref: loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    Ctx C(R);
    C.init((int) prompt.size() + gen + 4);
    std::vector<float> logits(VOCAB);
    FILE* fo = logits_out.empty() ? nullptr : fopen(logits_out.c_str(), "wb");
    std::vector<int> generated;
    for (size_t i = 0; i < prompt.size(); ++i) {
        float h[E];
        forward_token(C, prompt[i], (int) i, logits.data(), h);
        if (fo) fwrite(logits.data(), 4, VOCAB, fo);
        int am = 0; for (int v = 1; v < VOCAB; ++v) if (logits[v] > logits[am]) am = v;
        fprintf(stderr, "ref pos %zu tok %d -> argmax %d logit %.4f\n", i, prompt[i], am, logits[am]);
    }
    if (fo) fclose(fo);
    int pending0 = 0; for (int v = 1; v < VOCAB; ++v) if (logits[v] > logits[pending0]) pending0 = v;
    if (mtp_test) {
        if (!R.m.has_mtp) { fprintf(stderr, "ref: no MTP block\n"); return 1; }
        int pending = 0; for (int v = 1; v < VOCAB; ++v) if (logits[v] > logits[pending]) pending = v;
        const int tok_use = mtp_tok >= 0 ? mtp_tok : pending;
        std::vector<float> ml(VOCAB);
        mtp_forward(C, C.last_h.data(), tok_use, ml.data(), true, false);
        int am = 0; for (int v = 1; v < VOCAB; ++v) if (ml[v] > ml[am]) am = v;
        fprintf(stderr, "ref MTP draft tok %d -> argmax %d logit %.4f\n", tok_use, am, ml[am]);
        if (!mtp_out.empty()) { FILE* fm = fopen(mtp_out.c_str(), "wb"); if (fm) { fwrite(ml.data(), 4, VOCAB, fm); fclose(fm); } }
    }
    if (gen > 0) {
        int last = pending0;
        generated.push_back(last);
        for (int g = 1; g < gen; ++g) {
            float h[E];
            forward_token(C, last, (int) prompt.size() + g - 1, logits.data(), h);
            int am = 0; for (int v = 1; v < VOCAB; ++v) if (logits[v] > logits[am]) am = v;
            generated.push_back(am); last = am;
            fprintf(stderr, "ref gen %d -> %d\n", g, am);
        }
    }
    if (!generated.empty()) {
        printf("gen:");
        for (int t : generated) printf(" %d", t);
        printf("\n");
    }
    return 0;
}
