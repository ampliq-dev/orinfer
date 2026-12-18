// m5_model.cu — Mistral 5 Nano loader. Reads either the official Hugging Face safetensors shards
// (host mmap + H2D copy, vectors widened BF16->F32, routed experts stacked from per-expert U8 files)
// or the packed engine file (M5PK, already in device plane layout, loaded through an O_DIRECT staging
// buffer so the 55 GiB file does not fill the page cache on Orin).
#include "m5_hf.h"
#include "m5_model.h"
#include "m5_pack.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <unordered_map>
#include <memory>

namespace m5 {

namespace {

struct Arena {
    uint8_t* base = nullptr; size_t off = 0, cap = 0;
    template <class T> T* take(size_t bytes) {
        off = (off + 255) & ~size_t(255);
        T* p = reinterpret_cast<T*>(base ? base + off : nullptr);
        off += bytes;
        if (base && off > cap) { fprintf(stderr, "arena overflow\n"); exit(1); }
        return p;
    }
};

struct PEntry {
    PackEntry e;
};

struct Planner {
    bool packed = false;
    bool direct = false;
    const std::unordered_map<std::string, PEntry>* pdir = nullptr;
    const std::unordered_map<std::string, PEntry>* patch = nullptr;
    const m5st::Dir* st = nullptr;
    const std::unordered_map<std::string, m5hf::TensorSpec>* specs = nullptr;
    Arena& A;
    std::vector<TensorRec>& recs;

    Planner(Arena& A_, std::vector<TensorRec>& r_) : A(A_), recs(r_) {}

    WQ take_wq(int f, size_t R, size_t K) {
        WQ w; w.fmt = f; w.rows = (int) R;
        size_t b[4]; plane_bytes(f, R, K, b);
        for (int i = 0; i < 4; ++i) w.p[i] = b[i] ? A.take<uint8_t>(b[i]) : nullptr;
        return w;
    }
    const PEntry* find_entry(const std::string& name) const {
        if (patch) { auto pit = patch->find(name); if (pit != patch->end()) return &pit->second; }
        auto it = pdir->find(name);
        if (it == pdir->end()) return nullptr;
        return &it->second;
    }
    void check_packed(const std::string& name, int fmt, int K, long rows) const {
        const PEntry* pat = find_entry(name);
        if (!pat) { fprintf(stderr, "packed file: missing tensor %s\n", name.c_str()); exit(1); }
        const PackEntry& e = pat->e;
        if ((int) e.fmt != fmt || (int) e.K != K || (int) e.rows != rows) {
            fprintf(stderr, "packed file: %s is fmt %s K %u rows %llu, expected %s K %d rows %ld\n", name.c_str(),
                    fmt_name(e.fmt), e.K, (unsigned long long) e.rows, fmt_name(fmt), K, rows);
            exit(1);
        }
        size_t b[4]; plane_bytes(fmt, (size_t) rows, (size_t) K, b);
        if (e.bytes0 != b[0] || e.bytes1 != b[1]) {
            fprintf(stderr, "packed file: %s plane bytes %llu/%llu, expected %zu/%zu\n", name.c_str(),
                    (unsigned long long) e.bytes0, (unsigned long long) e.bytes1, b[0], b[1]);
            exit(1);
        }
    }
    void check_direct(const std::string& name, int fmt, int K, long rows) const {
        auto sit = specs->find(name);
        if (sit == specs->end()) { fprintf(stderr, "internal spec missing: %s\n", name.c_str()); exit(1); }
        const auto& s = sit->second;
        if (s.fmt != fmt || s.K != K || s.rows != rows) {
            fprintf(stderr, "spec %s: fmt %s K %d rows %ld, expected %s K %d rows %ld\n", name.c_str(),
                    fmt_name(s.fmt), s.K, s.rows, fmt_name(fmt), K, rows);
            exit(1);
        }
        auto chk = [&](const std::string& src, int dt, long r, long elems) {
            const auto* ti = st->find(src);
            if (!ti) { fprintf(stderr, "%s: source tensor %s missing\n", name.c_str(), src.c_str()); exit(1); }
            if (ti->dtype != dt || ti->rows != r || ti->row_elems != elems) {
                fprintf(stderr, "%s: source %s dtype %d rows %ld elems %ld, expected dtype %d rows %ld elems %ld\n",
                        name.c_str(), src.c_str(), ti->dtype, ti->rows, ti->row_elems, dt, r, elems);
                exit(1);
            }
        };
        if (fmt == F_MXFP4) {
            for (int e = 0; e < NEXP; ++e) {
                chk(s.src[e], m5st::DT_U8, s.src_rows_per, K / 2);
                chk(s.src_sc[e], m5st::DT_U8, s.src_rows_per, K / 32);
            }
        } else if (fmt == F_BF16) {
            chk(s.src[0], m5st::DT_BF16, rows, K);
        } else {
            chk(s.src[0], s.src_dtype, 1, K);
            if (s.src_dtype == m5st::DT_F32) { /* ok */ }
        }
    }
    WQ mat(const std::string& name, int fmt, int K, long rows) {
        int use = fmt;
        if (packed) {
            const PEntry* pe = find_entry(name);
            if (pe && fmt == F_BF16 && ((int) pe->e.fmt == F_FP8 || (int) pe->e.fmt == F_Q8_0 || (int) pe->e.fmt == F_Q6_0)) use = (int) pe->e.fmt;
            check_packed(name, use, K, rows);
        } else check_direct(name, fmt, K, rows);
        WQ w = take_wq(use, (size_t) rows, (size_t) K);
        TensorRec r; r.name = name; r.fmt = use; r.K = K; r.rows = (int) rows; r.store = 0; r.w = w;
        size_t b[4]; plane_bytes(use, (size_t) rows, (size_t) K, b);
        r.bytes = b[0] + b[1];
        recs.push_back(r);
        return w;
    }
    const float* vec(const std::string& name, int count) {
        if (packed) check_packed(name, F_F32, count, 1);
        else {
            auto it = specs->find(name);
            if (it == specs->end()) { fprintf(stderr, "spec missing: %s\n", name.c_str()); exit(1); }
            const auto& s = it->second;
            if (s.fmt != F_F32 || s.K != count || s.rows != 1) { fprintf(stderr, "bad vec spec %s\n", name.c_str()); exit(1); }
            const auto* ti = st->find(s.src[0]);
            if (!ti) { fprintf(stderr, "missing vector source %s\n", s.src[0].c_str()); exit(1); }
            if ((ti->dtype != m5st::DT_BF16 && ti->dtype != m5st::DT_F32) || ti->rows * ti->row_elems != count) {
                fprintf(stderr, "vector %s: source %s dtype %d elems %ld, expected %d\n", name.c_str(), s.src[0].c_str(), ti->dtype,
                        ti->rows * ti->row_elems, count);
                exit(1);
            }
        }
        float* p = A.take<float>((size_t) count * 4);
        TensorRec r; r.name = name; r.fmt = F_F32; r.K = count; r.rows = 1; r.store = 1; r.f32 = p; r.bytes = (size_t) count * 4;
        recs.push_back(r);
        return p;
    }
    // direct-source vector whose HF shape is [C, taps] (conv1d), still contiguous C*taps
    const float* vec2d(const std::string& name, int count) {
        if (packed) check_packed(name, F_F32, count, 1);
        else {
            auto it = specs->find(name);
            if (it == specs->end()) { fprintf(stderr, "spec missing: %s\n", name.c_str()); exit(1); }
            const auto& s = it->second;
            if (s.fmt != F_F32 || s.K != count) { fprintf(stderr, "bad vec spec %s\n", name.c_str()); exit(1); }
            const auto* ti = st->find(s.src[0]);
            if (!ti) { fprintf(stderr, "missing vector source %s\n", s.src[0].c_str()); exit(1); }
            if ((ti->dtype != m5st::DT_BF16 && ti->dtype != m5st::DT_F32) || ti->rows * ti->row_elems != count) {
                fprintf(stderr, "vec2d %s: source %s dtype %d elems %ld expected %d\n", name.c_str(), s.src[0].c_str(), ti->dtype,
                        ti->rows * ti->row_elems, count);
                exit(1);
            }
        }
        float* p = A.take<float>((size_t) count * 4);
        TensorRec r; r.name = name; r.fmt = F_F32; r.K = count; r.rows = 1; r.store = 1; r.f32 = p; r.bytes = (size_t) count * 4;
        recs.push_back(r);
        return p;
    }
};

static void plan_model(Planner& P, Model& m, uint64_t mask, bool want_mtp) {
    auto plan_moe = [&](MoeW& W, const std::string& bp) {
        W.gate_inp = P.mat(bp + "ffn_gate_inp.weight", F_BF16, E, NEXP);
        W.exp_b = P.vec(bp + "ffn_exp_probs_b", NEXP);
        W.latent_down = P.mat(bp + "moe_down_proj.weight", F_BF16, E, LD);
        W.latent_up = P.mat(bp + "moe_up_proj.weight", F_BF16, LD, E);
        W.routed_norm = P.vec(bp + "moe_up_norm.weight", LD);
        W.up_exps = P.mat(bp + "ffn_up_exps.weight", F_MXFP4, LD, (long) NEXP * FF_EXP);
        W.down_exps = P.mat(bp + "ffn_down_exps.weight", F_MXFP4, FF_EXP, (long) NEXP * LD);
        W.up_shexp = P.mat(bp + "ffn_up_shexp.weight", F_BF16, E, FF_EXP);
        W.down_shexp = P.mat(bp + "ffn_down_shexp.weight", F_BF16, FF_EXP, E);
    };
    const m5hf::Layout L = m5hf::nano_layout();
    for (int il = 0; il < NL; ++il) {
        if (!((mask >> il) & 1)) continue;
        Layer& l = m.L[il];
        l.attn = L.attn[il];
        l.ffn = L.ffn_kind[il];
        const std::string bp = "blk." + std::to_string(il) + ".";
        l.hc_attn.read = P.vec(bp + "attn_read.weight", HC);
        l.hc_attn.write = P.vec(bp + "attn_write.weight", HC);
        l.hc_attn.retain = P.vec(bp + "attn_retain.weight", HC);
        l.attn_norm = P.vec(bp + "attn_norm.weight", E);
        if (l.attn) {
            AttW& A = l.att;
            A.q = P.mat(bp + "attn_q.weight", F_BF16, E, ATT_QD);
            A.k = P.mat(bp + "attn_k.weight", F_BF16, E, ATT_KVD);
            A.v = P.mat(bp + "attn_v.weight", F_BF16, E, ATT_KVD);
            A.out = P.mat(bp + "attn_output.weight", F_BF16, ATT_QD, E);
            A.idx_q_norm = P.vec(bp + "idx_q_norm.weight", E);
            A.idx_q_norm_b = P.vec(bp + "idx_q_norm.bias", E);
            A.idx_wq = P.mat(bp + "idx_wq_b.weight", F_BF16, E, IDX_H * IDX_D);
            A.idx_wk = P.mat(bp + "idx_wk.weight", F_BF16, E, IDX_D);
            A.idx_k_norm = P.vec(bp + "idx_k_norm.weight", IDX_D);
            A.idx_k_norm_b = P.vec(bp + "idx_k_norm.bias", IDX_D);
            A.idx_w = P.mat(bp + "idx_weights.weight", F_BF16, E, IDX_H);
        } else {
            GdnW& g = l.gdn;
            g.q = P.mat(bp + "gdp_q.weight", F_BF16, E, GDN_QD);
            g.k = P.mat(bp + "gdp_k.weight", F_BF16, E, GDN_KD);
            g.v = P.mat(bp + "gdp_v.weight", F_BF16, E, GDN_VD);
            g.decay = P.mat(bp + "gdp_decay.weight", F_BF16, E, GDN_H);
            g.beta = P.mat(bp + "gdp_beta.weight", F_BF16, E, GDN_BETA);
            g.gate = P.mat(bp + "gdp_gate.weight", F_BF16, E, GDN_OUT);
            g.out = P.mat(bp + "gdp_out.weight", F_BF16, GDN_OUT, E);
            g.q_conv = P.vec2d(bp + "gdp_q_conv.weight", GDN_QD * 4);
            g.k_conv = P.vec2d(bp + "gdp_k_conv.weight", GDN_KD * 4);
            g.v_conv = P.vec2d(bp + "gdp_v_conv.weight", GDN_VD * 4);
            g.a = P.vec(bp + "gdp_a_log.weight", GDN_H);
            g.dt_bias = P.vec(bp + "gdp_dt_bias.weight", GDN_H);
            g.o_norm = P.vec(bp + "gdp_o_norm.weight", GDN_OUT);
        }
        if (l.ffn > 0) {
            l.hc_ffn.read = P.vec(bp + "ffn_read.weight", HC);
            l.hc_ffn.write = P.vec(bp + "ffn_write.weight", HC);
            l.hc_ffn.retain = P.vec(bp + "ffn_retain.weight", HC);
            l.ffn_norm = P.vec(bp + "ffn_norm.weight", E);
            if (l.ffn == 1) {
                l.ffn_up = P.mat(bp + "ffn_up.weight", F_BF16, E, FF_DENSE);
                l.ffn_down = P.mat(bp + "ffn_down.weight", F_BF16, FF_DENSE, E);
            } else {
                l.hc_moe.read = P.vec(bp + "moe_sc_read.weight", HC);
                l.pre_exp_norm = P.vec(bp + "moe_sc_norm.weight", E);
                plan_moe(l.moe, bp);
            }
        }
    }
    m.tok_embd = P.mat("token_embd.weight", F_BF16, E, VOCAB);
    m.head = P.mat("output.weight", F_BF16, E, VOCAB);
    m.out_norm = P.vec("output_norm.weight", E);
    m.out_hc.read = P.vec("output_wide_read.weight", HC);
    m.has_mtp = false;
    if (((mask >> NL) & 1) && want_mtp) {
        Mtp& M = m.mtp;
        M.eh_proj = P.mat("mtp.eh_proj.weight", F_BF16, 2 * E, E);
        M.enorm = P.vec("mtp.enorm.weight", E);
        M.hnorm = P.vec("mtp.hnorm.weight", E);
        M.shared_head_norm = P.vec("mtp.shared_head_norm.weight", E);
        M.attn_norm = P.vec("mtp.attn_norm.weight", E);
        M.ffn_norm = P.vec("mtp.ffn_norm.weight", E);
        M.pre_exp_norm = P.vec("mtp.moe_sc_norm.weight", E);
        AttW& A = M.att;
        A.q = P.mat("mtp.attn_q.weight", F_BF16, E, ATT_QD);
        A.k = P.mat("mtp.attn_k.weight", F_BF16, E, ATT_KVD);
        A.v = P.mat("mtp.attn_v.weight", F_BF16, E, ATT_KVD);
        A.out = P.mat("mtp.attn_output.weight", F_BF16, ATT_QD, E);
        A.idx_q_norm = P.vec("mtp.idx_q_norm.weight", E);
        A.idx_q_norm_b = P.vec("mtp.idx_q_norm.bias", E);
        A.idx_wq = P.mat("mtp.idx_wq_b.weight", F_BF16, E, IDX_H * IDX_D);
        A.idx_wk = P.mat("mtp.idx_wk.weight", F_BF16, E, IDX_D);
        A.idx_k_norm = P.vec("mtp.idx_k_norm.weight", IDX_D);
        A.idx_k_norm_b = P.vec("mtp.idx_k_norm.bias", IDX_D);
        A.idx_w = P.mat("mtp.idx_weights.weight", F_BF16, E, IDX_H);
        plan_moe(M.moe, "mtp.");
        M.present = true;
        m.has_mtp = true;
    }
}

// ---------------------------------------------------------------- loading helpers
struct ODirectCopier {
    int fd = -1;
    uint8_t* hbuf = nullptr;
    size_t cap = 0;
    ODirectCopier(const char* path, size_t cap_) : cap(cap_) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd < 0) { perror("open O_DIRECT"); exit(1); }
        M5_CK(cudaMallocHost(&hbuf, cap + 8192));
    }
    ~ODirectCopier() { if (fd >= 0) close(fd); if (hbuf) M5_CK(cudaFreeHost(hbuf)); }
    // copy file range [off, off+len) into device dst
    void copy_plane(uint64_t off, uint64_t len, void* dst) {
        uint64_t cur = 0;
        while (cur < len) {
            size_t n = (size_t) std::min<uint64_t>(len - cur, (uint64_t) (cap & ~size_t(4095)));
            const uint64_t fo = off + cur;
            const uint64_t a0 = fo & ~4095ull;
            const uint64_t a1 = (fo + n + 4095) & ~4095ull;
            uint64_t done = 0;
            while (done < a1 - a0) {
                ssize_t r = pread(fd, hbuf + done, (size_t) (a1 - a0 - done), (off_t) (a0 + done));
                if (r < 0) { perror("pread packed"); exit(1); }
                if (r == 0) break;
                done += (uint64_t) r;
            }
            if (done < (fo - a0) + n) { fprintf(stderr, "packed file short read at %llu\n", (unsigned long long) fo); exit(1); }
            M5_CK(cudaMemcpy((uint8_t*) dst + cur, hbuf + (fo - a0), n, cudaMemcpyHostToDevice));
            cur += n;
        }
    }
};

__global__ void k_bf16_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, long n) {
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < n; i += (long) gridDim.x * blockDim.x)
        dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}

struct PHeaderDir {
    PackHeader hdr{};
    std::unordered_map<std::string, PEntry> dir;
};

static bool read_packed_dir(const char* path, PHeaderDir& out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    lseek(fd, 0, SEEK_SET);
    if (read(fd, &out.hdr, sizeof out.hdr) != (ssize_t) sizeof out.hdr) { close(fd); return false; }
    if (memcmp(out.hdr.magic, M5PK_MAGIC, 8) != 0 || out.hdr.version != M5PK_VERSION) { close(fd); return false; }
    for (uint32_t i = 0; i < out.hdr.n_tensors; ++i) {
        uint8_t fixed[50];
        if (read(fd, fixed, 50) != 50) { close(fd); return false; }
        uint16_t nl; memcpy(&nl, fixed, 2);
        PEntry en; memcpy(&en.e.fmt, fixed + 2, 1); memcpy(&en.e.flags, fixed + 3, 1);
        memcpy(&en.e.pad, fixed + 4, 2);
        memcpy(&en.e.K, fixed + 6, 4);
        memcpy(&en.e.rows, fixed + 10, 8);
        memcpy(&en.e.off0, fixed + 18, 8);
        memcpy(&en.e.bytes0, fixed + 26, 8);
        memcpy(&en.e.off1, fixed + 34, 8);
        memcpy(&en.e.bytes1, fixed + 42, 8);
        std::string name(nl, '\0');
        if (nl && read(fd, &name[0], nl) != nl) { close(fd); return false; }
        out.dir.emplace(name, en);
    }
    close(fd);
    return true;
}

static void load_direct_safetensors(const std::string& dir, Model& m, const std::vector<TensorRec>& recs,
                                    const std::unordered_map<std::string, m5hf::TensorSpec>& specs, size_t cap, int verbose) {
    m5st::Dir st;
    if (!st.open(dir)) { fprintf(stderr, "cannot open safetensors in %s\n", dir.c_str()); exit(1); }
    std::map<std::string, int> fmt_count;
    std::vector<float> vtmp;
    for (auto& r : recs) {
        const auto& s = specs.at(r.name);
        if (r.store == 1) {
            const auto* ti = st.find(s.src[0]);
            if (ti->dtype == m5st::DT_F32) {
                M5_CK(cudaMemcpy((void*) r.f32, st.data(*ti), (size_t) r.K * 4, cudaMemcpyHostToDevice));
                ++fmt_count["F32"];
            } else {
                vtmp.resize((size_t) r.K);
                const uint16_t* p = (const uint16_t*) st.data(*ti);
                for (int j = 0; j < r.K; ++j) { uint32_t u = (uint32_t) p[j] << 16; memcpy(&vtmp[(size_t) j], &u, 4); }
                M5_CK(cudaMemcpy((void*) r.f32, vtmp.data(), (size_t) r.K * 4, cudaMemcpyHostToDevice));
                ++fmt_count["F32(bf16)"];
            }
        } else if (r.fmt == F_BF16) {
            const auto* ti = st.find(s.src[0]);
            M5_CK(cudaMemcpy((void*) r.w.p[0], st.data(*ti), (size_t) r.rows * r.K * 2, cudaMemcpyHostToDevice));
            ++fmt_count["BF16"];
        } else if (r.fmt == F_MXFP4) {
            const long rpe = s.src_rows_per;
            const size_t code_row = (size_t) r.K / 2, sc_row = (size_t) r.K / 32;
            for (int e = 0; e < NEXP; ++e) {
                const auto* tp = st.find(s.src[e]);
                const auto* ts = st.find(s.src_sc[e]);
                M5_CK(cudaMemcpy((uint8_t*) r.w.p[0] + (size_t) e * rpe * code_row, st.data(*tp), (size_t) rpe * code_row, cudaMemcpyHostToDevice));
                M5_CK(cudaMemcpy((uint8_t*) r.w.p[1] + (size_t) e * rpe * sc_row, st.data(*ts), (size_t) rpe * sc_row, cudaMemcpyHostToDevice));
            }
            ++fmt_count["MXFP4"];
        }
    }
    M5_CK(cudaDeviceSynchronize());
    if (verbose) {
        printf("loaded %zu tensors from safetensors %s\nformats:", recs.size(), dir.c_str());
        for (auto& kv : fmt_count) printf(" [%s x%d]", kv.first.c_str(), kv.second);
        printf("\n");
    }
    (void) cap;
}

}  // namespace

void load_model(const char* path, Model& m, uint64_t mask, int verbose) {
    auto T0 = std::chrono::steady_clock::now();
    struct stat pst{};
    if (stat(path, &pst) != 0) { fprintf(stderr, "cannot stat %s\n", path); exit(1); }
    Arena A;
    std::vector<TensorRec> recs;
    Planner P(A, recs);
    std::string source;
    PHeaderDir ph, php;
    bool have_patch = false;
    const char* patch_path = nullptr;
    m5st::Dir st;
    std::unordered_map<std::string, m5hf::TensorSpec> spec_map;
    bool want_mtp = false;
    if (S_ISDIR(pst.st_mode)) {
        source = "safetensors";
        if (!st.open(path)) { fprintf(stderr, "cannot open safetensors in %s\n", path); exit(1); }
        want_mtp = st.find("mtp_linear.weight") != nullptr;
        P.direct = true; P.st = &st;
        for (auto& s : m5hf::nano_tensors(want_mtp)) spec_map[s.internal] = s;
        P.specs = &spec_map;
    } else {
        source = "pack";
        if (!read_packed_dir(path, ph)) { fprintf(stderr, "not a packed M5PK file: %s\n", path); exit(1); }
        want_mtp = (ph.hdr.flags & M5PK_FLAG_MTP) != 0;
        P.packed = true; P.pdir = &ph.dir;
        const char* pp = getenv("M5_PATCH");
        if (pp && *pp) {
            if (!read_packed_dir(pp, php)) { fprintf(stderr, "not a packed M5PK patch file: %s\n", pp); exit(1); }
            have_patch = true; patch_path = pp; P.patch = &php.dir;
        }
    }
    m.source = source;
    // sizing pass
    plan_model(P, m, mask, want_mtp);
    const size_t need = A.off + 256;
    if (getenv("M5_PLAN_ONLY")) {
        printf("plan: %.3f GiB (%zu recs, source %s, mtp %d)\n", need / 1073741824.0, recs.size(), source.c_str(), (int) m.has_mtp);
        return;
    }
    M5_CK(cudaMalloc(&m.arena, need));
    m.arena_bytes = need;
    A.base = (uint8_t*) m.arena; A.off = 0; A.cap = need;
    recs.clear();
    plan_model(P, m, mask, want_mtp);
    m.recs = recs;
    if (verbose) {
        const char* pp = getenv("M5_PATCH");
        printf("arena: %.3f GiB (%zu tensors, source %s%s%s%s)\n", need / 1073741824.0, recs.size(), source.c_str(),
               m.has_mtp ? ", MTP" : "", (pp && *pp) ? ", patch " : "", (pp && *pp) ? pp : "");
        size_t ffree = 0, ftotal = 0; cudaMemGetInfo(&ffree, &ftotal);
        printf("after arena: device free %.3f / total %.3f GiB\n", ffree / 1073741824.0, ftotal / 1073741824.0);
        if (FILE* f = fopen("/proc/meminfo", "r")) {
            char line[256];
            while (fgets(line, sizeof line, f)) if (!strncmp(line, "MemFree:", 8) || !strncmp(line, "MemAvailable:", 13)) printf("%s", line);
            fclose(f);
        }
        fflush(stdout);
    }

    if (!P.packed) {
        size_t fb = 0; for (auto& r : recs) fb += r.bytes;
        m.file_tensor_bytes = fb;
        load_direct_safetensors(path, m, recs, spec_map, (size_t) 64 << 20, verbose);
        return;
    }
    // packed file: copy each entry plane through a 64 MiB O_DIRECT staging buffer
    const size_t cap = (size_t) 64 << 20;
    ODirectCopier cp(path, cap);
    std::unique_ptr<ODirectCopier> cpp;
    std::map<std::string, int> fmt_count;
    size_t loaded = 0;
    for (auto& r : recs) {
        const PEntry* enp = nullptr;
        ODirectCopier* use = &cp;
        if (have_patch) {
            auto pit = php.dir.find(r.name);
            if (pit != php.dir.end()) {
                enp = &pit->second;
                if (!cpp) cpp.reset(new ODirectCopier(patch_path, cap));
                use = cpp.get();
            }
        }
        if (!enp) {
            auto it = ph.dir.find(r.name);
            if (it == ph.dir.end()) { fprintf(stderr, "packed file: missing tensor %s\n", r.name.c_str()); exit(1); }
            enp = &it->second;
        }
        const PEntry& en = *enp;
        if (r.store == 1) {
            use->copy_plane(en.e.off0, en.e.bytes0, (void*) r.f32);
            ++fmt_count["F32"];
        } else if (r.fmt == F_FP8 || r.fmt == F_Q8_0 || r.fmt == F_Q6_0) {
            use->copy_plane(en.e.off0, en.e.bytes0, (void*) r.w.p[0]);
            use->copy_plane(en.e.off1, en.e.bytes1, (void*) r.w.p[1]);
            ++fmt_count[fmt_name(r.fmt)];
        } else if (r.fmt == F_BF16 || r.fmt == F_F32) {
            use->copy_plane(en.e.off0, en.e.bytes0, (void*) r.w.p[0]);
            ++fmt_count[fmt_name(r.fmt)];
        } else if (r.fmt == F_MXFP4) {
            use->copy_plane(en.e.off0, en.e.bytes0, (void*) r.w.p[0]);
            use->copy_plane(en.e.off1, en.e.bytes1, (void*) r.w.p[1]);
            ++fmt_count["MXFP4"];
        }
        loaded += r.bytes;
    }
    M5_CK(cudaDeviceSynchronize());
    m.file_tensor_bytes = loaded;
    auto T1 = std::chrono::steady_clock::now();
    if (verbose) {
        printf("loaded %zu tensors, %.2f GB in %.1f s\nformats:", recs.size(), loaded / 1e9, std::chrono::duration<double>(T1 - T0).count());
        for (auto& kv : fmt_count) printf(" [%s x%d]", kv.first.c_str(), kv.second);
        printf("\n");
    }
}

// ---------------------------------------------------------------- dequantisation check (device)
__device__ __forceinline__ unsigned long long hterm(float v, unsigned long long n) {
    return (unsigned long long) (__float_as_uint(v) ^ 0xA5A5A5A5u) * ((n * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) | 1ull);
}
__device__ __forceinline__ float e8m0_f32(unsigned e) {
    if (e == 0) return __uint_as_float(0x00400000u);   // 2^-127
    if (e >= 255) return 0.f;
    return __uint_as_float(e << 23);                   // 2^(e-127)
}
__device__ __forceinline__ void deq_chunk(const WQ& w, int K, long row, int kc, float (&v)[32]) {
    const int nb = K / 32;
    switch (w.fmt) {
        case F_F32: {
            const float* p = (const float*) w.p[0] + (size_t) row * K + (size_t) kc * 32;
            for (int l = 0; l < 32; ++l) v[l] = p[l];
        } break;
        case F_Q8_0: {
            const int8_t* q = (const int8_t*) w.p[0] + (size_t) row * K + (size_t) kc * 32;
            const float d = __half2float(((const half*) w.p[1])[(size_t) row * nb + kc]);
            for (int l = 0; l < 32; ++l) v[l] = __fmul_rn(d, (float) q[l]);
        } break;
        case F_BF16: {
            const uint16_t* p = (const uint16_t*) w.p[0] + (size_t) row * K + (size_t) kc * 32;
            for (int l = 0; l < 32; ++l) v[l] = __uint_as_float((uint32_t) p[l] << 16);
        } break;
        case F_FP8: {
            const uint8_t* p = (const uint8_t*) w.p[0] + (size_t) row * K + (size_t) kc * 32;
            uint16_t h = ((const uint16_t*) w.p[1])[(size_t) row * nb + kc];
            const unsigned hs = (h >> 15) & 1u, he = (h >> 10) & 31u, hm = h & 1023u;
            float sc;
            if (he == 0u) { sc = (float) hm * (1.f / 16777216.f); if (hs) sc = -sc; }
            else sc = __uint_as_float((hs << 31) | ((he + 112u) << 23) | (hm << 13));
            for (int l = 0; l < 32; ++l) {
                const unsigned b = p[l], s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
                float f;
                if (e == 0u) f = (float) m * (1.f / 512.f);
                else f = __uint_as_float((s << 31) | ((e + 120u) << 23) | (m << 20));
                if (e == 0u && s) f = -f;
                v[l] = f * sc;
            }
        } break;
        case F_MXFP4: {
            static const float lut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                          -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            const uint8_t* q = (const uint8_t*) w.p[0] + (size_t) row * (K / 2) + (size_t) kc * 16;
            const float d = e8m0_f32(((const uint8_t*) w.p[1])[(size_t) row * nb + kc]);
            for (int j = 0; j < 16; ++j) {
                v[2 * j] = __fmul_rn(d, lut[q[j] & 0xF]);
                v[2 * j + 1] = __fmul_rn(d, lut[q[j] >> 4]);
            }
        } break;
        default: break;
    }
}
__global__ void k_deq_hash(WQ w, int K, long rows, unsigned long long* out) {
    const long nch = rows * (K / 32);
    unsigned long long h = 0;
    for (long i = blockIdx.x * (long) blockDim.x + threadIdx.x; i < nch; i += (long) gridDim.x * blockDim.x) {
        const long row = i / (K / 32); const int kc = (int) (i % (K / 32));
        float v[32]; deq_chunk(w, K, row, kc, v);
        for (int l = 0; l < 32; ++l) h += hterm(v[l], (unsigned long long) row * K + kc * 32 + l);
    }
    atomicAdd(out, h);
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
    float v[32]; deq_chunk(w, K, row, kc, v);
    for (int l = 0; l < 32; ++l) out[kc * 32 + l] = v[l];
}
void deq_row(const TensorRec& r, long row, float* host) {
    float* d; M5_CK(cudaMalloc(&d, (size_t) r.K * 4));
    k_deq_row<<<1, 1024>>>(r.w, r.K, row, d);
    M5_CK(cudaMemcpy(host, d, (size_t) r.K * 4, cudaMemcpyDeviceToHost));
    M5_CK(cudaFree(d));
}
uint64_t deq_hash(const TensorRec& r) {
    static unsigned long long* d = nullptr;
    if (!d) M5_CK(cudaMalloc(&d, 8));
    M5_CK(cudaMemset(d, 0, 8));
    if (r.store == 1) k_f32_hash<<<64, 256>>>(r.f32, (long) r.K * r.rows, d);
    else if (r.fmt == F_BF16) k_bf16_hash<<<64, 256>>>((const uint16_t*) r.w.p[0], (long) r.K * r.rows, d);
    else k_deq_hash<<<512, 256>>>(r.w, r.K, r.rows, d);
    M5_CK(cudaGetLastError());
    unsigned long long h = 0;
    M5_CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost));
    return h;
}

}  // namespace m5
