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
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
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


// ---------------------------------------------------------------- GGUF (llama.cpp format) reader
// Supports the tensors present in the unsloth NemoChonk UE/UD GGUFs: F32, BF16, Q8_0, MXFP4.
struct GgufTensor {
    int shard = 0;
    uint64_t off = 0;       // absolute file offset of tensor data
    uint32_t type = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    int nd = 0;
};
struct GgufShard { int fd = -1; uint64_t size = 0; };
struct GgufSet {
    std::vector<GgufShard> shards;
    std::unordered_map<std::string, GgufTensor> map;
    int alignment = 32;
    uint32_t split_count = 1;
    std::string arch;
    bool open(const char* path);
};

static void gg_read_exact(int fd, uint64_t off, void* dst, size_t len) {
    uint8_t* p = (uint8_t*) dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t) (off + done));
        if (r < 0) { perror("pread gguf"); exit(1); }
        if (r == 0) { fprintf(stderr, "gguf short read at %llu\n", (unsigned long long) (off + done)); exit(1); }
        done += (size_t) r;
    }
}

struct GgufReader {
    const uint8_t* b; size_t n, o = 0;
    void need(size_t k) { if (o + k > n) { fprintf(stderr, "gguf header truncated\n"); exit(1); } }
    uint8_t u8() { need(1); return b[o++]; }
    uint16_t u16() { uint16_t v; need(2); memcpy(&v, b + o, 2); o += 2; return v; }
    uint32_t u32() { uint32_t v; need(4); memcpy(&v, b + o, 4); o += 4; return v; }
    uint64_t u64() { uint64_t v; need(8); memcpy(&v, b + o, 8); o += 8; return v; }
    void skip(size_t k) { need(k); o += k; }
    std::string str() {
        uint64_t len = u64();
        if (len > (uint64_t) (n - o)) { fprintf(stderr, "gguf bad string\n"); exit(1); }
        std::string s((const char*) (b + o), (size_t) len);
        o += (size_t) len;
        return s;
    }
    // skip one GGUF metadata value of the given type; captures strings/ints when wanted
    void skip_val(uint32_t t, bool capture = false, uint64_t* ival = nullptr, std::string* sval = nullptr) {
        switch (t) {
            case 0: { uint8_t v = u8(); if (capture && ival) *ival = v; } break;
            case 1: { int8_t v = (int8_t) u8(); if (capture && ival) *ival = (uint64_t) (int64_t) v; } break;
            case 2: { uint16_t v = u16(); if (capture && ival) *ival = v; } break;
            case 3: { int16_t v; need(2); memcpy(&v, b + o, 2); o += 2; if (capture && ival) *ival = (uint64_t) (int64_t) v; } break;
            case 4: { uint32_t v = u32(); if (capture && ival) *ival = v; } break;
            case 5: { int32_t v; need(4); memcpy(&v, b + o, 4); o += 4; if (capture && ival) *ival = (uint64_t) (int64_t) v; } break;
            case 6: { need(4); o += 4; } break;
            case 7: { u8(); } break;
            case 8: { std::string s = str(); if (capture && sval) *sval = s; } break;
            case 9: {
                uint32_t et = u32(); uint64_t cnt = u64();
                if (et <= 12) {
                    for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                } else { fprintf(stderr, "gguf unknown array type %u\n", et); exit(1); }
            } break;
            case 10: { uint64_t v = u64(); if (capture && ival) *ival = v; } break;
            case 11: { int64_t v; need(8); memcpy(&v, b + o, 8); o += 8; if (capture && ival) *ival = (uint64_t) v; } break;
            case 12: { need(8); o += 8; } break;
            default: fprintf(stderr, "gguf unknown metadata type %u\n", t); exit(1);
        }
    }
};

static std::string gg_sibling(const std::string& p, int idx, int total) {
    size_t pos = p.find("-00001-of-");
    if (pos == std::string::npos) return p;
    std::string q = p;
    char buf[16]; snprintf(buf, sizeof buf, "%05d", idx + 1);
    q.replace(pos + 1, 5, buf);
    char tb[16]; snprintf(tb, sizeof tb, "%05d", total);
    size_t tpos = q.find("-of-", pos);
    if (tpos != std::string::npos) q.replace(tpos + 4, 5, tb);
    return q;
}

static bool gg_parse_shard(const char* path, GgufSet& set) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open gguf"); return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    uint64_t sz = (uint64_t) st.st_size;
    uint64_t hlen = std::min<uint64_t>(sz, (uint64_t) 128 << 20);
    std::vector<uint8_t> hdr((size_t) hlen);
    gg_read_exact(fd, 0, hdr.data(), hdr.size());
    if (hlen < 4 || memcmp(hdr.data(), "GGUF", 4) != 0) { close(fd); return false; }
    GgufReader r{hdr.data(), hdr.size(), 0};
    r.skip(4);
    uint32_t ver = r.u32();
    if (ver != 2 && ver != 3) { fprintf(stderr, "unsupported GGUF version %u\n", ver); exit(1); }
    uint64_t nt = r.u64(), nkv = r.u64();
    int shard_idx = (int) set.shards.size();
    uint64_t local_split_no = 0;
    std::string local_arch;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = r.str();
        uint32_t t = r.u32();
        if (k == "general.architecture") r.skip_val(t, true, nullptr, &local_arch);
        else if (k == "split.count") { uint64_t v = 1; r.skip_val(t, true, &v, nullptr); set.split_count = (uint32_t) v; }
        else if (k == "split.no") { r.skip_val(t, true, &local_split_no, nullptr); }
        else if (k == "general.alignment" || k == "general.alignment.bytes") { uint64_t v = 32; r.skip_val(t, true, &v, nullptr); set.alignment = (int) v; }
        else r.skip_val(t);
    }
    (void) local_split_no;
    if (!local_arch.empty()) {
        if (set.arch.empty()) set.arch = local_arch;
        if (local_arch != "nemochonk" && local_arch != "mistral5") {
            fprintf(stderr, "GGUF architecture %s is not nemochonk/mistral5\n", local_arch.c_str());
            exit(1);
        }
    }
    struct TempT { std::string name; GgufTensor t; uint64_t rel; };
    std::vector<TempT> temps;
    temps.reserve((size_t) nt);
    for (uint64_t i = 0; i < nt; ++i) {
        TempT x; x.name = r.str();
        uint32_t nd = r.u32();
        if (nd > 4) { fprintf(stderr, "gguf tensor %s nd=%u\n", x.name.c_str(), nd); exit(1); }
        x.t.nd = (int) nd;
        for (int d = 0; d < 4; ++d) x.t.ne[d] = 1;
        for (uint32_t d = 0; d < nd; ++d) x.t.ne[d] = r.u64();
        x.t.type = r.u32();
        x.rel = r.u64();
        x.t.shard = shard_idx;
        temps.push_back(std::move(x));
    }
    size_t dstart = (r.o + (size_t) set.alignment - 1) / (size_t) set.alignment * (size_t) set.alignment;
    for (auto& x : temps) {
        x.t.off = (uint64_t) dstart + x.rel;
        if (x.t.off > sz) { fprintf(stderr, "gguf tensor %s offset beyond file\n", x.name.c_str()); exit(1); }
        set.map.emplace(x.name, x.t);
    }
    GgufShard sh; sh.fd = fd; sh.size = sz; set.shards.push_back(sh);
    return true;
}

bool GgufSet::open(const char* path) {
    if (!gg_parse_shard(path, *this)) return false;
    for (uint32_t i = 1; i < split_count; ++i) {
        std::string p = gg_sibling(path, (int) i, (int) split_count);
        if (p == path || !gg_parse_shard(p.c_str(), *this)) {
            fprintf(stderr, "cannot open GGUF split %u: %s\n", i + 1, p.c_str());
            return false;
        }
    }
    return true;
}

static std::string gguf_map_name(const std::string& n) {
    if (n == "token_embd.weight" || n == "output.weight" || n == "output_norm.weight") return n;
    if (n == "output_wide_read.weight") return "hc_head_read.weight";
    if (n.rfind("mtp.", 0) == 0) {
        const std::string p = "blk.40.";
        std::string s = n.substr(4);
        if (s == "eh_proj.weight") return p + "nextn.eh_proj.weight";
        if (s == "enorm.weight") return p + "nextn.enorm.weight";
        if (s == "hnorm.weight") return p + "nextn.hnorm.weight";
        if (s == "shared_head_norm.weight") return p + "nextn.shared_head_norm.weight";
        if (s == "attn_norm.weight") return p + "attn_norm.weight";
        if (s == "ffn_norm.weight") return p + "ffn_norm.weight";
        if (s == "moe_sc_norm.weight") return p + "ffn_pre_exp_norm.weight";
        if (s == "attn_q.weight") return p + "attn_q.weight";
        if (s == "attn_k.weight") return p + "attn_k.weight";
        if (s == "attn_v.weight") return p + "attn_v.weight";
        if (s == "attn_output.weight") return p + "attn_output.weight";
        if (s == "idx_q_norm.weight") return p + "indexer.q_norm.weight";
        if (s == "idx_q_norm.bias") return p + "indexer.q_norm.bias";
        if (s == "idx_wq_b.weight") return p + "indexer.attn_q_b.weight";
        if (s == "idx_wk.weight") return p + "indexer.attn_k.weight";
        if (s == "idx_k_norm.weight") return p + "indexer.k_norm.weight";
        if (s == "idx_k_norm.bias") return p + "indexer.k_norm.bias";
        if (s == "idx_weights.weight") return p + "indexer.proj.weight";
        if (s == "ffn_gate_inp.weight") return p + "ffn_gate_inp.weight";
        if (s == "ffn_exp_probs_b") return p + "exp_probs_b.bias";
        if (s == "moe_down_proj.weight") return p + "ffn_latent_down.weight";
        if (s == "moe_up_norm.weight") return p + "ffn_routed_norm.weight";
        if (s == "moe_up_proj.weight") return p + "ffn_latent_up.weight";
        if (s == "ffn_up_shexp.weight") return p + "ffn_up_shexp.weight";
        if (s == "ffn_down_shexp.weight") return p + "ffn_down_shexp.weight";
        if (s == "ffn_up_exps.weight") return p + "ffn_up_exps.weight";
        if (s == "ffn_down_exps.weight") return p + "ffn_down_exps.weight";
        return "";
    }
    if (n.rfind("blk.", 0) != 0) return "";
    size_t dot = n.find('.', 4);
    if (dot == std::string::npos) return "";
    const std::string bp = n.substr(0, dot + 1);
    const std::string f = n.substr(dot + 1);
    if (f == "attn_read.weight") return bp + "hc_attn_read.weight";
    if (f == "attn_write.weight") return bp + "hc_attn_write.weight";
    if (f == "attn_retain.weight") return bp + "hc_attn_mix.weight";
    if (f == "attn_norm.weight") return bp + "attn_norm.weight";
    if (f == "attn_q.weight" || f == "gdp_q.weight") return bp + "attn_q.weight";
    if (f == "attn_k.weight" || f == "gdp_k.weight") return bp + "attn_k.weight";
    if (f == "attn_v.weight" || f == "gdp_v.weight") return bp + "attn_v.weight";
    if (f == "attn_output.weight" || f == "gdp_out.weight") return bp + "attn_output.weight";
    if (f == "attn_gate.weight" || f == "gdp_gate.weight") return bp + "attn_gate.weight";
    if (f == "idx_q_norm.weight") return bp + "indexer.q_norm.weight";
    if (f == "idx_q_norm.bias") return bp + "indexer.q_norm.bias";
    if (f == "idx_wq_b.weight") return bp + "indexer.attn_q_b.weight";
    if (f == "idx_wk.weight") return bp + "indexer.attn_k.weight";
    if (f == "idx_k_norm.weight") return bp + "indexer.k_norm.weight";
    if (f == "idx_k_norm.bias") return bp + "indexer.k_norm.bias";
    if (f == "idx_weights.weight") return bp + "indexer.proj.weight";
    if (f == "gdp_decay.weight") return bp + "ssm_alpha.weight";
    if (f == "gdp_beta.weight") return bp + "ssm_beta.weight";
    if (f == "gdp_q_conv.weight" || f == "gdp_k_conv.weight" || f == "gdp_v_conv.weight") return bp + "ssm_conv1d.weight";
    if (f == "gdp_a_log.weight") return bp + "ssm_a.weight";
    if (f == "gdp_dt_bias.weight") return bp + "ssm_dt.bias";
    if (f == "gdp_o_norm.weight") return bp + "ssm_norm.weight";
    if (f == "ffn_read.weight") return bp + "hc_ffn_read.weight";
    if (f == "ffn_write.weight") return bp + "hc_ffn_write.weight";
    if (f == "ffn_retain.weight") return bp + "hc_ffn_mix.weight";
    if (f == "ffn_norm.weight") return bp + "ffn_norm.weight";
    if (f == "ffn_up.weight") return bp + "ffn_up.weight";
    if (f == "ffn_down.weight") return bp + "ffn_down.weight";
    if (f == "moe_sc_read.weight") return bp + "hc_moe_read.weight";
    if (f == "moe_sc_norm.weight") return bp + "ffn_pre_exp_norm.weight";
    if (f == "ffn_gate_inp.weight") return bp + "ffn_gate_inp.weight";
    if (f == "ffn_exp_probs_b") return bp + "exp_probs_b.bias";
    if (f == "moe_down_proj.weight") return bp + "ffn_latent_down.weight";
    if (f == "moe_up_norm.weight") return bp + "ffn_routed_norm.weight";
    if (f == "moe_up_proj.weight") return bp + "ffn_latent_up.weight";
    if (f == "ffn_up_shexp.weight") return bp + "ffn_up_shexp.weight";
    if (f == "ffn_down_shexp.weight") return bp + "ffn_down_shexp.weight";
    if (f == "ffn_up_exps.weight") return bp + "ffn_up_exps.weight";
    if (f == "ffn_down_exps.weight") return bp + "ffn_down_exps.weight";
    return "";
}

struct PEntry {
    PackEntry e;
};

struct Planner {
    bool packed = false;
    bool direct = false;
    bool gguf = false;
    const GgufSet* gg_main = nullptr;
    const GgufSet* gg_mtp = nullptr;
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
    const GgufTensor* gg_source(const std::string& name, const GgufSet*& gs) const {
        gs = (!name.empty() && name.rfind("mtp.", 0) == 0) ? gg_mtp : gg_main;
        if (!gs) { fprintf(stderr, "GGUF source missing for %s\n", name.c_str()); exit(1); }
        std::string gn = gguf_map_name(name);
        if (gn.empty()) { fprintf(stderr, "no GGUF mapping for %s\n", name.c_str()); exit(1); }
        auto it = gs->map.find(gn);
        if (it == gs->map.end()) { fprintf(stderr, "GGUF tensor %s missing (for %s)\n", gn.c_str(), name.c_str()); exit(1); }
        return &it->second;
    }
    static uint64_t gg_elems(const GgufTensor& t) {
        uint64_t e = 1; for (int i = 0; i < t.nd; ++i) e *= t.ne[i]; return e;
    }
    WQ mat(const std::string& name, int fmt, int K, long rows) {
        int use = fmt;
        if (gguf) {
            const GgufSet* gs = nullptr;
            const GgufTensor* gt = gg_source(name, gs);
            if (gt->type == 8) use = F_Q8_0;
            else if (gt->type == 39) use = F_MXFP4;
            else if (gt->type == 30) use = F_BF16;
            else if (gt->type == 0) {
                if (fmt != F_BF16) { fprintf(stderr, "GGUF F32 matrix %s unexpected (wanted %s)\n", name.c_str(), fmt_name(fmt)); exit(1); }
                use = F_BF16;
            } else {
                fprintf(stderr, "GGUF tensor %s has unsupported type %u\n", name.c_str(), gt->type);
                exit(1);
            }
            if (gt->nd < 1 || (int) gt->ne[0] != K || gg_elems(*gt) != (uint64_t) K * (uint64_t) rows) {
                fprintf(stderr, "GGUF tensor %s dims mismatch (ne0 %llu elems %llu, want K %d rows %ld)\n", name.c_str(),
                        (unsigned long long) gt->ne[0], (unsigned long long) gg_elems(*gt), K, rows);
                exit(1);
            }
        } else if (packed) {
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
        if (gguf) {
            const GgufSet* gs = nullptr;
            const GgufTensor* gt = gg_source(name, gs);
            uint64_t el = gg_elems(*gt);
            bool mix = (name.find("attn_retain.weight") != std::string::npos || name.find("ffn_retain.weight") != std::string::npos);
            bool conv = (name.find("gdp_q_conv.weight") != std::string::npos || name.find("gdp_k_conv.weight") != std::string::npos ||
                         name.find("gdp_v_conv.weight") != std::string::npos);
            if (mix ? (el != 9) : (conv ? (el != 67584) : (el != (uint64_t) count))) {
                fprintf(stderr, "GGUF vector %s elems %llu expected %d\n", name.c_str(), (unsigned long long) el, count);
                exit(1);
            }
            if (gt->type != 0 && gt->type != 30) { fprintf(stderr, "GGUF vector %s unsupported type %u\n", name.c_str(), gt->type); exit(1); }
        } else if (packed) check_packed(name, F_F32, count, 1);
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
        if (gguf) {
            const GgufSet* gs = nullptr;
            const GgufTensor* gt = gg_source(name, gs);
            if (gg_elems(*gt) != 67584u) { fprintf(stderr, "GGUF conv %s elems %llu\n", name.c_str(), (unsigned long long) gg_elems(*gt)); exit(1); }
            if (gt->type != 0 && gt->type != 30) { fprintf(stderr, "GGUF conv %s unsupported type %u\n", name.c_str(), gt->type); exit(1); }
        } else if (packed) check_packed(name, F_F32, count, 1);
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


// ---------------------------------------------------------------- GGUF loading
static inline float gg_f32_from_bf16(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t gg_bf16_from_f32(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}
static inline float gg_inv_sigmoid(float y) {
    if (y < 1e-30f) return -69.0f;
    if (y > 1.0f - 1e-7f) return 20.0f;
    return logf(y / (1.0f - y));
}
static inline float gg_inv_2sigmoid(float x) {
    float y = x * 0.5f;
    if (y < 1e-30f) return -69.0f;
    if (y > 1.0f - 1e-7f) return 20.0f;
    return logf(y / (1.0f - y));
}
static inline float gg_inv_retention(float g) {
    float s = (1.0f - g) / MAX_FORGET;
    if (s < 1e-30f) return -69.0f;
    if (s > 1.0f - 1e-7f) return 20.0f;
    return -logf(s / (1.0f - s));
}
static bool gg_is_conv(const std::string& n) {
    return n.find("gdp_q_conv.weight") != std::string::npos || n.find("gdp_k_conv.weight") != std::string::npos ||
           n.find("gdp_v_conv.weight") != std::string::npos;
}
static bool gg_is_retain(const std::string& n) {
    return n.find("attn_retain.weight") != std::string::npos || n.find("ffn_retain.weight") != std::string::npos;
}

static int gg_perm_kind(const std::string& n) {
    auto ends = [&](const char* suf) {
        size_t l = strlen(suf);
        return n.size() >= l && n.compare(n.size() - l, l, suf) == 0;
    };
    if (ends(".gdp_k.weight")) return 1;
    if (ends(".gdp_v.weight")) return 2;
    if (ends(".gdp_beta.weight")) return 3;
    return 0;
}
static uint64_t gg_perm_row(int kind, uint64_t dst) {
    const uint64_t H = GDN_H, NH = GDN_NH;
    const uint64_t D = kind == 1 ? GDN_QK_D : (kind == 2 ? GDN_V_D : 1);
    uint64_t h = dst / (NH * D);
    uint64_t rem = dst % (NH * D);
    uint64_t u = rem / D;
    uint64_t d = rem % D;
    return (u * H + h) * D + d;
}

static void load_gguf_tensors(const GgufSet& main, const GgufSet& mtp, Model& m,
                              const std::vector<TensorRec>& recs, int verbose) {
    std::map<std::string, int> fmt_count;
    size_t loaded = 0;
    std::vector<uint8_t> raw, o0, o1;
    const size_t CH = (size_t) 32 << 20;
    for (const auto& r : recs) {
        const GgufSet* gs = (r.name.rfind("mtp.", 0) == 0) ? &mtp : &main;
        std::string gn = gguf_map_name(r.name);
        if (gn.empty()) { fprintf(stderr, "GGUF: no mapping for %s\n", r.name.c_str()); exit(1); }
        auto it = gs->map.find(gn);
        if (it == gs->map.end()) { fprintf(stderr, "GGUF: missing %s (for %s)\n", gn.c_str(), r.name.c_str()); exit(1); }
        const GgufTensor& gt = it->second;
        const GgufShard& sh = gs->shards[gt.shard];
        uint64_t elems = 1;
        for (int d = 0; d < gt.nd; ++d) elems *= gt.ne[d];
        if (r.store == 1) {
            size_t n = (size_t) elems;
            std::vector<float> sv(n), dv((size_t) r.K);
            if (gt.type == 0) {
                raw.resize(n * 4);
                gg_read_exact(sh.fd, gt.off, raw.data(), raw.size());
                memcpy(sv.data(), raw.data(), n * 4);
            } else if (gt.type == 30) {
                raw.resize(n * 2);
                gg_read_exact(sh.fd, gt.off, raw.data(), raw.size());
                for (size_t i = 0; i < n; ++i) {
                    uint16_t b; memcpy(&b, raw.data() + 2 * i, 2);
                    sv[i] = gg_f32_from_bf16(b);
                }
            } else {
                fprintf(stderr, "GGUF vector %s unsupported type %u\n", r.name.c_str(), gt.type);
                exit(1);
            }
            if (r.name == "output_wide_read.weight" ||
                r.name.find(".attn_read.weight") != std::string::npos || r.name.find(".ffn_read.weight") != std::string::npos ||
                r.name.find(".moe_sc_read.weight") != std::string::npos) {
                for (size_t i = 0; i < (size_t) r.K; ++i) dv[i] = gg_inv_sigmoid(sv[i]);
            } else if (r.name.find(".attn_write.weight") != std::string::npos || r.name.find(".ffn_write.weight") != std::string::npos) {
                for (size_t i = 0; i < (size_t) r.K; ++i) dv[i] = gg_inv_2sigmoid(sv[i]);
            } else if (gg_is_retain(r.name)) {
                if (n != 9) { fprintf(stderr, "GGUF retain %s elems %zu\n", r.name.c_str(), n); exit(1); }
                for (int i = 0; i < 3; ++i) dv[i] = gg_inv_retention(sv[i * 3 + i]);
            } else if (r.name.find(".gdp_a_log.weight") != std::string::npos) {
                for (size_t i = 0; i < (size_t) r.K; ++i) dv[i] = logf(std::max(1e-30f, -sv[i]));
            } else if (gg_is_conv(r.name)) {
                if (n != (size_t) GDN_CH * GDN_CONV) { fprintf(stderr, "GGUF conv %s elems %zu\n", r.name.c_str(), n); exit(1); }
                if (r.name.find("gdp_q_conv.weight") != std::string::npos) {
                    memcpy(dv.data(), sv.data(), (size_t) GDN_QD * GDN_CONV * 4);
                } else if (r.name.find("gdp_k_conv.weight") != std::string::npos) {
                    const int chunk = GDN_QK_D * GDN_CONV;
                    const size_t base = (size_t) GDN_QD * GDN_CONV;
                    for (int h = 0; h < GDN_H; ++h)
                        for (int nh = 0; nh < GDN_NH; ++nh)
                            memcpy(dv.data() + ((h * GDN_NH + nh) * chunk),
                                   sv.data() + base + ((nh * GDN_H + h) * chunk), chunk * 4);
                } else {
                    const int chunk = GDN_V_D * GDN_CONV;
                    const size_t base = (size_t) (GDN_QD + GDN_KD) * GDN_CONV;
                    for (int h = 0; h < GDN_H; ++h)
                        for (int nh = 0; nh < GDN_NH; ++nh)
                            memcpy(dv.data() + ((h * GDN_NH + nh) * chunk),
                                   sv.data() + base + ((nh * GDN_H + h) * chunk), chunk * 4);
                }
            } else {
                if (n != (size_t) r.K) { fprintf(stderr, "GGUF vector %s elems %zu expected %d\n", r.name.c_str(), n, r.K); exit(1); }
                memcpy(dv.data(), sv.data(), (size_t) r.K * 4);
            }
            M5_CK(cudaMemcpy((void*) r.f32, dv.data(), (size_t) r.K * 4, cudaMemcpyHostToDevice));
            ++fmt_count["F32"];
            loaded += r.bytes;
        } else {
            const int pk = gg_perm_kind(r.name);
            if (pk) {
                uint64_t rows_n = elems / (uint64_t) r.K;
                if (gt.type == 8 && r.fmt == F_Q8_0) {
                    const uint64_t nb = (uint64_t) r.K / 32;
                    const uint64_t blocks = rows_n * nb;
                    raw.resize((size_t) blocks * 34);
                    gg_read_exact(sh.fd, gt.off, raw.data(), raw.size());
                    o0.resize((size_t) rows_n * (uint64_t) r.K);
                    o1.resize((size_t) rows_n * nb * 2);
                    for (uint64_t dr = 0; dr < rows_n; ++dr) {
                        uint64_t sr = gg_perm_row(pk, dr);
                        for (uint64_t kc = 0; kc < nb; ++kc) {
                            const uint8_t* src = raw.data() + (sr * nb + kc) * 34;
                            memcpy(o1.data() + (dr * nb + kc) * 2, src, 2);
                            memcpy(o0.data() + dr * (uint64_t) r.K + kc * 32, src + 2, 32);
                        }
                    }
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0], o0.data(), o0.size(), cudaMemcpyHostToDevice));
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[1], o1.data(), o1.size(), cudaMemcpyHostToDevice));
                    ++fmt_count["Q8_0"];
                } else if (gt.type == 30 && r.fmt == F_BF16) {
                    raw.resize((size_t) elems * 2);
                    gg_read_exact(sh.fd, gt.off, raw.data(), raw.size());
                    o0.resize((size_t) elems * 2);
                    for (uint64_t dr = 0; dr < rows_n; ++dr) {
                        uint64_t sr = gg_perm_row(pk, dr);
                        memcpy(o0.data() + dr * (uint64_t) r.K * 2, raw.data() + sr * (uint64_t) r.K * 2, (size_t) r.K * 2);
                    }
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0], o0.data(), o0.size(), cudaMemcpyHostToDevice));
                    ++fmt_count["BF16"];
                } else if (gt.type == 0 && r.fmt == F_BF16) {
                    raw.resize((size_t) elems * 4);
                    gg_read_exact(sh.fd, gt.off, raw.data(), raw.size());
                    o0.resize((size_t) elems * 2);
                    for (uint64_t dr = 0; dr < rows_n; ++dr) {
                        uint64_t sr = gg_perm_row(pk, dr);
                        const float* f = (const float*) (raw.data() + sr * (uint64_t) r.K * 4);
                        uint16_t* b = (uint16_t*) (o0.data() + dr * (uint64_t) r.K * 2);
                        for (uint64_t i = 0; i < (uint64_t) r.K; ++i) b[i] = gg_bf16_from_f32(f[i]);
                    }
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0], o0.data(), o0.size(), cudaMemcpyHostToDevice));
                    ++fmt_count["F32->BF16"];
                } else {
                    fprintf(stderr, "GGUF permuted matrix %s unsupported type %u fmt %s\n", r.name.c_str(), gt.type, fmt_name(r.fmt));
                    exit(1);
                }
                loaded += r.bytes;
                if (sh.fd >= 0) posix_fadvise(sh.fd, (off_t) gt.off, 0, POSIX_FADV_DONTNEED);
                continue;
            }
            if (gt.type == 8) {
                if (r.fmt != F_Q8_0) { fprintf(stderr, "GGUF Q8_0 target %s fmt %s\n", r.name.c_str(), fmt_name(r.fmt)); exit(1); }
                uint64_t total = elems / 32;
                uint64_t chunk = std::min<uint64_t>(total, (uint64_t) (CH / 34));
                raw.resize((size_t) chunk * 34); o0.resize((size_t) chunk * 32); o1.resize((size_t) chunk * 2);
                for (uint64_t blk = 0; blk < total; blk += chunk) {
                    uint64_t nb = std::min<uint64_t>(chunk, total - blk);
                    gg_read_exact(sh.fd, gt.off + blk * 34, raw.data(), (size_t) nb * 34);
                    for (uint64_t i = 0; i < nb; ++i) {
                        const uint8_t* src = raw.data() + i * 34;
                        memcpy(o1.data() + i * 2, src, 2);
                        memcpy(o0.data() + i * 32, src + 2, 32);
                    }
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0] + blk * 32, o0.data(), (size_t) nb * 32, cudaMemcpyHostToDevice));
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[1] + blk * 2, o1.data(), (size_t) nb * 2, cudaMemcpyHostToDevice));
                }
                ++fmt_count["Q8_0"];
            } else if (gt.type == 39) {
                if (r.fmt != F_MXFP4) { fprintf(stderr, "GGUF MXFP4 target %s fmt %s\n", r.name.c_str(), fmt_name(r.fmt)); exit(1); }
                uint64_t total = elems / 32;
                uint64_t chunk = std::min<uint64_t>(total, (uint64_t) (CH / 17));
                raw.resize((size_t) chunk * 17); o0.resize((size_t) chunk * 16); o1.resize((size_t) chunk * 1);
                for (uint64_t blk = 0; blk < total; blk += chunk) {
                    uint64_t nb = std::min<uint64_t>(chunk, total - blk);
                    gg_read_exact(sh.fd, gt.off + blk * 17, raw.data(), (size_t) nb * 17);
                    for (uint64_t i = 0; i < nb; ++i) {
                        const uint8_t* src = raw.data() + i * 17;
                        o1[(size_t) i] = src[0];
                        const uint8_t* q = src + 1;
                        uint8_t* o = o0.data() + i * 16;
#if defined(__aarch64__)
                        {
                            uint8x16_t qv = vld1q_u8(q);
                            uint16x8_t x = vreinterpretq_u16_u8(qv);
                            const uint16x8_t m0f = vdupq_n_u16(0x000f), mf0 = vdupq_n_u16(0x00f0);
                            uint16x8_t lop = vorrq_u16(vandq_u16(x, m0f), vandq_u16(vshrq_n_u16(x, 4), mf0));
                            uint16x8_t hip = vorrq_u16(vandq_u16(vshrq_n_u16(x, 4), m0f), vandq_u16(vshrq_n_u16(x, 8), mf0));
                            vst1q_u8(o, vcombine_u8(vmovn_u16(lop), vmovn_u16(hip)));
                        }
#else
                        for (int j = 0; j < 8; ++j) {
                            uint8_t a = q[2 * j], b = q[2 * j + 1];
                            o[j] = (uint8_t) ((a & 15) | ((b & 15) << 4));
                            o[8 + j] = (uint8_t) ((a >> 4) | (b & 0xf0));
                        }
#endif
                    }
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0] + blk * 16, o0.data(), (size_t) nb * 16, cudaMemcpyHostToDevice));
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[1] + blk * 1, o1.data(), (size_t) nb * 1, cudaMemcpyHostToDevice));
                }
                ++fmt_count["MXFP4"];
            } else if (gt.type == 30) {
                if (r.fmt != F_BF16) { fprintf(stderr, "GGUF BF16 target %s fmt %s\n", r.name.c_str(), fmt_name(r.fmt)); exit(1); }
                uint64_t total_bytes = elems * 2;
                uint64_t chunk = std::min<uint64_t>(total_bytes, (uint64_t) CH);
                raw.resize((size_t) chunk);
                for (uint64_t off = 0; off < total_bytes; off += chunk) {
                    uint64_t nb = std::min<uint64_t>(chunk, total_bytes - off);
                    gg_read_exact(sh.fd, gt.off + off, raw.data(), (size_t) nb);
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0] + off, raw.data(), (size_t) nb, cudaMemcpyHostToDevice));
                }
                ++fmt_count["BF16"];
            } else if (gt.type == 0) {
                if (r.fmt != F_BF16) { fprintf(stderr, "GGUF F32 matrix target %s fmt %s\n", r.name.c_str(), fmt_name(r.fmt)); exit(1); }
                uint64_t total_elems = elems;
                uint64_t chunk_elems = std::min<uint64_t>(total_elems, (uint64_t) (CH / 4));
                raw.resize((size_t) chunk_elems * 4); o0.resize((size_t) chunk_elems * 2);
                for (uint64_t off = 0; off < total_elems; off += chunk_elems) {
                    uint64_t ne = std::min<uint64_t>(chunk_elems, total_elems - off);
                    gg_read_exact(sh.fd, gt.off + off * 4, raw.data(), (size_t) ne * 4);
                    const float* f = (const float*) raw.data();
                    uint16_t* b = (uint16_t*) o0.data();
                    for (uint64_t i = 0; i < ne; ++i) b[i] = gg_bf16_from_f32(f[i]);
                    M5_CK(cudaMemcpy((uint8_t*) r.w.p[0] + off * 2, o0.data(), (size_t) ne * 2, cudaMemcpyHostToDevice));
                }
                ++fmt_count["F32->BF16"];
            } else {
                fprintf(stderr, "GGUF matrix %s unsupported type %u\n", r.name.c_str(), gt.type);
                exit(1);
            }
            loaded += r.bytes;
        }
        if (sh.fd >= 0) posix_fadvise(sh.fd, (off_t) gt.off, 0, POSIX_FADV_DONTNEED);
    }
    M5_CK(cudaDeviceSynchronize());
    m.file_tensor_bytes = loaded;
    if (verbose) {
        printf("loaded %zu tensors, %.2f GB\nformats:", recs.size(), loaded / 1e9);
        for (auto& kv : fmt_count) printf(" [%s x%d]", kv.first.c_str(), kv.second);
        printf("\n");
    }
}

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
    bool is_gguf = false;
    if (S_ISREG(pst.st_mode)) {
        int gfd = open(path, O_RDONLY);
        if (gfd >= 0) {
            char magic[4] = {};
            if (pread(gfd, magic, 4, 0) == 4 && memcmp(magic, "GGUF", 4) == 0) is_gguf = true;
            close(gfd);
        }
    }
    GgufSet gg_main, gg_mtp;
    if (is_gguf) {
        source = "gguf";
        if (!gg_main.open(path)) { fprintf(stderr, "cannot open GGUF: %s\n", path); exit(1); }
        const char* mp = getenv("M5_MTP");
        want_mtp = mp && *mp;
        if (want_mtp && !gg_mtp.open(mp)) { fprintf(stderr, "cannot open GGUF MTP: %s\n", mp); exit(1); }
        P.gguf = true; P.gg_main = &gg_main; P.gg_mtp = want_mtp ? &gg_mtp : nullptr;
    } else if (S_ISDIR(pst.st_mode)) {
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
        fflush(stdout);
        if (getenv("M5_PLAN_ONLY_EXIT")) exit(0);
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

    if (P.gguf) {
        load_gguf_tensors(gg_main, gg_mtp, m, recs, verbose);
        return;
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
