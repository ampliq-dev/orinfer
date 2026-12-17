// q4.cu — Qwen4-35B-A3B decode engine, program `q4`:
//   q4 run   --model M --tokens T.i32 [--n N] [--gen G] [--dump DIR] [--logits F] [--pred F] [--eager] [--force DIR]
//            [--prefix-memory-gib G]
//   q4 gen   --model M -p TEXT [-n N] [--raw] [--think]
//   q4 bench --model M [--tg N] [--depth D]
//   q4 deqcheck --model M --out F          (dequantization hashes of every tensor, against tools/q4/deq_hash.py)
//   q4 bytes --model M                     (weight bytes read per decoded token)
//   q4 spec  --model M -p TEXT [--check] [--mtp-from F] [--dh-rank F [--dh-n N] [--dh-lo nv4|screen|screen2|screen3|screen4]]   (MTP speculative decoding, q4_spec.h)
//   q4 serve --model M [--ctx N] [--spec none|off|auto] [--dh-rank F] [--mmproj F] [--prefix-memory-gib G] [--prefix-warm F]
//            (JSON-lines engine protocol, q4_serve.cuh)
//   q4 prefixcheck --model M --tokens T.i32 [--split N] [--prefix-memory-gib G] [--mtp]  (cache exactness vs cold)
//   q4 vision --mmproj F --image P [--out F]   (vision tower only: grid, timing, embedding rows)
//   q4 vgen --model M --mmproj F --image P -p TEXT [-n N]   (greedy answer about an image)
// The PLE table is read from the second split next to the model (…-00002-of-00002.gguf) unless --ple F is given.
#include "q4_kernels.cuh"
#include "gdn.cuh"
#include "attn.cuh"
#include "q4_prefill.cuh"
#include "q4_ple.h"
#include "q4_front.h"
#include "q4_mm.h"
#include "q4_vision.h"
#include "base/gguf.h"
#include "../core/serve_json.h"

namespace qw { using namespace dec; }

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <climits>
#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <cstring>
#include <map>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace qw {
#include "q4_dhlow.cuh"
#include "q4_tc_verify.cuh"
#include "q4_vi8.cuh"

static const char* DEF_MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

template <int K, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt: format %s not compiled for this matrix\n", fmt_name(w.fmt)); exit(1); }
}
// routed experts: Q4_K / Q5_K / Q6_K / Q8_0 gate-up and down; the shared expert Q8_0 (trunk) or Q5_K (MTP block)
template <int K, class Fn>
void with_fmt_e(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt_e: format %s not compiled for experts\n", fmt_name(w.fmt)); exit(1); }
}
template <int K, class Fn>
void with_fmt_s(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt_s: format %s not compiled for the shared expert / hc\n", fmt_name(w.fmt)); exit(1); }
}

template <class T> static T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

static std::vector<char> read_file(const std::string& p, bool must = true) {
    std::vector<char> v;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); } return v; }
    fseek(f, 0, SEEK_END); v.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (!v.empty() && fread(v.data(), 1, v.size(), f) != v.size()) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}
static bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static void print_mem(const char* when) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256]; std::string out;
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5) || !strncmp(line, "VmRSS", 5)) { line[strcspn(line, "\n")] = 0; out += std::string(" ") + line; }
    fclose(f);
    fprintf(stderr, "mem (%s):%s\n", when, out.c_str());
}
static std::string split2_of(const std::string& p) {
    const std::string a = "-00001-of-00002.gguf";
    if (p.size() > a.size() && p.compare(p.size() - a.size(), a.size(), a) == 0) return p.substr(0, p.size() - a.size()) + "-00002-of-00002.gguf";
    return "";
}

// eager-mode dumps: per name a [T][n] host buffer, written at the end as <name>.f32 / .i32
struct Dumper {
    std::string dir; int T = 0, t = 0;
    std::map<std::string, std::pair<int, std::vector<float>>> f;
    std::map<std::string, std::pair<int, std::vector<int>>> i;
    static std::string key(const char* name, int il) { return il < 0 ? std::string(name) : std::string(name) + "-" + std::to_string(il); }
    void put(const char* name, int il, const float* d, int n, cudaStream_t s) {
        auto& e = f[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0.f); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, n * 4, cudaMemcpyDeviceToHost));
    }
    void puti(const char* name, int il, const int* d, int n, cudaStream_t s) {
        auto& e = i[key(name, il)];
        if (e.second.empty()) { e.first = n; e.second.assign((size_t) T * n, 0); }
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(e.second.data() + (size_t) t * n, d, n * 4, cudaMemcpyDeviceToHost));
    }
    void write() {
        mkdir(dir.c_str(), 0755);
        for (auto& kv : f) { FILE* o = fopen((dir + "/" + kv.first + ".f32").c_str(), "wb"); fwrite(kv.second.second.data(), 4, kv.second.second.size(), o); fclose(o); }
        for (auto& kv : i) { FILE* o = fopen((dir + "/" + kv.first + ".i32").c_str(), "wb"); fwrite(kv.second.second.data(), 4, kv.second.second.size(), o); fclose(o); }
    }
};

static int parse_kv_fmt(const std::string& s) {
    if (s.empty() || s == "f16") return KV_F16;
    if (s == "fp8" || s == "e4m3") return KV_FP8;
    if (s == "i8" || s == "int8") return KV_I8;
    if (s == "q3") return KV_Q3;
    if (s == "q2") return KV_Q2;
    if (s == "q4") return KV_Q4;
    fprintf(stderr, "--kv: f16 | fp8 | i8 | q4 | q3 | q2 (got %s)\n", s.c_str());
    exit(1);
}
static const char* kv_name(int f) { return f == KV_FP8 ? "fp8" : f == KV_I8 ? "i8" : f == KV_Q3 ? "q3" : f == KV_Q2 ? "q2" : f == KV_Q4 ? "q4" : "f16"; }

#ifndef OC_NW
#define OC_NW 4
#endif
struct Engine {
    Model m;
    Ple ple;
    Scr s{};
    cudaStream_t st{};
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    void *gdn_scr = nullptr, *att_scr = nullptr;
    GdnState* gdn_layers[NL] = {};    // the GDN layers (commit after a verify pass)
    int n_gdn = 0;
    unsigned long long* hcf_bar = nullptr;   // grid-barrier counter of k_hc_fused
    bool hcf_on = false;                     // fused hc mix usable (occupancy, formats); Q4_HCF=0 disables
    bool hcf_rows = false;                   // also for verify rows (Q4_HCF=3)
    // tensor-core batched verify expert path (--tc-verify / Q4_TC_VERIFY=1; default = bit-identical row kernels)
    bool tc_verify = false, tc_prewarmed = false;
    int vi8_mode = 0;  // --vi8 / Q4_VI8: 1 dense, 2 expert, 3 both (opt-in, default 0)
    int vi8_mask = 7;  // debug/ablation bits: 1 hc mix, 2 projections, 4 out projection+combine
    int4* tc_jobs = nullptr; int* tc_njobs = nullptr; int* tc_perm = nullptr; int* tc_pidx = nullptr;
    int* tc_rowf = nullptr; int* tc_slotf = nullptr; half* tc_actX = nullptr; float* tc_actY = nullptr;
    half* tc_actD = nullptr; float* tc_downY = nullptr;
    int tc_sh_gu[NL + 1] = {}, tc_sh_down[NL + 1] = {};
    int* d_commit = nullptr;          // device: rows to commit
    int* commit_pin = nullptr;        // pinned staging of the same
    float* iq = nullptr;
    uint8_t* ple_host = nullptr;      // pinned rows of the current token ([PLE_NH][72])
    uint8_t* ple_chunk = nullptr;     // pinned rows of a prefill chunk ([PF_TMAX][PLE_NH][72])
    const uint8_t* ple_chunk_dev = nullptr;
    int* d_ptoks = nullptr;           // prefill chunk tokens
    int max_ctx = 4096;
    bool idx_off = false;         // request/engine max position < IDX_TOPK: QSA indexer never used
    int kv_fmt = KV_F16, idx_fmt = KV_F16;   // compressed cache format (opt-in; 0 = F16 default)
    Dumper* D = nullptr;
    cudaGraphExec_t graph = nullptr;  // full token (logits + argmax)
    uint64_t load_mask = TRUNK_LAYERS;
    std::string mtp_from;             // --mtp-from: load blk.40.* tensors from another GGUF
    std::vector<int> seq;             // tokens of the sequence so far (PLE hashing; image rows hold <|image_pad|>)
    // M-RoPE: rpt[i] = (t, h, w) rope position of cache index i (device table of every attention layer); a text token at
    // index i has rope position i + rdelta (images advance the rope position by max(grid) instead of their rows)
    int4* rpt = nullptr;
    int4* rp_pin = nullptr;           // pinned: rope positions of a prefill chunk
    int* rpos_pin = nullptr;          // pinned: s.rpos after an image chunk
    float* d_emb = nullptr;           // image embedding rows of a chunk [PF_TMAX][E]
    int* d_erow = nullptr;            // per chunk row: row of d_emb or -1
    int rdelta = 0;
    // Q4_SPEC_PROF=1: per-round phase stamps (in-graph %globaltimer) + host timings; default off
    bool prof_on = false;
    unsigned long long *prof_ts = nullptr, *prof_pin = nullptr;
    double prof_graph = 0, prof_pre = 0, prof_ver = 0, prof_catch = 0, prof_commit = 0, prof_tail = 0;
    double prof_ver_R[RMAX + 1] = {};
    long prof_rounds = 0, prof_rounds_R[RMAX + 1] = {};
    void prof_reset() {
        prof_graph = prof_pre = prof_ver = prof_catch = prof_commit = prof_tail = 0;
        for (int i = 0; i <= RMAX; ++i) { prof_ver_R[i] = 0; prof_rounds_R[i] = 0; }
        prof_rounds = 0;
    }

    void init(const char* path, int max_ctx_, const std::string& ple_path = "") {
        max_ctx = (max_ctx_ + KPOOL - 1) / KPOOL * KPOOL;
        if (max_ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "max_ctx %d > %d (engine context limit)\n", max_ctx, qsa::MAX_SEL_CTX); exit(1); }
        idx_off = max_ctx <= IDX_TOPK;
        if (kv_fmt == KV_F16 && idx_fmt != KV_F16) { fprintf(stderr, "--kv-idx requires a compressed --kv\n"); exit(1); }
        if (kv_fmt != KV_F16) {
            if (idx_fmt == KV_F16) idx_fmt = kv_fmt;
            if (attn_version() != 3) { fprintf(stderr, "compressed KV requires --att 3\n"); exit(1); }
        }
        { const char* e = getenv("Q4_TC_VERIFY"); tc_verify = e && e[0] == '1'; }
        vi8_mode = 0;
        if (const char* e = getenv("Q4_VI8")) {
            if (!strcmp(e, "dense") || !strcmp(e, "1")) vi8_mode = 1;
            else if (!strcmp(e, "expert") || !strcmp(e, "2")) vi8_mode = 2;
            else if (!strcmp(e, "all") || !strcmp(e, "3")) vi8_mode = 3;
        }
        load_model(path, m, load_mask, true, 1, mtp_from.empty() ? nullptr : mtp_from.c_str());
        const std::string p2 = ple_path.empty() ? split2_of(path) : ple_path;
        if (p2.empty() || !exists(p2)) { fprintf(stderr, "PLE table file not found (%s); give --ple\n", p2.c_str()); exit(1); }
        ple.open(path, p2);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        alloc_scr(s);
        if (vi8_mode & 1) {
            if (const char* e = getenv("Q4_VI8_MASK")) vi8_mask = atoi(e);
            vi8::init_ctx();
            printf("verify: int8 tensor-core dense path enabled (--vi8, mask %d)\n", vi8_mask);
        }
        if (vi8_mode & 2) {
            bool ok = true;
            for (int il = 0; il < NL && ok; ++il) {
                const Layer& L = m.L[il];
                auto ef = [](int f) { return f == F_Q4_K || f == F_Q5_K || f == F_Q6_K; };
                if (!ef(L.gate.fmt) || !ef(L.up.fmt) || !ef(L.down.fmt) || L.sh_gate.fmt != F_Q8_0 || L.sh_up.fmt != F_Q8_0 || L.sh_down.fmt != F_Q8_0) ok = false;
            }
            if (!ok) { fprintf(stderr, "verify: --vi8 expert formats unsupported in this model, expert int8 disabled\n"); vi8_mode &= ~2; }
        }
        if (vi8_mode & 2) {
            tc_jobs = dalloc<int4>(NEXP); tc_njobs = dalloc<int>(2);
            tc_perm = dalloc<int>(RMAX * TOPK); tc_pidx = dalloc<int>(RMAX * TOPK);
            tc_rowf = dalloc<int>(RMAX * NSLOT); tc_slotf = dalloc<int>(RMAX * NSLOT);
            tc_actY = dalloc<float>(RMAX * NSLOT * FF);
            tc_downY = dalloc<float>(RMAX * NSLOT * E);
            printf("verify: int8 tensor-core expert path enabled (--vi8)\n");
        }
        if (tc_verify) {
            if (!(vi8_mode & 2)) {
                tc_jobs = dalloc<int4>(NEXP); tc_njobs = dalloc<int>(2);
                tc_perm = dalloc<int>(RMAX * TOPK); tc_pidx = dalloc<int>(RMAX * TOPK);
                tc_rowf = dalloc<int>(RMAX * NSLOT); tc_slotf = dalloc<int>(RMAX * NSLOT);
                tc_actX = dalloc<half>(RMAX * E);
                tc_actY = dalloc<float>(RMAX * NSLOT * FF);
                tc_actD = dalloc<half>(RMAX * NSLOT * FF);
                tc_downY = dalloc<float>(RMAX * NSLOT * E);
            }
            printf("verify experts: tensor-core batched path enabled (--tc-verify)\n");
        }
        CK(cudaHostAlloc(&ple_host, (size_t) RMAX * Ple::TOKB_MAX, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_host, 0)); s.ple_rows = (const uint8_t*) dp; }
        iq = dalloc<float>(RMAX * IDX_H * IDX_D);
        CK(cudaHostAlloc(&ple_chunk, (size_t) pf::PF_TMAX * Ple::TOKB_MAX, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_chunk, 0)); ple_chunk_dev = (const uint8_t*) dp; }
        d_ptoks = dalloc<int>(pf::PF_TMAX);
        {   // M-RoPE layout this engine implements (q4_cfg.h mrope_pos)
            gguf::File g(path);
            auto it = g.arr.find("qwen4exp.rope.dimension_sections");
            if (it == g.arr.end() || it->second.size() != 4 || it->second[0] != 11 || it->second[1] != 11 || it->second[2] != 10 || it->second[3] != 0) {
                fprintf(stderr, "unexpected qwen4exp.rope.dimension_sections (11, 11, 10, 0 expected)\n"); exit(1);
            }
        }
        rpt = dalloc<int4>((size_t) max_ctx + 64);
        if (!qsa::tok_sc()) qsa::tok_sc() = dalloc<float>((size_t) qsa::MAX_SEL_CTX / KPOOL);
        if (qsa::ovf_floats(max_ctx) && !qsa::ovf()) {   // QSA scores beyond the shared-memory part, one slot per chunk row
            qsa::ovf_stride() = qsa::ovf_floats(max_ctx);
            qsa::ovf() = dalloc<float>((size_t) pf::PF_TMAX * qsa::ovf_stride());
        }
        CK(cudaHostAlloc(&rp_pin, (size_t) pf::PF_TMAX * sizeof(int4), cudaHostAllocDefault));
        CK(cudaHostAlloc(&rpos_pin, sizeof(int), cudaHostAllocDefault));
        d_emb = dalloc<float>((size_t) pf::PF_TMAX * E);
        d_erow = dalloc<int>(pf::PF_TMAX);
        size_t state = 0;
        const int nl_state = (load_mask >> MTP_LAYER) & 1 ? NL + 1 : NL;
        for (int il = 0; il < nl_state; ++il) {
            if (!m.L[il].attn) {
                gst[il].S = dalloc<float>(GDN_S_BYTES / 4); gst[il].conv = dalloc<float>(GDN_CONV_BYTES / 4);
                state += GDN_S_BYTES + GDN_CONV_BYTES;
            } else if (kv_fmt == KV_F16) {
                ast[il].k = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D); ast[il].v = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D);
                ast[il].ikr = dalloc<float>((size_t) max_ctx * IDX_D); ast[il].ikp = dalloc<float>((size_t) max_ctx / KPOOL * IDX_D);
                ast[il].max_ctx = max_ctx;
                ast[il].rpt = rpt;
                state += (size_t) max_ctx * (ATT_KV * ATT_D * 2 * 2 + IDX_D * 4 + IDX_D);
            } else {
                AttState& a = ast[il];
                a.kv_fmt = kv_fmt; a.idx_fmt = idx_fmt; a.max_ctx = max_ctx; a.rpt = rpt;
                const size_t kcb = kvq::code_bytes(ATT_D, kv_fmt), ksn = kvq::scale_n(ATT_D, kv_fmt);
                const size_t icb = kvq::code_bytes(IDX_D, idx_fmt), isn = kvq::scale_n(IDX_D, idx_fmt);
                const size_t nkv = (size_t) max_ctx * ATT_KV;
                const size_t nip = (size_t) max_ctx / KPOOL;
                a.q.k = dalloc<uint8_t>(nkv * kcb + 16); a.q.ksc = dalloc<float2>(nkv * ksn);
                a.q.v = dalloc<uint8_t>(nkv * kcb + 16); a.q.vsc = dalloc<float2>(nkv * ksn);
                a.q.ikr = dalloc<uint8_t>((size_t) max_ctx * icb + 16); a.q.ikrsc = dalloc<float2>((size_t) max_ctx * isn);
                a.q.ikp = dalloc<uint8_t>(nip * icb + 16); a.q.ikpsc = dalloc<float2>(nip * isn);
                state += nkv * 2 * (kcb + ksn * 8) + (size_t) max_ctx * (icb + isn * 8) + nip * (icb + isn * 8);
            }
        }
        for (int il = 0; il < NL; ++il)
            if (gst[il].S) { gst[il].spec = dalloc<uint8_t>(gdn_spec_bytes(RMAX)); state += gdn_spec_bytes(RMAX); gdn_layers[n_gdn++] = &gst[il]; }
        d_commit = dalloc<int>(1);
        prof_on = getenv("Q4_SPEC_PROF") && getenv("Q4_SPEC_PROF")[0] && getenv("Q4_SPEC_PROF")[0] != '0';
        if (prof_on) { prof_ts = dalloc<unsigned long long>(8); CK(cudaHostAlloc(&prof_pin, 8 * sizeof(unsigned long long), cudaHostAllocDefault)); }
        hcf_init();
        CK(cudaHostAlloc(&commit_pin, 64, cudaHostAllocDefault));
        if (gdn_scratch_bytes()) gdn_scr = dalloc<uint8_t>(gdn_scratch_bytes());
        att_scr = dalloc<uint8_t>(attn_scratch_bytes());
        if (nl_state > NL) {
            mtp_on = true;
            alloc_scr(sm);
            hin = dalloc<float>(HCD); hprev = dalloc<float>(HCD); mact = dalloc<int8_t>(HC * ACT_2E);
            CK(cudaHostAlloc(&hpin, 64 * sizeof(int), cudaHostAllocDefault));
            draft_dev = dalloc<int>(RMAX);
            CK(cudaHostAlloc(&draft_pin, RMAX * sizeof(int), cudaHostAllocDefault));
            CK(cudaHostAlloc(&round_pin, (RMAX + 1) * sizeof(int), cudaHostAllocDefault));
            lp_dev = dalloc<float>(1);
            CK(cudaHostAlloc(&lp_pin, sizeof(float), cudaHostAllocDefault));
        }
        if (kv_fmt == KV_F16) printf("state: %.1f MB (max_ctx %d)%s\n", state / 1e6, max_ctx, mtp_on ? ", MTP block loaded" : "");
        else printf("state: %.1f MB (max_ctx %d, kv %s, idx %s)%s\n", state / 1e6, max_ctx, kv_name(kv_fmt), kv_name(idx_fmt), mtp_on ? ", MTP block loaded" : "");
        check_formats();
        pfg::predequant_model(m);
        if (tc_verify) tc_prewarm();
        { int iv = idx_off ? 1 : 0; CK(cudaMemcpyToSymbolAsync(q4_qsa_off, &iv, sizeof(int), 0, cudaMemcpyHostToDevice, st)); }
        CK(cudaDeviceSynchronize());
    }
    void set_idx_off(bool v) {
        idx_off = v;
        int iv = v ? 1 : 0;
        CK(cudaMemcpyToSymbolAsync(q4_qsa_off, &iv, sizeof(int), 0, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
    }
    void destroy_graphs() {
        if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; }
        for (int i = 0; i <= RMAX; ++i) {
            if (vgraph[i]) { CK(cudaGraphExecDestroy(vgraph[i])); vgraph[i] = nullptr; }
            if (dgraph[i]) { CK(cudaGraphExecDestroy(dgraph[i])); dgraph[i] = nullptr; }
            if (rgraph[i]) { CK(cudaGraphExecDestroy(rgraph[i])); rgraph[i] = nullptr; }
        }
        if (g_mdraft) { CK(cudaGraphExecDestroy(g_mdraft)); g_mdraft = nullptr; }
        if (g_mcatch) { CK(cudaGraphExecDestroy(g_mcatch)); g_mcatch = nullptr; }
        if (dgraph_step) { CK(cudaGraphExecDestroy(dgraph_step)); dgraph_step = nullptr; }
        if (dgraph_cont) { CK(cudaGraphExecDestroy(dgraph_cont)); dgraph_cont = nullptr; }
    }
    // server requests may switch between long contexts (QSA enabled) and short prompts (indexer skipped); recapture the
    // token/verify/draft graphs for the mode so the skipped indexer nodes are not even launched. cli sets idx_off before
    // its one-time capture, so this is a no-op there.
    void ensure_idx_off(bool v) {
        if (idx_off == v) return;
        CK(cudaStreamSynchronize(st));
        destroy_graphs();
        set_idx_off(v);
        capture(0);
        capture_verify();
        capture_mtp();
        capture_round();
    }
    // per-token buffers for RMAX rows (strides S_* of q4_kernels.cuh)
    static void alloc_scr(Scr& s) {
        s.pos = dalloc<int>(RMAX); s.rpos = dalloc<int>(RMAX); s.tok = dalloc<int>(RMAX); s.pred = dalloc<int>(RMAX);
        s.X = dalloc<float>(RMAX * S_X); s.parts = dalloc<float>(RMAX * S_PARTS);
        s.xn = dalloc<float>(RMAX * S_X); s.actN = dalloc<int8_t>(RMAX * S_ACTN); s.lo = dalloc<float>(RMAX * S_LO);
        s.actE = dalloc<int8_t>(RMAX * S_ACTE); s.xnf = dalloc<float>(RMAX * E);
        s.proj = dalloc<float>(RMAX * S_PROJ); s.iproj = dalloc<float>(RMAX * IDX_PROJ);
        s.actV = dalloc<int8_t>(RMAX * S_ACTV); s.vf = dalloc<float>(RMAX * GDN_VD);
        s.m = dalloc<float>(RMAX * E);
        s.logit_r = dalloc<float>(RMAX * (NEXP + 1));
        s.ids = dalloc<int>(RMAX * S_IDS); s.wts = dalloc<float>(RMAX * S_WTS); s.ticket = dalloc<int>(RMAX * 4);
        s.actD = dalloc<int8_t>(RMAX * S_ACTD);
        s.logits = dalloc<float>((size_t) RMAX * VOCAB);
        s.bmax = dalloc<float>(RMAX * AM_BLOCKS); s.bidx = dalloc<int>(RMAX * AM_BLOCKS);
        s.pemb = dalloc<float>(RMAX * PLE_IN); s.pkv = dalloc<float>(RMAX * (HCD + E)); s.pring = dalloc<float>((size_t) PLE_RING * HCD);
    }
    // row r of the per-token buffers (the PLE ring is shared: rows run in position order)
    Scr row(int r) const {
        Scr q = s;
        q.pos += r; q.rpos += r; q.tok += r; q.pred += r;
        q.X += r * S_X; q.parts += r * S_PARTS; q.xn += r * S_X; q.actN += r * S_ACTN; q.lo += r * S_LO; q.actE += r * S_ACTE;
        q.xnf += r * E; q.proj += r * S_PROJ; q.iproj += r * IDX_PROJ; q.actV += r * S_ACTV; q.vf += r * GDN_VD; q.m += r * E;
        q.logit_r += r * (NEXP + 1); q.ids += r * S_IDS; q.wts += r * S_WTS; q.ticket += r * 4; q.actD += r * S_ACTD;
        q.logits += (size_t) r * VOCAB; q.bmax += r * AM_BLOCKS; q.bidx += r * AM_BLOCKS;
        q.ple_rows += (size_t) r * ple.tokb; q.pemb += r * PLE_IN; q.pkv += r * (HCD + E);
        return q;
    }
    void check_formats() {
        auto need = [](bool ok, const char* what, int f) { if (!ok) { fprintf(stderr, "unexpected format %s: %s\n", fmt_name(f), what); exit(1); } };
        need(m.head.fmt == F_Q6_K || m.head.fmt == F_Q8_0, "head (Q6_K or Q8_0)", m.head.fmt);
        need(m.tok_embd.fmt == F_IQ4_NL || m.tok_embd.fmt == F_Q8_0, "token_embd (IQ4_NL or Q8_0)", m.tok_embd.fmt);
        need(m.ple.kv.fmt == F_BF16 || m.ple.kv.fmt == F_Q8_0, "PLE key/value (BF16 or Q8_0)", m.ple.kv.fmt);
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            need(L.gate.fmt == L.up.fmt, "experts up (= gate)", L.up.fmt);
            need(L.sh_gate.fmt == L.sh_up.fmt && L.sh_down.fmt == L.sh_gate.fmt, "shared expert (one format)", L.sh_up.fmt);
            if (L.attn) need(L.idx.fmt == F_BF16, "indexer projection (BF16)", L.idx.fmt);
        }
    }
    void reset() {
        for (int il = 0; il < NL; ++il)
            if (gst[il].S) { CK(cudaMemsetAsync(gst[il].S, 0, GDN_S_BYTES, st)); CK(cudaMemsetAsync(gst[il].conv, 0, GDN_CONV_BYTES, st)); }
        CK(cudaMemsetAsync(s.pring, 0, (size_t) PLE_RING * HCD * 4, st));
        CK(cudaMemsetAsync(s.pos, 0, 4, st));
        CK(cudaMemsetAsync(s.rpos, 0, 4, st));
        if (hprev) CK(cudaMemsetAsync(hprev, 0, HCD * 4, st));
        CK(cudaStreamSynchronize(st));
        seq.clear();
        rdelta = 0;
    }

    void dump(const char* n, int il, const float* d, int len) { if (D) D->put(n, il, d, len, st); }

    // hc mix of the current X of R rows (partials: np per stream) -> actE / xnf (mixed), lo (down | inject)
    template <int ROWS, int R>
    static bool hcf_fits() {
        CK(cudaFuncSetAttribute(k_hc_fused<ROWS, R>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        int nb = 0, nsm = 0, dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_hc_fused<ROWS, R>, HCF_NW * 32, 0));
        return nb * nsm >= HCF_NB;
    }
    // ---------------------------------------------------------------------------------- tensor-core verify experts
    void tc_prewarm() {
        if (tc_prewarmed) return;
        tc_prewarmed = true;
        for (int il = 0; il < NL; ++il) {
            const Layer& L = m.L[il];
            tc_sh_gu[il] = std::min(pfg::wshift(L.sh_gate, E), pfg::wshift(L.sh_up, E));
            tc_sh_down[il] = pfg::wshift(L.sh_down, FF);
        }
        pfg::gemm_attr<F_Q4_K, E>(); pfg::gemm_attr<F_Q5_K, E>(); pfg::gemm_attr<F_Q6_K, E>(); pfg::gemm_attr<F_Q8_0, E>();
        pfg::gemm_attr<F_Q5_K, FF>(); pfg::gemm_attr<F_Q6_K, FF>(); pfg::gemm_attr<F_Q8_0, FF>();
        CK(cudaGetLastError());
    }
    template <int R>
    void tc_ffn_layer(int il) {
        const Layer& L = m.L[il];
        tc_prewarm();
        vi8::k_vi8_group<R><<<1, 256, 0, st>>>(s.ids, tc_perm, tc_pidx, tc_jobs, tc_njobs, tc_rowf, tc_slotf);
        tc::k_deq_rows<E><<<(R * E + 255) / 256, 256, 0, st>>>(s.actE, S_ACTE, R, tc_actX);
        {   // routed gate/up: grouped fit, one weight read per union expert, all rows routed to it
            pfg::GemmP g{};
            g.w = pfg::planes(L.gate); g.u = pfg::planes(L.up); g.dual = 1; g.row0 = 0; g.M = 2 * FF;
            g.X = tc_actX; g.ldx = E; g.gather = tc_perm; g.T = R;
            g.Y = tc_actY; g.ldy = FF; g.epi = pfg::EPI_SWIGLU_F32;
            g.jobs = tc_jobs; g.njobs = tc_njobs; g.rows_per_exp = FF; g.shift = 0;
            pfg::gemm_any(E, L.gate.fmt, g, R * TOPK, 16, st);
        }
        {   // shared gate/up: dense dual GEMM over the R rows, appended after the routed positions
            pfg::GemmP g{};
            g.w = pfg::planes(L.sh_gate); g.u = pfg::planes(L.sh_up); g.dual = 1; g.row0 = 0; g.M = 2 * FF;
            g.X = tc_actX; g.ldx = E; g.T = R;
            g.Y = tc_actY + (size_t) R * TOPK * FF; g.ldy = FF; g.epi = pfg::EPI_SWIGLU_F32;
            g.shift = tc_sh_gu[il];
            pfg::gemm_any(E, L.sh_gate.fmt, g, 1, 16, st);
        }
        tc::k_quant_flat<FF><<<(R * NSLOT * (FF / 32) + 7) / 8, 256, 0, st>>>(tc_actY, tc_rowf, tc_slotf, R * NSLOT, s.actD);
        tc::k_deq_flat<FF><<<(R * NSLOT * FF + 255) / 256, 256, 0, st>>>(s.actD, tc_rowf, tc_slotf, R * NSLOT, tc_actD);
        {   // routed down: grouped GEMM, compact input/output rows
            pfg::GemmP g{};
            g.w = pfg::planes(L.down); g.M = E; g.X = tc_actD; g.ldx = FF; g.T = R;
            g.Y = tc_downY; g.ldy = E; g.epi = pfg::EPI_F32;
            g.jobs = tc_jobs; g.njobs = tc_njobs; g.rows_per_exp = E; g.shift = 0;
            pfg::gemm_any(FF, L.down.fmt, g, R * TOPK, 16, st);
        }
        {   // shared down: dense GEMM over the R rows
            pfg::GemmP g{};
            g.w = pfg::planes(L.sh_down); g.M = E; g.X = tc_actD + (size_t) R * TOPK * FF; g.ldx = FF; g.T = R;
            g.Y = tc_downY + (size_t) R * TOPK * E; g.ldy = E; g.epi = pfg::EPI_F32;
            g.shift = tc_sh_down[il];
            pfg::gemm_any(FF, L.sh_down.fmt, g, 1, 16, st);
        }
        tc::k_combine<R><<<E / (8 * 2), 256, 0, st>>>(tc_downY, tc_pidx, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
        CK(cudaGetLastError());
    }
    void hcf_init() {
        hcf_bar = dalloc<unsigned long long>(2);
        const char* e = getenv("Q4_HCF");
        hcf_on = !(e && e[0] == '0');
        hcf_rows = e && e[0] == '3';
        hcf_on = hcf_on && hcf_fits<HC_DI, 1>() && hcf_fits<HC_LR, 1>() && hcf_fits<HC_DI, 2>() && hcf_fits<HC_LR, 2>() &&
                 hcf_fits<HC_DI, 3>() && hcf_fits<HC_LR, 3>() && hcf_fits<HC_DI, 4>() && hcf_fits<HC_LR, 4>();
        if (!hcf_on && !(e && e[0] == '0')) fprintf(stderr, "hc mix: fused kernel not resident on all SMs, using three kernels\n");
    }
    static bool hcf_fmt(const HcW& h) {
        auto al = [](const void* p) { return ((uintptr_t) p & 15) == 0; };
        return h.di.fmt == F_Q8_0 && h.up.fmt == F_Q8_0 && al(h.up.p[0]) && al(h.up.p[1]);
    }
    // hc mix: one k_hc_fused launch (plain step, Q8_0 W_di / W_up), else k_hc_norm + k_hc_di + k_hc_mix*
    template <int R>
    void hc_mix(const HcW& h, int np, bool inject) {
        if constexpr (R > 1) {
            if ((vi8_mode & 1) && (vi8_mask & 1) && h.di.fmt == F_Q8_0 && h.up.fmt == F_Q8_0) {
                k_hc_norm<<<dim3(HCD / NT_N, R), NT_N, 0, st>>>(s.X, s.parts, np, h.norm, s.xn, s.actN);
                vi8::ActQ8 xa{s.actN, S_ACTN, reinterpret_cast<const half2*>(s.actN + HCD), S_ACTN / 4};
                vi8::launch_q8_split<HCD, 8>(h.di, xa, h.di.rows, R, s.lo, S_LO, 1.f / HC, st);
                vi8::k_vi8_quant_z<<<R, 256, 0, st>>>(s.lo, R, vi8::ctx().zq);
                vi8::k_vi8_hc_up<<<E / 32, 128, 0, st>>>(h.up, vi8::ctx().zq, s.xn, s.xnf, s.actE, R);
                CK(cudaGetLastError());
                return;
            }
        }
        if constexpr (R <= 4) {
            if (hcf_on && hcf_fmt(h) && (R == 1 || hcf_rows)) {
                const auto fdi = mv::FQ8<HCD>::mk(h.di.p[0], h.di.p[1], nullptr, nullptr);
                const int8_t* uc = (const int8_t*) h.up.p[0]; const half* us = (const half*) h.up.p[1];
                auto go = [&](auto kern) { kern<<<HCF_NB, HCF_NW * 32, 0, st>>>(s.X, s.parts, np, h.norm, s.xn, s.actN, fdi, s.lo, uc, us, s.actE, s.xnf, hcf_bar); };
                if (inject) go(k_hc_fused<HC_DI, R>); else go(k_hc_fused<HC_LR, R>);
                CK(cudaGetLastError());
                return;
            }
        }
        k_hc_norm<<<dim3(HCD / NT_N, R), NT_N, 0, st>>>(s.X, s.parts, np, h.norm, s.xn, s.actN);
        with_fmt_s<HCD>(h.di, [&](auto f) {
            using F = decltype(f);
            if (inject) k_hc_di<F, HC_DI, 4, R><<<hc_di_blocks<F, HC_DI>(), 128, 0, st>>>(f, s.actN, s.lo);
            else k_hc_di<F, HC_LR, 4, R><<<hc_di_blocks<F, HC_LR>(), 128, 0, st>>>(f, s.actN, s.lo);
        });
        if (h.up.fmt == F_Q8_0) {
            if (R == 1) k_hc_mix_f1<1><<<E / 32, 128, 0, st>>>((const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.lo, s.xn, s.actE, s.xnf);
            else k_hc_mix_f<R><<<E / 32, 128, 0, st>>>((const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.lo, s.xn, s.actE, s.xnf);
        }
        else if (R == 1) with_fmt_s<HC_LR>(h.up, [&](auto f) { k_hc_mix<decltype(f)><<<E / 32, 128, 0, st>>>(f, s.lo, s.xn, s.actE, s.xnf); });   // MTP block (Q5_K)
        else { fprintf(stderr, "hc up projection: Q8_0 expected for verify rows\n"); exit(1); }
        CK(cudaGetLastError());
    }

    // int8 tensor-core FFN for R verify rows: routed union experts (one read per union expert, compact
    // positions) + shared expert dense + down, all with q8_1 activations and f32 combine.
    template <int R>
    void vi8_ffn_layer(int il) {
        const Layer& L = m.L[il];
        vi8::k_vi8_group<R><<<1, 256, 0, st>>>(s.ids, tc_perm, tc_pidx, tc_jobs, tc_njobs, tc_rowf, tc_slotf);
        auto pl = [](const WQ& w) { return pfg::Planes{w.p[0], w.p[1], w.p[2], w.p[3]}; };
        {
            vi8::E8P p{};
            p.w = pl(L.gate); p.u = pl(L.up); p.dual = 1; p.M = 2 * FF; p.rows_per_exp = FF;
            p.jobs = tc_jobs; p.njobs = tc_njobs;
            p.xq = s.actE; p.xrow_stride = S_ACTE; p.xslot_stride = 0; p.gather = tc_perm;
            p.Y = tc_actY; p.ldy = FF;
            if (L.gate.fmt == F_Q4_K) vi8::launch_e8<F_Q4_K, E, true>(p, R * TOPK, st);
            else if (L.gate.fmt == F_Q5_K) vi8::launch_e8<F_Q5_K, E, true>(p, R * TOPK, st);
            else vi8::launch_e8<F_Q6_K, E, true>(p, R * TOPK, st);
        }
        {
            vi8::ActQ8 xa{s.actE, S_ACTE, reinterpret_cast<const half2*>(s.actE + E), S_ACTE / 4};
            vi8::launch_dual_swiglu<E>(L.sh_gate, L.sh_up, xa, FF, R, tc_actY, FF, R * TOPK, st);
        }
        tc::k_quant_flat<FF><<<(R * NSLOT * (FF / 32) + 7) / 8, 256, 0, st>>>(tc_actY, tc_rowf, tc_slotf, R * NSLOT, s.actD);
        {
            vi8::E8P p{};
            p.w = pl(L.down); p.dual = 0; p.M = E; p.rows_per_exp = E;
            p.jobs = tc_jobs; p.njobs = tc_njobs;
            p.xq = s.actD; p.xrow_stride = S_ACTD; p.xslot_stride = ACT_D; p.rowf = tc_rowf; p.slotf = tc_slotf;
            p.Y = tc_downY; p.ldy = E;
            if (L.down.fmt == F_Q4_K) vi8::launch_e8<F_Q4_K, FF, false>(p, R * TOPK, st);
            else if (L.down.fmt == F_Q5_K) vi8::launch_e8<F_Q5_K, FF, false>(p, R * TOPK, st);
            else vi8::launch_e8<F_Q6_K, FF, false>(p, R * TOPK, st);
        }
        {
            vi8::ActQ8 xa{s.actD + TOPK * ACT_D, S_ACTD, reinterpret_cast<const half2*>(s.actD + TOPK * ACT_D + FF), S_ACTD / 4};
            vi8::launch_q8<FF>(L.sh_down, xa, E, R, tc_downY + (size_t) R * TOPK * E, E, 1.f, st);
        }
        vi8::k_vi8_combine_fast<R, true><<<dim3(E / 128, R), 128, 0, st>>>(tc_downY, tc_pidx, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
        CK(cudaGetLastError());
    }

    // one layer for the R rows of s (np: partials per stream of the residual producer, updated)
    template <int R>
    void layer_rows(int il, int& np) {
        const Layer& L = m.L[il];
        if (il == PLE_LAYER) {
            for (int r = 0; r < R; ++r) {
                if (ple.q8) k_ple_emb<true><<<1, 256, 0, st>>>(row(r).ple_rows, row(r).pemb);
                else k_ple_emb<false><<<1, 256, 0, st>>>(row(r).ple_rows, row(r).pemb);
            }
            if (m.ple.kv.fmt == F_Q8_0)
                k_mv_q8<PLE_IN, 8, R><<<(HCD + E) / 8, 256, 0, st>>>((const int8_t*) m.ple.kv.p[0], (const half*) m.ple.kv.p[1],
                                                                   HCD + E, s.pemb, s.pkv, PLE_IN, HCD + E);
            else
                k_mv_bf16<PLE_IN, 8, R><<<(HCD + E) / 8, 256, 0, st>>>((const uint16_t*) m.ple.kv.p[0], HCD + E, s.pemb, s.pkv, PLE_IN, HCD + E);
            for (int r = 0; r < R; ++r) k_ple_mix<<<1, PLE_NT, 0, st>>>(row(r), m.ple);
            CK(cudaGetLastError());
            np = 1;
            dump("ple_emb", -1, s.pemb, PLE_IN);
            dump("ple_out", il, s.X, HCD);
        }
        dump("l_in", il, s.X, HCD);
        hc_mix<R>(L.hca, np, true);
        dump("attn_in", il, s.xnf, E);
        {
            bool vi8_ok = (vi8_mode & 1) && (vi8_mask & 2) && R > 1 && L.nproj > 0;
            for (int k = 0; k < L.nproj; ++k) vi8_ok = vi8_ok && L.proj[k].w.fmt == F_Q8_0;
            if (vi8_ok) {
                vi8::ActQ8 xa{s.actE, S_ACTE, reinterpret_cast<const half2*>(s.actE + E), S_ACTE / 4};
                for (int k = 0; k < L.nproj; ++k)
                    vi8::launch_q8<E>(L.proj[k].w, xa, L.proj[k].w.rows, R, s.proj + L.proj[k].row0, S_PROJ, 1.f, st);
            } else {
                SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj;
                int nb = 0;
                for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
                P.blk0[L.nproj] = nb;
                k_mv_seg<R><<<nb, SEG_NW * 32, 0, st>>>(P);
            }
        }
        CK(cudaGetLastError());
        if (!L.attn) {
            if (R == 1) {
                GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = gdn_scr; io.layer = il;
                gdn_enqueue(L.gdn, gst[il], io, st);
            } else {   // verify rows: S and the conv ring stay; the row records go to the stash (commit() replays them)
                gdn_enqueue_spec(L.gdn, gst[il], RMAX, s.proj, S_PROJ, R, s.pos, s.actV, s.vf, st);
            }
        } else {
            if (!idx_off)
                k_mv_bf16<E, 8, R, true><<<IDX_PROJ / 8, 256, 0, st>>>((const uint16_t*) L.idx.p[0], IDX_PROJ, s.xnf, s.iproj, E, IDX_PROJ);
            for (int r = 0; r < R; ++r) {
                const Scr q = row(r);
                AttIO io; io.pos = q.pos; io.rpos = q.rpos; io.proj = q.proj; io.iproj = idx_off ? nullptr : q.iproj; io.iq = iq + r * IDX_H * IDX_D;
                io.out_q8 = q.actV; io.out_f32 = q.vf; io.scratch = att_scr; io.layer = il;
                attn_enqueue(L.att, ast[il], io, st);
            }
        }
        CK(cudaGetLastError());
        dump("mix_out", il, s.vf, GDN_VD);
        if (R > 1 && (vi8_mode & 1) && (vi8_mask & 4) && L.out.fmt == F_Q8_0) {
            vi8::ActQ8 xa{s.actV, S_ACTV, reinterpret_cast<const half2*>(s.actV + GDN_VD), S_ACTV / 4};
            vi8::launch_q8<GDN_VD>(L.out, xa, E, R, s.m, E, 1.f, st);
            np = E / 128;
            vi8::k_vi8_combine_fast<R, false><<<dim3(np, R), 128, 0, st>>>(s.m, nullptr, nullptr, s.lo + HC_LR, s.m, s.X, s.parts);
        } else {
            with_fmt_s<GDN_VD>(L.out, [&](auto f) {
                using F = decltype(f);
                constexpr int RPW = mv::rpw_for(F::CPR);
                np = E / (OC_NW * RPW);
                k_out_comb<F, GDN_VD, OC_NW, R><<<np, OC_NW * 32, 0, st>>>(f, s.actV, s.lo + HC_LR, s.m, s.X, s.parts);
            });
        }
        CK(cudaGetLastError());
        dump("attn_out", il, s.m, E);
        hc_mix<R>(L.hcf, np, true);
        dump("ffn_in", il, s.xnf, E);
        k_router<R><<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.sh_gate_inp, il);
        CK(cudaGetLastError());
        if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, NSLOT); }
        if (R > 1 && (vi8_mode & 2)) {
            vi8_ffn_layer<R>(il);
            np = E / 128;
        } else if (tc_verify && R > 1) {
            tc_ffn_layer<R>(il);
            np = E / (8 * 2);
        } else {
            with_fmt_e<E>(L.gate, [&](auto g) {
                with_fmt_s<E>(L.sh_gate, [&](auto gs) {
                    using F = decltype(g); using FS = decltype(gs);
                    const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
                    const FS us = FS::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
                    if (R == 1) k_ffn_gu1<F, FS><<<dim3(FF / 32, NSLOT, 1), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
                    else k_ffn_gu<F, FS, R><<<dim3(FF / 32, R * TOPK + 1), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
                });
            });
            CK(cudaGetLastError());
            with_fmt_e<FF>(L.down, [&](auto d) {
                with_fmt_s<FF>(L.sh_down, [&](auto ds) {
                    using F = decltype(d); using FS = decltype(ds);
                    constexpr int RPW = dn_rpw<F, FS>();
                    np = E / (8 * RPW);
                    k_ffn_dn<F, FS, 8, R><<<np, 256, 0, st>>>(d, ds, s.actD, s.ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
                });
            });
            CK(cudaGetLastError());
        }
        dump("ffn_out", il, s.m, E);
        dump("l_out", il, s.X, HCD);
    }

    // R tokens s.tok[0..R) at positions *s.pos + r (their PLE rows in ple_host rows r) -> logits / pred of every row.
    // R = 1 is the plain step (pos += 1; feed: tok = pred); R > 1 is a verify pass: positions stay, the GDN states run
    // through all R rows without changing S (gdn_enqueue_spec; commit() replays the accepted prefix).
    template <int R>
    void enqueue_rows(int feed, bool head = true) {
        if (R > 1) k_rows_pos<<<1, 32, 0, st>>>(s.pos, s.rpos, R);
        for (int r = 0; r < R; ++r) {
            if (m.tok_embd.fmt == F_Q8_0) k_embed_q8<<<N_B, NT_N, 0, st>>>(row(r), m.tok_embd);
            else k_embed<<<N_B, NT_N, 0, st>>>(row(r), m.tok_embd);
        }
        CK(cudaGetLastError());
        dump("embd", -1, s.X, E);
        int np = N_B;
        for (int il = 0; il < NL; ++il) layer_rows<R>(il, np);
        if (!head) { k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos); CK(cudaGetLastError()); return; }
        enqueue_head<R>(np);
        for (int r = 0; r < R; ++r) k_argmax<<<AM_BLOCKS, 256, 0, st>>>(row(r), R == 1 ? feed : 0, R == 1 ? 1 : 0);
        CK(cudaGetLastError());
    }
    void enqueue_token(int feed, bool head = true) { enqueue_rows<1>(feed, head); }
    template <int R = 1>
    void enqueue_head(int np, const HcW* hc = nullptr) {
        hc_mix<R>(hc ? *hc : m.out_hc, np, false);
        dump("result_norm", -1, s.xnf, E);
        if (m.head.fmt == F_Q8_0) {
            auto f = mv::FQ8<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 16);
            k_head_r<mv::FQ8<E>, R><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
        } else {
            auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
            const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
            k_head_r<mv::FQ6K<E>, R><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
        }
        CK(cudaGetLastError());
    }
    // after a verify pass of R rows: keep the first n (1 <= n <= R): the GDN layers replay the accepted rows' records
    // into their states (one launch for all layers; same per-row arithmetic as a plain step), pos += n
    void commit(int n, int R) {
        *commit_pin = n;
        CK(cudaMemcpyAsync(d_commit, commit_pin, 4, cudaMemcpyHostToDevice, st));
        gdn_commit(gdn_layers, n_gdn, RMAX, d_commit, st);
        pf::k_pos_add<<<1, 1, 0, st>>>(s.pos, s.rpos, n);
        CK(cudaGetLastError());
        seq.resize(seq.size() - (R - n));
    }
    cudaGraphExec_t vgraph[RMAX + 1] = {};   // verify passes by row count (2..RMAX)
    void capture_verify() {
        for (int R = 2; R <= RMAX; ++R) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            switch (R) { case 2: enqueue_rows<2>(0); break; case 3: enqueue_rows<3>(0); break; case 4: enqueue_rows<4>(0); break; case 5: enqueue_rows<5>(0); break; case 6: enqueue_rows<6>(0); break; default: enqueue_rows<7>(0); }
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&vgraph[R], g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    // verify pass: tokens toks[0..R) at the next R positions (appended to seq; commit() trims the rejected ones)
    void verify(const int* toks, int R) {
        CK(cudaStreamSynchronize(st));
        const int p = (int) seq.size();
        seq.insert(seq.end(), toks, toks + R);
        ple.gather(seq.data(), p, R, ple_host);
        CK(cudaMemcpyAsync(s.tok, toks, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(vgraph[R], st));
    }

    // ---- MTP drafter (blk.40). Entry at position q: (token y_q, trunk hidden H_{q-1} in hin) -> MTP row q (its KV /
    // indexer rows), draft for position q + 1 (with head). sm holds the MTP rows' scratch, sm.pos the entry position.
    bool mtp_on = false;
    bool mtp_prompt = true;    // prompt chunks also fill the MTP rows
    Scr sm{};
    float* hin = nullptr;      // [HCD] hidden of the entry
    float* hprev = nullptr;    // [HCD] trunk hidden of the last trunk position (after its step / verify row)
    int8_t* mact = nullptr;    // [HC][ACT_2E]
    int* hpin = nullptr;       // pinned host ints (positions, tokens)
    cudaGraphExec_t g_mdraft = nullptr, g_mcatch = nullptr;
    // one-graph speculative round: draft chain per depth D (1..DMAX) and verify+accept+commit+catch-up per R = D+1 (2..RMAX)
    cudaGraphExec_t dgraph[RMAX + 1] = {}, rgraph[RMAX + 1] = {};
    int* draft_dev = nullptr;  // device: drafted tokens [RMAX]
    int* draft_pin = nullptr;  // pinned host: same
    int* round_pin = nullptr;  // pinned host: verify preds [RMAX] + accepted row count at [RMAX]
    cudaGraphExec_t dgraph_step = nullptr, dgraph_cont = nullptr;   // adaptive draft: first / continuation step (+ head lp)
    float* lp_dev = nullptr;   // device: log probability of the drafted token
    float* lp_pin = nullptr;   // pinned host: same
    int* dh_inv = nullptr;     // ranked draft head: global token id -> row of dh.logits
    int dh_n = 0; WQ dh{}; int* dh_map = nullptr;   // draft head: Q6_K rows of the dh_n top-ranked tokens
    int* dh_cand_pin = nullptr; float* dh_clog_pin = nullptr; int* dh_cnt_pin = nullptr;   // sampled draft: screen candidates on host
    std::vector<int> dh_map_host;   // row -> global token id (identity for the full head)
    void make_draft_head(const std::string& rank_file, int n) {
        if (m.head.fmt != F_Q6_K && m.head.fmt != F_Q8_0) {
            fprintf(stderr, "draft head: the ranked-row gather is Q6_K/Q8_0 only (head is %s)\n", fmt_name(m.head.fmt)); exit(1);
        }
        auto r = read_file(rank_file);
        if ((long) r.size() != (long) VOCAB * 4 || n <= 0 || n > VOCAB) { fprintf(stderr, "draft head: bad rank file / size\n"); exit(1); }
        dh_map = dalloc<int>(n);
        CK(cudaMemcpy(dh_map, r.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        std::vector<int> inv(VOCAB, -1);
        const int* map = (const int*) r.data();
        dh_map_host.assign(map, map + n);
        for (int i = 0; i < n; ++i) inv[map[i]] = i;
        dh_inv = dalloc<int>(VOCAB);
        CK(cudaMemcpy(dh_inv, inv.data(), (size_t) VOCAB * 4, cudaMemcpyHostToDevice));
        dh = m.head;
        const bool q8 = m.head.fmt == F_Q8_0;
        const size_t sz[4] = {q8 ? (size_t) E : (size_t) E / 2, q8 ? (size_t) E / 16 : (size_t) E / 4,
                              q8 ? (size_t) 0 : (size_t) E / 16, q8 ? (size_t) 0 : (size_t) E / 256 * 2};
        for (int p = 0; p < 4; ++p) dh.p[p] = sz[p] ? dalloc<uint8_t>((size_t) n * sz[p]) : nullptr;
        dh.rows = n;
        if (q8) k_gather_q8<<<n, 128>>>(m.head, dh, dh_map, n);
        else k_gather_q6k<<<n, 128>>>(m.head, dh, dh_map, n);
        CK(cudaDeviceSynchronize());
        dh_n = n;
        const double rowb = q8 ? E + E / 16 : 1680.0;
        printf("draft head: %d rows (%.1f MB, %s)\n", n, n * rowb / 1e6, fmt_name(m.head.fmt));
    }
    // ---- low-bit draft head (q4_dhlow.cuh): a 4-bit/2-bit side copy of the same output rows (Q6_K or Q8_0),
    // built at load. dh_lo 0 = off (full head rows, unchanged path), 1 = NVFP4 argmax, 2 = NVFP4 screen + exact
    // rescore, 3 = 2-bit screen + exact rescore, 4 = 3-bit screen + exact rescore.
    int dh_lo = 0, dh_cap = 512;   // 0 off, 1 nv4, 2 nv4 screen, 3 2-bit screen, 4 3-bit screen
    WQ dhl{};                   // NVFP4 (qs, sc) rows of the same table (modes 1/2)
    uint8_t* dhl_q = nullptr; uint8_t* dhl_s = nullptr;   // 2/3-bit screen tables (modes 3/4)
    int* dh_cand = nullptr; int* dh_cnt = nullptr; float* dh_clog = nullptr; long* dh_stat = nullptr;
    float* dh_bmax = nullptr; int* dh_barg = nullptr; int* dh_hist = nullptr; int* dh_thr = nullptr; float* dh_mx = nullptr;
    void make_lo_head(int mode, int cap) {
        const int n = dh_n ? dh_n : VOCAB;
        if (m.head.fmt != F_Q6_K && m.head.fmt != F_Q8_0) {
            fprintf(stderr, "low-bit draft head: the head is %s, Q6_K or Q8_0 only\n", fmt_name(m.head.fmt)); exit(1);
        }
        if (!dh_n) {   // the full output table: identity row map so the argmax kernels read token ids unchanged
            std::vector<int> id(n);
            for (int i = 0; i < n; ++i) id[i] = i;
            dh_map = dalloc<int>(n);
            CK(cudaMemcpy(dh_map, id.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
            dh_map_host = id;
        }
        const WQ src = dh_n ? dh : m.head;   // rows 0..n of the table the MTP step reads
        dhl = src;
        const bool nv4 = mode == 1 || mode == 2;
        const bool bits3 = mode == 4;
        const double rowb = nv4 ? E / 2 + E / 16 : bits3 ? E * 3 / 8 + E / 16 : E / 4 + E / 16;
        if (nv4) {
            dhl.p[0] = dalloc<uint8_t>((size_t) n * (E / 2));
            dhl.p[1] = dalloc<uint8_t>((size_t) n * (E / 16));
            dhl.p[2] = dhl.p[3] = nullptr;
            dhl.rows = n;
        } else {
            const size_t qb = bits3 ? (size_t) E * 3 / 8 : (size_t) E / 4;
            dhl_q = dalloc<uint8_t>((size_t) n * qb);
            dhl_s = dalloc<uint8_t>((size_t) n * (E / 16));
            dhl.p[0] = dhl_q; dhl.p[1] = dhl_s; dhl.p[2] = dhl.p[3] = nullptr; dhl.rows = n;
        }
        float* err = dalloc<float>(n);
        if (mode == 1 || mode == 2) k_lo_quant<<<(n + 7) / 8, 256>>>(src, (uint8_t*) dhl.p[0], (uint8_t*) dhl.p[1], err, n);
        else if (mode == 3) k_lo_quant2<<<(n + 7) / 8, 256>>>(src, dhl_q, dhl_s, err, n);
        else k_lo_quant3<<<(n + 7) / 8, 256>>>(src, dhl_q, dhl_s, err, n);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        std::vector<float> e(n);
        CK(cudaMemcpy(e.data(), err, (size_t) n * 4, cudaMemcpyDeviceToHost));
        cudaFree(err);
        double sum = 0; float mx = 0;
        for (float v : e) { sum += v; mx = std::max(mx, v); }
        dh_lo = mode; dh_cap = cap > 0 ? std::min(cap, 512) : 512;
        if (mode >= 2) {
            dh_cand = dalloc<int>(dh_cap); dh_cnt = dalloc<int>(1); dh_clog = dalloc<float>(dh_cap);
            dh_stat = dalloc<long>(2);
            dh_bmax = dalloc<float>(DH_SEL_B); dh_barg = dalloc<int>(DH_SEL_B);
            dh_hist = dalloc<int>(DHS_BINS); dh_thr = dalloc<int>(1); dh_mx = dalloc<float>(1);
            CK(cudaHostAlloc(&dh_cand_pin, (size_t) dh_cap * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&dh_clog_pin, (size_t) dh_cap * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&dh_cnt_pin, 4, cudaHostAllocDefault));
        }
        const char* tag = mode == 1 ? "nvfp4" : mode == 2 ? "nvfp4+screen" : mode == 3 ? "nv2+screen" : "nv3+screen";
        const double src_rowb = src.fmt == F_Q8_0 ? E + E / 16 : E / 2 + E / 4 + E / 16 + E / 256 * 2;
        printf("draft head: %s %d rows (%.1f MB), %s %.1f MB, weight rel err mean %.3f %% max %.3f %%\n",
               tag, n, n * rowb / 1e6, fmt_name(src.fmt), n * src_rowb / 1e6, 100.0 * sum / n, 100.0 * mx);
        if (mode >= 2) printf("draft head: screen top-%d of the %d-bit logits, up to %d exact rescored rows/step\n",
                              dh_cap * 3 / 4, mode == 3 ? 2 : mode == 4 ? 3 : 4, dh_cap);
    }
    void mtp_enqueue(bool head) {
        std::swap(s, sm);
        if (m.tok_embd.fmt == F_Q8_0) k_mtp_in<true><<<1, 1024, 0, st>>>(s.tok, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, hin, mact);
        else k_mtp_in<false><<<1, 1024, 0, st>>>(s.tok, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, hin, mact);
        int np = 0;
        with_fmt_s<2 * E>(m.mtp_eh, [&](auto f) {
            using F = decltype(f);
            constexpr int RPW = mv::rpw_for(F::CPR);
            np = E / (4 * RPW);
            k_mtp_eh<F, 4><<<np, 128, 0, st>>>(f, mact, s.X, s.parts);
        });
        CK(cudaGetLastError());
        layer_rows<1>(MTP_LAYER, np);
        if (head && dh_lo) {   // low-bit draft head: side copy of the same table, optionally screened + rescored
            hc_mix<1>(m.mtp_hc, np, false);
            const int hn = dh_n ? dh_n : VOCAB;
            if (dh_lo <= 2) {
                const int rpb = HEAD_NW * mv::rpw_for(E / 32);
                auto f = mv::FNV4<E>::mk(dhl.p[0], dhl.p[1], nullptr, nullptr);
                k_head_r<mv::FNV4<E>, 1><<<(hn + rpb - 1) / rpb, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits, hn);
            } else {
                const int rpb = HEAD_NW;
                const int nb = (hn + rpb - 1) / rpb;
                if (dh_lo == 3) {
                    constexpr int ROWS = 4;
                    k_head_low2_rows<ROWS><<<(hn + HEAD_NW * ROWS - 1) / (HEAD_NW * ROWS), HEAD_NW * 32, 0, st>>>(dhl_q, dhl_s, s.actE, s.logits, hn);
                } else k_head_low_r<3><<<nb, HEAD_NW * 32, 0, st>>>(dhl_q, dhl_s, s.actE, s.logits, hn);
            }
            if (dh_lo == 1) k_argmax_map<<<1, 1024, 0, st>>>(s, dh_map, hn);
            else {
                const WQ q6 = dh_n ? dh : m.head;
                k_dh_max_grid<<<DH_SEL_B, 256, 0, st>>>(s.logits, hn, dh_bmax, dh_barg, dh_hist);
                k_dh_hist_grid<<<DH_SEL_B, 256, 0, st>>>(s.logits, hn, DH_SEL_B, dh_bmax, dh_barg, dh_hist, dh_cand, dh_cnt, dh_cap, dh_mx);
                k_dh_thr_hist<<<1, 256, 0, st>>>(dh_hist, dh_cap * 3 / 4, dh_thr);
                k_dh_filt_grid<<<DH_SEL_B, 256, 0, st>>>(s.logits, hn, dh_mx, dh_thr, dh_cand, dh_cnt, dh_cap);
                k_head_cand<<<(dh_cap + 7) / 8, 256, 0, st>>>(q6, dh_cand, dh_cnt, dh_cap, dh_clog, s.actE);
                k_pick_cand<<<1, 1024, 0, st>>>(s, dh_cand, dh_clog, dh_cnt, dh_cap, dh_map, dh_stat);
            }
        } else if (head && dh_n) {   // draft head: the dh_n most frequent tokens (Q6_K or Q8_0 rows)
            hc_mix<1>(m.mtp_hc, np, false);
            if (dh.fmt == F_Q8_0) {
                auto f = mv::FQ8<E>::mk(dh.p[0], dh.p[1], nullptr, nullptr);
                const int rpb = HEAD_NW * mv::rpw_for(E / 16);
                k_head_r<mv::FQ8<E>, 1><<<(dh_n + rpb - 1) / rpb, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits, dh_n);
            } else {
                auto f = mv::FQ6K<E>::mk(dh.p[0], dh.p[1], dh.p[2], dh.p[3]);
                const int rpb = HEAD_NW * mv::rpw_for(E / 32);
                k_head_r<mv::FQ6K<E>, 1><<<(dh_n + rpb - 1) / rpb, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits, dh_n);
            }
            k_argmax_map<<<1, 1024, 0, st>>>(s, dh_map, dh_n);
        } else if (head) {
            enqueue_head<1>(np, &m.mtp_hc);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 1, 1);
        } else k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos);
        CK(cudaGetLastError());
        std::swap(s, sm);
    }
    // Headless MTP catch-up only needs the layer's KV/indexer cache rows: the MX block's token+hidden mix,
    // attention input hc_mix, the K/V projection rows and the indexer raw-key row, then the cache writes.
    // The attention output, output projection, FFN/MoE and head are dead for this row (the next catch-up row or
    // draft step recomputes its scratch from the trunk hidden), so skip them. Default F16 cache only.
    void mtp_enqueue_cache_only() {
        std::swap(s, sm);
        if (m.tok_embd.fmt == F_Q8_0) k_mtp_in<true><<<1, 1024, 0, st>>>(s.tok, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, hin, mact);
        else k_mtp_in<false><<<1, 1024, 0, st>>>(s.tok, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, hin, mact);
        int np = 0;
        with_fmt_s<2 * E>(m.mtp_eh, [&](auto f) {
            using F = decltype(f);
            constexpr int RPW = mv::rpw_for(F::CPR);
            np = E / (4 * RPW);
            k_mtp_eh<F, 4><<<np, 128, 0, st>>>(f, mact, s.X, s.parts);
        });
        CK(cudaGetLastError());
        const Layer& L = m.L[MTP_LAYER];
        hc_mix<1>(L.hca, np, true);
        // attention K/V projection rows only (q+gate rows are not needed to fill the cache); the projection may
        // be one grouped segment (same format) or separate q/k/v segments, so intersect each with [K, V end).
        SegP P{};
        P.a = s.actE; P.y = s.proj;
        int nb = 0, ns = 0;
        for (int k = 0; k < L.nproj && ns < MAX_SEG; ++k) {
            const int s0 = L.proj[k].row0, s1 = s0 + L.proj[k].w.rows;
            const int a = std::max(s0, ATT_P_K), b = std::min(s1, ATT_PROJ);
            if (a >= b) continue;
            const int cpr = L.proj[k].w.fmt == F_Q8_0 ? E / 16 : E / 32;
            const int rpw = mv::rpw_for(cpr);
            P.blk0[ns] = nb;
            P.row0[ns] = L.proj[k].row0;
            P.w[ns] = L.proj[k].w;
            P.rstart[ns] = a - s0;
            P.rcount[ns] = b - a;
            nb += (b - a + SEG_NW * rpw - 1) / (SEG_NW * rpw);
            ++ns;
        }
        P.nseg = ns;
        P.blk0[ns] = nb;
        k_mv_seg<1><<<nb, SEG_NW * 32, 0, st>>>(P);
        // indexer raw-key projection only (query rows are not needed)
        if (!idx_off) {
            const uint16_t* idx_w = (const uint16_t*) L.idx.p[0] + (size_t) IDX_H * IDX_D * E;
            k_mv_bf16<E, 8, 1, true><<<IDX_D / 8, 256, 0, st>>>(idx_w, IDX_D, s.xnf, s.iproj + IDX_H * IDX_D);
            att::k_idx_key_pre<<<1, IDX_D, 0, st>>>(L.att, ast[MTP_LAYER], s.pos, s.rpos, s.iproj + IDX_H * IDX_D);
        }
        att::k_att_kv_pre<<<ATT_KV, att::NT, 0, st>>>(L.att, ast[MTP_LAYER], s.pos, s.rpos, s.proj);
        CK(cudaGetLastError());
        std::swap(s, sm);
    }
    void capture_mtp() {
        if (!mtp_on) return;
        for (int h = 0; h < 2; ++h) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            // headless catch-up rows only need their MTP cache rows (same cache writes as the full layer)
            if (h == 0 && ast[MTP_LAYER].kv_fmt == 0 && ast[MTP_LAYER].idx_fmt == 0) mtp_enqueue_cache_only();
            else mtp_enqueue(h == 1);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(h ? &g_mdraft : &g_mcatch, g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    // ---- one graph per phase of a speculative round (PLE rows stay host-side between the draft and verify graphs):
    // draft chain D = 1..DMAX: prep + D x (MTP row + draft head) + hidden/DFT copies, drafts saved to draft_dev;
    // verify graph R = D + 1: verify rows, device acceptance, conditional catch-up rows 1..n-1, GDN commit, pos/hprev update.
    void capture_round() {
        if (!mtp_on) return;
        for (int D = 1; D <= RMAX - 1; ++D) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            k_draft_prep<<<1, 256, 0, st>>>(sm.pos, sm.rpos, s.pos, s.rpos, hprev, hin);
            for (int k = 0; k < D; ++k) {
                if (k > 0) k_hin_copy<<<1, 256, 0, st>>>(hin, sm.X);
                mtp_enqueue(true);
                k_save_int<<<1, 1, 0, st>>>(draft_dev + k, sm.pred);
            }
            CK(cudaGetLastError());
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&dgraph[D], g, 0));
            CK(cudaGraphDestroy(g));
        }
        for (int R = 2; R <= RMAX; ++R) {
            cudaGraph_t gv;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            switch (R) { case 2: enqueue_rows<2>(0); break; case 3: enqueue_rows<3>(0); break; case 4: enqueue_rows<4>(0); break; case 5: enqueue_rows<5>(0); break; case 6: enqueue_rows<6>(0); break; default: enqueue_rows<7>(0); }
            CK(cudaStreamEndCapture(st, &gv));
            cudaGraph_t g;
            CK(cudaGraphCreate(&g, 0));
            cudaGraphNode_t stNode[5];
            unsigned long long* pts = prof_ts;
            int pidx[5] = {0, 1, 2, 3, 4};
            auto stamp = [&](int i, cudaGraphNode_t after) -> cudaGraphNode_t {
                cudaGraphNode_t out;
                void* tsargs[] = {&pts, &pidx[i]};
                cudaKernelNodeParams tkp = {};
                tkp.func = (void*) k_prof_stamp; tkp.gridDim = dim3(1); tkp.blockDim = dim3(1); tkp.kernelParams = tsargs;
                CK(cudaGraphAddKernelNode(&out, g, after ? &after : nullptr, after ? 1 : 0, &tkp));
                stNode[i] = out;
                return out;
            };
            cudaGraphNode_t cur = nullptr;
            if (prof_on) cur = stamp(0, cur);
            cudaGraphNode_t verNode;
            CK(cudaGraphAddChildGraphNode(&verNode, g, prof_on ? &cur : nullptr, prof_on ? 1 : 0, gv));
            cudaGraphConditionalHandle h = 0;
            CK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
            cudaGraphNode_t accNode;
            Scr sarg = s; int Darg = R - 1; int* narg = d_commit; cudaGraphConditionalHandle harg = h;
            void* aargs[] = {&sarg, &Darg, &narg, &harg};
            cudaKernelNodeParams akp = {};
            akp.func = (void*) k_accept_round; akp.gridDim = dim3(1); akp.blockDim = dim3(1); akp.kernelParams = aargs;
            CK(cudaGraphAddKernelNode(&accNode, g, &verNode, 1, &akp));
            if (prof_on) cur = stamp(1, accNode);
            cudaGraphNode_t condNode;
            cudaGraphNodeParams np = {};
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = h; np.conditional.type = cudaGraphCondTypeSwitch; np.conditional.size = R + 1;
            CK(cudaGraphAddNode(&condNode, g, prof_on ? &cur : &accNode, nullptr, 1, &np));
            if (prof_on) cur = stamp(2, condNode);
            cudaGraph_t* bodies = np.conditional.phGraph_out;
            for (int n = 1; n <= R; ++n) {
                cudaGraph_t bg = bodies[n];
                if (n <= 1) continue;   // n = 1: no accepted draft, empty catch-up body
                CK(cudaStreamBeginCaptureToGraph(st, bg, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
                for (int k = 1; k < n; ++k) {
                    k_mtp_catch_prep<<<1, 256, 0, st>>>(sm.pos, sm.rpos, sm.tok, s.X, s.pos, s.rpos, s.tok, k, hin);
                    if (ast[MTP_LAYER].kv_fmt == 0 && ast[MTP_LAYER].idx_fmt == 0) mtp_enqueue_cache_only();
                    else mtp_enqueue(false);
                }
                CK(cudaGetLastError());
                cudaGraph_t got;
                CK(cudaStreamEndCapture(st, &got));
            }
            gdn::CommitP cp = {};
            for (int i = 0; i < n_gdn; ++i) {
                cp.S[i] = gdn_layers[i]->S; cp.ring[i] = gdn_layers[i]->conv; cp.spec[i] = (const char*) gdn_layers[i]->spec;
            }
            cp.rmax = RMAX; cp.n = d_commit;
            cudaGraphNode_t commitNode;
            void* cargs[] = {&cp};
            cudaKernelNodeParams ckp = {};
            ckp.func = (void*) gdn::k_gdn_commit; ckp.gridDim = dim3(GDN_NV, n_gdn); ckp.blockDim = dim3(gdn::NT); ckp.kernelParams = cargs;
            CK(cudaGraphAddKernelNode(&commitNode, g, prof_on ? &cur : &condNode, 1, &ckp));
            if (prof_on) cur = stamp(3, commitNode);
            cudaGraphNode_t posNode;
            int* spos = s.pos; int* srpos = s.rpos; const int* cn = d_commit;
            void* pargs[] = {&spos, &srpos, &cn};
            cudaKernelNodeParams pkp = {};
            pkp.func = (void*) k_round_pos_add; pkp.gridDim = dim3(1); pkp.blockDim = dim3(1); pkp.kernelParams = pargs;
            CK(cudaGraphAddKernelNode(&posNode, g, prof_on ? &cur : &commitNode, 1, &pkp));
            cudaGraphNode_t hnode;
            const float* hX = s.X; int hstride = S_X; float* hdst = hprev;
            void* hargs[] = {&hX, &hstride, &cn, &hdst};
            cudaKernelNodeParams hkp = {};
            hkp.func = (void*) k_hprev_copy; hkp.gridDim = dim3(1); hkp.blockDim = dim3(256); hkp.kernelParams = hargs;
            CK(cudaGraphAddKernelNode(&hnode, g, &posNode, 1, &hkp));
            if (prof_on) cur = stamp(4, hnode);
            CK(cudaGraphInstantiate(&rgraph[R], g, 0));
            CK(cudaGraphDestroy(g));
            CK(cudaGraphDestroy(gv));
        }
        const int nlog = dh_n ? dh_n : VOCAB;
        const int* inv = dh_n ? dh_inv : nullptr;
        for (int cont = 0; cont < 2; ++cont) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (!cont) k_draft_prep<<<1, 256, 0, st>>>(sm.pos, sm.rpos, s.pos, s.rpos, hprev, hin);
            else k_hin_copy<<<1, 256, 0, st>>>(hin, sm.X);
            mtp_enqueue(true);
            if (dh_lo >= 2) k_draft_lp_cand<<<1, 256, 0, st>>>(dh_clog, dh_cnt, dh_cap, lp_dev);
            else k_draft_lp<<<1, 1024, 0, st>>>(sm.logits, nlog, inv, sm.pred, lp_dev);
            CK(cudaGetLastError());
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(cont ? &dgraph_cont : &dgraph_step, g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    // greedy draft chain: D chained drafts from x at the current trunk position/hidden; result d[0..D)
    void mtp_draft_graph(int x, int D, int* d) {
        hpin[1] = x;
        CK(cudaMemcpyAsync(sm.tok, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(dgraph[D], st));
        CK(cudaMemcpyAsync(draft_pin, draft_dev, (size_t) D * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int k = 0; k < D; ++k) d[k] = draft_pin[k];
    }
    // adaptive draft step: first one starts from (x at the current trunk position, hprev), later ones continue the
    // MTP chain from sm; returns the drafted token and its head log-probability (one graph launch + one wait).
    void mtp_adapt_step(bool first, int x, int* tok, float* lp) {
        if (first) {
            hpin[1] = x;
            CK(cudaMemcpyAsync(sm.tok, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaGraphLaunch(dgraph_step, st));
        } else {
            CK(cudaGraphLaunch(dgraph_cont, st));
        }
        CK(cudaMemcpyAsync(draft_pin, sm.pred, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(lp_pin, lp_dev, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        *tok = draft_pin[0];
        *lp = lp_pin[0];
    }
    // sampled-draft step: same MTP graph as mtp_adapt_step, plus the exact rescored screen candidates/logits copied
    // to host so the Spec can draw the draft token from the draft head distribution at temp/top-k/top-p.
    void mtp_adapt_step_sampled(bool first, int x) {
        if (first) {
            hpin[1] = x;
            CK(cudaMemcpyAsync(sm.tok, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaGraphLaunch(dgraph_step, st));
        } else CK(cudaGraphLaunch(dgraph_cont, st));
        if (dh_cand_pin) {
            CK(cudaMemcpyAsync(dh_cnt_pin, dh_cnt, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(dh_cand_pin, dh_cand, (size_t) dh_cap * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(dh_clog_pin, dh_clog, (size_t) dh_cap * 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaMemcpyAsync(draft_pin, sm.pred, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(lp_pin, lp_dev, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
    void set_mtp_tok(int tok) {
        hpin[1] = tok;
        CK(cudaMemcpyAsync(sm.tok, hpin + 1, 4, cudaMemcpyHostToDevice, st));
    }
    // greedy verify + acceptance + catch-up + commit graph; PLE rows are staged by the host (ple.gather) first.
    // toks[0..R) are at the next R positions; y[0..R) receive the row argmax, *n_out the accepted rows (1..R).
    void round_graph(const int* toks, int R, int* y, int* n_out) {
        auto t0 = std::chrono::steady_clock::now();
        const int p0 = (int) seq.size();
        seq.insert(seq.end(), toks, toks + R);
        ple.gather(seq.data(), p0, R, ple_host);
        CK(cudaMemcpyAsync(s.tok, toks, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        auto t1 = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(rgraph[R], st));
        CK(cudaMemcpyAsync(round_pin, s.pred, (size_t) R * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(round_pin + RMAX, d_commit, 4, cudaMemcpyDeviceToHost, st));
        if (prof_on) CK(cudaMemcpyAsync(prof_pin, prof_ts, 5 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        auto t2 = std::chrono::steady_clock::now();
        if (prof_on) {
            const double v = (double) (prof_pin[1] - prof_pin[0]) / 1e6;
            const double c = (double) (prof_pin[2] - prof_pin[1]) / 1e6;
            const double m = (double) (prof_pin[3] - prof_pin[2]) / 1e6;
            const double tl = (double) (prof_pin[4] - prof_pin[3]) / 1e6;
            prof_ver += v; prof_catch += c; prof_commit += m; prof_tail += tl;
            prof_ver_R[R] += v; prof_rounds_R[R]++;
            prof_rounds++;
            prof_graph += std::chrono::duration<double, std::milli>(t2 - t0).count();
            prof_pre += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        for (int r = 0; r < R; ++r) y[r] = round_pin[r];
        *n_out = round_pin[RMAX];
        seq.resize(seq.size() - (R - *n_out));
    }
    // MTP row at position q: token y, hidden from src (device [HCD]); with head: the draft lands in sm.pred / sm.tok
    void mtp_row(int q, int y, const float* src, bool head) {
        hpin[0] = q; hpin[1] = y; hpin[2] = q + rdelta;
        CK(cudaMemcpyAsync(sm.pos, hpin, 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(sm.rpos, hpin + 2, 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(sm.tok, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        if (src != hin) CK(cudaMemcpyAsync(hin, src, HCD * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaGraphLaunch(head ? g_mdraft : g_mcatch, st));
    }
    // D chained drafts from the entry (y at position q, hidden hprev) -> d[0..D)
    void mtp_draft(int q, int y, int D, int* d) {
        mtp_row(q, y, hprev, true);
        CK(cudaMemcpyAsync(hpin + 8, sm.pred, 4, cudaMemcpyDeviceToHost, st));
        for (int k = 1; k < D; ++k) {
            CK(cudaMemcpyAsync(hin, sm.X, HCD * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaGraphLaunch(g_mdraft, st));
            CK(cudaMemcpyAsync(hpin + 8 + k, sm.pred, 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
        for (int k = 0; k < D; ++k) d[k] = hpin[8 + k];
    }

    // ---- chunk path (q4_prefill.cuh): T tokens appended to seq at the current position; state as T decode steps;
    // logits + pred of the last row if want_logits; pos += T. Rows beyond position 2050 attend
    // through the QSA selection (q4_qsa.cuh), as the token path does.
    bool prefill_handles(int pos0, int T) const { return T >= 1 && T <= pf::PF_TMAX && pos0 >= 0 && pos0 + T <= max_ctx; }
    // Image rows (mixed chunks): mm.erow[t] >= 0 takes embedding row mm.erow[t] of mm.emb (host [rows][E]) instead of
    // the token embedding (toks[t] = <|image_pad|> there, for the PLE hash); mm.rp[t] is the row's (t, h, w) rope
    // position; mm.rdelta_after = rope position of a text token at index pos0 + T minus pos0 + T.
    struct MmChunk { const int* erow = nullptr; const float* emb = nullptr; const int4* rp = nullptr; int rdelta_after = 0; };
    void prefill(const int* toks, int T, bool want_logits, const MmChunk* mm = nullptr) {
        const int pos0 = (int) seq.size();
        seq.insert(seq.end(), toks, toks + T);
        ple.gather(seq.data(), pos0, T, ple_chunk);
        CK(cudaMemcpyAsync(d_ptoks, toks, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        int nimg = 0;
        for (int t = 0; t < T; ++t) {
            if (mm && mm->rp) rp_pin[t] = mm->rp[t];
            else { const int p = pos0 + t + rdelta; rp_pin[t] = make_int4(p, p, p, 0); }
            if (mm && mm->erow && mm->erow[t] >= 0) nimg = std::max(nimg, mm->erow[t] + 1);
        }
        CK(cudaMemcpyAsync(rpt + pos0, rp_pin, (size_t) T * sizeof(int4), cudaMemcpyHostToDevice, st));
        if (nimg) {
            CK(cudaMemcpyAsync(d_erow, mm->erow, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_emb, mm->emb, (size_t) nimg * E * 4, cudaMemcpyHostToDevice, st));
        }
        pf::Ctx c{pos0, &m, gst, ast, s.pos, s.rpos, s.forced, idx_off};
        if (D) pf::dbg().dump = [this, pos0](const char* n, int il, const float* d, int T_, int len) {
            std::vector<float> h((size_t) T_ * len);
            CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
            auto& e = D->f[Dumper::key(n, il)];
            if (e.second.empty()) { e.first = len; e.second.assign((size_t) D->T * len, 0.f); }
            memcpy(e.second.data() + (size_t) pos0 * len, h.data(), h.size() * 4);
        };
        pf::run(c, d_ptoks, T, pf::PleIO{ple_chunk_dev, s.pring, ple.q8}, st, nimg ? d_erow : nullptr, d_emb);
        pf::dbg().dump = nullptr;
        if (want_logits) {
            pf::ProfSpan ps(pf::PS_OTHER_HEAD, st);
            pf::k_last_parts<<<HCD / NT_N, NT_N, 0, st>>>(pf::buf().X + (size_t) (T - 1) * HCD, s.X, s.parts);
            enqueue_head<1>(N_B);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0, 0);
        }
        if (mtp_on && mtp_prompt) {   // MTP rows of the chunk positions (entries from the trunk's final residual rows)
            pf::Buf& B = pf::buf();
            if (m.tok_embd.fmt == F_Q8_0) pf::k_mtp_in_rows<true><<<T, 1024, 0, st>>>(d_ptoks, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, B.X, hprev, B.mtph);
            else pf::k_mtp_in_rows<false><<<T, 1024, 0, st>>>(d_ptoks, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, B.X, hprev, B.mtph);
            CK(cudaMemcpyAsync(hprev, B.X + (size_t) (T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, st));
            pfg::dense(m.mtp_eh, 2 * E, B.mtph, 2 * E, T * HC, B.X, E, st);
            pf::Ctx cm{pos0, &m, gst, ast, s.pos, s.rpos, nullptr, idx_off};
            pf::layer(cm, B, MTP_LAYER, T, pf::PleIO{ple_chunk_dev, s.pring, ple.q8}, st);
        }
        pf::k_pos_add<<<1, 1, 0, st>>>(s.pos, s.rpos, T);
        if (mm && mm->rp) {   // the rope position of the next text token
            rdelta = mm->rdelta_after;
            *rpos_pin = pos0 + T + rdelta;
            CK(cudaMemcpyAsync(s.rpos, rpos_pin, 4, cudaMemcpyHostToDevice, st));
        }
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));   // ple_chunk / d_ptoks / rp_pin / the embedding rows are reused by the next chunk
        pf::prof_flush();
    }

    // chunk [i, i + T) of a mixed prompt (the state holds S[0 .. i)): image rows staged contiguously
    std::vector<int> mm_erow;
    std::vector<float> mm_stage;
    void prefill_seq(const q4mm::Seq& S, int i, int T, bool want_logits) {
        mm_erow.assign(T, -1);
        mm_stage.clear();
        for (int t = 0; t < T; ++t) {
            const float* r = S.rowp[i + t];
            if (!r) continue;
            mm_erow[t] = (int) (mm_stage.size() / E);
            mm_stage.insert(mm_stage.end(), r, r + E);
        }
        MmChunk mc{mm_erow.data(), mm_stage.data(), S.rp.data() + i, S.rdelta_at(i + T)};
        prefill(S.toks.data() + i, T, want_logits, &mc);
    }

    // host: the PLE rows of seq[i] -> pinned buffer (the next launch reads them)
    void stage_ple(int i) { ple.gather(seq.data(), i, 1, ple_host); }

    bool warmed = false;
    cudaGraphExec_t capture_one(int feed, bool head) {
        if (!warmed) {
            seq.assign(1, 0); stage_ple(0);
            const int z = 0; CK(cudaMemcpy(s.tok, &z, 4, cudaMemcpyHostToDevice));
            enqueue_token(feed, head);
            CK(cudaStreamSynchronize(st));
            reset();
            warmed = true;
        }
        cudaGraph_t g;
        cudaGraphExec_t ex;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        enqueue_token(feed, head);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ex, g, 0));
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
        fprintf(stderr, "graph: %zu kernels per token\n", n);
        CK(cudaGraphDestroy(g));
        return ex;
    }
    void capture(int feed) { graph = capture_one(feed, true); }
    // logits/pred of the current state from s.X + s.parts computed by the chunk path (prefix-cache full-hit restore)
    void head_from_saved() {
        enqueue_head<1>(N_B);
        k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0, 0);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
    }
    // token tok at the next position: stage its PLE rows, run the step
    void step_tok(int tok) {
        CK(cudaStreamSynchronize(st));   // the previous step may still read ple_host (layer 1)
        seq.push_back(tok);
        stage_ple((int) seq.size() - 1);
        CK(cudaMemcpyAsync(s.tok, &seq.back(), 4, cudaMemcpyHostToDevice, st));
        if (graph && !D) CK(cudaGraphLaunch(graph, st));
        else enqueue_token(0);
    }
};

#include "q4_prefix.h"
#include "q4_spec.h"

// ------------------------------------------------------------------------------------------ CLI
struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char** argv, int from) {
        for (int i = from; i < argc; ++i) {
            std::string a = argv[i];
            const bool lng = a.rfind("--", 0) == 0, shrt = !lng && a.size() == 2 && a[0] == '-';
            if (lng || shrt) {
                const std::string k = a.substr(lng ? 2 : 1);
                const std::string nx = i + 1 < argc ? argv[i + 1] : std::string();
                const bool nx_opt = nx.rfind("--", 0) == 0 || (nx.size() >= 2 && nx[0] == '-' && isalpha((unsigned char) nx[1]));
                if (i + 1 < argc && !nx_opt) kv[k] = argv[++i];
                else kv[k] = "1";
            }
        }
    }
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    long num(const char* k, long d) const { auto it = kv.find(k); return it == kv.end() ? d : atol(it->second.c_str()); }
};

static void apply_flags(const Args& a) {
    attn_version() = (int) a.num("att", attn_version());
    if (a.has("tc-verify")) setenv("Q4_TC_VERIFY", "1", 1);
    if (a.has("no-tc-verify")) setenv("Q4_TC_VERIFY", "0", 1);
    if (a.has("pf-prof")) setenv("Q4_PF_PROF", "1", 1);
    if (a.has("prefill-int8")) setenv("Q4_PREFILL_INT8", "1", 1);
    if (a.has("no-prefill-int8")) setenv("Q4_PREFILL_INT8", "0", 1);
    if (a.has("vi8")) {
        const std::string v = a.str("vi8", "all");
        const char* m = v == "dense" ? "1" : v == "expert" ? "2" : v == "all" ? "3" : v.c_str();
        setenv("Q4_VI8", m, 1);
    }
    if (a.has("verify-int8")) setenv("Q4_VI8", "3", 1);
    if (a.has("no-vi8")) setenv("Q4_VI8", "0", 1);
}
static void set_kv(Engine& e, const Args& a) {
    e.mtp_from = a.str("mtp-from");
    e.kv_fmt = parse_kv_fmt(a.str("kv", "f16"));
    e.idx_fmt = a.has("kv-idx") ? parse_kv_fmt(a.str("kv-idx", "f16")) : e.kv_fmt;
    if (e.kv_fmt == KV_F16 && e.idx_fmt != KV_F16) { fprintf(stderr, "--kv-idx requires a compressed --kv\n"); exit(1); }
}

static std::vector<int> read_i32(const std::string& p) {
    auto v = read_file(p);
    std::vector<int> r(v.size() / 4);
    memcpy(r.data(), v.data(), r.size() * 4);
    return r;
}

static void load_forced(Engine& e, const std::string& dir, int T) {
    std::vector<int> f((size_t) T * NL * TOPK, 0);
    for (int il = 0; il < NL; ++il) {
        auto v = read_i32(dir + "/topk-" + std::to_string(il) + ".i32");
        if ((int) (v.size() / TOPK) < T) { fprintf(stderr, "force: layer %d has too few rows\n", il); exit(1); }
        for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) f[((size_t) t * NL + il) * TOPK + k] = v[(size_t) t * TOPK + k];
    }
    int* d = dalloc<int>(f.size());
    CK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    e.s.forced = d;
    printf("forced routing: %d layers, %d positions\n", NL, T);
}

static int cmd_run(const Args& a) {
    apply_flags(a);
    auto toks = read_i32(a.str("tokens"));
    const int T = (int) std::min<long>(toks.size(), a.num("n", (long) toks.size()));
    const int G = (int) a.num("gen", 0);
    Engine e;
    set_kv(e, a);
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, T + G + 16)), a.str("ple"));
    if (a.has("force")) load_forced(e, a.str("force"), T + G);
    Dumper dmp;
    if (a.has("dump")) { dmp.dir = a.str("dump"); dmp.T = T + G; }
    const bool eager = a.has("eager") || a.has("dump");
    if (!eager) e.capture(0);
    if (a.has("dump")) e.D = &dmp;
    const double pfx_gib = atof(a.str("prefix-memory-gib", "0").c_str());
    if (!(pfx_gib >= 0.0)) { fprintf(stderr, "--prefix-memory-gib: must be >= 0\n"); return 1; }
    std::unique_ptr<PrefixCache> pfx;
    if (pfx_gib > 0) pfx = std::make_unique<PrefixCache>(e, (size_t) (pfx_gib * 1073741824.0));
    e.reset();
    if (a.has("verify-logits")) {
        const int Rv = (int) a.num("verify-logits", 4);
        if (Rv < 2 || Rv > RMAX) { fprintf(stderr, "verify-logits: R must be 2..%d\n", RMAX); return 1; }
        e.capture_verify();
        FILE* vf = fopen(a.str("logits", "verify_logits.f32").c_str(), "wb");
        if (!vf) { fprintf(stderr, "verify-logits: cannot open output\n"); return 1; }
        std::vector<float> row(VOCAB);
        for (int p = 0; p < T;) {
            const int n = std::min(Rv, T - p);
            e.verify(toks.data() + p, n);
            CK(cudaStreamSynchronize(e.st));
            for (int r = 0; r < n; ++r) {
                CK(cudaMemcpy(row.data(), e.s.logits + (size_t) r * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost));
                fwrite(row.data(), 4, VOCAB, vf);
            }
            e.commit(n, n);
            p += n;
        }
        fclose(vf);
        return 0;
    }
    if (a.has("prefix-logits")) {   // logits of every prefix end through the chunk path (row p-1 = prefix length p)
        FILE* pf = fopen(a.str("prefix-logits").c_str(), "wb");
        if (!pf) { fprintf(stderr, "cannot write %s\n", a.str("prefix-logits").c_str()); return 1; }
        std::vector<float> row(VOCAB);
        for (int p = 1; p <= T; ++p) {
            e.reset();
            e.prefill(toks.data(), p, true);
            CK(cudaMemcpyAsync(row.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            fwrite(row.data(), 4, VOCAB, pf);
        }
        fclose(pf);
        return 0;
    }
    FILE* lf = a.has("logits") ? fopen(a.str("logits").c_str(), "wb") : nullptr;
    FILE* hf = a.has("headin") ? fopen(a.str("headin").c_str(), "wb") : nullptr;   // the head's q8_1 input per token
    std::vector<int8_t> hin(ACT_E);
    std::vector<float> lg(VOCAB);
    std::vector<int> preds;
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    int t_begin = 0;
    if (a.has("prefill")) {   // the prompt through the chunk path, chunks of --prefill N tokens
        std::vector<int> prompt(toks.begin(), toks.begin() + T);
        int reuse = 0;
        const char* src = "cold";
        if (pfx) {
            PrefixEntry* from = pfx->find(prompt, false);
            if (from) { reuse = from->len; src = "prefix"; pfx->restore(from); }
            else ++pfx->misses;
        }
        PrefixPlan plan;
        if (pfx && T > reuse) {
            const int hint = pfx->lcp_hint(prompt, reuse);
            plan = pfx->begin(prompt, prompt, reuse, T, false, hint);
        }
        const int L0 = (int) a.num("prefill", 2048);
        for (int p = reuse; p < T;) {
            int L = std::min(T - p, L0);
            if (plan.active()) {
                const int nc = pfx->next_ckpt(plan, p);
                if (nc < p + L) L = nc - p;
            }
            if (L <= 0) { fprintf(stderr, "chunk %d at %d refused\n", L, p); return 1; }
            bool want = p + L == T;
            if (plan.active() && pfx->at_ckpt(plan, p + L)) want = true;
            if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d refused\n", L, p); return 1; }
            e.prefill(toks.data() + p, L, want);
            if (plan.active()) pfx->after_chunk(plan, p, p + L);
            p += L;
        }
        if (plan.active()) pfx->abort(plan);
        if (reuse == T && reuse > 0) e.head_from_saved();
        CK(cudaMemcpy(&next, e.s.pred, 4, cudaMemcpyDeviceToHost));
        if (lf) { CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); fwrite(lg.data(), 4, VOCAB, lf); }
        for (int r = 0; r < T - 1; ++r) preds.push_back(-1);
        preds.push_back(next);
        t_begin = T;
        if (pfx) fprintf(stderr, "prefix: source %s reused %d/%d, cache %s\n", src, reuse, T, pfx->json().c_str());
    }
    for (int t = t_begin; t < T + G; ++t) {
        const int tok = t < T ? toks[t] : next;
        dmp.t = t;
        e.step_tok(tok);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        if (lf) CK(cudaMemcpyAsync(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        if (hf) CK(cudaMemcpyAsync(hin.data(), e.s.actE, ACT_E, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        if (lf) fwrite(lg.data(), 4, VOCAB, lf);
        if (hf) fwrite(hin.data(), 1, ACT_E, hf);
        preds.push_back(next);
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (lf) fclose(lf);
    if (hf) fclose(hf);
    printf("%d tokens in %.2f s (%s); ple gather %.3f ms/token\n", T + G, dt, eager ? "eager" : "graph", 1e3 * e.ple.gather_s / std::max(1L, e.ple.gathered));
    printf("pred tail:");
    for (int t = std::max(0, T + G - 12); t < T + G; ++t) printf(" %d", preds[t]);
    printf("\n");
    if (G) { printf("greedy continuation:"); for (int t = T - 1; t < T + G - 1; ++t) printf(" %d", preds[t]); printf("\n"); }
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(preds.data(), 4, preds.size(), o); fclose(o); }
    if (e.D) { dmp.write(); printf("dumps in %s\n", dmp.dir.c_str()); }
    print_mem("run end");
    return 0;
}

// exactness check of the prefix cache in one process: same prompt (full hit), a shared-prefix + different-suffix
// prompt, and a strict prefix prompt, each restored from the cache vs a cold prefill of the same tokens; all logits
// must be bit-identical. --mtp loads the MTP block and also compares the complete saved state hash (including MTP
// KV/rows and hprev).
static uint64_t hash_dev(const void* p, size_t bytes, cudaStream_t st) {
    uint64_t h = 1469598103934665603ULL;
    std::vector<uint8_t> buf(1u << 20);
    const uint8_t* q = reinterpret_cast<const uint8_t*>(p);
    while (bytes) {
        const size_t n = std::min(bytes, buf.size());
        CK(cudaMemcpyAsync(buf.data(), q, n, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ULL; }
        q += n; bytes -= n;
    }
    return h;
}
static uint64_t pfx_state_hash(Engine& e, int len) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    const int nl = e.mtp_on ? NL + 1 : NL;
    for (int il = 0; il < nl; ++il) {
        if (e.m.L[il].attn && e.ast[il].k) {
            mix(hash_dev(e.ast[il].k, (size_t) len * ATT_KV * ATT_D * sizeof(half), e.st));
            mix(hash_dev(e.ast[il].v, (size_t) len * ATT_KV * ATT_D * sizeof(half), e.st));
            mix(hash_dev(e.ast[il].ikr, (size_t) len * IDX_D * sizeof(float), e.st));
            mix(hash_dev(e.ast[il].ikp, (size_t) (len / KPOOL) * IDX_D * sizeof(float), e.st));
        }
        if (e.gst[il].S) {
            mix(hash_dev(e.gst[il].S, GDN_S_BYTES, e.st));
            mix(hash_dev(e.gst[il].conv, GDN_CONV_BYTES, e.st));
        }
    }
    mix(hash_dev(e.rpt, (size_t) len * sizeof(int4), e.st));
    mix(hash_dev(e.s.pring, (size_t) PLE_RING * HCD * 4, e.st));
    mix(hash_dev(e.s.X, (size_t) HCD * 4, e.st));
    mix(hash_dev(e.s.parts, (size_t) HC * PSTRIDE * 4, e.st));
    if (e.mtp_on) mix(hash_dev(e.hprev, (size_t) HCD * 4, e.st));
    return h;
}
static int cmd_pcache(const Args& a) {
    apply_flags(a);
    auto toks = read_i32(a.str("tokens"));
    const int nA = (int) std::min<long>(toks.size(), a.num("n", (long) toks.size()));
    toks.resize(nA);
    if (nA < 64) { fprintf(stderr, "pcache: need >= 64 prompt tokens\n"); return 1; }
    const int split = (int) std::min<long>(nA, a.num("split", nA * 2 / 3));
    std::vector<int> A = toks, B(A.begin(), A.begin() + split), C(A.begin(), A.begin() + split);
    const int tail = std::min(nA - split, std::max(1, nA - split));
    for (int i = 0; i < tail; ++i) {
        int v = (A[split + i] + 7919 * (i + 1) + 13) % VOCAB;
        if (v < 0) v += VOCAB;
        if (v == A[split + i]) v = (v + 1) % VOCAB;
        B.push_back(v);
    }
    const int G = (int) a.num("gen", 0);
    Engine e;
    if (a.has("mtp")) e.load_mask = ALL_LAYERS;
    const int maxn = std::max({(int) A.size(), (int) B.size(), (int) C.size()}) + G + 64;
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("ctx", maxn), a.str("ple"));
    const double mem_gib = atof(a.str("prefix-memory-gib", "2.0").c_str());
    if (!(mem_gib > 0)) { fprintf(stderr, "pcache: --prefix-memory-gib must be > 0\n"); return 1; }
    PrefixCache pc(e, (size_t) (mem_gib * 1073741824.0));
    auto cold = [&](const std::vector<int>& ids, std::vector<float>& lg, int& pred, uint64_t* state_hash) {
        e.reset();
        e.mtp_prompt = e.mtp_on;
        for (int p = 0; p < (int) ids.size();) {
            const int L = std::min((int) ids.size() - p, pf::PF_TMAX);
            e.prefill(ids.data() + p, L, p + L == (int) ids.size());
            p += L;
        }
        lg.assign(VOCAB, 0.f);
        CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&pred, e.s.pred, 4, cudaMemcpyDeviceToHost));
        if (state_hash) *state_hash = pfx_state_hash(e, (int) ids.size());
    };
    auto cached = [&](const std::vector<int>& ids, bool allow, std::vector<float>& lg, int& pred, int& reused, const char** src, double& ms) {
        e.reset();
        e.mtp_prompt = e.mtp_on;
        auto t0 = std::chrono::steady_clock::now();
        PrefixEntry* from = allow ? pc.find(ids, e.mtp_on) : nullptr;
        if (from) { reused = from->len; *src = "prefix"; pc.restore(from); }
        else { reused = 0; *src = "cold"; ++pc.misses; }
        PrefixPlan plan;
        if ((int) ids.size() > reused) {
            const int hint = pc.lcp_hint(ids, reused);
            plan = pc.begin(ids, ids, reused, (int) ids.size(), e.mtp_on, hint);
        }
        while (reused < (int) ids.size() && (int) e.seq.size() < (int) ids.size()) {
            const int p = (int) e.seq.size();
            int L = std::min((int) ids.size() - p, pf::PF_TMAX);
            if (plan.active()) {
                const int nc = pc.next_ckpt(plan, p);
                if (nc < p + L) L = nc - p;
            }
            bool want = p + L == (int) ids.size() || (plan.active() && pc.at_ckpt(plan, p + L));
            e.prefill(ids.data() + p, L, want);
            if (plan.active()) pc.after_chunk(plan, p, p + L);
        }
        if (plan.active()) pc.abort(plan);
        if (reused == (int) ids.size() && reused > 0) e.head_from_saved();
        lg.assign(VOCAB, 0.f);
        CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&pred, e.s.pred, 4, cudaMemcpyDeviceToHost));
        ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    auto cmp = [&](const char* what, const std::vector<float>& a, int pa, const std::vector<float>& b, int pb) {
        int nd = 0; float mx = 0.f;
        for (int i = 0; i < VOCAB; ++i) if (memcmp(&a[i], &b[i], 4)) { ++nd; mx = std::max(mx, fabsf(a[i] - b[i])); }
        printf("%-34s: logits %s (%d/%d differ, max|d| %.3g), pred %d vs %d %s\n", what, nd ? "DIFFER" : "BIT-IDENTICAL", nd, VOCAB, mx,
               pa, pb, pa == pb ? "same" : "DIFF");
        return nd == 0 && pa == pb;
    };
    long bad = 0;
    std::vector<float> lA, lB, lC, lw; int pA, pB, pC, pw; uint64_t hA = 0, hw = 0;
    auto t0 = std::chrono::steady_clock::now();
    cold(A, lA, pA, &hA);
    const double tcA = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int reuse; const char* src; double ms;
    cached(A, false, lw, pw, reuse, &src, ms);
    printf("A cold populate: %d tokens, %.3f s (%.0f tok/s), reused %d (%s)\n", nA, ms, nA / std::max(ms, 1e-9), reuse, src);
    bad += !cmp("A cold populate vs cold", lA, pA, lw, pw);
    cached(A, true, lw, pw, reuse, &src, ms);
    bool ok = cmp("A again (exact full prefix)", lA, pA, lw, pw);
    printf("  reused %d/%d (%s), %.4f s; cold %.3f s\n", reuse, nA, src, ms, tcA);
    hw = pfx_state_hash(e, nA);
    printf("  full state hash%s: %s (%016llx vs %016llx)\n", a.has("mtp") ? " (incl MTP)" : "", hw == hA ? "identical" : "DIFFER",
           (unsigned long long) hw, (unsigned long long) hA);
    ok = ok && hw == hA;
    bad += !ok;
    cold(B, lB, pB, nullptr);
    cached(B, true, lw, pw, reuse, &src, ms);
    ok = cmp("B shared prefix + different tail", lB, pB, lw, pw);
    printf("  shared prefix %d, reused %d (%s), prefilled %d, %.3f s\n", split, reuse, src, (int) B.size() - reuse, ms);
    bad += !ok;
    cached(B, true, lw, pw, reuse, &src, ms);
    ok = cmp("B again (exact full prefix)", lB, pB, lw, pw);
    printf("  reused %d/%d (%s), %.4f s\n", reuse, (int) B.size(), src, ms);
    bad += !ok;
    cold(C, lC, pC, nullptr);
    cached(C, true, lw, pw, reuse, &src, ms);
    ok = cmp("C strict prefix of A", lC, pC, lw, pw);
    printf("  shared prefix %d, reused %d (%s), prefilled %d, %.3f s\n", split, reuse, src, (int) C.size() - reuse, ms);
    bad += !ok;
    printf("pcache: mem %.2f GiB, %s\n", mem_gib, pc.json().c_str());
    printf("pcache summary: %s\n", bad ? "MISMATCH" : "all restored runs bit-identical to cold prefill");
    print_mem("pcache end");
    return bad ? 2 : 0;
}

static int cmd_gen(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
    std::string text = a.str("p", "Hello");
    if (!a.has("raw")) text = qwfe::chat_prompt(text, a.str("system"), a.has("think"));
    auto toks = qwfe::tokenize(text, true);
    const int N = (int) a.num("n", 128);
    Engine e;
    set_kv(e, a);
    e.init(model.c_str(), (int) a.num("max-ctx", (long) toks.size() + N + 64), a.str("ple"));
    e.capture(0);
    e.reset();
    int next = 0;
    auto t0 = std::chrono::steady_clock::now();
    if (a.has("token-prompt")) { for (size_t t = 0; t < toks.size(); ++t) e.step_tok(toks[t]); }
    else {
        for (int p = 0; p < (int) toks.size();) {
            const int L = std::min((int) toks.size() - p, pf::PF_TMAX);
            if (e.prefill_handles(p, L)) { e.prefill(toks.data() + p, L, true); p += L; }
            else { e.step_tok(toks[p]); ++p; }
        }
    }
    CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    auto t1 = std::chrono::steady_clock::now();
    std::string out;
    std::vector<int> gen;
    for (int i = 0; i < N; ++i) {
        gen.push_back(next);
        if (qwfe::is_eog(next)) break;
        out += qwfe::piece(next);
        e.step_tok(next);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    auto t2 = std::chrono::steady_clock::now();
    const double pd = std::chrono::duration<double>(t1 - t0).count(), gd = std::chrono::duration<double>(t2 - t1).count();
    printf("%s\n", out.c_str());
    fprintf(stderr, "prompt %zu tokens %.2f s, %zu generated in %.2f s = %.2f tok/s\n", toks.size(), pd, gen.size(), gd, gen.size() / gd);
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(gen.data(), 4, gen.size(), o); fclose(o); }
    return 0;
}

// q4 vision --mmproj F --image P [--image P2 ...] [--out emb.f32] [--max-tokens N] [--reps R]
// the tower alone (no language model): grid, timings, embedding rows of all images concatenated -> --out
static int cmd_vision(const Args& a, const std::vector<std::string>& images) {
    if (!q4vis::init(a.str("mmproj").c_str(), (int) a.num("max-tokens", 0))) return 1;
    const int reps = (int) a.num("reps", 1);
    std::vector<float> all;
    for (const auto& p : images) {
        q4vis::Image im; std::string err;
        std::vector<double> ms;
        for (int r = 0; r < reps; ++r) {
            if (!q4vis::encode_file(p, im, &err)) { fprintf(stderr, "%s: %s\n", p.c_str(), err.c_str()); return 1; }
            ms.push_back(im.encode_ms);
        }
        printf("%s: %dx%d -> %dx%d px, grid %d x %d = %d tokens (%d positions), prep %.1f ms, tower ms:", p.c_str(), im.src_w, im.src_h, im.w, im.h,
               im.grid_x, im.grid_y, im.rows, im.n_pos(), im.prep_ms);
        for (double m : ms) printf(" %.1f", m);
        printf("\n");
        all.insert(all.end(), im.emb.begin(), im.emb.end());
    }
    if (a.has("out")) { FILE* o = fopen(a.str("out").c_str(), "wb"); fwrite(all.data(), 4, all.size(), o); fclose(o); }
    return 0;
}

// the user turn as llama-server renders an OpenAI message [image..., text] with --mmproj: the content is flattened
// (no newline next to a media marker) and mtmd puts <|vision_start|> [rows] <|vision_end|> in place of each marker
static q4mm::Seq image_prompt(const std::vector<q4vis::Image>& ims, const std::string& text, const std::string& system, bool think) {
    const std::string MK = "\x01";
    std::string user;
    for (size_t i = 0; i < ims.size(); ++i) user += MK;
    user += text;
    const std::string full = qwfe::chat_prompt(user, system, think);
    q4mm::Seq S;
    size_t at = 0; int k = 0;
    bool first = true;
    for (;;) {
        const size_t m = full.find(MK, at);
        const std::string piece = full.substr(at, m == std::string::npos ? std::string::npos : m - at);
        const std::string txt = (k > 0 ? std::string("<|vision_end|>") : std::string()) + piece + (m != std::string::npos ? "<|vision_start|>" : "");
        S.add_tokens(qwfe::tokenize(txt, first));
        first = false;
        if (m == std::string::npos) break;
        S.add_image(ims[k].emb.data(), ims[k].grid_x, ims[k].grid_y, q4vis::EMB_DIM);
        ++k; at = m + MK.size();
    }
    return S;
}

// q4 vgen --model M --mmproj F --image P [--image P2] -p TEXT [-n N] [--think] [--system S] [--max-tokens N]
//         [--chunk C] [--dump-seq F]: greedy answer about the images (chunk path for the prompt, C rows per chunk)
static int cmd_vgen(const Args& a, const std::vector<std::string>& paths) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
    if (!q4vis::init(a.str("mmproj").c_str(), (int) a.num("max-tokens", 0))) return 1;
    std::vector<q4vis::Image> ims(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        std::string err;
        if (!q4vis::encode_file(paths[i], ims[i], &err)) { fprintf(stderr, "%s: %s\n", paths[i].c_str(), err.c_str()); return 1; }
        fprintf(stderr, "%s: grid %d x %d = %d tokens, tower %.1f ms\n", paths[i].c_str(), ims[i].grid_x, ims[i].grid_y, ims[i].rows, ims[i].encode_ms);
    }
    q4mm::Seq S = image_prompt(ims, a.str("p", "Describe this image."), a.str("system"), a.has("think"));
    if (a.has("dump-seq")) {
        std::vector<int> k(S.size());
        for (int i = 0; i < S.size(); ++i) k[i] = S.rowp[i] ? -1 : S.toks[i];
        FILE* o = fopen(a.str("dump-seq").c_str(), "wb"); fwrite(k.data(), 4, k.size(), o); fclose(o);
    }
    const int N = (int) a.num("n", 256), C = (int) std::min<long>(a.num("chunk", pf::PF_TMAX), pf::PF_TMAX);
    Engine e;
    set_kv(e, a);
    e.init(model.c_str(), (int) a.num("max-ctx", (long) S.size() + N + 64), a.str("ple"));
    e.capture(0);
    e.reset();
    auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < S.size();) {
        const int L = std::min(S.size() - p, C);
        e.prefill_seq(S, p, L, p + L == S.size());
        p += L;
    }
    int next = 0;
    CK(cudaMemcpy(&next, e.s.pred, 4, cudaMemcpyDeviceToHost));
    auto t1 = std::chrono::steady_clock::now();
    std::string out;
    std::vector<int> gen;
    for (int i = 0; i < N; ++i) {
        gen.push_back(next);
        if (qwfe::is_eog(next)) break;
        out += qwfe::piece(next);
        e.step_tok(next);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    auto t2 = std::chrono::steady_clock::now();
    printf("%s\n", out.c_str());
    fprintf(stderr, "prompt %d positions (rope end %d) %.2f s, %zu generated in %.2f s\n", S.size(), S.next_rp,
            std::chrono::duration<double>(t1 - t0).count(), gen.size(), std::chrono::duration<double>(t2 - t1).count());
    if (a.has("pred")) { FILE* o = fopen(a.str("pred").c_str(), "wb"); fwrite(gen.data(), 4, gen.size(), o); fclose(o); }
    return 0;
}

// decode timing: a deterministic token stream (greedy feed from a fixed start) after an optional depth of filler
static int cmd_pp(const Args& a);
static int cmd_bench(const Args& a) {
    if (a.has("pp")) return cmd_pp(a);
    apply_flags(a);
    const int tg = (int) a.num("tg", 128), depth = (int) a.num("depth", 0);
    Engine e;
    set_kv(e, a);
    e.init(a.str("model", DEF_MODEL).c_str(), depth + tg + 64, a.str("ple"));
    e.capture(0);
    e.reset();
    int next = 760;   // " the"
    {   // depth filler through the chunk path
        std::vector<int> f(depth);
        for (int i = 0; i < depth; ++i) f[i] = 1000 + (i * 7919) % 100000;
        for (int p = 0; p < depth; p += pf::PF_TMAX) e.prefill(f.data() + p, std::min(depth - p, pf::PF_TMAX), false);
    }
    CK(cudaStreamSynchronize(e.st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double gather0 = e.ple.gather_s;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < tg; ++i) {
        e.step_tok(next);
        CK(cudaMemcpyAsync(&next, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // GPU-only time of one graph launch (same token repeatedly, positions advance)
    CK(cudaEventRecord(e0, e.st));
    for (int i = 0; i < 16; ++i) CK(cudaGraphLaunch(e.graph, e.st));
    CK(cudaEventRecord(e1, e.st));
    CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("tg%d @ depth %d: %.2f tok/s (%.3f ms/token, host loop); graph alone %.3f ms; ple gather %.3f ms/token\n", tg, depth, tg / dt,
           1e3 * dt / tg, ms / 16, 1e3 * (e.ple.gather_s - gather0) / tg);
#ifdef HCF_TRACE
    {   // phase clocks of the last k_hc_fused launch (the head mix): mean / max over blocks, relative to each block's start
        long long tr[HCF_NB][8]; CK(cudaMemcpyFromSymbol(tr, hcf_tr, sizeof(tr)));
        for (int k = 1; k < 7; ++k) { double mn = 0, mx = 0; for (int b = 0; b < HCF_NB; ++b) { double d = tr[b][k] - tr[b][0]; mn += d / HCF_NB; mx = std::max(mx, d); }
            printf("hcf phase %d: mean %.0f max %.0f cycles\n", k, mn, mx); }
    }
#endif
    if (a.has("replay")) {   // diagnostic: groups of the step's kernels replayed alone (real weights), us per launch
        auto rep = [&](const char* nm, const std::function<void()>& f) {
            cudaGraph_t g; cudaGraphExec_t ex;
            CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal)); f(); CK(cudaStreamEndCapture(e.st, &g));
            CK(cudaGraphInstantiate(&ex, g, 0));
            float best = 1e9;
            for (int r = 0; r < 6; ++r) {
                CK(cudaEventRecord(e0, e.st)); CK(cudaGraphLaunch(ex, e.st)); CK(cudaEventRecord(e1, e.st)); CK(cudaEventSynchronize(e1));
                float t; CK(cudaEventElapsedTime(&t, e0, e1)); if (r) best = std::min(best, t);
            }
            printf("replay %-10s %8.1f us per layer\n", nm, best * 1e3 / NL);
            CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g));
        };
        Scr& s = e.s;
        rep("out_comb", [&] { for (int il = 0; il < NL; ++il) with_fmt_s<GDN_VD>(e.m.L[il].out, [&](auto f) { using F = decltype(f); constexpr int RPW = mv::rpw_for(F::CPR);
            k_out_comb<F, GDN_VD, OC_NW, 1><<<E / (OC_NW * RPW), OC_NW * 32, 0, e.st>>>(f, s.actV, s.lo + HC_LR, s.m, s.X, s.parts); }); });
        auto seg = [&](int il) { const Layer& L = e.m.L[il]; SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj; int nb = 0;
            for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
            P.blk0[L.nproj] = nb; k_mv_seg<1><<<nb, SEG_NW * 32, 0, e.st>>>(P); };
        auto oc = [&](int il) { with_fmt_s<GDN_VD>(e.m.L[il].out, [&](auto f) { using F = decltype(f); constexpr int RPW = mv::rpw_for(F::CPR);
            k_out_comb<F, GDN_VD, OC_NW, 1><<<E / (OC_NW * RPW), OC_NW * 32, 0, e.st>>>(f, s.actV, s.lo + HC_LR, s.m, s.X, s.parts); }); };
        auto hcn = [&](int il) { k_hc_norm<<<dim3(HCD / NT_N, 1), NT_N, 0, e.st>>>(s.X, s.parts, 512, e.m.L[il].hca.norm, s.xn, s.actN); };
        auto hcd = [&](int il) { with_fmt_s<HCD>(e.m.L[il].hca.di, [&](auto f) { using F = decltype(f); k_hc_di<F, HC_DI, 4, 1><<<hc_di_blocks<F, HC_DI>(), 128, 0, e.st>>>(f, s.actN, s.lo); }); };
        auto hcm = [&](int il) { const HcW& h = e.m.L[il].hca; k_hc_mix_f1<1><<<E / 32, 128, 0, e.st>>>((const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.lo, s.xn, s.actE, s.xnf); };
        if (const char* rp = getenv("Q4_REPLAY")) {   // a sequence of kernel letters per layer: n d m s o
            rep(rp, [&] { for (int il = 0; il < NL; ++il) for (const char* c = rp; *c; ++c) {
                if (*c == 'n') hcn(il); else if (*c == 'd') hcd(il); else if (*c == 'm') hcm(il); else if (*c == 's') seg(il); else if (*c == 'o') oc(il); } });
        }
        rep("seg", [&] { for (int il = 0; il < NL; ++il) seg(il); });
        rep("seg+oc", [&] { for (int il = 0; il < NL; ++il) { seg(il); oc(il); } });
        rep("hc_di", [&] { for (int il = 0; il < NL; ++il) with_fmt_s<HCD>(e.m.L[il].hca.di, [&](auto f) { using F = decltype(f);
            k_hc_di<F, HC_DI, 4, 1><<<hc_di_blocks<F, HC_DI>(), 128, 0, e.st>>>(f, s.actN, s.lo); }); });
        rep("hc_mix", [&] { for (int il = 0; il < NL; ++il) { const HcW& h = e.m.L[il].hca;
            k_hc_mix_f1<1><<<E / 32, 128, 0, e.st>>>((const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.lo, s.xn, s.actE, s.xnf); } });
        rep("ffn_dn", [&] { for (int il = 0; il < NL; ++il) { const Layer& L = e.m.L[il]; with_fmt_e<FF>(L.down, [&](auto d) { with_fmt_s<FF>(L.sh_down, [&](auto ds) {
            using F = decltype(d); using FS = decltype(ds); constexpr int RPW = mv::rpw_for(F::CPR);
            k_ffn_dn<F, FS, 8, 1><<<E / (8 * RPW), 256, 0, e.st>>>(d, ds, s.actD, s.ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts); }); }); } });
        // The head kernel is the step's purest weight stream (178 GB/s over the whole table). Restricting its row count
        // gives the same code at a smaller burst, i.e. what a short stream costs on this box: 6.9 MB, the size of one
        // out_comb launch, already loses ~5 % of the ceiling. This is the reference for "is this kernel slow because of
        // its code or because of its size".
        auto head_n = [&](int nrows) { auto f = mv::FQ6K<E>::mk(e.m.head.p[0], e.m.head.p[1], e.m.head.p[2], e.m.head.p[3]);
            k_head_r<mv::FQ6K<E>, 1><<<(nrows + HEAD_NW - 1) / HEAD_NW, HEAD_NW * 32, 0, e.st>>>(f, s.actE, s.logits, nrows); };
        rep("head_6.9M", [&] { for (int il = 0; il < NL; ++il) head_n(4096); });
        rep("head_13.8", [&] { for (int il = 0; il < NL; ++il) head_n(8192); });
        {   // the plain step's fused hc mix, production shape (81 launches of one mix each)
            auto hcf = [&](int il) { const HcW& h = e.m.L[il].hca;
                const auto fdi = mv::FQ8<HCD>::mk(h.di.p[0], h.di.p[1], nullptr, nullptr);
                k_hc_fused<HC_DI, 1><<<HCF_NB, HCF_NW * 32, 0, e.st>>>(s.X, s.parts, 512, h.norm, s.xn, s.actN, fdi, s.lo,
                    (const int8_t*) h.up.p[0], (const half*) h.up.p[1], s.actE, s.xnf, e.hcf_bar); };
            rep("hc_fused", [&] { for (int il = 0; il < NL; ++il) hcf(il); });
        }
    }
    if (a.has("verify")) {   // verify passes (rows at the current position, nothing committed) + a full restore
        e.capture_verify();
        for (int R = 2; R <= RMAX; ++R) {
            CK(cudaEventRecord(e0, e.st));
            for (int i = 0; i < 8; ++i) CK(cudaGraphLaunch(e.vgraph[R], e.st));
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float vm = 0; CK(cudaEventElapsedTime(&vm, e0, e1));
            CK(cudaEventRecord(e0, e.st));
            for (int i = 0; i < 8; ++i) { e.seq.resize(e.seq.size() + R); e.commit(R, R); }
            CK(cudaEventRecord(e1, e.st));
            CK(cudaEventSynchronize(e1));
            float cm = 0; CK(cudaEventElapsedTime(&cm, e0, e1));
            printf("verify R=%d: %.3f ms + commit %.3f ms = %.3f ms (%.2fx plain)\n", R, vm / 8, cm / 8, (vm + cm) / 8, (vm + cm) / 8 / (ms / 16));
        }
    }
    print_mem("bench end");
    return 0;
}

// attention + QSA cost per token at a synthetic depth: all trunk attention layers on zero activations/cache; the
// cache rows are never prefilled, only the position pointer is set, so the measurement is the attention kernels
// (k_idx_pre, QSA scan/select, k_att_pre, k_att3/k_att3q, merge) for one token at `depth`.
static int cmd_att(const Args& a) {
    apply_flags(a);
    const int depth = (int) a.num("depth", 1024);
    const int reps = (int) a.num("reps", 16);
    const int maxctx = (int) a.num("max-ctx", depth + 64);
    Engine e;
    set_kv(e, a);
    e.init(a.str("model", DEF_MODEL).c_str(), maxctx, a.str("ple"));
    e.reset();
    const int p = depth - 1;
    CK(cudaMemcpy(e.s.pos, &p, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(e.s.rpos, &p, 4, cudaMemcpyHostToDevice));
    int att_layers[NL], n_att = 0;
    for (int il = 0; il < NL; ++il) if (e.m.L[il].attn) att_layers[n_att++] = il;
    auto run_one = [&] {
        for (int q = 0; q < n_att; ++q) {
            const int il = att_layers[q];
            AttIO io;
            io.pos = e.s.pos; io.rpos = e.s.rpos; io.proj = e.s.proj; io.iproj = e.s.iproj; io.iq = e.iq;
            io.out_q8 = e.s.actV; io.out_f32 = e.s.vf; io.scratch = e.att_scr; io.layer = il;
            attn_enqueue(e.m.L[il].att, e.ast[il], io, e.st);
        }
    };
    run_one();
    CK(cudaStreamSynchronize(e.st));
    cudaEvent_t a0, a1; CK(cudaEventCreate(&a0)); CK(cudaEventCreate(&a1));
    CK(cudaEventRecord(a0, e.st));
    for (int r = 0; r < reps; ++r) run_one();
    CK(cudaEventRecord(a1, e.st));
    CK(cudaEventSynchronize(a1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a0, a1));
    printf("att depth %d kv %s idx %s: %.3f ms/token over %d attention layers (%.3f ms/layer)\n", depth, kv_name(e.kv_fmt), kv_name(e.idx_fmt),
           ms / reps, n_att, ms / reps / n_att);
    print_mem("att end");
    return 0;
}

// prefill timing: --pp N tokens (deterministic ids) through the chunk path, chunks of --chunk (default PF_TMAX);
// --reps R runs (the first one also warms the PLE pages and the GEMM attributes); prints the best.
static int cmd_pp(const Args& a) {
    apply_flags(a);
    std::vector<int> Ns;
    { const std::string sp = a.str("pp", "1024"); size_t i = 0;
      while (i <= sp.size()) { size_t j = sp.find(',', i); if (j == std::string::npos) j = sp.size();
          if (j > i) Ns.push_back(atoi(sp.substr(i, j - i).c_str())); i = j + 1; } }
    if (Ns.empty()) { fprintf(stderr, "q4 bench --pp: no sizes\n"); return 1; }
    int maxN = 0; for (int N : Ns) maxN = std::max(maxN, N);
    const int C = (int) a.num("chunk", pf::PF_TMAX), R = (int) a.num("reps", 3);
    Engine e;
    set_kv(e, a);
    e.init(a.str("model", DEF_MODEL).c_str(), maxN + 64, a.str("ple"));
    e.capture(0);
    std::vector<int> toks(maxN);
    for (int i = 0; i < maxN; ++i) toks[i] = 1000 + (int) ((i * 7919L) % 100000);
    const bool prof_on = getenv("Q4_PF_PROF") && getenv("Q4_PF_PROF")[0] && getenv("Q4_PF_PROF")[0] != '0';
    for (int N : Ns) {
        double best = 1e9;
        for (int r = 0; r < R; ++r) {
            e.reset();
            CK(cudaDeviceSynchronize());
            if (prof_on) pf::prof_reset();
            const double g0 = e.ple.gather_s;
            auto t0 = std::chrono::steady_clock::now();
            for (int p = 0; p < N;) {
                const int L = std::min(N - p, C);
                if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d beyond the dense range\n", L, p); return 1; }
                e.prefill(toks.data() + p, L, p + L == N);
                p += L;
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("pp%d (chunk %d) run %d: %.3f s = %.1f tok/s (ple gather %.1f ms)\n", N, C, r, dt, N / dt, 1e3 * (e.ple.gather_s - g0));
            if (prof_on) { pf::prof_flush(); pf::prof().print(); }
            best = std::min(best, dt);
        }
        printf("pp%d best: %.1f tok/s\n", N, N / best);
    }
    return 0;
}

// verify rows: logits of every row byte-identical to the plain step at the same position, and after commit(n) the
// next plain step identical too. --tokens FILE (>= 48 tokens)
static int cmd_vtest(const Args& a) {
    apply_flags(a);
    auto toks = read_i32(a.str("tokens"));
    const int T = std::min<int>((int) toks.size(), 48);
    Engine e;
    set_kv(e, a);
    e.init(a.str("model", DEF_MODEL).c_str(), 256, a.str("ple"));
    e.capture(0);
    e.capture_verify();
    std::vector<float> L((size_t) T * VOCAB), row(VOCAB);
    e.reset();
    for (int t = 0; t < T; ++t) {
        e.step_tok(toks[t]);
        CK(cudaMemcpyAsync(L.data() + (size_t) t * VOCAB, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
    }
    CK(cudaStreamSynchronize(e.st));
    {   // plain determinism: replay
        e.reset();
        for (int t = 0; t < 12; ++t) e.step_tok(toks[t]);
        CK(cudaMemcpyAsync(row.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        printf("plain replay identical: %d\n", !memcmp(row.data(), L.data() + (size_t) 11 * VOCAB, VOCAB * 4));
    }
    auto maxd = [&](const float* x, const float* y) { double m = 0; for (int i = 0; i < VOCAB; ++i) m = std::max(m, (double) fabsf(x[i] - y[i])); return m; };
    int pass = 0, fail = 0;
    const int starts[3] = {5, 18, 39};
    for (int R = 2; R <= RMAX; ++R)
        for (int P : starts)
            for (int n = 1; n <= R; ++n) {
                e.reset();
                for (int t = 0; t < P; ++t) e.step_tok(toks[t]);
                e.verify(toks.data() + P, R);
                CK(cudaStreamSynchronize(e.st));
                bool ok = true;
                for (int r = 0; r < R; ++r) {
                    CK(cudaMemcpy(row.data(), e.s.logits + (size_t) r * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost));
                    if (memcmp(row.data(), L.data() + (size_t) (P + r) * VOCAB, VOCAB * 4)) { ok = false; printf("  R %d P %d row %d differs (max %.3g)\n", R, P, r, maxd(row.data(), L.data() + (size_t) (P + r) * VOCAB)); }
                }
                e.commit(n, R);
                e.step_tok(toks[P + n]);
                CK(cudaMemcpyAsync(row.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                if (memcmp(row.data(), L.data() + (size_t) (P + n) * VOCAB, VOCAB * 4)) { ok = false; printf("  R %d P %d n %d: step after commit differs\n", R, P, n); }
                ok ? ++pass : ++fail;
            }
    printf("vtest: %d PASS, %d FAIL\n", pass, fail);
    return fail != 0;
}

// speculative decoding run: prompt (-p text with the chat template, or --tokens FILE), -n tokens, --temp, --top-k,
// --top-p, --seed, --mode auto|plain|1|2|3; --check: plain greedy run first, the speculative output must equal it
static int cmd_spec(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    std::vector<int> toks;
    if (a.has("tokens")) toks = read_i32(a.str("tokens"));
    else {
        if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
        std::string text = a.str("p", "Write a Python function that checks whether a number is prime.");
        if (!a.has("raw")) text = qwfe::chat_prompt(text, a.str("system"), !a.has("no-think"));
        toks = qwfe::tokenize(text, true);
    }
    const int N = (int) a.num("n", 256);
    Engine e;
    set_kv(e, a);
    e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), (int) a.num("max-ctx", (long) toks.size() + N + 64), a.str("ple"));
    e.capture(0);
    e.capture_verify();
    if (a.has("dh-rank")) e.make_draft_head(a.str("dh-rank"), (int) a.num("dh-n", 32768));
    if (a.has("dh-lo")) {   // low-bit draft head built at load: nv4 (4-bit argmax) | screen (2-bit screen, exact rescore)
        const std::string lo = a.str("dh-lo");
        if (lo == "nv4") e.make_lo_head(1, 0);
        else if (lo == "screen" || lo == "screen2") e.make_lo_head(3, (int) a.num("dh-cap", 512));
        else if (lo == "screen3") e.make_lo_head(4, (int) a.num("dh-cap", 512));
        else if (lo == "screen4") e.make_lo_head(2, (int) a.num("dh-cap", 512));
        else { fprintf(stderr, "dh-lo: nv4|screen|screen2|screen3|screen4\n"); return 1; }
    }
    e.capture_mtp();
    e.capture_round();
    Spec sp(e);
    if (a.has("dmax")) { sp.dmax = (int) std::max(0L, std::min<long>(RMAX - 1, a.num("dmax", 5))); sp.dmax_set = true; }
    if (a.has("adapt-thr")) { sp.adapt_thr = atof(a.str("adapt-thr").c_str()); sp.thr_set = true; }
    if (a.has("suffix-min")) sp.suffix_min = (int) a.num("suffix-min", 8);
    if (a.has("suffix-max")) sp.suffix_max = (int) std::max(0L, std::min<long>(4, a.num("suffix-max", 4)));
    sp.calibrate();
    if (a.has("smpcheck")) {
        // statistical check of the sampled path: real target distributions of R rows at a fixed prefix, then
        // Monte Carlo of the host rejection step for each row against the exact target distribution
        const float temp = (float) atof(a.str("temp", "1").c_str());
        sp.smp.temp = temp; sp.smp.top_k = (int) a.num("top-k", 0);
        sp.smp.top_p = (float) atof(a.str("top-p", "1").c_str());
        e.reset();
        for (int p = 0; p < (int) toks.size();) { const int L = std::min((int) toks.size() - p, pf::PF_TMAX); e.prefill(toks.data() + p, L, true); p += L; }
        int x; CK(cudaMemcpy(&x, e.s.pred, 4, cudaMemcpyDeviceToHost));
        const int DD = 3;
        int d[Spec::DMAX]; e.mtp_draft((int) toks.size(), x, DD, d);
        int toksR[RMAX]; toksR[0] = x; for (int k = 0; k < DD; ++k) toksR[k + 1] = d[k];
        const int R = DD + 1;
        e.verify(toksR, R);
        sp.smp.dists(e.s.logits, R, e.st, sp.hl, sp.dr);
        const long trials = a.num("reps", 200000);
        Sampler sim; sim.temp = temp; sim.top_k = sp.smp.top_k; sim.top_p = sp.smp.top_p; sim.rng.seed(987654321);
        double sum_err = 0;
        for (int i = 0; i < R; ++i) {
            const auto& dd = sp.dr[i];
            double ps = 0; for (auto& c : dd) ps += c.first;
            sum_err = std::max(sum_err, fabs(ps - 1.0));
            std::map<int, long long> cnt;
            for (long t = 0; t < trials; ++t) {
                int tok;
                if (i < DD) {
                    float pd = 0; for (auto& c : dd) if (c.second == d[i]) pd = c.first;
                    if (sim.uni() < pd) tok = d[i]; else tok = sim.draw(dd, d[i]);
                } else tok = sim.draw(dd);
                ++cnt[tok];
            }
            std::map<int, double> theo;
            for (auto& c : dd) theo[c.second] = c.first;
            double tv = 0, md = 0;
            for (auto& c : dd) {
                const double pe = (double) (cnt.count(c.second) ? cnt[c.second] : 0) / (double) trials;
                tv += fabs(pe - c.first);
                md = std::max(md, fabs(pe - c.first));
            }
            for (auto& kv : cnt) if (!theo.count(kv.first)) tv += (double) kv.second / (double) trials;
            tv *= 0.5;
            printf("smpcheck row %d: proposal %d p=%.4f, %zu candidates, TV %.5f max|dP| %.5f over %ld samples\n",
                   i, i < DD ? d[i] : -1, i < DD ? [&] { for (auto& c : dd) if (c.second == d[i]) return (double) c.first; return 0.0; }() : 0.0,
                   dd.size(), tv, md, trials);
        }
        printf("smpcheck: max |sum p - 1| = %.3g, temp %.2f top-k %d top-p %.3f, R=%d\n", sum_err, temp, sp.smp.top_k, sp.smp.top_p, R);
        return 0;
    }
    if (a.has("dstudy")) {   // task B: plain greedy with a 6-token MTP draft chain at every position (no R=6 verify)
        std::vector<int> out(1);
        e.reset();
        for (int p = 0; p < (int) toks.size();) { const int L = std::min((int) toks.size() - p, pf::PF_TMAX); e.prefill(toks.data() + p, L, true); p += L; }
        CK(cudaMemcpy(out.data(), e.s.pred, 4, cudaMemcpyDeviceToHost));
        sp.dstudy(N, out);
        printf("dstudy first tokens:");
        for (int i = 0; i < std::min<int>(12, (int) out.size()); ++i) printf(" %d", out[i]);
        printf("\n");
        return 0;
    }
    const std::string md = a.str("mode", "auto");
    float temp = (float) atof(a.str("temp", "0").c_str());
    uint64_t seed_cur = (uint64_t) a.num("seed", 11);
    double ttft = 0;
    std::vector<int> stop_ids;
    if (a.has("stop-ids")) {
        std::stringstream ss(a.str("stop-ids"));
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) stop_ids.push_back(atoi(item.c_str()));
    }
    double last_dt = 0;
    size_t last_tokens = 0;
    auto run = [&](int mode, std::vector<int>& out) {
        sp.mode = mode;
        sp.smp.temp = temp; sp.smp.top_k = (int) a.num("top-k", 0); sp.smp.top_p = (float) atof(a.str("top-p", "1").c_str());
        sp.smp.rng.seed(seed_cur);
        sp.rounds = sp.drafted = sp.accepted = sp.plain_steps = sp.emitted = 0;
        for (int i = 0; i <= Spec::DMAX; ++i) { sp.pos_att[i] = sp.pos_acc[i] = 0; sp.adapt_hist[i] = 0; }
        sp.suf_calls = sp.suf_rounds = sp.suf_drafted = sp.suf_accepted = 0;
        for (int i = 0; i < 7; ++i) { sp.suf_att[i] = sp.suf_acc[i] = sp.suf_depth[i] = 0; }
        for (int i = 0; i < 4; ++i) sp.suf_len[i] = 0;
        sp.suf_prop_s = 0; sp.p_draft = sp.p_wall = sp.p_samp_ver = sp.p_samp_sampler = sp.p_samp_commit = sp.p_samp_catch = 0;
        sp.p_draft_n = sp.p_samp_rounds = 0; e.prof_reset();
        { static const double a0[Spec::DMAX + 1] = {0, 0.75, 0.6, 0.5, 0.5, 0.5, 0.5};
          for (int i = 0; i <= Spec::DMAX; ++i) sp.acc[i] = a0[i];
          sp.reset_sacc(); }
        sp.ng.clear();
        auto tt0 = std::chrono::steady_clock::now();
        e.reset();
        for (int p = 0; p < (int) toks.size();) { const int L = std::min((int) toks.size() - p, pf::PF_TMAX); e.prefill(toks.data() + p, L, true); p += L; }
        int x;
        if (temp <= 0.f) CK(cudaMemcpy(&x, e.s.pred, 4, cudaMemcpyDeviceToHost));
        else { CK(cudaDeviceSynchronize()); sp.smp.dists(e.s.logits, 1, e.st, sp.hl, &sp.dd); x = sp.smp.draw(sp.dd); }
        ttft = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        out.assign(1, x);
        auto t0 = std::chrono::steady_clock::now();
        bool stopped = false;
        while ((int) out.size() < N) {
            const size_t before = out.size();
            sp.round(x, out);
            if (!stop_ids.empty()) {
                for (size_t k = before; k < out.size(); ++k) {
                    if (std::find(stop_ids.begin(), stop_ids.end(), out[k]) != stop_ids.end()) {
                        out.resize(k + 1);
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        sp.p_wall = dt * 1e3;
        if (!stopped) out.resize(N);
        last_dt = dt;
        last_tokens = out.size();
        return (last_tokens > 0 ? (double) (last_tokens - 1) : 0.0) / dt;
    };
    std::vector<int> ref, outv;
    if (a.has("sweep-list")) {   // benchmark: one process, many configs/prompts (keeps the model loaded)
        FILE* f = fopen(a.str("sweep-list").c_str(), "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", a.str("sweep-list").c_str()); return 1; }
        char line[1024];
        while (fgets(line, sizeof line, f)) {
            char name[64], path[512]; float t = 0; int cap = 3; float thr = 0.5f; unsigned long long sd = 0;
            const int nf = sscanf(line, "%63s %511s %f %d %f %llu", name, path, &t, &cap, &thr, &sd);
            if (line[0] == '#' || (nf != 5 && nf != 6)) continue;
            std::vector<char> pf = read_file(path);
            std::string body(pf.data(), pf.size());
            toks = qwfe::tokenize(qwfe::chat_prompt(body, a.str("system"), !a.has("no-think")), true);
            temp = t; seed_cur = nf == 6 ? (uint64_t) sd : (uint64_t) a.num("seed", 11);
            sp.dmax = std::max(0, std::min(RMAX - 1, cap)); sp.dmax_set = true;
            sp.adapt_thr = thr; sp.thr_set = thr >= 0.0f;   // negative thr: default online acceptance-EMA stop
            const double tps = run(Spec::ADAPT, outv);
            printf("SWEEP %s temp=%.0f cap=%d thr=%.3f tok_s=%.2f tok_round=%.3f rounds=%ld acc=%.1f%% drafted=%.2f depth=",
                   name, t, cap, thr, tps, (double) sp.emitted / std::max(1L, sp.rounds), sp.rounds,
                   100.0 * sp.accepted / std::max(1L, sp.drafted), (double) sp.drafted / std::max(1L, sp.rounds));
            for (int i = 1; i <= sp.dmax; ++i) printf("%d:%ld ", i, sp.adapt_hist[i]);
            printf("cond=");
            for (int i = 1; i <= sp.dmax; ++i) printf("%.2f ", sp.pos_att[i] ? (double) sp.pos_acc[i] / sp.pos_att[i] : 0.0);
            printf("sacc=");
            for (int i = 1; i <= sp.dmax; ++i) printf("%.2f ", sp.sacc[i]);
            printf("\n");
            fflush(stdout);
        }
        fclose(f);
        return 0;
    }
    if (a.has("seed-sweep")) {   // statistical test harness: plain vs spec over N seeds, optional token dump
        const int ns = (int) a.num("seed-sweep", 8);
        const int mode = md == "adaptive" || md == "adapt" ? Spec::ADAPT : md == "auto" ? -1 : atoi(md.c_str());
        FILE* fo = a.has("tok-out") ? fopen(a.str("tok-out").c_str(), "w") : nullptr;
        for (int sd = 0; sd < ns; ++sd) {
            seed_cur = (uint64_t) a.num("seed", 11) + (uint64_t) sd;
            const double tp = run(0, ref);
            if (fo) { fprintf(fo, "P %d", sd); for (int v : ref) fprintf(fo, " %d", v); fprintf(fo, "\n"); }
            seed_cur = (uint64_t) a.num("seed", 11) + (uint64_t) sd;
            const double ts = run(mode, outv);
            if (fo) { fprintf(fo, "S %d", sd); for (int v : outv) fprintf(fo, " %d", v); fprintf(fo, "\n"); }
            printf("seed %d: plain %.2f, spec %.2f\n", sd, tp, ts);
        }
        if (fo) fclose(fo);
        return 0;
    }
    if (a.has("check") || md == "plain") {
        const double tps = run(0, ref);
        printf("plain: %.2f tok/s, TTFT %.0f ms\n", tps, ttft * 1e3);
    }
    if (md != "plain") {
        const int mode = md == "auto" ? -1 : (md == "adaptive" || md == "adapt") ? Spec::ADAPT : atoi(md.c_str());
        if (mode > sp.dmax) { fprintf(stderr, "mode %d > dmax %d (use --dmax N to enable R>4)\n", mode, sp.dmax); return 1; }
        const double tps = run(mode, outv);
        printf("spec %s: %.2f tok/s, TTFT %.0f ms; rounds %ld (plain %ld), drafted %ld, accepted %ld (%.1f %%), tokens/round %.2f; "
               "decode_tokens %zu decode_s %.6f; acc est",
               md.c_str(), tps, ttft * 1e3, sp.rounds, sp.plain_steps, sp.drafted, sp.accepted, 100.0 * sp.accepted / std::max(1L, sp.drafted),
               (double) sp.emitted / std::max(1L, sp.rounds), last_tokens, last_dt);
        for (int i = 1; i <= sp.dmax; ++i) printf(" %.2f", sp.acc[i]);
        printf("\nacc per draft:");
        for (int i = 1; i <= sp.dmax; ++i) printf(" %d %.1f%% (%ld/%ld),", i, 100.0 * sp.pos_acc[i] / std::max(1L, sp.pos_att[i]), sp.pos_acc[i], sp.pos_att[i]);
        printf(" mean accepted %.2f tokens/round\n", (double) sp.emitted / std::max(1L, sp.rounds));
        if (mode == Spec::ADAPT) {
            printf("adaptive: mean drafted %.2f/round, ", (double) sp.drafted / std::max(1L, sp.rounds));
            if (sp.thr_set) printf("thr %.3f, ", sp.threshold());
            else printf("online(m %.2f, floor %.2f/%.2f), ", sp.stop_margin, sp.stop_floor, sp.stop_floor_sample);
            printf("cap %d, depth rounds", sp.depth_cap());
            for (int i = 1; i <= Spec::DMAX; ++i) printf(" %d=%ld", i, sp.adapt_hist[i]);
            printf("\n");
        }
        if (sp.suffix_min > 0 && mode != 0) {
            printf("suffix: %ld/%ld rounds (len 8-15/16-31/32-63/64+ %ld/%ld/%ld/%ld), drafted %ld, accepted %ld (%.1f%%), tokens/round %.2f, per depth",
                   sp.suf_rounds, sp.suf_calls, sp.suf_len[0], sp.suf_len[1], sp.suf_len[2], sp.suf_len[3],
                   sp.suf_drafted, sp.suf_accepted, 100.0 * sp.suf_accepted / std::max(1L, sp.suf_drafted),
                   (double) (sp.suf_accepted + sp.suf_rounds) / std::max(1L, sp.suf_rounds));
            for (int k = 1; k <= 4; ++k) printf(" %d:%ld/%ld", k, sp.suf_acc[k], sp.suf_att[k]);
            printf(" accept hist %ld/%ld/%ld/%ld/%ld; propose %.3f ms/round\n",
                   sp.suf_depth[0], sp.suf_depth[1], sp.suf_depth[2], sp.suf_depth[3], sp.suf_depth[4],
                   1e3 * sp.suf_prop_s / std::max(1L, sp.suf_calls));
        }
        if (a.has("check")) {
            int same = 0;
            while (same < N && ref[same] == outv[same]) ++same;
            printf("check: %s (%d / %d identical)%s\n", same == N ? "IDENTICAL" : "DIFFERENT", same, N, temp > 0.f ? " (sampled: equal only in distribution)" : "");
        }
        if (e.prof_on && sp.rounds > 0) {
            const double n = (double) sp.rounds;
            if (temp <= 0.f) {
                const double vr = e.prof_rounds ? e.prof_ver / e.prof_rounds : 0;
                const double cr = e.prof_rounds ? e.prof_catch / e.prof_rounds : 0;
                const double mr = e.prof_rounds ? e.prof_commit / e.prof_rounds : 0;
                const double tr = e.prof_rounds ? e.prof_tail / e.prof_rounds : 0;
                const double pr = e.prof_rounds ? e.prof_pre / e.prof_rounds : 0;
                const double gr = e.prof_rounds ? e.prof_graph / e.prof_rounds : 0;
                const double host = (sp.p_wall - sp.p_draft - e.prof_graph) / n;
                printf("prof greedy (ms/round): wall %.2f; draft %.2f (%.2f steps x %.3f); verify+accept %.2f; catch-up %.2f; commit %.2f; tail %.2f; host %.2f (setup %.2f + launch/sync/parse %.2f + other %.2f)\n",
                       sp.p_wall / n, sp.p_draft / n, sp.p_draft_n / n, sp.p_draft / std::max(1L, sp.p_draft_n),
                       vr, cr, mr, tr, host, pr, gr - pr - vr - cr - mr - tr, host);
                printf("prof greedy verify+accept by R:");
                for (int R = 2; R <= RMAX; ++R) if (e.prof_rounds_R[R]) printf(" R=%d %.2f ms (%ld)", R, e.prof_ver_R[R] / e.prof_rounds_R[R], e.prof_rounds_R[R]);
                printf("\n");
            } else {
                const double sn = (double) std::max(1L, sp.p_samp_rounds);
                printf("prof sampled (ms/round): wall %.2f; draft %.2f (%.2f steps x %.3f); verify %.2f; sampler+accept %.2f; catch-up %.2f; commit %.2f; host %.2f\n",
                       sp.p_wall / n, sp.p_draft / n, sp.p_draft_n / n, sp.p_draft / std::max(1L, sp.p_draft_n),
                       sp.p_samp_ver / sn, sp.p_samp_sampler / sn, sp.p_samp_catch / sn, sp.p_samp_commit / sn,
                       (sp.p_wall - sp.p_draft - sp.p_samp_ver - sp.p_samp_sampler - sp.p_samp_catch - sp.p_samp_commit) / n);
            }
        }
    }
    if (temp > 0.f) printf("sampler: %ld rows through the device pre-filter, %ld full-row fallbacks, %ld mismatches (checked: %s)\n",
                           sp.smp.dev_rows, sp.smp.dev_fallback, sp.smp.dev_mismatch, sp.smp.dev_check ? "yes" : "no");
    if (pf::prof().on) pf::prof().print();
    if (a.has("show") && !a.has("tokens")) { std::string t; for (int v : (outv.empty() ? ref : outv)) t += qwfe::piece(v); printf("%s\n", t.c_str()); }
    return 0;
}

static int cmd_deqcheck(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, ALL_LAYERS, true);
    FILE* o = fopen(a.str("out", "deq_hashes.txt").c_str(), "w");
    for (auto& r : m.recs) fprintf(o, "%s %016llx\n", r.name.c_str(), (unsigned long long) deq_hash(r));
    fclose(o);
    printf("%zu hashes written\n", m.recs.size());
    return 0;
}

static int cmd_bytes(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, ALL_LAYERS, true);
    std::map<std::string, double> cls;
    double tot = 0;
    for (auto& r : m.recs) {
        double b = (double) r.file_bytes;
        if (r.store == 2) b = b / 2;   // f32 stored as bf16
        std::string n = r.name, c;
        const bool mtp = n.rfind("blk.40.", 0) == 0;
        if (n.find("_exps") != std::string::npos) { b *= (double) TOPK / NEXP; c = "experts (8/256)"; }
        else if (n == "token_embd.weight") { b = b / VOCAB; c = "embedding row"; }
        else if (n.find("hc_") != std::string::npos) c = "hyper-connections";
        else if (n.find("shexp") != std::string::npos) c = "shared expert";
        else if (n == "output.weight") c = "head";
        else if (n.find("ple_") != std::string::npos) c = "ple";
        else if (n.find("indexer") != std::string::npos) c = "indexer";
        else if (n.find("gate_inp") != std::string::npos) c = "router";
        else if (n.find("attn_") != std::string::npos || n.find("ssm_") != std::string::npos) c = "mixer projections";
        else c = "other";
        if (mtp) c = "MTP block: " + c;
        cls[c] += b;
        if (!mtp) tot += b;
    }
    for (auto& kv : cls) printf("%-40s %9.1f MB\n", kv.first.c_str(), kv.second / 1e6);
    printf("trunk total per token: %.1f MB\n", tot / 1e6);
    return 0;
}

#include "q4_serve.cuh"

}  // namespace qw

int main(int argc, char** argv) {
    using namespace qw;
    if (argc < 2) { fprintf(stderr, "usage: q4 run|gen|bench|att|vtest|spec|serve|prefixcheck|vision|vgen|deqcheck|bytes [options]\n"); return 1; }
    const std::string cmd = argv[1];
    Args a(argc, argv, 2);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "gen") return cmd_gen(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "att") return cmd_att(a);
    if (cmd == "deqcheck") return cmd_deqcheck(a);
    if (cmd == "vtest") return cmd_vtest(a);
    if (cmd == "spec") return cmd_spec(a);
    if (cmd == "bytes") return cmd_bytes(a);
    if (cmd == "serve") return cmd_serve(a);
    if (cmd == "prefixcheck") return cmd_pcache(a);
    if (cmd == "vision" || cmd == "vgen") {
        std::vector<std::string> imgs;
        for (int i = 2; i + 1 < argc; ++i) if (!strcmp(argv[i], "--image")) imgs.push_back(argv[i + 1]);
        if (imgs.empty() || !a.has("mmproj")) { fprintf(stderr, "%s: --mmproj F and --image P required\n", cmd.c_str()); return 1; }
        return cmd == "vision" ? cmd_vision(a, imgs) : cmd_vgen(a, imgs);
    }
    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
