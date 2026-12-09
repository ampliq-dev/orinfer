// q4.cu — Qwen4-35B-A3B decode engine, program `q4`:
//   q4 run   --model M --tokens T.i32 [--n N] [--gen G] [--dump DIR] [--logits F] [--pred F] [--eager] [--force DIR]
//   q4 gen   --model M -p TEXT [-n N] [--raw] [--think]
//   q4 bench --model M [--tg N] [--depth D]
//   q4 deqcheck --model M --out F          (dequantization hashes of every tensor, against tools/q4/deq_hash.py)
//   q4 bytes --model M                     (weight bytes read per decoded token)
//   q4 spec  --model M -p TEXT [--check]   (MTP speculative decoding, q4_spec.h)
//   q4 serve --model M [--ctx N] [--spec none|off|auto] [--agents N] [--batch 0|1] [--dh-rank F] [--mmproj F]
//                                           (JSON-lines engine protocol and concurrent sessions: q4_serve.cuh,
//                                            STATUS-concurrent.md; --agents N also runs the MTP block, per session)
//   q4 btest --model M --tokens F [--rows R] [--n N]   (batched rows of independent sessions = plain steps)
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

#include <cuda_profiler_api.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <cstring>
#include <cstdarg>
#include <map>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace qw {

static const char* DEF_MODEL = "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";

template <int K, class Fn>
void with_fmt(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt: format %s not compiled for this matrix\n", fmt_name(w.fmt)); exit(1); }
}
// routed experts: Q4_K / Q5_K gate-up, Q5_K / Q6_K down; the shared expert Q8_0 (trunk) or Q5_K (MTP block)
template <int K, class Fn>
void with_fmt_e(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q4_K) fn(mv::FQ4K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q6_K) fn(mv::FQ6K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else { fprintf(stderr, "with_fmt_e: format %s not compiled for experts\n", fmt_name(w.fmt)); exit(1); }
}
template <int K, class Fn>
void with_fmt_s(const WQ& w, Fn&& fn) {
    if (w.fmt == F_Q8_0) fn(mv::FQ8<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
    else if (w.fmt == F_Q5_K) fn(mv::FQ5K<K>::mk(w.p[0], w.p[1], w.p[2], w.p[3]));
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

#ifndef OC_NW
#define OC_NW 4
#endif
// Everything one live sequence owns (concurrent mode, --agents N): the engine's own gst/ast/rpt/seq/rdelta/s.pos/rpos/pring
// are the working set of the selected sequence; Engine::select() swaps them with a slot. gst/ast are empty in slot 0 (its
// state starts in the engine fields) and hold a full state set in slots 1..N-1.
struct SessionState {
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    int4* rpt = nullptr;
    int* dpos = nullptr;      // device: cache index of the next token
    int* drpos = nullptr;     // device: rope position of the next token
    float* pring = nullptr;   // PLE conv ring
    std::vector<int> seq;
    int rdelta = 0;
    float *hin = nullptr, *hprev = nullptr;   // MTP: entry hidden / trunk hidden of the last live position
    int8_t* mact = nullptr;           // MTP mixing input
    Scr sm{};                         // MTP per-token scratch (its two graphs bake these pointers)
    cudaGraphExec_t graph = nullptr;  // plain step graph captured with this state selected
    cudaGraphExec_t vgraph[RMAX + 1] = {};   // verify passes by row count (2..RMAX)
    cudaGraphExec_t g_mdraft = nullptr, g_mcatch = nullptr;   // MTP draft (with head) / catch-up rows
};

struct Engine {
    Model m;
    Ple ple;
    Scr s{};
    cudaStream_t st{};
    GdnState gst[NL + 1];
    AttState ast[NL + 1];
    void *gdn_scr = nullptr, *att_scr = nullptr;
    void* att_scr_rows = nullptr;    // RMAX per-row attention scratch (batch steps)
    float* tok_sc_rows = nullptr;    // RMAX per-row QSA score buffers (batch steps)
    GdnState* gdn_layers[NL] = {};    // the GDN layers (commit after a verify pass)
    int n_gdn = 0;
    unsigned long long* hcf_bar = nullptr;   // grid-barrier counter of k_hc_fused
    bool hcf_on = false;                     // fused hc mix usable (occupancy, formats); Q4_HCF=0 disables
    bool hcf_rows = false;                   // also for verify rows (Q4_HCF=3)
    int* d_commit = nullptr;          // device: rows to commit
    int* commit_pin = nullptr;        // pinned staging of the same
    float* iq = nullptr;
    uint8_t* ple_host = nullptr;      // pinned rows of the current token ([PLE_NH][72])
    uint8_t* ple_chunk = nullptr;     // pinned rows of a prefill chunk ([PF_TMAX][PLE_NH][72])
    const uint8_t* ple_chunk_dev = nullptr;
    int* d_ptoks = nullptr;           // prefill chunk tokens
    int max_ctx = 4096;
    Dumper* D = nullptr;
    cudaGraphExec_t graph = nullptr;  // full token (logits + argmax)
    uint64_t load_mask = TRUNK_LAYERS;
    std::vector<int> seq;             // tokens of the sequence so far (PLE hashing; image rows hold <|image_pad|>)
    // M-RoPE: rpt[i] = (t, h, w) rope position of cache index i (device table of every attention layer); a text token at
    // index i has rope position i + rdelta (images advance the rope position by max(grid) instead of their rows)
    int4* rpt = nullptr;
    int4* rp_pin = nullptr;           // pinned: rope positions of a prefill chunk
    int* rpos_pin = nullptr;          // pinned: s.rpos after an image chunk
    float* d_emb = nullptr;           // image embedding rows of a chunk [PF_TMAX][E]
    int* d_erow = nullptr;            // per chunk row: row of d_emb or -1
    int rdelta = 0;

    void init(const char* path, int max_ctx_, const std::string& ple_path = "") {
        max_ctx = (max_ctx_ + KPOOL - 1) / KPOOL * KPOOL;
        if (max_ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "max_ctx %d > %d (engine context limit)\n", max_ctx, qsa::MAX_SEL_CTX); exit(1); }
        load_model(path, m, load_mask, true);
        const std::string p2 = ple_path.empty() ? split2_of(path) : ple_path;
        if (p2.empty() || !exists(p2)) { fprintf(stderr, "PLE table file not found (%s); give --ple\n", p2.c_str()); exit(1); }
        ple.open(path, p2);
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        alloc_scr(s);
        CK(cudaHostAlloc(&ple_host, (size_t) RMAX * Ple::TOKB, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_host, 0)); s.ple_rows = (const uint8_t*) dp; }
        iq = dalloc<float>(RMAX * IDX_H * IDX_D);
        CK(cudaHostAlloc(&ple_chunk, (size_t) pf::PF_TMAX * Ple::TOKB, cudaHostAllocMapped));
        { void* dp; CK(cudaHostGetDevicePointer(&dp, ple_chunk, 0)); ple_chunk_dev = (const uint8_t*) dp; }
        d_ptoks = dalloc<int>(pf::PF_TMAX);
        {   // M-RoPE layout this engine implements (q4_cfg.h mrope_pos)
            gguf::File g(path);
            auto it = g.arr.find("qwen4exp.rope.dimension_sections");
            if (it == g.arr.end() || it->second.size() != 4 || it->second[0] != 11 || it->second[1] != 11 || it->second[2] != 10 || it->second[3] != 0) {
                fprintf(stderr, "unexpected qwen4exp.rope.dimension_sections (11, 11, 10, 0 expected)\n"); exit(1);
            }
        }
        if (!qsa::tok_sc()) qsa::tok_sc() = dalloc<float>((size_t) qsa::MAX_SEL_CTX / KPOOL);
        if (qsa::ovf_floats(max_ctx) && !qsa::ovf()) {   // QSA scores beyond the shared-memory part, one slot per chunk row
            qsa::ovf_stride() = qsa::ovf_floats(max_ctx);
            qsa::ovf() = dalloc<float>((size_t) pf::PF_TMAX * qsa::ovf_stride());
        }
        CK(cudaHostAlloc(&rp_pin, (size_t) pf::PF_TMAX * sizeof(int4), cudaHostAllocDefault));
        CK(cudaHostAlloc(&rpos_pin, sizeof(int), cudaHostAllocDefault));
        d_emb = dalloc<float>((size_t) pf::PF_TMAX * E);
        d_erow = dalloc<int>(pf::PF_TMAX);
        size_t state = alloc_state(gst, ast, rpt, s.pos, s.rpos, s.pring);
        for (int il = 0; il < NL; ++il)
            if (gst[il].S) gdn_layers[n_gdn++] = &gst[il];
        d_commit = dalloc<int>(1);
        hcf_init();
        CK(cudaHostAlloc(&commit_pin, 64, cudaHostAllocDefault));
        if (gdn_scratch_bytes()) gdn_scr = dalloc<uint8_t>(gdn_scratch_bytes());
        att_scr = dalloc<uint8_t>(attn_scratch_bytes());
        att_scr_rows = dalloc<uint8_t>((size_t) RMAX * attn_scratch_bytes());
        tok_sc_rows = dalloc<float>((size_t) RMAX * (qsa::MAX_SEL_CTX / KPOOL));
        if ((load_mask >> MTP_LAYER) & 1) {
            mtp_on = true;
            alloc_scr(sm);
            hin = dalloc<float>(HCD); hprev = dalloc<float>(HCD); mact = dalloc<int8_t>(HC * ACT_2E);
            CK(cudaHostAlloc(&hpin, 64 * sizeof(int), cudaHostAllocDefault));
        }
        printf("state: %.1f MB (max_ctx %d)%s\n", state / 1e6, max_ctx, mtp_on ? ", MTP block loaded" : "");
        check_formats();
        CK(cudaDeviceSynchronize());
    }
    // the state of one sequence: KV / indexer caches, GDN S + conv ring, PLE ring, rope table, positions. Null entries
    // are allocated (slots of concurrent sessions); the engine's own pointers are passed in for the first sequence.
    size_t alloc_state(GdnState* g, AttState* a, int4*& rp, int*& dp, int*& drp, float*& pr) {
        size_t state = 0;
        rp = dalloc<int4>((size_t) max_ctx + 64);
        if (!dp) dp = dalloc<int>(1);
        if (!drp) drp = dalloc<int>(1);
        if (!pr) pr = dalloc<float>((size_t) PLE_RING * HCD);
        const int nl_state = (load_mask >> MTP_LAYER) & 1 ? NL + 1 : NL;
        for (int il = 0; il < nl_state; ++il) {
            if (!m.L[il].attn) {
                g[il].S = dalloc<float>(GDN_S_BYTES / 4); g[il].conv = dalloc<float>(GDN_CONV_BYTES / 4);
                state += GDN_S_BYTES + GDN_CONV_BYTES;
            } else {
                a[il].k = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D); a[il].v = dalloc<half>((size_t) max_ctx * ATT_KV * ATT_D);
                a[il].ikr = dalloc<float>((size_t) max_ctx * IDX_D); a[il].ikp = dalloc<float>((size_t) max_ctx / KPOOL * IDX_D);
                a[il].max_ctx = max_ctx;
                a[il].rpt = rp;
                state += (size_t) max_ctx * (ATT_KV * ATT_D * 2 * 2 + IDX_D * 4 + IDX_D);
            }
        }
        for (int il = 0; il < NL; ++il)
            if (g[il].S) { g[il].spec = dalloc<uint8_t>(gdn_spec_bytes(RMAX)); state += gdn_spec_bytes(RMAX); }
        return state;
    }
    // ---- concurrent sessions (--agents N): the engine's gst/ast/rpt/seq/rdelta/s.pos/rpos/pring are the selected
    // session's working set; select() swaps it with a slot. The state of every session lives in exactly one place (a
    // slot, or the engine fields for `loaded`), `where[]` says where.
    int n_agents = 0;
    std::vector<SessionState> sess;
    std::vector<int> where;
    int loaded = 0;
    void swap_state(SessionState& t) {
        for (int il = 0; il <= NL; ++il) { std::swap(gst[il], t.gst[il]); std::swap(ast[il], t.ast[il]); }
        std::swap(rpt, t.rpt);
        std::swap(seq, t.seq);
        std::swap(rdelta, t.rdelta);
        std::swap(s.pos, t.dpos);
        std::swap(s.rpos, t.drpos);
        std::swap(s.pring, t.pring);
        std::swap(hin, t.hin);
        std::swap(hprev, t.hprev);
        std::swap(mact, t.mact);
        std::swap(sm, t.sm);
    }
    void select(int i) {
        if (i != loaded) {
            const int w = where[i];
            if (w < 0) { fprintf(stderr, "select: session %d is not in a slot\n", i); exit(1); }
            swap_state(sess[w]);
            if (loaded >= 0) where[loaded] = w;
            where[i] = -1;
            loaded = i;
        }
        // every captured graph bakes this session's state pointers, so the current ones follow the selection
        graph = sess[i].graph;
        for (int r = 2; r <= RMAX; ++r) vgraph[r] = sess[i].vgraph[r];
        g_mdraft = sess[i].g_mdraft;
        g_mcatch = sess[i].g_mcatch;
    }
    // move the selected session's state out of the engine fields into a free slot (batched steps need the slots)
    void unload() {
        if (loaded < 0) return;
        int f = -1;
        for (int k = 0; k < (int) where.size() && f < 0; ++k) {
            bool used = false;
            for (int i = 0; i < n_agents; ++i) used |= where[i] == k;
            if (!used) f = k;
        }
        if (f < 0) { fprintf(stderr, "unload: no free slot\n"); exit(1); }
        swap_state(sess[f]);
        where[loaded] = f;
        loaded = -1;
        graph = nullptr;
    }
    void alloc_mtp(SessionState& t) {
        alloc_scr(t.sm);
        t.hin = dalloc<float>(HCD);
        t.hprev = dalloc<float>(HCD);
        t.mact = dalloc<int8_t>(HC * ACT_2E);
    }
    void init_agents(int n) {
        if (n <= 1) return;
        sess.resize(n);
        where.assign(n, -1);
        bpos = dalloc<int>(RMAX);
        brpos = dalloc<int>(RMAX);
        for (int i = 1; i < n; ++i) {
            alloc_state(sess[i].gst, sess[i].ast, sess[i].rpt, sess[i].dpos, sess[i].drpos, sess[i].pring);
            if (mtp_on) alloc_mtp(sess[i]);
            where[i] = i;
        }
        where[0] = -1;   // session 0's state is the engine's own
        loaded = 0;
        n_agents = n;
    }
    // one plain-step graph per session: a graph bakes its kernel arguments, so the state pointers must be the session's
    void capture_agents() {
        for (int i = 0; i < n_agents; ++i) {
            select(i);
            graph = capture_one(0, true);
            sess[i].graph = graph;
        }
        select(0);
        for (int i = 0; i < n_agents; ++i) reset_session(i);
    }
    // per-session verify and MTP graphs; after make_draft_head (the draft graph bakes the draft-head variant)
    void capture_agents_spec() {
        if (!mtp_on) return;
        for (int i = 0; i < n_agents; ++i) {
            select(i);
            capture_verify();
            for (int r = 2; r <= RMAX; ++r) sess[i].vgraph[r] = vgraph[r];
            capture_mtp();
            sess[i].g_mdraft = g_mdraft;
            sess[i].g_mcatch = g_mcatch;
        }
        select(0);
    }
    void reset_session(int i) { select(i); reset(); }
    // the slot holding session sid's state (null when sid is the loaded one); call after unload() to step sessions
    // that are not selected (batched steps): their state may live in any slot after earlier swaps
    SessionState* slot_of(int sid) { const int w = where[sid]; return w >= 0 ? &sess[w] : nullptr; }
    // ---- batched step of R independent sequences: row r runs the R-row kernels with SessionState ss[r]'s own KV, GDN
    // state, PLE ring and position. Attention/GDN are launched per row (they are not weight-bound); everything weight-
    // bound is one pass for all R rows. Not used for R = 1 (that keeps its own graph).
    SessionState* bss[RMAX] = {};
    bool batch = false;
    int *bpos = nullptr, *brpos = nullptr;   // scratch positions of a batched step (no session is loaded then)
    template <int R>
    void batch_step_t(SessionState* const* ss, const int* toks, const int* poses) {
        CK(cudaStreamSynchronize(st));   // the previous step may still read ple_host
        int hp[RMAX], hr[RMAX];
        const int* sq[RMAX]; int at[RMAX];
        batch = true;
        for (int r = 0; r < R; ++r) {
            bss[r] = ss[r];
            ss[r]->seq.push_back(toks[r]);
            sq[r] = ss[r]->seq.data(); at[r] = (int) ss[r]->seq.size() - 1;
            hp[r] = poses[r];
            hr[r] = poses[r] + ss[r]->rdelta;
        }
        ple.gather_multi(sq, at, R, ple_host);   // one pass for the whole step (all rows' 16 n-gram rows)
        CK(cudaMemcpyAsync(s.tok, toks, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(bpos, hp, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(brpos, hr, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        int* sp = s.pos; int* sr = s.rpos;   // no session is selected: the rows read bpos/brpos
        s.pos = bpos; s.rpos = brpos;
        enqueue_rows<R>(0);
        s.pos = sp; s.rpos = sr;
        batch = false;
    }
    void batch_step(SessionState* const* ss, const int* toks, const int* poses, int R) {
        static_assert(RMAX <= ATT_ROWS, "batched attention row capacity");
        switch (R) {
            case 2: batch_step_t<2>(ss, toks, poses); break;
            case 3: batch_step_t<3>(ss, toks, poses); break;
            case 4: batch_step_t<4>(ss, toks, poses); break;
            default: fprintf(stderr, "batch_step: R = %d is not supported\n", R); exit(1);
        }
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
        q.ple_rows += (size_t) r * Ple::TOKB; q.pemb += r * PLE_IN; q.pkv += r * (HCD + E);
        return q;
    }
    void check_formats() {
        auto need = [](bool ok, const char* what, int f) { if (!ok) { fprintf(stderr, "unexpected format %s: %s\n", fmt_name(f), what); exit(1); } };
        need(m.head.fmt == F_Q6_K, "head (Q6_K)", m.head.fmt);
        need(m.tok_embd.fmt == F_IQ4_NL, "token_embd (IQ4_NL)", m.tok_embd.fmt);
        need(m.ple.kv.fmt == F_BF16, "PLE key/value (BF16)", m.ple.kv.fmt);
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
        if (hcf_on && hcf_fmt(h) && (R == 1 || hcf_rows)) {
            const auto fdi = mv::FQ8<HCD>::mk(h.di.p[0], h.di.p[1], nullptr, nullptr);
            const int8_t* uc = (const int8_t*) h.up.p[0]; const half* us = (const half*) h.up.p[1];
            auto go = [&](auto kern) { kern<<<HCF_NB, HCF_NW * 32, 0, st>>>(s.X, s.parts, np, h.norm, s.xn, s.actN, fdi, s.lo, uc, us, s.actE, s.xnf, hcf_bar); };
            if (inject) go(k_hc_fused<HC_DI, R>); else go(k_hc_fused<HC_LR, R>);
            CK(cudaGetLastError());
            return;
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

    // one layer for the R rows of s (np: partials per stream of the residual producer, updated)
    template <int R>
    void layer_rows(int il, int& np) {
        const Layer& L = m.L[il];
        if (il == PLE_LAYER) {
            for (int r = 0; r < R; ++r) k_ple_emb<<<1, 256, 0, st>>>(row(r).ple_rows, row(r).pemb);
            k_mv_bf16<PLE_IN, 8, R><<<(HCD + E) / 8, 256, 0, st>>>((const uint16_t*) m.ple.kv.p[0], HCD + E, s.pemb, s.pkv, PLE_IN, HCD + E);
            for (int r = 0; r < R; ++r) {   // batch: each row keeps its own PLE conv ring
                Scr qr = row(r);
                if (batch) qr.pring = bss[r]->pring;
                k_ple_mix<<<1, PLE_NT, 0, st>>>(qr, m.ple);
            }
            CK(cudaGetLastError());
            np = 1;
            dump("ple_emb", -1, s.pemb, PLE_IN);
            dump("ple_out", il, s.X, HCD);
        }
        dump("l_in", il, s.X, HCD);
        hc_mix<R>(L.hca, np, true);
        dump("attn_in", il, s.xnf, E);
        {
            SegP P{}; P.nseg = L.nproj; P.a = s.actE; P.y = s.proj;
            int nb = 0;
            for (int k = 0; k < L.nproj; ++k) { P.blk0[k] = nb; P.row0[k] = L.proj[k].row0; P.w[k] = L.proj[k].w; nb += seg_blocks(L.proj[k].w); }
            P.blk0[L.nproj] = nb;
            k_mv_seg<R><<<nb, SEG_NW * 32, 0, st>>>(P);
        }
        CK(cudaGetLastError());
        if (!L.attn) {
            if (batch) {   // independent sequences: one launch for all rows, each with its own S / ring / position
                GdnState* gs[RMAX] = {}; const float* pj[RMAX] = {}; int* ps[RMAX] = {}; int8_t* oq[RMAX] = {}; float* of[RMAX] = {};
                for (int r = 0; r < R; ++r) {
                    const Scr q = row(r);
                    gs[r] = &bss[r]->gst[il]; pj[r] = q.proj; ps[r] = q.pos; oq[r] = q.actV; of[r] = q.vf;
                }
                gdn_enqueue_multi(L.gdn, gs, pj, GDN_PROJ, R, ps, oq, of, st);
            } else if (R == 1) {
                GdnIO io; io.pos = s.pos; io.proj = s.proj; io.out_q8 = s.actV; io.out_f32 = s.vf; io.scratch = gdn_scr; io.layer = il;
                gdn_enqueue(L.gdn, gst[il], io, st);
            } else {   // verify rows: S and the conv ring stay; the row records go to the stash (commit() replays them)
                gdn_enqueue_spec(L.gdn, gst[il], RMAX, s.proj, S_PROJ, R, s.pos, s.actV, s.vf, st);
            }
        } else {
            k_mv_bf16<E, 8, R><<<IDX_PROJ / 8, 256, 0, st>>>((const uint16_t*) L.idx.p[0], IDX_PROJ, s.xnf, s.iproj, E, IDX_PROJ);
            if (batch && R > 1) {   // one attention launch per kernel over the R rows (each row its own state / scratch)
                AttRows ar{};
                for (int r = 0; r < R; ++r) {
                    const Scr q = row(r);
                    ar.st[r] = bss[r]->ast[il];
                    ar.pos[r] = q.pos; ar.rpos[r] = q.rpos; ar.proj[r] = q.proj; ar.iproj[r] = q.iproj;
                    ar.iq[r] = iq + r * IDX_H * IDX_D; ar.out_q8[r] = q.actV; ar.out_f32[r] = q.vf;
                    ar.sc[r] = (att::Scratch*) ((char*) att_scr_rows + (size_t) r * attn_scratch_bytes());
                    ar.s2[r] = (att::Scratch2*) ((char*) ar.sc[r] + sizeof(att::Scratch));
                    ar.gsc[r] = tok_sc_rows + (size_t) r * (qsa::MAX_SEL_CTX / KPOOL);
                }
                attn_enqueue_rows(L.att, ar, R, st);
            } else {
                for (int r = 0; r < R; ++r) {
                    const Scr q = row(r);
                    AttIO io; io.pos = q.pos; io.rpos = q.rpos; io.proj = q.proj; io.iproj = q.iproj; io.iq = iq + r * IDX_H * IDX_D;
                    io.out_q8 = q.actV; io.out_f32 = q.vf; io.scratch = att_scr; io.layer = il;
                    attn_enqueue(L.att, batch ? bss[r]->ast[il] : ast[il], io, st);
                }
            }
        }
        CK(cudaGetLastError());
        dump("mix_out", il, s.vf, GDN_VD);
        with_fmt_s<GDN_VD>(L.out, [&](auto f) {
            using F = decltype(f);
            constexpr int RPW = mv::rpw_for(F::CPR);
            np = E / (OC_NW * RPW);
            k_out_comb<F, GDN_VD, OC_NW, R><<<np, OC_NW * 32, 0, st>>>(f, s.actV, s.lo + HC_LR, s.m, s.X, s.parts);
        });
        CK(cudaGetLastError());
        dump("attn_out", il, s.m, E);
        hc_mix<R>(L.hcf, np, true);
        dump("ffn_in", il, s.xnf, E);
        k_router<R><<<RT_BLOCKS, RT_NW * 32, 0, st>>>(s, L.router, L.sh_gate_inp, il);
        CK(cudaGetLastError());
        if (D) { dump("router_logits", il, s.logit_r, NEXP); D->puti("topk", il, s.ids, TOPK, st); dump("topk_w", il, s.wts, NSLOT); }
        with_fmt_e<E>(L.gate, [&](auto g) {
            with_fmt_s<E>(L.sh_gate, [&](auto gs) {
                using F = decltype(g); using FS = decltype(gs);
                const F u = F::mk(L.up.p[0], L.up.p[1], L.up.p[2], L.up.p[3]);
                const FS us = FS::mk(L.sh_up.p[0], L.sh_up.p[1], L.sh_up.p[2], L.sh_up.p[3]);
                if (R == 1) k_ffn_gu1<F, FS, 1><<<dim3(FF / 32, NSLOT, 1), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
                else k_ffn_gu<F, FS, R><<<dim3(FF / 32, R * TOPK + 1), GU_NW * 32, 0, st>>>(g, u, gs, us, s.actE, s.ids, s.actD);
            });
        });
        CK(cudaGetLastError());
        with_fmt_e<FF>(L.down, [&](auto d) {
            with_fmt_s<FF>(L.sh_down, [&](auto ds) {
                using F = decltype(d); using FS = decltype(ds);
                constexpr int RPW = mv::rpw_for(F::CPR);
                np = E / (8 * RPW);
                k_ffn_dn<F, FS, 8, R><<<np, 256, 0, st>>>(d, ds, s.actD, s.ids, s.wts, s.lo + HC_LR, s.m, s.X, s.parts);
            });
        });
        CK(cudaGetLastError());
        dump("ffn_out", il, s.m, E);
        dump("l_out", il, s.X, HCD);
    }

    // R tokens s.tok[0..R) at positions *s.pos + r (their PLE rows in ple_host rows r) -> logits / pred of every row.
    // R = 1 is the plain step (pos += 1; feed: tok = pred); R > 1 is a verify pass: positions stay, the GDN states run
    // through all R rows without changing S (gdn_enqueue_spec; commit() replays the accepted prefix).
    template <int R>
    void enqueue_rows(int feed, bool head = true) {
        if (R > 1 && !batch) k_rows_pos<<<1, 32, 0, st>>>(s.pos, s.rpos, R);   // batch rows bring their own positions
        for (int r = 0; r < R; ++r) k_embed<<<N_B, NT_N, 0, st>>>(row(r), m.tok_embd);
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
        auto f = mv::FQ6K<E>::mk(m.head.p[0], m.head.p[1], m.head.p[2], m.head.p[3]);
        const int rows_per_block = HEAD_NW * mv::rpw_for(E / 32);
        k_head_r<mv::FQ6K<E>, R><<<(VOCAB + rows_per_block - 1) / rows_per_block, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits);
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
            switch (R) { case 2: enqueue_rows<2>(0); break; case 3: enqueue_rows<3>(0); break; default: enqueue_rows<4>(0); }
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
    int dh_n = 0; WQ dh{}; int* dh_map = nullptr;   // draft head: Q6_K rows of the dh_n top-ranked tokens
    void make_draft_head(const std::string& rank_file, int n) {
        auto r = read_file(rank_file);
        if ((long) r.size() != (long) VOCAB * 4 || n <= 0 || n > VOCAB) { fprintf(stderr, "draft head: bad rank file / size\n"); exit(1); }
        dh_map = dalloc<int>(n);
        CK(cudaMemcpy(dh_map, r.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        dh = m.head;
        const size_t sz[4] = {E / 2, E / 4, E / 16, E / 256 * 2};
        for (int p = 0; p < 4; ++p) dh.p[p] = dalloc<uint8_t>((size_t) n * sz[p]);
        dh.rows = n;
        k_gather_q6k<<<n, 128>>>(m.head, dh, dh_map, n);
        CK(cudaDeviceSynchronize());
        dh_n = n;
        printf("draft head: %d rows (%.1f MB)\n", n, n * 1680.0 / 1e6);
    }
    void mtp_enqueue(bool head) {
        std::swap(s, sm);
        k_mtp_in<<<1, 1024, 0, st>>>(s.tok, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, hin, mact);
        int np = 0;
        with_fmt_s<2 * E>(m.mtp_eh, [&](auto f) {
            using F = decltype(f);
            constexpr int RPW = mv::rpw_for(F::CPR);
            np = E / (4 * RPW);
            k_mtp_eh<F, 4><<<np, 128, 0, st>>>(f, mact, s.X, s.parts);
        });
        CK(cudaGetLastError());
        layer_rows<1>(MTP_LAYER, np);
        if (head && dh_n) {   // draft head: the dh_n most frequent tokens
            hc_mix<1>(m.mtp_hc, np, false);
            auto f = mv::FQ6K<E>::mk(dh.p[0], dh.p[1], dh.p[2], dh.p[3]);
            const int rpb = HEAD_NW * mv::rpw_for(E / 32);
            k_head_r<mv::FQ6K<E>, 1><<<(dh_n + rpb - 1) / rpb, HEAD_NW * 32, 0, st>>>(f, s.actE, s.logits, dh_n);
            k_argmax_map<<<1, 1024, 0, st>>>(s, dh_map, dh_n);
        } else if (head) {
            enqueue_head<1>(np, &m.mtp_hc);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 1, 1);
        } else k_advance<<<1, 1, 0, st>>>(s.pos, s.rpos);
        CK(cudaGetLastError());
        std::swap(s, sm);
    }
    void capture_mtp() {
        if (!mtp_on) return;
        for (int h = 0; h < 2; ++h) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            mtp_enqueue(h == 1);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(h ? &g_mdraft : &g_mcatch, g, 0));
            CK(cudaGraphDestroy(g));
        }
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
        pf::Ctx c{pos0, &m, gst, ast, s.pos, s.rpos, s.forced};
        if (D) pf::dbg().dump = [this, pos0](const char* n, int il, const float* d, int T_, int len) {
            std::vector<float> h((size_t) T_ * len);
            CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
            auto& e = D->f[Dumper::key(n, il)];
            if (e.second.empty()) { e.first = len; e.second.assign((size_t) D->T * len, 0.f); }
            memcpy(e.second.data() + (size_t) pos0 * len, h.data(), h.size() * 4);
        };
        pf::run(c, d_ptoks, T, pf::PleIO{ple_chunk_dev, s.pring}, st, nimg ? d_erow : nullptr, d_emb);
        pf::dbg().dump = nullptr;
        if (want_logits) {
            pf::k_last_parts<<<HCD / NT_N, NT_N, 0, st>>>(pf::buf().X + (size_t) (T - 1) * HCD, s.X, s.parts);
            enqueue_head<1>(N_B);
            k_argmax<<<AM_BLOCKS, 256, 0, st>>>(s, 0, 0);
        }
        if (mtp_on && mtp_prompt) {   // MTP rows of the chunk positions (entries from the trunk's final residual rows)
            pf::Buf& B = pf::buf();
            pf::k_mtp_in_rows<<<T, 1024, 0, st>>>(d_ptoks, m.tok_embd, m.mtp_enorm, m.mtp_hnorm, B.X, hprev, B.mtph);
            CK(cudaMemcpyAsync(hprev, B.X + (size_t) (T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, st));
            pfg::dense(m.mtp_eh, 2 * E, B.mtph, 2 * E, T * HC, B.X, E, st);
            pf::Ctx cm{pos0, &m, gst, ast, s.pos, s.rpos, nullptr};
            pf::layer(cm, B, MTP_LAYER, T, pf::PleIO{ple_chunk_dev, s.pring}, st);
        }
        pf::k_pos_add<<<1, 1, 0, st>>>(s.pos, s.rpos, T);
        if (mm && mm->rp) {   // the rope position of the next text token
            rdelta = mm->rdelta_after;
            *rpos_pin = pos0 + T + rdelta;
            CK(cudaMemcpyAsync(s.rpos, rpos_pin, 4, cudaMemcpyHostToDevice, st));
        }
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));   // ple_chunk / d_ptoks / rp_pin / the embedding rows are reused by the next chunk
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

    // ---- batched prompt prefill: the prompt slices of several sessions through one pass of the weight kernels.
    // The chunk's rows are the slices one after another (each session's slice contiguous), so every weight-bound GEMM
    // runs once for all of them, while GDN / attention / the PLE conv run per slice on that session's own state.
    // Caller: every session unloaded (in a slot), text-only slices, below the QSA selection threshold, rows <= PF_TMAX.
    struct PfIn {
        int sid = -1;
        const int* toks = nullptr;
        int n = 0;
        bool last = false;   // this slice completes the prompt: produce the first-token logits
        int pos0 = 0, t0 = 0;   // filled in: cache index of the slice's first row / its row in the chunk
    };
    // returns the number of first-token rows written (s.pred[0..k), s.logits[0..k * VOCAB))
    int prefill_multi(PfIn* in, int ns) {
        int T = 0;
        for (int g = 0; g < ns; ++g) {
            SessionState* ss = slot_of(in[g].sid);
            if (!ss) { fprintf(stderr, "prefill_multi: session %d is loaded\n", in[g].sid); exit(1); }
            in[g].pos0 = (int) ss->seq.size();
            in[g].t0 = T;
            if (in[g].n <= 0 || T + in[g].n > pf::PF_TMAX) { fprintf(stderr, "prefill_multi: chunk of %d rows\n", T + in[g].n); exit(1); }
            if (in[g].pos0 + in[g].n > max_ctx) { fprintf(stderr, "prefill_multi: beyond ctx\n"); exit(1); }
            if ((in[g].pos0 + in[g].n) / KPOOL > IDX_TOPB) { fprintf(stderr, "prefill_multi: QSA row in a combined chunk\n"); exit(1); }
            T += in[g].n;
        }
        for (int g = 0; g < ns; ++g) {
            SessionState* ss = slot_of(in[g].sid);
            const int p0 = in[g].pos0, n = in[g].n, pos = in[g].t0;
            ss->seq.insert(ss->seq.end(), in[g].toks, in[g].toks + n);
            ple.gather(ss->seq.data(), p0, n, ple_chunk + (size_t) pos * Ple::TOKB);
            for (int t = 0; t < n; ++t) { const int p = p0 + t + ss->rdelta; rp_pin[pos + t] = make_int4(p, p, p, 0); }
            CK(cudaMemcpyAsync(ss->rpt + p0, rp_pin + pos, (size_t) n * sizeof(int4), cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_ptoks + pos, in[g].toks, (size_t) n * 4, cudaMemcpyHostToDevice, st));
        }
        pf::Seg sg[RMAX];
        for (int g = 0; g < ns; ++g) {
            SessionState* ss = slot_of(in[g].sid);
            sg[g] = pf::Seg{in[g].t0, in[g].n, ss->gst, ss->ast, ss->dpos, ss->drpos, ss->pring, in[g].pos0};
        }
        pf::Ctx c0{0, &m, gst, ast, s.pos, s.rpos, s.forced};
        pf::run_seg(c0, sg, ns, d_ptoks, T, pf::PleIO{ple_chunk_dev, nullptr}, st);
        int nl = 0;
        for (int g = 0; g < ns; ++g) {   // first-token logits of the completing slices: their last rows into rows 0..nl
            if (!in[g].last) continue;
            const int r = nl++;
            pf::k_last_parts<<<HCD / NT_N, NT_N, 0, st>>>(pf::buf().X + (size_t) (in[g].t0 + in[g].n - 1) * HCD,
                                                          s.X + (size_t) r * S_X, s.parts + (size_t) r * S_PARTS);
        }
        for (int g = 0; g < ns; ++g) {   // each session's own position scalars advance by its slice
            SessionState* ss = slot_of(in[g].sid);
            pf::k_pos_add<<<1, 1, 0, st>>>(ss->dpos, ss->drpos, in[g].n);
        }
        CK(cudaGetLastError());
        if (nl) {
            // one hc mix + head pass over the completing rows (each row is exactly the one-row instance: k_head_r<1>)
            switch (nl) {
                case 1: enqueue_head<1>(N_B); break;
                case 2: enqueue_head<2>(N_B); break;
                case 3: enqueue_head<3>(N_B); break;
                default: enqueue_head<4>(N_B); break;
            }
            for (int r = 0; r < nl; ++r) k_argmax<<<AM_BLOCKS, 256, 0, st>>>(row(r), 0, 0);   // logits row r -> pred row r
        }
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));   // ple_chunk / d_ptoks / rp_pin are reused by the next chunk
        return nl;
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

static void apply_flags(const Args& a) { attn_version() = (int) a.num("att", attn_version()); }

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
    e.init(a.str("model", DEF_MODEL).c_str(), (int) a.num("max-ctx", std::max(4096, T + G + 16)), a.str("ple"));
    if (a.has("force")) load_forced(e, a.str("force"), T + G);
    Dumper dmp;
    if (a.has("dump")) { dmp.dir = a.str("dump"); dmp.T = T + G; }
    const bool eager = a.has("eager") || a.has("dump");
    if (!eager) e.capture(0);
    if (a.has("dump")) e.D = &dmp;
    e.reset();
    FILE* lf = a.has("logits") ? fopen(a.str("logits").c_str(), "wb") : nullptr;
    FILE* hf = a.has("headin") ? fopen(a.str("headin").c_str(), "wb") : nullptr;   // the head's q8_1 input per token
    std::vector<int8_t> hin(ACT_E);
    std::vector<float> lg(VOCAB);
    std::vector<int> preds;
    auto t0 = std::chrono::steady_clock::now();
    int next = 0;
    int t_begin = 0;
    if (a.has("prefill")) {   // the prompt through the chunk path, chunks of --prefill N tokens
        const int L0 = (int) a.num("prefill", 2048);
        for (int p = 0; p < T;) {
            const int L = std::min(T - p, L0);
            if (!e.prefill_handles(p, L)) { fprintf(stderr, "chunk %d at %d refused\n", L, p); return 1; }
            e.prefill(toks.data() + p, L, true);
            p += L;
        }
        CK(cudaMemcpy(&next, e.s.pred, 4, cudaMemcpyDeviceToHost));
        if (lf) { CK(cudaMemcpy(lg.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); fwrite(lg.data(), 4, VOCAB, lf); }
        for (int r = 0; r < T - 1; ++r) preds.push_back(-1);
        preds.push_back(next);
        t_begin = T;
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

static int cmd_gen(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
    std::string text = a.str("p", "Hello");
    if (!a.has("raw")) text = qwfe::chat_prompt(text, a.str("system"), a.has("think"));
    auto toks = qwfe::tokenize(text, true);
    const int N = (int) a.num("n", 128);
    Engine e;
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

// prefill timing: --pp N tokens (deterministic ids) through the chunk path, chunks of --chunk (default PF_TMAX);
// --reps R runs (the first one also warms the PLE pages and the GEMM attributes); prints the best.
static int cmd_pp(const Args& a) {
    apply_flags(a);
    const int N = (int) a.num("pp", 1024), C = (int) a.num("chunk", pf::PF_TMAX), R = (int) a.num("reps", 3);
    Engine e;
    e.init(a.str("model", DEF_MODEL).c_str(), N + 64, a.str("ple"));
    e.capture(0);
    std::vector<int> toks(N);
    for (int i = 0; i < N; ++i) toks[i] = 1000 + (int) ((i * 7919L) % 100000);
    double best = 1e9;
    for (int r = 0; r < R; ++r) {
        e.reset();
        CK(cudaDeviceSynchronize());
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
        best = std::min(best, dt);
    }
    printf("pp%d best: %.1f tok/s\n", N, N / best);
    return 0;
}

// verify rows: logits of every row byte-identical to the plain step at the same position, and after commit(n) the
// next plain step identical too. --tokens FILE (>= 48 tokens)
static int cmd_vtest(const Args& a) {
    apply_flags(a);
    auto toks = read_i32(a.str("tokens"));
    const int T = std::min<int>((int) toks.size(), 48);
    Engine e;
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
    e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), (int) a.num("max-ctx", (long) toks.size() + N + 64), a.str("ple"));
    e.capture(0);
    e.capture_verify();
    if (a.has("dh-rank")) e.make_draft_head(a.str("dh-rank"), (int) a.num("dh-n", 32768));
    e.capture_mtp();
    Spec sp(e);
    sp.calibrate();
    const std::string md = a.str("mode", "auto");
    const float temp = (float) atof(a.str("temp", "0").c_str());
    auto run = [&](int mode, std::vector<int>& out) {
        sp.mode = mode;
        sp.smp.temp = temp; sp.smp.top_k = (int) a.num("top-k", 0); sp.smp.top_p = (float) atof(a.str("top-p", "1").c_str());
        sp.smp.rng.seed((uint64_t) a.num("seed", 11));
        sp.rounds = sp.drafted = sp.accepted = sp.plain_steps = sp.emitted = 0;
        e.reset();
        for (int p = 0; p < (int) toks.size();) { const int L = std::min((int) toks.size() - p, pf::PF_TMAX); e.prefill(toks.data() + p, L, true); p += L; }
        int x;
        if (temp <= 0.f) CK(cudaMemcpy(&x, e.s.pred, 4, cudaMemcpyDeviceToHost));
        else { CK(cudaDeviceSynchronize()); sp.smp.dists(e.s.logits, 1, e.st, sp.hl, &sp.dd); x = sp.smp.draw(sp.dd); }
        out.assign(1, x);
        auto t0 = std::chrono::steady_clock::now();
        while ((int) out.size() < N) sp.round(x, out);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.resize(N);
        return (N - 1) / dt;
    };
    std::vector<int> ref, outv;
    if (a.has("check") || md == "plain") {
        const double tps = run(0, ref);
        printf("plain: %.2f tok/s\n", tps);
    }
    if (md != "plain") {
        const int mode = md == "auto" ? -1 : atoi(md.c_str());
        const double tps = run(mode, outv);
        printf("spec %s: %.2f tok/s; rounds %ld (plain %ld), drafted %ld, accepted %ld (%.1f %%), tokens/round %.2f; acc est %.2f %.2f %.2f\n",
               md.c_str(), tps, sp.rounds, sp.plain_steps, sp.drafted, sp.accepted, 100.0 * sp.accepted / std::max(1L, sp.drafted),
               (double) sp.emitted / std::max(1L, sp.rounds), sp.acc[1], sp.acc[2], sp.acc[3]);
        if (a.has("check")) {
            int same = 0;
            while (same < N && ref[same] == outv[same]) ++same;
            printf("check: %s (%d / %d identical)%s\n", same == N ? "IDENTICAL" : "DIFFERENT", same, N, temp > 0.f ? " (sampled: equal only in distribution)" : "");
        }
    }
    if (temp > 0.f) printf("sampler: %ld rows through the device pre-filter, %ld full-row fallbacks, %ld mismatches (checked: %s)\n",
                           sp.smp.dev_rows, sp.smp.dev_fallback, sp.smp.dev_mismatch, sp.smp.dev_check ? "yes" : "no");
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

// batched-step check: R sessions with their own prompts and positions, stepped together. Every row of a batched step
// must be byte-identical to the same session's own plain step (logits and greedy prediction).
static int cmd_btest(const Args& a) {
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    const int N = (int) a.num("n", 24), R = (int) a.num("rows", 2);
    if (R < 2 || R > RMAX) { fprintf(stderr, "--rows: 2 .. %d\n", RMAX); return 1; }
    Engine e;
    e.init(model.c_str(), 512, a.str("ple"));
    e.init_agents(R);
    e.capture_agents();
    std::vector<int> toks;
    if (a.has("tokens")) toks = read_i32(a.str("tokens"));
    else { toks.resize(512); for (int i = 0; i < 512; ++i) toks[i] = 1000 + (i * 7919) % 100000; }
    if ((int) toks.size() < 13 * R + 40) { fprintf(stderr, "btest: token file too short\n"); return 1; }
    std::vector<std::vector<int>> pr(R);
    for (int r = 0; r < R; ++r) {   // different prompts and different lengths, so positions and KV content differ
        const int L = 20 + 7 * r;
        pr[r].assign(toks.begin() + 13 * r, toks.begin() + 13 * r + L);
    }
    for (int i = 0; i < R; ++i) e.reset_session(i);
    // serial reference: each session on its own, plain steps
    std::vector<float> ref((size_t) R * (N + 1) * VOCAB);
    std::vector<int> rp((size_t) R * (N + 1));
    for (int r = 0; r < R; ++r) {
        e.select(r);
        e.prefill(pr[r].data(), (int) pr[r].size(), true);
        CK(cudaMemcpy(&rp[(size_t) r * (N + 1)], e.s.pred, 4, cudaMemcpyDeviceToHost));
        int x = rp[(size_t) r * (N + 1)];
        for (int t = 0; t < N; ++t) {
            e.step_tok(x);
            CK(cudaMemcpyAsync(ref.data() + ((size_t) r * (N + 1) + t + 1) * VOCAB, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(&rp[(size_t) r * (N + 1) + t + 1], e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            x = rp[(size_t) r * (N + 1) + t + 1];
        }
    }
    // batched pass: same prompts, rows of different sessions in one step each round
    for (int i = 0; i < R; ++i) e.reset_session(i);
    SessionState* ss[RMAX] = {};
    int x[RMAX] = {}, pos[RMAX] = {};
    for (int r = 0; r < R; ++r) {
        e.select(r);
        e.prefill(pr[r].data(), (int) pr[r].size(), true);
        CK(cudaMemcpy(&x[r], e.s.pred, 4, cudaMemcpyDeviceToHost));
    }
    e.unload();
    for (int r = 0; r < R; ++r) { ss[r] = e.slot_of(r); pos[r] = (int) ss[r]->seq.size(); }
    int bad = 0;
    std::vector<float> row(VOCAB);
    for (int t = 0; t < N; ++t) {
        e.batch_step(ss, x, pos, R);
        int pred[RMAX] = {};
        CK(cudaMemcpyAsync(pred, e.s.pred, (size_t) R * 4, cudaMemcpyDeviceToHost, e.st));
        for (int r = 0; r < R; ++r) {
            CK(cudaMemcpyAsync(row.data(), e.s.logits + (size_t) r * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            const float* rr = ref.data() + ((size_t) r * (N + 1) + t + 1) * VOCAB;
            if (memcmp(row.data(), rr, VOCAB * 4)) {
                double md = 0; int n = 0;
                for (int i = 0; i < VOCAB; ++i) { const double d = fabs((double) row[i] - rr[i]); if (d > md) md = d; if (row[i] != rr[i]) ++n; }
                printf("  row %d token %d: logits differ (max %.3g, %d values)\n", r, t + 1, md, n);
                ++bad;
            }
            if (pred[r] != rp[(size_t) r * (N + 1) + t + 1]) { printf("  row %d token %d: pred %d != %d\n", r, t + 1, pred[r], rp[(size_t) r * (N + 1) + t + 1]); ++bad; }
            x[r] = pred[r];
            pos[r] = pos[r] + 1;
        }
    }
    printf("btest R=%d, %d tokens x %d rows: %s (%d mismatches)\n", R, N, R, bad ? "DIFFERENT" : "IDENTICAL", bad);
    if (a.has("time")) {   // ms per step of the batched step vs a plain step of one session, at the same depth
        const int NS = (int) a.num("time", 60), D = (int) a.num("depth", 200);
        for (int i = 0; i < R; ++i) e.reset_session(i);
        for (int r = 0; r < R; ++r) {   // prompts (plus filler tokens) to depth D, so both paths run the same context
            e.select(r);
            std::vector<int> pr2 = pr[r];
            while ((int) pr2.size() < D) pr2.push_back(toks[(13 * r + (int) pr2.size()) % toks.size()]);
            e.prefill(pr2.data(), (int) pr2.size(), true);
            CK(cudaMemcpy(&x[r], e.s.pred, 4, cudaMemcpyDeviceToHost));
            pos[r] = (int) e.seq.size();
        }
        e.unload();
        for (int r = 0; r < R; ++r) ss[r] = e.slot_of(r);
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        const bool prof = a.has("prof");
        if (a.has("verify-time")) {   // verify R rows + commit(1): the same weight pass with one shared GDN state
            e.select(0);
            e.capture_verify();
            std::vector<int> vt(R, 0);
            CK(cudaEventRecord(ev0, e.st));
            for (int t = 0; t < NS; ++t) { e.verify(vt.data(), R); e.commit(1, R); CK(cudaStreamSynchronize(e.st)); }
            CK(cudaEventRecord(ev1, e.st)); CK(cudaStreamSynchronize(e.st));
            float mv = 0; CK(cudaEventElapsedTime(&mv, ev0, ev1));
            printf("btest verify R=%d: %.2f ms/pass (depth %d)\n", R, mv / NS, D);
            pos[0] = (int) e.seq.size();
            e.unload();
        }
        auto run_batch = [&] {
            if (prof) CK(cudaProfilerStart());
            CK(cudaEventRecord(ev0, e.st));
            for (int t = 0; t < NS; ++t) {
                e.batch_step(ss, x, pos, R);
                int pred[RMAX] = {};
                CK(cudaMemcpyAsync(pred, e.s.pred, (size_t) R * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                for (int r = 0; r < R; ++r) { x[r] = pred[r]; pos[r] += 1; }
            }
            CK(cudaEventRecord(ev1, e.st)); CK(cudaStreamSynchronize(e.st));
            float ms = 0; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (prof) CK(cudaProfilerStop());
            return ms / NS;
        };
        const double mb = run_batch();
        e.select(0);
        int x0;
        CK(cudaMemcpy(&x0, e.s.pred, 4, cudaMemcpyDeviceToHost));
        const bool prof1 = a.has("prof-plain");
        if (prof1) CK(cudaProfilerStart());
        CK(cudaEventRecord(ev0, e.st));
        for (int t = 0; t < NS; ++t) {
            e.step_tok(x0);
            CK(cudaMemcpyAsync(&x0, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
        CK(cudaEventRecord(ev1, e.st)); CK(cudaStreamSynchronize(e.st));
        if (prof1) CK(cudaProfilerStop());
        float ms1 = 0; CK(cudaEventElapsedTime(&ms1, ev0, ev1));
        printf("btest time R=%d: batch %.2f ms/step, plain %.2f ms/step, extra %.2f ms, depth %d\n", R, mb, ms1 / NS, mb - ms1 / NS, D);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }
    return bad != 0;
}

#include "q4_serve.cuh"

}  // namespace qw

int main(int argc, char** argv) {
    using namespace qw;
    if (argc < 2) { fprintf(stderr, "usage: q4 run|gen|bench|vtest|btest|spec|serve|vision|vgen|deqcheck|bytes [options]\n"); return 1; }
    const std::string cmd = argv[1];
    Args a(argc, argv, 2);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "gen") return cmd_gen(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "deqcheck") return cmd_deqcheck(a);
    if (cmd == "vtest") return cmd_vtest(a);
    if (cmd == "btest") return cmd_btest(a);
    if (cmd == "spec") return cmd_spec(a);
    if (cmd == "bytes") return cmd_bytes(a);
    if (cmd == "serve") return cmd_serve(a);
    if (cmd == "vision" || cmd == "vgen") {
        std::vector<std::string> imgs;
        for (int i = 2; i + 1 < argc; ++i) if (!strcmp(argv[i], "--image")) imgs.push_back(argv[i + 1]);
        if (imgs.empty() || !a.has("mmproj")) { fprintf(stderr, "%s: --mmproj F and --image P required\n", cmd.c_str()); return 1; }
        return cmd == "vision" ? cmd_vision(a, imgs) : cmd_vgen(a, imgs);
    }
    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
