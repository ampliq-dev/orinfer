// g4_serve.cuh — real prompts for GigaChat4: a session over the decode engine (prompt fed token by token through
// the decode graph; a chunked prefill comes later), `g4 gen` and `g4 serve` (the JSON-lines protocol of
// engine/serve.cuh, subset: generate / tokenize / detokenize / status / reset / cancel / quit).
#pragma once
#include "../core/serve_json.h"
#include "../gpu_sample.cuh"
#include "g4_front.h"

#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace g4 {

// K of the screened head (head_screen.cuh) for a request: the host sampler reads only the top_k (or 1024) largest
// logits, greedy only the largest; 0 = the full head is needed (bias / penalties change the ranking)
inline int head_k_for(const g4fe::SamplerCfg& sc) {
    if (!sc.bias.empty() || sc.presence != 0.f || sc.frequency != 0.f) return 0;
    if (sc.temp <= 0.f) return 1;
    return sc.top_k > 0 && sc.top_k < 1024 ? sc.top_k : 1024;
}
inline bool g_head_screen = true;   // --head-screen 0: always the full head

// Prompt checkpoint: the recurrent state (GDN S + conv ring of every GDN layer, 53.5 MB) at position pos, the tokens
// [0, pos) and, for checkpoints taken at the end of a prompt, the logits at pos. The MLA caches are positional
// (row p = position p, never written by another position), so a checkpoint is valid while the live token sequence
// still starts with its tokens (rows [0, pos) intact); restoring it only rewinds the position.
struct Ckpt {
    bool used = false, end = false;
    int pos = 0;
    std::vector<int> toks;
    uint8_t* gdn = nullptr;      // [n GDN layers][GDN_CKPT_BYTES] device
    std::vector<float> logits;   // end checkpoints only
    uint64_t stamp = 0;
};

// state = the positions fed so far. A prompt starts from the live state (exact extension) or from the longest valid
// checkpoint that is a prefix of it; the rest is processed by the chunk path (g4_prefill.cuh) where it applies and
// token by token through the decode graph elsewhere (--pf token|chunk|shallow, see g_pf_mode).
struct Session {
    Engine& e;
    std::vector<int> fed;
    std::vector<float> logits;
    bool logits_ok = false;      // `logits` belong to the last position of `fed`
    // canonical prefix: positions [0, canon) hold exactly the state a cold run of fed[0, canon) would build. Chunk-path
    // rows and token-path rows of the same tokens differ slightly (f16 GEMM vs q8_1 matvec inputs), so a generated
    // token fed through the decode graph at a position the chunk path accepts ends the canonical prefix. Reuse (live
    // state, checkpoints) starts only from canonical positions, so greedy output never depends on request history.
    int canon = 0;
    // chunk-start alignment: every chunk starts at a multiple of pf_align (restores and live reuse included). 1 since
    // g4-prefill f2d8f16 (43e350c): the chunk path is byte-independent of chunk starts. b37ca51 needed 4 (its 4-token
    // GatedNorm blocks contracted FMAs differently per slot). G4_PF_ALIGN=N restores an alignment for tests.
    int pf_align = 1;
    int pf_mode = 0;
    int* d_toks = nullptr;       // chunk token ids (device)
    std::vector<Ckpt> ends, mids;   // end-of-prompt checkpoints (LRU) and checkpoints every ckpt_every positions
    int ckpt_every = 0;
    uint64_t clock = 0;
    std::vector<int> gdn_layers;
    // report of the last prefill
    int last_reuse = 0, last_chunk_pos = 0, last_token_pos = 0;
    const char* last_src = "cold";
    explicit Session(Engine& en, int nends = 0, int nmids = 0, int every = 0) : e(en), logits(VOCAB) {
        pf_mode = g_pf_mode;
#ifdef G4_HAVE_PREFILL
        if (g_pf_shallow) pf4::allow_deep() = false;   // chunks only while the prompt ends within 2,048 positions
        if (pf_mode) pf4::buf_for(e.max_ctx);           // chunk scratch now, not on the first request
#else
        pf_mode = 0;
#endif
        for (int il = 0; il < NL; ++il) if (!e.m.L[il].mla) gdn_layers.push_back(il);
        CK(cudaMalloc(&d_toks, 2048 * sizeof(int)));
        ends.resize(nends); mids.resize(every > 0 ? nmids : 0);
        if (const char* a = getenv("G4_PF_ALIGN")) pf_align = std::max(1, atoi(a));
        ckpt_every = every > 0 && nmids > 0 ? (every + pf_align - 1) / pf_align * pf_align : 0;
        for (auto* pool : {&ends, &mids})
            for (auto& c : *pool) CK(cudaMalloc(&c.gdn, ckpt_bytes()));
        if (nends + (int) mids.size())
            fprintf(stderr, "session: %d end-of-prompt + %d interval checkpoints (every %d positions), %.1f MB each\n", nends, (int) mids.size(),
                    ckpt_every, ckpt_bytes() / 1e6);
    }
    size_t ckpt_bytes() const { return gdn_layers.size() * (GDN_S_BYTES + GDN_CONV_BYTES); }
    void reset() { e.reset(); fed.clear(); logits_ok = false; canon = 0; }
    // speculative decoding (g4_spec.cuh): called after positions [a, a + T) were fed, chunk = by the chunk path (rows
    // in the chunk buffer) or one token by the decode graph (final residual and out_norm partials in e.s)
    std::function<void(int a, int T, bool chunk)> on_fed;
    // would a cold run process position p token by token (decode arithmetic)?
    bool token_canonical(int p) const {
#ifdef G4_HAVE_PREFILL
        return pf_mode == 0 || !g4_prefill_handles(e, p, 1);
#else
        (void) p; return true;
#endif
    }
    int ctx() const { return e.max_ctx; }
    // feed one token at position fed.size(); head = compute logits (copied to host)
    void feed(int tok, bool head, bool copy = true) {   // copy = false: logits stay on the device (GPU sampler)
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.launch(head);
        if (on_fed) on_fed((int) fed.size(), 1, false);
        if (canon == (int) fed.size() && token_canonical(canon)) ++canon;
        fed.push_back(tok);
        logits_ok = head && copy;
        if (head && copy) {
            CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
    }
    // greedy decoding on the device: argmax and feed inside the graph, one step in flight ahead of the host (the
    // host's own argmax picks the same token: lowest id among equal maxima). `first` is the token the caller sampled
    // from `logits`; it is fed here. on_tok(t) gets each further token; returning false ends generation (t is then
    // already fed: the step that consumes it was launched before t was read). At most `maxn` tokens reach on_tok; the
    // last of those is not fed, as with feed(). Returns the number of tokens passed to on_tok.
    template <class F> int greedy_device(int first, int maxn, F&& on_tok) {
        if (maxn <= 0 || (int) fed.size() >= ctx()) return 0;
        if (!evs[0]) for (auto& v : evs) CK(cudaEventCreateWithFlags(&v, cudaEventDisableTiming));
        int q = (int) fed.size();   // position of the step in flight; it writes ring[q]
        CK(cudaMemcpyAsync(e.s.tok, &first, 4, cudaMemcpyHostToDevice, e.st));
        e.launch_fd(); push_fed(first);
        CK(cudaEventRecord(evs[0], e.st));
        int n = 0, k = 0;
        for (;;) {
            const bool more = n + 1 < maxn && (int) fed.size() < ctx();
            if (more) { e.launch_fd(); CK(cudaEventRecord(evs[(k + 1) & 1], e.st)); }
            CK(cudaEventSynchronize(evs[k & 1]));
            const int t = ((volatile int*) e.ring_h)[q];
            if (more) push_fed(t);   // the step just launched consumed t
            ++n;
            const bool cont = on_tok(t);
            if (!cont || !more) break;
            ++q; ++k;
        }
        CK(cudaStreamSynchronize(e.st));
        logits_ok = false;
        return n;
    }
    cudaEvent_t evs[2] = {};
    void push_fed(int t) { if (canon == (int) fed.size() && token_canonical(canon)) ++canon; fed.push_back(t); }
    // ---- checkpoints
    static bool prefix_eq(const std::vector<int>& a, const std::vector<int>& b, int n) {
        return (int) a.size() >= n && (int) b.size() >= n && std::equal(a.begin(), a.begin() + n, b.begin());
    }
    bool ck_valid(const Ckpt& c) const { return c.used && prefix_eq(fed, c.toks, c.pos); }
    void save(Ckpt& c, bool with_logits) {
        if (canon != (int) fed.size()) return;   // only canonical states are kept
        c.used = true; c.end = with_logits; c.pos = (int) fed.size(); c.toks = fed; c.stamp = ++clock;
        for (size_t j = 0; j < gdn_layers.size(); ++j) {
            const GdnState& g = e.gst[gdn_layers[j]];
            uint8_t* dst = c.gdn + j * (GDN_S_BYTES + GDN_CONV_BYTES);
            CK(cudaMemcpyAsync(dst, g.S, GDN_S_BYTES, cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(dst + GDN_S_BYTES, g.conv, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, e.st));
        }
        if (with_logits) c.logits = logits; else c.logits.clear();
        CK(cudaStreamSynchronize(e.st));
    }
    Ckpt* pick(std::vector<Ckpt>& pool) {
        if (pool.empty()) return nullptr;
        for (auto& c : pool) if (c.used && c.pos == (int) fed.size() && prefix_eq(fed, c.toks, c.pos)) return &c;   // refresh
        for (auto& c : pool) if (!c.used || !ck_valid(c)) return &c;                                               // free / stale
        Ckpt* t = &pool[0];
        for (auto& c : pool) if (c.stamp < t->stamp) t = &c;                                                      // LRU
        return t;
    }
    void restore(Ckpt& c) {
        for (size_t j = 0; j < gdn_layers.size(); ++j) {
            GdnState& g = e.gst[gdn_layers[j]];
            const uint8_t* src = c.gdn + j * (GDN_S_BYTES + GDN_CONV_BYTES);
            CK(cudaMemcpyAsync(g.S, src, GDN_S_BYTES, cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(g.conv, src + GDN_S_BYTES, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, e.st));
        }
        CK(cudaMemcpyAsync(e.s.pos, &c.pos, 4, cudaMemcpyHostToDevice, e.st));
        fed.resize(c.pos);
        canon = c.pos;
        logits_ok = c.end && !c.logits.empty();
        if (logits_ok) logits = c.logits;
        c.stamp = ++clock;
        CK(cudaStreamSynchronize(e.st));
    }
    void drop_ckpts() { for (auto* pool : {&ends, &mids}) for (auto& c : *pool) { c.used = false; c.toks.clear(); } }
    std::string ckpt_json() const {
        std::string s = "[";
        bool first = true;
        for (auto* pool : {&ends, &mids})
            for (auto& c : *pool) {
                if (!c.used) continue;
                if (!first) s += ',';
                first = false;
                s += sj::Obj().str("kind", pool == &ends ? "prompt" : "interval").integer("pos", c.pos).boolean("valid", ck_valid(c)).done();
            }
        return s + "]";
    }
    // ---- prompt processing
    // positions [fed.size(), end) by the chunk path (end - fed.size() <= 2048), logits of the last one if asked
    void chunk(const std::vector<int>& ids, size_t end, bool want_logits) {
#ifdef G4_HAVE_PREFILL
        const size_t a = fed.size();
        const int T = (int) (end - a);
        CK(cudaMemcpyAsync(d_toks, ids.data() + a, (size_t) T * 4, cudaMemcpyHostToDevice, e.st));
        g4_prefill(e, d_toks, T, want_logits, e.st);
        if (on_fed) on_fed((int) a, T, true);
        if (canon == (int) a) canon = (int) end;
        fed.insert(fed.end(), ids.begin() + a, ids.begin() + end);
        logits_ok = want_logits;
        if (want_logits) CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
#else
        (void) ids; (void) end; (void) want_logits;
        fprintf(stderr, "chunk path not compiled in\n"); exit(1);
#endif
    }
    // make the state hold exactly `ids` and the logits of its last position; returns the number of reused positions.
    // cancelled() is polled between chunks (and every 32 positions on the token path); on cancel the state holds a
    // prefix of ids and logits_ok is false. keep_ckpt: save an end-of-prompt checkpoint (and interval checkpoints).
    int prefill(const std::vector<int>& ids, bool allow_reuse, bool keep_ckpt = true, const std::function<bool()>& cancelled = nullptr) {
        const size_t n = ids.size();
        int reuse = 0;
        Ckpt* from = nullptr;
        last_src = "cold";
        if (allow_reuse) {
            const int L = (int) fed.size();
            if (L > 0 && canon == L && L <= (int) n && prefix_eq(fed, ids, L) && (L < (int) n ? L % pf_align == 0 : logits_ok)) { reuse = L; last_src = "live"; }
            for (auto* pool : {&ends, &mids})
                for (auto& c : *pool)
                    if (c.pos > reuse && c.pos <= (int) n && ck_valid(c) && prefix_eq(c.toks, ids, c.pos) && (c.pos < (int) n || c.end)) {
                        reuse = c.pos; from = &c; last_src = "prompt_ckpt";
                    }
        }
        if (from) restore(*from);
        else if (reuse == 0) reset();   // checkpoints stay: they are valid again once fed re-matches their tokens
        last_reuse = reuse; last_chunk_pos = last_token_pos = 0;
        while (fed.size() < n) {
            if (cancelled && cancelled()) { logits_ok = false; break; }
            const size_t i = fed.size();
            // everything the chunk path accepts goes through it (also short remainders after a restore): it is
            // byte-independent of where chunks start, so a prompt ends in the same state however it arrived
            size_t end = std::min(n, i + 2048);
#ifdef G4_HAVE_PREFILL
            if (!pf4::allow_deep() && i < (size_t) IDX_TOPK) end = std::min(end, (size_t) IDX_TOPK);
#endif
            if (ckpt_every) end = std::min(end, (i / ckpt_every + 1) * (size_t) ckpt_every);
            const size_t n_al = n - n % pf_align;   // the prompt's last aligned position: the final piece starts there
            if (end == n && n_al > i) end = n_al;
            bool use_chunk = false;
#ifdef G4_HAVE_PREFILL
            use_chunk = pf_mode > 0 && g4_prefill_handles(e, (int) i, (int) (end - i));
#endif
            if (use_chunk) {
                chunk(ids, end, end == n);
                last_chunk_pos += (int) (end - i);
            } else {   // token path up to the next interval boundary, 32 positions at a time (cancel granularity)
                end = std::min(n, i + 32);
                if (ckpt_every) end = std::min(end, (i / ckpt_every + 1) * (size_t) ckpt_every);
                for (size_t k = i; k < end; ++k) feed(ids[k], k + 1 == n);
                last_token_pos += (int) (end - i);
            }
            if (keep_ckpt && ckpt_every && end < n && end % ckpt_every == 0) { Ckpt* c = pick(mids); if (c) save(*c, false); }
            else if (keep_ckpt && end < n && end == n_al && (int) end > reuse) { Ckpt* c = pick(ends); if (c) save(*c, false); }   // prompt end, aligned
        }
        CK(cudaStreamSynchronize(e.st));
        if (keep_ckpt && fed.size() == n && (size_t) reuse < n && n % pf_align == 0) { Ckpt* c = pick(ends); if (c) save(*c, true); }
        return reuse;
    }
};

// ------------------------------------------------------------------------------------------ g4 gen
static int cmd_gen(const Args& a) {
    // generated text on stdout, everything else on stderr
    FILE* txt = fdopen(dup(1), "w");
    dup2(2, 1);
    const std::string model = a.str("model", DEF_MODEL);
    apply_rope_flag(a);
    if (!g4fe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    std::string text = a.str("p", a.str("prompt"));
    if (a.has("prompt-file")) { auto v = read_file(a.str("prompt-file")); text.assign(v.begin(), v.end()); }
    const std::string prompt = a.has("raw") ? text : g4fe::chat_prompt(text, a.str("system"), a.has("think"));
    const std::vector<int> ids = g4fe::tokenize(prompt, true);
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 8192));
    e.capture_all();
    Session ses(e);
    g4fe::SamplerCfg sc;
    sc.temp = (float) atof(a.str("temp", "0").c_str());
    sc.top_k = (int) a.num("top-k", 0);
    sc.top_p = (float) atof(a.str("top-p", "1").c_str());
    sc.min_p = (float) atof(a.str("min-p", "0").c_str());
    sc.seed = (uint64_t) a.num("seed", 1);
    g4fe::Sampler smp; smp.reset(sc, VOCAB);
    const int maxn = (int) a.num("n", 512);
    fprintf(stderr, "prompt: %zu tokens\n", ids.size());
    if ((int) ids.size() >= e.max_ctx) { fprintf(stderr, "prompt longer than ctx %d\n", e.max_ctx); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    ses.prefill(ids, false, false);
    auto t1 = std::chrono::steady_clock::now();
    g4fe::Utf8Stream u8;
    int ng = 0; std::string reason = "length";
    const bool fast = sc.temp <= 0.f && !g_host_sampler;
    if (fast && maxn > 0) {   // greedy on the device (Session::greedy_device)
        const int t0 = smp.sample(ses.logits);
        bool stop = t0 == 128001 || g4fe::is_eog(t0);
        if (!stop) {
            fputs(u8.push(g4fe::piece(t0)).c_str(), txt); fflush(txt);
            ng = 1;
            ses.greedy_device(t0, maxn - 1, [&](int t) {
                if (t == 128001 || g4fe::is_eog(t)) { stop = true; return false; }
                fputs(u8.push(g4fe::piece(t)).c_str(), txt); fflush(txt);
                ++ng;
                return true;
            });
        }
        reason = stop ? "stop" : ng < maxn ? "context" : "length";
    }
    for (; !fast && ng < maxn; ++ng) {
        const int t = smp.sample(ses.logits);
        smp.accept(t);
        if (t == 128001 || g4fe::is_eog(t)) { reason = "stop"; break; }
        fputs(u8.push(g4fe::piece(t)).c_str(), txt); fflush(txt);
        if ((int) ses.fed.size() >= e.max_ctx) { reason = "context"; ++ng; break; }
        ses.feed(t, true);
    }
    fputs(u8.flush().c_str(), txt); fputc('\n', txt); fflush(txt);
    auto t2 = std::chrono::steady_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    {   // peak memory of the process (VmHWM)
        FILE* f = fopen("/proc/self/status", "r"); char line[256];
        while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM", 5)) fprintf(stderr, "%s", line);
        if (f) fclose(f);
    }
    fprintf(stderr, "\n[%s] prompt %zu tokens in %.2f s (%.1f tok/s; %d by chunks, %d token by token), %d tokens in %.2f s (%.2f tok/s)\n",
            reason.c_str(), ids.size(), pf, ids.size() / pf, ses.last_chunk_pos, ses.last_token_pos, ng, dc, ng / std::max(dc, 1e-9));
    return 0;
}

// g4 tok [--file F | --text T] [--chat]: token ids (BOS added), no model weights loaded
static int cmd_tok(const Args& a) {
    if (!g4fe::init(a.str("model", DEF_MODEL).c_str())) return 1;
    std::string text = a.str("text");
    if (a.has("file")) { auto v = read_file(a.str("file")); text.assign(v.begin(), v.end()); }
    if (a.has("chat")) text = g4fe::chat_prompt(text, "", a.has("think"));
    auto ids = g4fe::tokenize(text, true);
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    if (a.has("out")) { FILE* o = fopen(a.str("out").c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), o); fclose(o); }
    return 0;
}

// ------------------------------------------------------------------------------------------ g4 serve
// speculative decoding (g4_spec.cuh, compiled in with both attention blocks): created by cmd_serve when the engine
// runs with --spec auto|off (the MTP block is then loaded); requests choose with "speculation": "auto" | "off"
struct SpecIface {
    virtual ~SpecIface() {}
    // y already sampled and handled; emit(t) handles further tokens (false = stop); stats: JSON for the done event
    virtual int generate(int y, int maxn, const g4fe::SamplerCfg& sc, g4fe::Sampler& smp, const std::function<bool(int)>& emit, std::string& stats) = 0;
};
inline SpecIface* (*g_make_spec)(Session&) = nullptr;
// draft head: --dh-rank FILE (token ids in rank order, int32) --dh-n N (default 65,536): the MTP head computes only the
// N most probable rows (4-bit file: those Q4_K rows; FP8 file: an FP8 copy of those BF16 rows); proposals only
inline std::string g_dh_rank;
inline int g_dh_n = 65536;
static std::string g_spec_mode = "none";   // --spec: none (MTP not loaded) | off | auto (the request default)

struct LineQueue {
    std::mutex m; std::condition_variable cv; std::deque<std::string> q; bool eof = false;
    void reader() {
        std::string line; char buf[65536];
        while (fgets(buf, sizeof buf, stdin)) {
            line += buf;
            if (!line.empty() && line.back() == '\n') { std::lock_guard<std::mutex> l(m); q.push_back(line); line.clear(); cv.notify_all(); }
        }
        std::lock_guard<std::mutex> l(m); if (!line.empty()) q.push_back(line); eof = true; cv.notify_all();
    }
    bool pop(std::string& out, bool wait) {
        std::unique_lock<std::mutex> l(m);
        if (wait) cv.wait(l, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = q.front(); q.pop_front(); return true;
    }
};

struct Server {
    Engine& e; Session ses; FILE* out; LineQueue lq;
    gsamp::GSampler gs;   // GPU candidate step of the plain sampler
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;   // requests that arrived during a generation
    bool cancel_cur = false;
    SpecIface* sp = nullptr;
    Server(Engine& en, FILE* o) : e(en), ses(en, g_ckpts, g_ckpts, g_ckpt_every), out(o) {
        if (g_spec_mode != "none" && g_make_spec) sp = g_make_spec(ses);
    }
    void emit(const std::string& s) { fputs(s.c_str(), out); fputc('\n', out); fflush(out); }
    void error(const std::string& idk, const std::string& id, const char* code, const std::string& msg) {
        emit(sj::Obj().str("ev", "error").str(idk.c_str(), id).str("code", code).str("msg", msg).done());
    }
    bool input_ids(const sj::Value& in, std::vector<int>& ids, std::string& err) {
        // segments: ids / text; one BOS at the start of the whole input (text tokenized with add_special only for
        // the first segment when it is text, as llama-server tokenizes a rendered prompt)
        if (in.type == sj::Value::STR) { ids = g4fe::tokenize(in.s, true); return true; }
        if (in.type != sj::Value::ARR) { err = "input must be an array of segments"; return false; }
        bool first = true;
        for (const auto& seg : in.a) {
            if (seg.has("ids")) {
                for (const auto& v : seg.get("ids").a) {
                    const int t = (int) v.n;
                    if (t < 0 || t >= VOCAB) { err = "token id out of range"; return false; }
                    ids.push_back(t);
                }
            } else if (seg.has("text")) {
                auto t = g4fe::tokenize(seg.str("text"), first);
                ids.insert(ids.end(), t.begin(), t.end());
            } else if (seg.has("image")) { err = "this model takes no images"; return false; }
            else { err = "unknown segment"; return false; }
            first = false;
        }
        return true;
    }
    void status(const std::string& rid) {
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        emit(sj::Obj().str("ev", "status").str("rid", rid).boolean("busy", !cur_id.empty()).str("current", cur_id).integer("gen_tokens", cur_gen)
                 .integer("pos", (long long) ses.fed.size()).integer("ctx", ses.ctx()).integer("queued", (long long) pending.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0).boolean("vision", false)
                 .raw("image_cache", "null").raw("speculation", "{\"default\":\"off\"}").raw("checkpoints", ses.ckpt_json()).done());
    }
    // ops answered at once even during a generation; returns true if handled
    bool immediate(const sj::Value& r) {
        const std::string op = r.str("op");
        if (op == "tokenize") {
            std::vector<int> ids; std::string err;
            const sj::Value& in = r.has("input") ? r.get("input") : r.get("text");
            if (!input_ids(in, ids, err)) { error("rid", r.str("rid"), "bad_request", err); return true; }
            emit(sj::Obj().str("ev", "tokens").str("rid", r.str("rid")).raw("ids", sj::int_array(ids)).integer("image_tokens", 0).done());
            return true;
        }
        if (op == "detokenize") {
            std::string s;
            for (const auto& v : r.get("ids").a) s += g4fe::piece((int) v.n);
            emit(sj::Obj().str("ev", "text").str("rid", r.str("rid")).str("text", s).done());
            return true;
        }
        if (op == "status") { status(r.str("rid")); return true; }
        if (op == "cancel") {
            const std::string id = r.str("id");
            if (!cur_id.empty() && (id.empty() || id == cur_id)) { cancel_cur = true; return true; }
            for (auto it = pending.begin(); it != pending.end(); ++it)
                if (it->str("op") == "generate" && it->str("id") == id) { pending.erase(it); break; }
            return true;
        }
        return false;
    }
    // between tokens: answer immediate ops, queue the rest
    void poll() {
        std::string line;
        while (lq.pop(line, false)) {
            sj::Value r; std::string err;
            if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
            if (!immediate(r)) pending.push_back(r);
        }
    }
    void generate(const sj::Value& r) {
        const std::string id = r.str("id");
        std::vector<int> ids; std::string err;
        if (!input_ids(r.get("input"), ids, err)) { error("id", id, "bad_request", err); return; }
        if (ids.empty()) { error("id", id, "bad_request", "empty input"); return; }
        if ((int) ids.size() >= ses.ctx()) { error("id", id, "context_overflow", "prompt of " + std::to_string(ids.size()) + " tokens exceeds ctx"); return; }
        g4fe::SamplerCfg sc;
        sc.temp = (float) r.num("temperature", 0); sc.top_k = (int) r.num("top_k", 0);
        if (sc.top_k >= VOCAB) sc.top_k = 0;
        sc.top_p = (float) r.num("top_p", 1); sc.min_p = (float) r.num("min_p", 0);
        sc.presence = (float) r.num("presence_penalty", 0); sc.frequency = (float) r.num("frequency_penalty", 0);
        sc.seed = r.has("seed") ? (uint64_t) r.num("seed", 1) : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        for (const auto& b : r.get("logit_bias").a) if (b.type == sj::Value::ARR && b.a.size() == 2) sc.bias.push_back({(int) b.a[0].n, (float) b.a[1].n});
        std::vector<int> stop;
        for (const auto& v : r.get("stop_ids").a) stop.push_back((int) v.n);
        const bool ignore_eos = r.boolean("ignore_eos", false);
        const int maxn = (int) r.num("max_tokens", 512);
        g4fe::Sampler smp; smp.reset(sc, VOCAB);
        cur_id = id; cur_gen = 0; cancel_cur = false;
        ses.e.set_head_mode(0);   // prompt logits (and the checkpoints that store them) from the full head
        auto t0 = std::chrono::steady_clock::now();
        const int reused = ses.prefill(ids, r.boolean("cache", true), r.boolean("checkpoint", true), [&] { poll(); return cancel_cur; });
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        const char* src = ses.last_src;
        const long long prefilled = (long long) ses.fed.size() - reused;
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused).str("source", src)
                 .boolean("swa_restored", false).num("prefill_s", pf_s).raw("vision", "null").done());
        g4fe::Utf8Stream u8;
        std::string reason = "length";
        int fed_dec = 0;
        const int head_k = g_head_screen ? head_k_for(sc) : 0;
        if (head_k > 0) { ses.e.set_head_mode(1); ses.e.set_head_k(head_k); }
        auto handle = [&](int t) -> bool {   // count and emit t; false: t ends the turn
            smp.accept(t);
            ++cur_gen;
            const bool is_stop = std::find(stop.begin(), stop.end(), t) != stop.end() || (!ignore_eos && g4fe::is_eog(t));
            if (is_stop) {
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                reason = "stop";
                return false;
            }
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.push(g4fe::piece(t))).boolean("sp", g4fe::is_control(t)).done());
            return true;
        };
        // greedy without penalties / bias: argmax and feed on the device (Session::greedy_device), same tokens
        const std::string spec_req = r.str("speculation", g_spec_mode == "auto" ? "auto" : "off");
        const bool spec_fixed = spec_req.size() == 2 && spec_req[0] == 'k' && spec_req[1] >= '1' && spec_req[1] <= '4';
        if (spec_fixed) sc.spec_k = spec_req[1] - '0';   // fixed drafts per round (tests)
        const bool use_spec = sp && (spec_req == "auto" || spec_fixed);
        std::string spec_json = "{\"mode\":\"off\"}";
        const bool fast = !use_spec && sc.temp <= 0.f && sc.presence == 0.f && sc.frequency == 0.f && sc.bias.empty() && !g_host_sampler;
        if (use_spec) {
            poll();
            const int t0 = cancel_cur ? -1 : smp.sample(ses.logits);
            if (cancel_cur) reason = "cancel";
            else if (handle(t0) && maxn > 1) {
                if ((int) ses.fed.size() >= ses.ctx()) reason = "context";
                else {
                    bool ended = false;
                    std::string st;
                    fed_dec = sp->generate(t0, maxn - 1, sc, smp, [&](int t) {
                        poll();
                        if (cancel_cur) { reason = "cancel"; ended = true; return false; }
                        if (!handle(t)) { ended = true; return false; }
                        return true;
                    }, st);
                    spec_json = st;
                    if (!ended && cur_gen < maxn) reason = "context";
                }
            }
        }
        if (fast) {
            poll();
            const int t0 = cancel_cur ? -1 : smp.sample(ses.logits);
            if (cancel_cur) reason = "cancel";
            else if (handle(t0) && maxn > 1) {
                if ((int) ses.fed.size() >= ses.ctx()) reason = "context";
                else {
                    bool ended = false;
                    fed_dec = ses.greedy_device(t0, maxn - 1, [&](int t) {
                        poll();
                        if (cancel_cur) { reason = "cancel"; ended = true; return false; }
                        if (!handle(t)) { ended = true; return false; }
                        return true;
                    });
                    if (!ended && cur_gen < maxn) reason = "context";
                }
            }
        }
        if (!gs.n) gs.init(VOCAB, 1);
        bool dev_logits = false;   // the step's logits are on the device only (GPU sampler); the first come from the prompt
        for (int g = 0; !fast && !use_spec && g < maxn; ++g) {
            poll();
            if (cancel_cur) { reason = "cancel"; break; }
            const int t = dev_logits ? gsamp::draw(smp, gs, e.s.logits, e.st) : smp.sample(ses.logits);
            smp.accept(t);
            ++cur_gen;
            const bool is_stop = std::find(stop.begin(), stop.end(), t) != stop.end() || (!ignore_eos && g4fe::is_eog(t));
            if (is_stop) {
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                reason = "stop";
                break;
            }
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.push(g4fe::piece(t))).boolean("sp", g4fe::is_control(t)).done());
            if (g + 1 == maxn) break;
            if ((int) ses.fed.size() >= ses.ctx()) { reason = "context"; break; }
            dev_logits = gsamp::usable(sc, VOCAB);
            ses.feed(t, true, !dev_logits);
            ++fed_dec;
        }
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", prefilled).integer("gen_tokens", cur_gen).num("prefill_s", pf_s)
                 .num("decode_s", dc_s).num("prefill_tps", prefilled / std::max(pf_s, 1e-9)).num("decode_tps", fed_dec / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) ses.fed.size()).integer("seed", (long long) sc.seed).raw("vision", "null")
                 .raw("spec", spec_json).done());
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit(sj::Obj().str("ev", "ready").str("model", "gigachat4").integer("ctx", ses.ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", "[2]").integer("pid", getpid()).integer("prefill_chunk", ses.pf_mode ? 2048 : 1).boolean("vision", false).boolean("add_bos", true)
                 .raw("speculation", sp ? (g_spec_mode == "auto" ? "{\"default\":\"auto\",\"drafter\":\"mtp\"}" : "{\"default\":\"off\",\"drafter\":\"mtp\"}") : "{\"default\":\"off\"}").done());
        for (;;) {
            sj::Value r;
            if (!pending.empty()) { r = pending.front(); pending.pop_front(); }
            else {
                std::string line;
                if (!lq.pop(line, true)) break;  // EOF
                std::string err;
                if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
            }
            if (immediate(r)) continue;
            const std::string op = r.str("op");
            if (op == "generate") generate(r);
            else if (op == "reset") { ses.reset(); ses.drop_ckpts(); }
            else if (op == "quit") { emit("{\"ev\":\"bye\"}"); break; }
            else error("rid", r.str("rid"), "bad_request", "unknown op " + op);
        }
    }
};

static int cmd_serve(const std::string& model, const Args& a) {
    // the protocol owns stdout: everything else goes to stderr
    const int proto = dup(1);
    dup2(2, 1);
    FILE* out = fdopen(proto, "w");
    auto t0 = std::chrono::steady_clock::now();
    apply_rope_flag(a);
    if (!g4fe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    g_spec_mode = a.str("spec", "none");
    g_dh_rank = a.str("dh-rank", ""); g_dh_n = (int) a.num("dh-n", 65536);
    gsamp::g_gpu_sampler = a.str("sampler", "gpu") != "host";   // --sampler host: copy the logits, sample on the host
    g_head_screen = a.num("head-screen", 1) != 0;
    if (g_spec_mode != "none" && g_spec_mode != "off" && g_spec_mode != "auto") { fprintf(stderr, "--spec: none | off | auto\n"); return 1; }
    if (g_spec_mode != "none") g_mtp = true;
    Engine e;
    e.init(model.c_str(), (int) a.num("ctx", 32768));
    e.capture_all();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Server srv(e, out);
    srv.ses.reset();
    srv.run(load_s);
    return 0;
}

}  // namespace g4
