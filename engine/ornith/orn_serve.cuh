// orn_serve.cuh — real prompts for Ornith-1.5: a session over the engine (prompt through the chunk path,
// orn_prefill.cuh, in chunks of up to 2,048 tokens; --token-prompt feeds it token by token through the decode graph
// instead), `orn gen` and `orn serve` (the JSON-lines protocol of
// engine/serve.cuh, subset: generate / tokenize / detokenize / status / reset / cancel / quit). Adapted from
// engine/gigachat4/g4_serve.cuh (branch g4-decode 941c8c2): Ornith has no BOS, ends a turn with <|im_end|>
// (248046, EOG) and uses the native tokenizer (engine/tok).
#pragma once
#include "../core/serve_json.h"
#include "../gpu_sample.cuh"
#include "orn_front.h"

#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace orn {
static std::string g_spec_mode = "none";   // --spec: none (MTP not loaded) | off | auto (the request default)
static bool g_head_screen = true;          // --head-screen 0: always the full head
// K of the screened head (orn_hs.cuh) for a request: the host sampler reads only the top_k (or 1024) largest logits,
// greedy only the largest; bias and penalties change which logits are largest: full head (0)
inline int head_k_for(const ornfe::SamplerCfg& sc) {
    if (!sc.bias.empty() || sc.presence != 0.f || sc.frequency != 0.f) return 0;
    if (sc.temp <= 0.f) return 1;
    return (sc.top_k > 0 && sc.top_k < VOCAB) ? sc.top_k : 1024;
}

// Prompt path (adapted from engine/gigachat4/g4_serve.cuh, branch g4-decode c6c5821). A prompt starts from the live
// state (exact extension) or from the longest valid prompt checkpoint that is a prefix of it; the rest goes through
// the chunk path (orn_prefill.cuh) in chunks of up to g_pf_chunk_flag (2,048) positions, which accepts every span
// inside max_ctx (--token-prompt: token by token through the decode graph instead).
//
// Prompt checkpoint: the recurrent state (GDN S + conv ring of the 30 GDN layers, 66.8 MB on the device) at position
// pos, the tokens [0, pos) and, for checkpoints taken at the end of a prompt, the logits at pos. The KV caches are
// positional (row p = position p, written only by position p), so a checkpoint is valid while the live token sequence
// still starts with its tokens; restoring it rewinds the position (pos and rpos).
//
// Canonical prefix: positions [0, canon) hold exactly the state a cold run of fed[0, canon) builds. Chunk-path rows and
// token-path rows of the same tokens differ slightly (f16 GEMM vs q8_1 matvec inputs), so a generated token fed through
// the decode graph ends the canonical prefix (the chunk path accepts every position). Reuse starts only from canonical
// positions, so greedy output never depends on request history. The chunk path is byte-independent of where chunks
// start (ornpf split, STATUS), so no chunk alignment is needed.
struct Ckpt {
    bool used = false, end = false;
    int pos = 0;
    std::vector<int> toks;
    uint8_t* gdn = nullptr;      // [n GDN layers][GDN_S_BYTES + GDN_CONV_BYTES] device
    std::vector<float> logits;   // end checkpoints only
    uint64_t stamp = 0;
};

struct Session {
    Engine& e;
    std::vector<int> fed;
    std::vector<float> logits;
    bool logits_ok = false;      // `logits` belong to the last position of `fed`
    int canon = 0;
    int* d_toks = nullptr;
    std::vector<Ckpt> ends, mids;   // end-of-prompt checkpoints (LRU) and checkpoints every ckpt_every positions
    int ckpt_every = 0;
    uint64_t clock = 0;
    std::vector<int> gdn_layers;
    int last_reuse = 0, last_chunk_pos = 0, last_token_pos = 0;
    const char* last_src = "cold";
    // speculative decoding (orn_spec.cuh): called after positions [a, a + T) were fed (tokens already in fed), chunk =
    // by the chunk path (rows in pf::buf().x), else one token through the decode graph with the head (hidden in e.s.hout)
    std::function<void(int a, int T, bool chunk)> on_fed;
    explicit Session(Engine& en, int nends = 0, int nmids = 0, int every = 0) : e(en), logits(VOCAB) {
        for (int il = 0; il < NL; ++il) if (!e.m.L[il].attn) gdn_layers.push_back(il);
        CK(cudaMalloc(&d_toks, pf::PF_TMAX * sizeof(int)));
        if (g_pf_chunk_flag > 0) pf::buf();   // chunk scratch now, outside any capture, not on the first request
        ends.resize(nends); mids.resize(every > 0 ? nmids : 0);
        ckpt_every = every > 0 && nmids > 0 ? every : 0;
        for (auto* pool : {&ends, &mids})
            for (auto& c : *pool) CK(cudaMalloc(&c.gdn, ckpt_bytes()));
        CK(cudaDeviceSynchronize());   // allocations above are on the legacy stream; the engine works on a non-blocking one
        if (nends + (int) mids.size())
            fprintf(stderr, "session: %d end-of-prompt + %d interval checkpoints (every %d positions), %.1f MB each\n", nends, (int) mids.size(),
                    ckpt_every, ckpt_bytes() / 1e6);
    }
    size_t ckpt_bytes() const { return gdn_layers.size() * (GDN_S_BYTES + GDN_CONV_BYTES); }
    void reset() { e.reset(); fed.clear(); logits_ok = false; canon = 0; }
    bool chunk_mode() const { return g_pf_chunk_flag > 0; }
    int ctx() const { return e.max_ctx; }
    // feed one token at position fed.size() through the decode graph; head = compute logits (copied to host)
    void feed(int tok, bool head, bool copy = true) {   // copy = false: logits stay on the device (GPU sampler)
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.launch(head);
        if (canon == (int) fed.size() && !chunk_mode()) ++canon;   // token-path rows are canonical only in token mode
        fed.push_back(tok);
        logits_ok = head && copy;
        if (on_fed && head) on_fed((int) fed.size() - 1, 1, false);
        if (head && copy) {
            CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
    }
    // greedy without bias / penalties: feed tok through the decode graph, the argmax on the device (k_argmax: ties to the
    // lower id, as the host sampler's max_element); no logits copy. Returns the next token.
    int feed_greedy(int tok) {
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.launch(true);
        if (canon == (int) fed.size() && !chunk_mode()) ++canon;
        fed.push_back(tok);
        logits_ok = false;
        if (on_fed) on_fed((int) fed.size() - 1, 1, false);
        int nx = 0;
        CK(cudaMemcpyAsync(&nx, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        return nx;
    }
    // a token whose position was computed outside feed() (verify rows of speculative decoding)
    void push_fed(int tok) {
        if (canon == (int) fed.size() && !chunk_mode()) ++canon;
        fed.push_back(tok);
        logits_ok = false;
    }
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
        CK(cudaMemcpyAsync(e.s.rpos, &c.pos, 4, cudaMemcpyHostToDevice, e.st));   // text: rope position = cache index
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
    // positions [fed.size(), end) by the chunk path (end - fed.size() <= PF_TMAX), logits of the last one if asked
    void chunk(const std::vector<int>& ids, size_t end, bool want_logits) {
        const size_t a = fed.size();
        const int T = (int) (end - a);
        CK(cudaMemcpyAsync(d_toks, ids.data() + a, (size_t) T * 4, cudaMemcpyHostToDevice, e.st));
        e.prefill(d_toks, T, want_logits);
        if (canon == (int) a) canon = (int) end;
        fed.insert(fed.end(), ids.begin() + a, ids.begin() + end);
        logits_ok = want_logits;
        if (on_fed) on_fed((int) a, T, true);
        if (want_logits) CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));   // d_toks is reused by the next chunk
    }
    // make the state hold exactly `ids` and the logits of its last position; returns the number of reused positions.
    // cancelled() is polled between chunks (every 32 positions on the token path); on cancel the state holds a prefix of
    // ids and logits_ok is false. keep_ckpt: save an end-of-prompt checkpoint (and interval checkpoints).
    int prefill(const std::vector<int>& ids, bool allow_reuse, bool keep_ckpt = true, const std::function<bool()>& cancelled = nullptr) {
        const size_t n = ids.size();
        int reuse = 0;
        Ckpt* from = nullptr;
        last_src = "cold";
        if (allow_reuse) {
            const int L = (int) fed.size();
            if (L > 0 && canon == L && L <= (int) n && prefix_eq(fed, ids, L) && (L < (int) n || logits_ok)) { reuse = L; last_src = "live"; }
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
            size_t end;
            if (chunk_mode()) {   // everything the chunk path accepts goes through it (short remainders included)
                end = std::min(n, i + (size_t) std::min(g_pf_chunk_flag, pf::PF_TMAX));
                if (ckpt_every) end = std::min(end, (i / ckpt_every + 1) * (size_t) ckpt_every);
                if (!e.prefill_handles((int) i, (int) (end - i))) { fprintf(stderr, "prefill: chunk %zu at %zu refused\n", end - i, i); exit(1); }
                chunk(ids, end, end == n);
                last_chunk_pos += (int) (end - i);
            } else {              // token path, 32 positions at a time (cancel granularity)
                end = std::min(n, i + 32);
                if (ckpt_every) end = std::min(end, (i / ckpt_every + 1) * (size_t) ckpt_every);
                for (size_t k = i; k < end; ++k) feed(ids[k], k + 1 == n);
                last_token_pos += (int) (end - i);
            }
            if (keep_ckpt && ckpt_every && end < n && end % ckpt_every == 0) { Ckpt* c = pick(mids); if (c) save(*c, false); }
        }
        CK(cudaStreamSynchronize(e.st));
        if (keep_ckpt && fed.size() == n && (size_t) reuse < n) { Ckpt* c = pick(ends); if (c) save(*c, true); }
        return reuse;
    }
};

// ------------------------------------------------------------------------------------------ orn gen
// one generation on a loaded engine (gen; also lines of `orn runs` with -p): text to txt, the rest to stderr
static int gen_with(Engine& e, const Args& a, FILE* txt) {
    std::string text = a.str("p", a.str("prompt"));
    if (a.has("prompt-file")) { auto v = read_file(a.str("prompt-file")); text.assign(v.begin(), v.end()); }
    const std::string prompt = a.has("raw") ? text : ornfe::chat_prompt(text, a.str("system"), a.has("think"));
    const std::vector<int> ids = ornfe::tokenize(prompt, true);
    Session ses(e);   // no checkpoints
    ornfe::SamplerCfg sc;
    sc.temp = (float) atof(a.str("temp", "0").c_str());
    sc.top_k = (int) a.num("top-k", 0);
    sc.top_p = (float) atof(a.str("top-p", "1").c_str());
    sc.min_p = (float) atof(a.str("min-p", "0").c_str());
    sc.seed = (uint64_t) a.num("seed", 1);
    ornfe::Sampler smp; smp.reset(sc, VOCAB);
    const int maxn = (int) a.num("n", 512);
    fprintf(stderr, "prompt: %zu tokens\n", ids.size());
    if ((int) ids.size() >= e.max_ctx) { fprintf(stderr, "prompt longer than ctx %d\n", e.max_ctx); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    ses.prefill(ids, false, false);
    auto t1 = std::chrono::steady_clock::now();
    ornfe::Utf8Stream u8;
    int ng = 0; std::string reason = "length";
    for (; ng < maxn; ++ng) {
        const int t = smp.sample(ses.logits);
        smp.accept(t);
        if (ornfe::is_eog(t)) { reason = "stop"; break; }
        fputs(u8.push(ornfe::piece(t)).c_str(), txt); fflush(txt);
        if ((int) ses.fed.size() >= e.max_ctx) { reason = "context"; ++ng; break; }
        ses.feed(t, true);
    }
    fputs(u8.flush().c_str(), txt); fputc('\n', txt); fflush(txt);
    auto t2 = std::chrono::steady_clock::now();
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "\n[%s] prompt %zu tokens in %.2f s (%.1f tok/s, %s), %d tokens in %.2f s (%.2f tok/s)\n", reason.c_str(),
            ids.size(), pf, ids.size() / pf, g_pf_chunk_flag > 0 ? "chunk path" : "token by token", ng, dc, ng / std::max(dc, 1e-9));
    return 0;
}
static int cmd_gen(const Args& a) {
    // generated text on stdout, everything else on stderr
    FILE* txt = fdopen(dup(1), "w");
    dup2(2, 1);
    const std::string model = a.str("model", DEF_MODEL);
    apply_flags(a);
    if (!ornfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(model.c_str(), (int) a.num("ctx", 8192));
    e.capture_all();
    return gen_with(e, a, txt);
}

// orn tok [--file F | --text T] [--chat [--think] [--system S]]: token ids (no BOS for this vocabulary), no weights loaded
static int cmd_tok(const Args& a) {
    if (!ornfe::init(a.str("model", DEF_MODEL).c_str())) return 1;
    std::string text = a.str("text");
    if (a.has("file")) { auto v = read_file(a.str("file")); text.assign(v.begin(), v.end()); }
    if (a.has("chat")) text = ornfe::chat_prompt(text, a.str("system"), a.has("think"));
    auto ids = ornfe::tokenize(text, true);
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    if (a.has("out")) { FILE* o = fopen(a.str("out").c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), o); fclose(o); }
    return 0;
}

// ------------------------------------------------------------------------------------------ orn serve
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

// speculative decoding (orn_spec.cuh): created by cmd_serve when the engine runs with --spec auto|off (the MTP block
// is then loaded); requests choose with "speculation": "auto" | "off"
struct SpecIface {
    virtual ~SpecIface() {}
    // y already sampled and handled; emit(t) handles further tokens (false = stop); stats: JSON for the done event
    virtual int generate(int y, int maxn, const ornfe::SamplerCfg& sc, ornfe::Sampler& smp, const std::function<bool(int)>& emit, std::string& stats) = 0;
};
inline SpecIface* (*g_make_spec)(Session&, const Args&) = nullptr;

struct Server {
    Engine& e; Session ses; FILE* out; LineQueue lq;
    gsamp::GSampler gs;   // GPU candidate step of the plain sampler
    SpecIface* sp = nullptr;
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;   // requests that arrived during a generation
    bool cancel_cur = false;
    Server(Engine& en, FILE* o, const Args& a) : e(en), ses(en, g_ckpts, g_ckpts, g_ckpt_every), out(o) {
        if (g_spec_mode != "none" && g_make_spec) sp = g_make_spec(ses, a);
    }
    std::string spec_info() const {
        if (!sp) return "{\"default\":\"off\"}";
        return g_spec_mode == "auto" ? "{\"default\":\"auto\",\"drafter\":\"mtp\"}" : "{\"default\":\"off\",\"drafter\":\"mtp\"}";
    }
    void emit(const std::string& s) { fputs(s.c_str(), out); fputc('\n', out); fflush(out); }
    void error(const std::string& idk, const std::string& id, const char* code, const std::string& msg) {
        emit(sj::Obj().str("ev", "error").str(idk.c_str(), id).str("code", code).str("msg", msg).done());
    }
    bool input_ids(const sj::Value& in, std::vector<int>& ids, std::string& err) {
        // segments: ids / text (text tokenized with add_special only for the first segment, as llama-server tokenizes
        // a rendered prompt; this vocabulary adds nothing)
        if (in.type == sj::Value::STR) { ids = ornfe::tokenize(in.s, true); return true; }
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
                auto t = ornfe::tokenize(seg.str("text"), first);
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
                 .raw("image_cache", "null").raw("speculation", spec_info()).raw("checkpoints", ses.ckpt_json()).done());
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
            for (const auto& v : r.get("ids").a) s += ornfe::piece((int) v.n);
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
        ornfe::SamplerCfg sc;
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
        ornfe::Sampler smp; smp.reset(sc, VOCAB);
        cur_id = id; cur_gen = 0; cancel_cur = false;
        auto t0 = std::chrono::steady_clock::now();
        const int reused = ses.prefill(ids, r.boolean("cache", true), r.boolean("checkpoint", true), [&] { poll(); return cancel_cur; });
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        const char* src = ses.last_src;
        if (ses.fed.size() < ids.size()) {   // cancelled during the prompt
            emit(sj::Obj().str("ev", "done").str("id", id).str("reason", "cancel").integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                     .str("source", src).integer("prefilled", (long long) ses.fed.size() - reused).integer("gen_tokens", 0).num("prefill_s", pf_s)
                     .num("decode_s", 0).integer("pos", (long long) ses.fed.size()).raw("vision", "null").raw("spec", "{\"mode\":\"off\"}").done());
            cur_id.clear(); ++served;
            return;
        }
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused).str("source", src)
                 .boolean("swa_restored", false).num("prefill_s", pf_s).raw("vision", "null").done());
        ornfe::Utf8Stream u8;
        std::string reason = "length";
        int fed_dec = 0;
        auto handle = [&](int t) -> bool {   // count and emit t; false: t ends the turn
            smp.accept(t);
            ++cur_gen;
            const bool is_stop = std::find(stop.begin(), stop.end(), t) != stop.end() || (!ignore_eos && ornfe::is_eog(t));
            if (is_stop) {
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                reason = "stop";
                return false;
            }
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.push(ornfe::piece(t))).boolean("sp", ornfe::is_control(t)).done());
            return true;
        };
        const int head_k = (e.hs_on && g_head_screen && r.boolean("head_screen", true)) ? head_k_for(sc) : 0;
        if (head_k > 0) { e.head_mode = 1; e.set_head_k(head_k); }
        const std::string spec_req = r.str("speculation", g_spec_mode == "auto" ? "auto" : "off");
        const bool spec_fixed = spec_req.size() == 2 && spec_req[0] == 'k' && spec_req[1] >= '1' && spec_req[1] <= '4';
        if (spec_fixed) sc.spec_k = spec_req[1] - '0';   // fixed drafts per round (tests)
        const bool use_spec = sp && (spec_req == "auto" || spec_fixed);
        std::string spec_json = "{\"mode\":\"off\"}";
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
        const bool dev_greedy = sc.temp <= 0.f && sc.presence == 0.f && sc.frequency == 0.f && sc.bias.empty();
        int nxt = -1;   // next token from the device argmax (dev_greedy, after the first)
        if (!gs.n) gs.init(VOCAB, 1);
        bool dev_logits = false;   // the step's logits are on the device only (GPU sampler); the first come from the prompt
        for (int g = 0; !use_spec && g < maxn; ++g) {
            poll();
            if (cancel_cur) { reason = "cancel"; break; }
            const int t = nxt >= 0 ? nxt : dev_logits ? gsamp::draw(smp, gs, e.s.logits, e.st) : smp.sample(ses.logits);
            if (!handle(t)) break;
            if (g + 1 == maxn) break;
            if ((int) ses.fed.size() >= ses.ctx()) { reason = "context"; break; }
            if (dev_greedy) nxt = ses.feed_greedy(t);
            else { dev_logits = gsamp::usable(sc, VOCAB); ses.feed(t, true, !dev_logits); }
            ++fed_dec;
        }
        e.head_mode = 0;
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", (long long) ids.size() - reused).integer("gen_tokens", cur_gen).num("prefill_s", pf_s)
                 .num("decode_s", dc_s).num("prefill_tps", (ids.size() - reused) / std::max(pf_s, 1e-9)).num("decode_tps", fed_dec / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) ses.fed.size()).integer("seed", (long long) sc.seed).raw("vision", "null")
                 .raw("spec", spec_json).done());
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit(sj::Obj().str("ev", "ready").str("model", "ornith").integer("ctx", ses.ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", sj::int_array(ornfe::eog_ids())).integer("pid", getpid()).integer("prefill_chunk", g_pf_chunk_flag > 0 ? g_pf_chunk_flag : 1).boolean("vision", false).boolean("add_bos", false)
                 .raw("speculation", spec_info()).done());
        for (;;) {
            sj::Value r;
            if (!pending.empty()) { r = pending.front(); pending.pop_front(); }
            else {
                std::string line;
                if (!lq.pop(line, true)) { fflush(nullptr); _exit(0); }  // EOF
                std::string err;
                if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
            }
            if (immediate(r)) continue;
            const std::string op = r.str("op");
            if (op == "generate") generate(r);
            else if (op == "reset") { ses.reset(); ses.drop_ckpts(); }
            else if (op == "quit") { emit("{\"ev\":\"bye\"}"); fflush(nullptr); _exit(0); }  // exit() could hang (detached stdin reader, CUDA teardown)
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
    apply_flags(a);
    g_spec_mode = a.str("spec", "none");
    gsamp::g_gpu_sampler = a.str("sampler", "gpu") != "host";   // --sampler host: copy the logits, sample on the host
    if (g_spec_mode != "none" && g_spec_mode != "off" && g_spec_mode != "auto") { fprintf(stderr, "--spec: none | off | auto\n"); return 1; }
    if (!ornfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    Engine e;
    e.out_q8 = g_out_q8;
    if (g_spec_mode != "none") e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), (int) a.num("ctx", 32768));
    g_head_screen = a.num("head-screen", 1) != 0;
    if (g_head_screen) e.enable_head_screen();
    e.capture_all();
    Server srv(e, out, a);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    srv.ses.reset();
    srv.run(load_s);
    return 0;
}

}  // namespace orn
