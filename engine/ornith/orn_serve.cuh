// orn_serve.cuh — real prompts for Ornith-1.5: a session over the engine (prompt through the chunk path,
// orn_prefill.cuh, in chunks of up to 2,048 tokens; --token-prompt feeds it token by token through the decode graph
// instead), `orn gen` and `orn serve` (the JSON-lines protocol of
// engine/serve.cuh, subset: generate / tokenize / detokenize / status / reset / cancel / quit). Adapted from
// engine/gigachat4/g4_serve.cuh (branch g4-decode 941c8c2): Ornith has no BOS, ends a turn with <|im_end|>
// (248046, EOG) and uses the native tokenizer (engine/tok).
#pragma once
#include "../serve_json.h"
#include "orn_front.h"

#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace orn {

// chunk length of the prompt path: g_pf_chunk_flag (orn.cu apply_flags: --pf-chunk L, --token-prompt = 0: token by token)

// state = the positions fed so far; prompt reuse = exact extension of the live state (no checkpoints yet)
struct Session {
    Engine& e;
    std::vector<int> fed;
    std::vector<float> logits;
    int* d_toks = nullptr;
    explicit Session(Engine& en) : e(en), logits(VOCAB) {}
    void reset() { e.reset(); fed.clear(); }
    int ctx() const { return e.max_ctx; }
    // feed one token at position fed.size(); head = compute logits (copied to host)
    void feed(int tok, bool head) {
        CK(cudaMemcpyAsync(e.s.tok, &tok, 4, cudaMemcpyHostToDevice, e.st));
        e.launch(head);
        fed.push_back(tok);
        if (head) {
            CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
    }
    // make the state hold exactly `ids` and the logits of its last position; returns the number of reused positions
    int prefill(const std::vector<int>& ids, bool allow_reuse) {
        size_t reuse = 0;
        if (allow_reuse && !fed.empty() && fed.size() < ids.size() && std::equal(fed.begin(), fed.end(), ids.begin())) reuse = fed.size();
        else reset();
        if (g_pf_chunk_flag <= 0) {
            for (size_t i = reuse; i < ids.size(); ++i) feed(ids[i], i + 1 == ids.size());
        } else {   // chunk path for everything it accepts (all chunks here: 1 <= L <= PF_TMAX, inside max_ctx)
            if (!d_toks) CK(cudaMalloc(&d_toks, pf::PF_TMAX * sizeof(int)));
            const int L0 = std::min(g_pf_chunk_flag, pf::PF_TMAX);
            for (size_t i = reuse; i < ids.size();) {
                const int L = (int) std::min<size_t>(L0, ids.size() - i);
                const bool last = i + L == ids.size();
                if (!e.prefill_handles((int) i, L)) { fprintf(stderr, "prefill: chunk %d at %zu refused\n", L, i); exit(1); }
                CK(cudaMemcpyAsync(d_toks, ids.data() + i, (size_t) L * 4, cudaMemcpyHostToDevice, e.st));
                e.prefill(d_toks, L, last);
                CK(cudaStreamSynchronize(e.st));   // d_toks is reused by the next chunk
                fed.insert(fed.end(), ids.begin() + i, ids.begin() + i + L);
                i += L;
            }
            CK(cudaMemcpyAsync(logits.data(), e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
        }
        CK(cudaStreamSynchronize(e.st));
        return (int) reuse;
    }
};

// ------------------------------------------------------------------------------------------ orn gen
static int cmd_gen(const Args& a) {
    // generated text on stdout, everything else on stderr
    FILE* txt = fdopen(dup(1), "w");
    dup2(2, 1);
    const std::string model = a.str("model", DEF_MODEL);
    apply_flags(a);
    if (!ornfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    std::string text = a.str("p", a.str("prompt"));
    if (a.has("prompt-file")) { auto v = read_file(a.str("prompt-file")); text.assign(v.begin(), v.end()); }
    const std::string prompt = a.has("raw") ? text : ornfe::chat_prompt(text, a.str("system"), a.has("think"));
    const std::vector<int> ids = ornfe::tokenize(prompt, true);
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(model.c_str(), (int) a.num("ctx", 8192));
    e.capture_all();
    Session ses(e);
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
    ses.prefill(ids, false);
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

struct Server {
    Engine& e; Session ses; FILE* out; LineQueue lq;
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;   // requests that arrived during a generation
    bool cancel_cur = false;
    Server(Engine& en, FILE* o) : e(en), ses(en), out(o) {}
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
                 .raw("image_cache", "null").raw("speculation", "{\"default\":\"off\"}").done());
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
        const int reused = ses.prefill(ids, r.boolean("cache", true));
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        const char* src = reused ? "live" : "cold";
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused).str("source", src)
                 .boolean("swa_restored", false).num("prefill_s", pf_s).raw("vision", "null").done());
        ornfe::Utf8Stream u8;
        std::string reason = "length";
        int fed_dec = 0;
        for (int g = 0; g < maxn; ++g) {
            poll();
            if (cancel_cur) { reason = "cancel"; break; }
            const int t = smp.sample(ses.logits);
            smp.accept(t);
            ++cur_gen;
            const bool is_stop = std::find(stop.begin(), stop.end(), t) != stop.end() || (!ignore_eos && ornfe::is_eog(t));
            if (is_stop) {
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                reason = "stop";
                break;
            }
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.push(ornfe::piece(t))).boolean("sp", ornfe::is_control(t)).done());
            if (g + 1 == maxn) break;
            if ((int) ses.fed.size() >= ses.ctx()) { reason = "context"; break; }
            ses.feed(t, true);
            ++fed_dec;
        }
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", (long long) ids.size() - reused).integer("gen_tokens", cur_gen).num("prefill_s", pf_s)
                 .num("decode_s", dc_s).num("prefill_tps", (ids.size() - reused) / std::max(pf_s, 1e-9)).num("decode_tps", fed_dec / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) ses.fed.size()).integer("seed", (long long) sc.seed).raw("vision", "null")
                 .raw("spec", "{\"mode\":\"off\"}").done());
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit(sj::Obj().str("ev", "ready").str("model", "ornith").integer("ctx", ses.ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", sj::int_array(ornfe::eog_ids())).integer("pid", getpid()).integer("prefill_chunk", g_pf_chunk_flag > 0 ? g_pf_chunk_flag : 1).boolean("vision", false).boolean("add_bos", false)
                 .raw("speculation", "{\"default\":\"off\"}").done());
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
            else if (op == "reset") { ses.reset(); }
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
    if (!ornfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    Engine e;
    e.out_q8 = g_out_q8;
    e.init(model.c_str(), (int) a.num("ctx", 32768));
    e.capture_all();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    Server srv(e, out);
    srv.ses.reset();
    srv.run(load_s);
    return 0;
}

}  // namespace orn
