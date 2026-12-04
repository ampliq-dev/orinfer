// q4_serve.cuh — `q4 serve`: the JSON-lines engine protocol of engine/serve.cuh (subset, as engine/ornith/orn_serve.cuh:
// generate / tokenize / detokenize / status / reset / cancel / quit) over the Qwen4 Engine and Spec (q4_spec.h).
// Included inside namespace qw by q4.cu after the CLI helpers (Args, apply_flags).
//
// Prompt: a prompt that strictly extends the live token sequence (Engine::seq) continues it; otherwise reset and the
// whole prompt goes through the chunk path in chunks of up to pf::PF_TMAX. No prompt checkpoints.
// Decode: "speculation": "off" = plain steps (greedy: the device argmax s.pred; sampled: host Sampler over the copied
// logits); "auto" = Spec rounds (MTP drafts, gate). Both give the same greedy tokens; sampled is lossless.
// MTP state: the MTP rows and hprev must cover every live position for a speculative request to continue the live
// sequence; plain steps (and prompts of "off" requests, which skip the MTP rows) leave it stale, and such a request then
// starts from a reset instead.
// Sampling fields: temperature, top_k, top_p, seed. min_p, penalties and logit_bias are not implemented (ignored).
#pragma once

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
    Engine& e; Spec* sp; FILE* out; LineQueue lq;
    std::string spec_mode;       // --spec: none (MTP not loaded) | off | auto (the request default)
    Sampler own;                 // sampler of plain steps
    float* hl = nullptr;         // pinned [VOCAB] logits (sampled plain steps)
    std::vector<std::pair<float, int>> dd;
    bool mtp_ok = true;          // MTP rows + hprev cover the live sequence
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;
    bool cancel_cur = false;
    double acc0[Spec::DMAX + 1] = {};   // the gate's prior acceptance estimates, restored for every request
    Server(Engine& en, Spec* s, FILE* o, const std::string& mode) : e(en), sp(s), out(o), spec_mode(mode) {
        CK(cudaHostAlloc(&hl, (size_t) VOCAB * 4, cudaHostAllocDefault));
        if (sp) std::copy(sp->acc, sp->acc + Spec::DMAX + 1, acc0);
    }
    int ctx() const { return e.max_ctx; }
    std::string spec_info() const {
        if (!sp) return "{\"default\":\"off\"}";
        return spec_mode == "auto" ? "{\"default\":\"auto\",\"drafter\":\"mtp\"}" : "{\"default\":\"off\",\"drafter\":\"mtp\"}";
    }
    void emit(const std::string& s) { fputs(s.c_str(), out); fputc('\n', out); fflush(out); }
    void error(const std::string& idk, const std::string& id, const char* code, const std::string& msg) {
        emit(sj::Obj().str("ev", "error").str(idk.c_str(), id).str("code", code).str("msg", msg).done());
    }
    bool input_ids(const sj::Value& in, std::vector<int>& ids, std::string& err) {
        if (in.type == sj::Value::STR) { ids = qwfe::tokenize(in.s, true); return true; }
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
                auto t = qwfe::tokenize(seg.str("text"), first);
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
                 .integer("pos", (long long) e.seq.size()).integer("ctx", ctx()).integer("queued", (long long) pending.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0).boolean("vision", false)
                 .raw("image_cache", "null").raw("speculation", spec_info()).raw("checkpoints", "[]").done());
    }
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
            for (const auto& v : r.get("ids").a) s += qwfe::piece((int) v.n);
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
    void poll() {
        std::string line;
        while (lq.pop(line, false)) {
            sj::Value r; std::string err;
            if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
            if (!immediate(r)) pending.push_back(r);
        }
    }
    void reset() { e.reset(); mtp_ok = true; }
    // the state holds ids (logits / pred of the last position on the device); returns the reused positions. On cancel
    // the state holds a prefix of ids.
    int prefill(const std::vector<int>& ids, bool allow_reuse, bool with_mtp, const char*& src) {
        const size_t n = ids.size(), L = e.seq.size();
        int reuse = 0;
        if (allow_reuse && L > 0 && L < n && std::equal(e.seq.begin(), e.seq.end(), ids.begin()) && (!with_mtp || mtp_ok)) reuse = (int) L;
        src = reuse ? "live" : "cold";
        if (!reuse) reset();
        e.mtp_prompt = with_mtp;
        if (e.mtp_on && !with_mtp) mtp_ok = false;
        while (e.seq.size() < n) {
            poll();
            if (cancel_cur) break;
            const size_t i = e.seq.size();
            const int T = (int) std::min(n - i, (size_t) pf::PF_TMAX);
            if (!e.prefill_handles((int) i, T)) { fprintf(stderr, "prefill: chunk %d at %zu refused\n", T, i); exit(1); }
            e.prefill(ids.data() + i, T, i + T == n);
        }
        e.mtp_prompt = true;
        return reuse;
    }
    int first_token(Sampler& smp) {
        int x;
        if (smp.temp <= 0.f) CK(cudaMemcpy(&x, e.s.pred, 4, cudaMemcpyDeviceToHost));
        else { CK(cudaMemcpy(hl, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost)); smp.dist(hl, dd); x = smp.draw(dd); }
        return x;
    }
    void generate(const sj::Value& r) {
        const std::string id = r.str("id");
        std::vector<int> ids; std::string err;
        if (!input_ids(r.get("input"), ids, err)) { error("id", id, "bad_request", err); return; }
        if (ids.empty()) { error("id", id, "bad_request", "empty input"); return; }
        if ((int) ids.size() >= ctx()) { error("id", id, "context_overflow", "prompt of " + std::to_string(ids.size()) + " tokens exceeds ctx"); return; }
        const std::string spec_req = r.str("speculation", spec_mode == "auto" ? "auto" : "off");
        const bool use_spec = sp && spec_req != "off";
        Sampler& smp = use_spec ? sp->smp : own;
        smp.temp = (float) r.num("temperature", 0);
        smp.top_k = (int) r.num("top_k", 0);
        if (smp.top_k < 0 || smp.top_k >= VOCAB) smp.top_k = 0;
        smp.top_p = (float) r.num("top_p", 1);
        if (!(smp.top_p > 0.f && smp.top_p <= 1.f)) smp.top_p = 1.f;
        const uint64_t seed = r.has("seed") ? (uint64_t) r.num("seed", 1) : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        smp.rng.seed(seed);
        std::vector<int> stop;
        for (const auto& v : r.get("stop_ids").a) stop.push_back((int) v.n);
        const bool ignore_eos = r.boolean("ignore_eos", false);
        const int maxn = (int) r.num("max_tokens", 512);
        cur_id = id; cur_gen = 0; cancel_cur = false;
        auto t0 = std::chrono::steady_clock::now();
        const char* src = "cold";
        const int reused = prefill(ids, r.boolean("cache", true), use_spec, src);
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        if (e.seq.size() < ids.size()) {   // cancelled during the prompt
            emit(sj::Obj().str("ev", "done").str("id", id).str("reason", "cancel").integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                     .str("source", src).integer("prefilled", (long long) e.seq.size() - reused).integer("gen_tokens", 0).num("prefill_s", pf_s)
                     .num("decode_s", 0).integer("pos", (long long) e.seq.size()).raw("vision", "null").raw("spec", "{\"mode\":\"off\"}").done());
            cur_id.clear(); ++served;
            return;
        }
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused).str("source", src)
                 .boolean("swa_restored", false).num("prefill_s", pf_s).raw("vision", "null").done());
        qwfe::Utf8Stream u8;
        std::string reason = "length";
        auto handle = [&](int t) -> bool {   // count and emit t; false: the generation ends here
            ++cur_gen;
            const bool is_stop = std::find(stop.begin(), stop.end(), t) != stop.end() || (!ignore_eos && qwfe::is_eog(t));
            if (is_stop) {
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                reason = "stop";
                return false;
            }
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.push(qwfe::piece(t))).boolean("sp", qwfe::is_control(t)).done());
            if (cur_gen >= maxn) { reason = "length"; return false; }
            return true;
        };
        std::string spec_json = "{\"mode\":\"off\"}";
        int x = first_token(smp);
        bool go = maxn > 0 && handle(x);
        if (use_spec) {
            sp->mode = spec_req == "auto" ? -1 : (spec_req.size() == 2 && spec_req[0] == 'k' && spec_req[1] >= '0' && spec_req[1] <= '3') ? spec_req[1] - '0' : -1;
            const int mode_req = sp->mode;
            sp->rounds = sp->drafted = sp->accepted = sp->plain_steps = sp->emitted = 0;
            // the gate learns acceptance only from drafting rounds: once it chooses plain steps it stays there, so
            // estimates from an earlier request must not carry over
            std::copy(acc0, acc0 + Spec::DMAX + 1, sp->acc);
            std::vector<int> outv;
            while (go) {
                poll();
                if (cancel_cur) { reason = "cancel"; break; }
                const int p = (int) e.seq.size();
                if (p >= ctx()) { reason = "context"; break; }
                sp->mode = p + RMAX > ctx() ? 0 : mode_req;   // near the end of the context: plain rounds
                outv.clear();
                sp->round(x, outv);
                for (int t : outv) if (!(go = handle(t))) break;
            }
            sp->mode = -1;
            char b[320];
            snprintf(b, sizeof b, "{\"mode\":\"%s\",\"drafter\":\"mtp\",\"rounds\":%ld,\"plain_steps\":%ld,\"drafted\":%ld,\"accepted\":%ld,"
                     "\"accept_rate\":%.4f,\"tokens_per_round\":%.3f}", spec_req.c_str(), sp->rounds, sp->plain_steps, sp->drafted, sp->accepted,
                     (double) sp->accepted / std::max(1L, sp->drafted), (double) sp->emitted / std::max(1L, sp->rounds));
            spec_json = b;
        } else {
            while (go) {
                poll();
                if (cancel_cur) { reason = "cancel"; break; }
                if ((int) e.seq.size() >= ctx()) { reason = "context"; break; }
                e.step_tok(x);
                if (e.mtp_on) mtp_ok = false;
                if (smp.temp <= 0.f) {
                    CK(cudaMemcpyAsync(hl, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    x = *(int*) hl;
                } else {
                    CK(cudaMemcpyAsync(hl, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    smp.dist(hl, dd); x = smp.draw(dd);
                }
                go = handle(x);
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", (long long) ids.size() - reused).integer("gen_tokens", cur_gen).num("prefill_s", pf_s)
                 .num("decode_s", dc_s).num("prefill_tps", (ids.size() - reused) / std::max(pf_s, 1e-9)).num("decode_tps", std::max(cur_gen - 1, 0) / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) e.seq.size()).integer("seed", (long long) seed).raw("vision", "null").raw("spec", spec_json).done());
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit(sj::Obj().str("ev", "ready").str("model", "qwen4").integer("ctx", ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", sj::int_array(qwfe::eog_ids())).integer("pid", getpid()).integer("prefill_chunk", pf::PF_TMAX).boolean("vision", false)
                 .boolean("add_bos", false).raw("speculation", spec_info()).done());
        for (;;) {
            sj::Value r;
            if (!pending.empty()) { r = pending.front(); pending.pop_front(); }
            else {
                std::string line;
                if (!lq.pop(line, true)) { fflush(nullptr); _exit(0); }   // EOF
                std::string err;
                if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
            }
            if (immediate(r)) continue;
            const std::string op = r.str("op");
            if (op == "generate") generate(r);
            else if (op == "reset") reset();
            else if (op == "quit") { emit("{\"ev\":\"bye\"}"); fflush(nullptr); _exit(0); }   // exit() could hang (detached reader, CUDA teardown)
            else error("rid", r.str("rid"), "bad_request", "unknown op " + op);
        }
    }
};

// q4 serve --model M [--ctx N (32768, <= 65536)] [--spec none|off|auto] [--dh-rank F [--dh-n 65536]] [--ple F]
static int cmd_serve(const Args& a) {
    const int proto = dup(1);   // the protocol owns stdout: everything else goes to stderr
    dup2(2, 1);
    FILE* out = fdopen(proto, "w");
    auto t0 = std::chrono::steady_clock::now();
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL), mode = a.str("spec", "none");
    if (mode != "none" && mode != "off" && mode != "auto") { fprintf(stderr, "--spec: none | off | auto\n"); return 1; }
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    const int ctx = (int) a.num("ctx", 32768);
    if (ctx < 256 || ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "--ctx: 256 .. %d\n", qsa::MAX_SEL_CTX); return 1; }
    Engine e;
    if (mode != "none") e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), ctx, a.str("ple"));
    e.capture(0);
    Spec* sp = nullptr;
    if (mode != "none") {
        e.capture_verify();
        if (a.has("dh-rank")) e.make_draft_head(a.str("dh-rank"), (int) a.num("dh-n", 65536));
        e.capture_mtp();
        sp = new Spec(e);
        sp->calibrate();
    }
    e.reset();
    Server srv(e, sp, out, mode);
    srv.run(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
