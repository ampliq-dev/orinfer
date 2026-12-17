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
//
// Images (--mmproj F): an input segment {"image": {"data": BASE64, "sha256": HEX, "max_tokens": N}} becomes rows
// embedding positions (grid from the image header and the size policy of q4_vision.h). Every position has an int key:
// a token id (>= 0) or, for row r of an image, -1 - (iid * KEY_ROWS + r), iid a small id per (image hash, token cap), so
// prefix reuse compares image spans by hash like tokens. The engine state holds <|image_pad|> at image rows (PLE) and
// their M-RoPE positions (q4_mm.h). Embeddings live in an LRU cache in host memory (--image-cache-mb, default 512);
// an image is encoded only when a span outside the reused prefix needs it and the cache misses.
#pragma once
// (<list>, <memory>: included by q4.cu before namespace qw)

constexpr int KEY_ROWS = 8192;   // > any image's rows (4096 at most)

inline bool b64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        memset(T, -1, sizeof T);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        T[(uint8_t) '-'] = 62; T[(uint8_t) '_'] = 63;  // base64url too
        init = true;
    }
    out.clear();
    out.reserve(in.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0, pad = 0;
    for (unsigned char c : in) {
        if (c == '=') { ++pad; continue; }
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        if (pad || T[c] < 0) return false;
        acc = (acc << 6) | (uint32_t) T[c];
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t) (acc >> bits)); }
    }
    return bits < 6 && pad <= 2;
}
inline std::string hash_hex(const std::vector<uint8_t>& b) {   // engine-side content hash when the server sends none
    uint64_t h1 = 1469598103934665603ULL, h2 = 0x9E3779B97F4A7C15ULL ^ b.size();
    for (uint8_t c : b) { h1 = (h1 ^ c) * 1099511628211ULL; h2 = (h2 + c) * 0xff51afd7ed558ccdULL; h2 ^= h2 >> 29; }
    char o[40];
    snprintf(o, sizeof o, "fnv%016llx%016llx", (unsigned long long) h1, (unsigned long long) h2);
    return o;
}

struct ImgSpan {
    int pos = 0, rows = 0, gx = 0, gy = 0, iid = 0, cap = 0;
    std::vector<uint8_t> bytes;
};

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
    std::string spec_mode;       // --spec: none (MTP not loaded) | off | auto | adaptive (the request default)
    Sampler own;                 // sampler of plain steps
    float* hl = nullptr;         // pinned [VOCAB] logits (sampled plain steps)
    std::vector<std::pair<float, int>> dd;
    bool mtp_ok = true;          // MTP rows + hprev cover the live sequence
    PrefixCache* pc = nullptr;   // in-process prefix cache (--prefix-memory-gib; nullptr = off)
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;
    bool cancel_cur = false;
    double acc0[Spec::DMAX + 1] = {};   // the gate's prior acceptance estimates, restored for every request
    // vision
    bool vision = false;
    double max_mpix = 50;
    std::map<std::string, int> iid_of;  // "hash/cap" -> iid
    struct ImgEnt { std::shared_ptr<q4vis::Image> im; std::list<int>::iterator lru; };
    std::map<int, ImgEnt> icache;
    std::list<int> lru;                 // most recent first
    size_t icache_bytes = 0, icache_cap = (size_t) 512 << 20;
    long n_encoded_total = 0;
    std::vector<int> pkeys;             // keys of the live prompt (e.seq beyond it: generated tokens)
    int live_key(size_t i) const { return i < pkeys.size() ? pkeys[i] : e.seq[i]; }
    Server(Engine& en, Spec* s, FILE* o, const std::string& mode, PrefixCache* p = nullptr) : e(en), sp(s), out(o), spec_mode(mode), pc(p) {
        CK(cudaHostAlloc(&hl, (size_t) VOCAB * 4, cudaHostAllocDefault));
        if (sp) std::copy(sp->acc, sp->acc + Spec::DMAX + 1, acc0);
    }
    int ctx() const { return e.max_ctx; }
    std::string spec_info() const {
        if (!sp) return "{\"default\":\"off\"}";
        return spec_mode == "auto" ? "{\"default\":\"auto\",\"drafter\":\"mtp\"}" :
               spec_mode == "adaptive" ? "{\"default\":\"adaptive\",\"drafter\":\"mtp\"}" : "{\"default\":\"off\",\"drafter\":\"mtp\"}";
    }
    void emit(const std::string& s) { fputs(s.c_str(), out); fputc('\n', out); fflush(out); }
    void error(const std::string& idk, const std::string& id, const char* code, const std::string& msg) {
        emit(sj::Obj().str("ev", "error").str(idk.c_str(), id).str("code", code).str("msg", msg).done());
    }
    // one image segment -> its span (layout only: header read, no pixel decode)
    bool image_span(const sj::Value& seg, int pos, ImgSpan& sp, std::string& err) {
        if (!vision) { err = "this engine was started without vision (no --mmproj): image input is disabled"; return false; }
        const sj::Value& im = seg.get("image");
        const sj::Value& data = im.get("data");
        if (data.type != sj::Value::STR || data.s.empty()) { err = "image segment needs base64 'data'"; return false; }
        if (!b64_decode(data.s, sp.bytes)) { err = "image data is not valid base64"; return false; }
        int w = 0, h = 0;
        if (!q4vis::probe_bytes(sp.bytes.data(), sp.bytes.size(), w, h, &err)) return false;
        if ((double) w * h > max_mpix * 1e6) {
            char b[200];
            snprintf(b, sizeof b, "image too large: %d x %d px (%.1f megapixels); the limit is %.0f megapixels", w, h, w * h / 1e6, max_mpix);
            err = b; return false;
        }
        const int mt = (int) im.num("max_tokens", 0);
        sp.cap = mt > 0 ? std::min(mt, q4vis::token_cap()) : q4vis::token_cap();
        q4vis::grid_for_size(w, h, sp.cap, sp.gx, sp.gy);
        sp.rows = sp.gx * sp.gy; sp.pos = pos;
        std::string sha = im.str("sha256");
        if (sha.empty()) sha = hash_hex(sp.bytes);
        const std::string key = sha + "/cap" + std::to_string(sp.cap);
        auto it = iid_of.find(key);
        if (it == iid_of.end()) {
            if ((long) iid_of.size() >= (long) (INT32_MAX / KEY_ROWS - 1)) { err = "image id space exhausted; restart the engine"; return false; }
            it = iid_of.emplace(key, (int) iid_of.size()).first;
        }
        sp.iid = it->second;
        return true;
    }
    bool input_ids(const sj::Value& in, std::vector<int>& ids, std::string& err, std::vector<ImgSpan>* spans = nullptr) {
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
            } else if (seg.has("image")) {
                ImgSpan sp;
                if (!image_span(seg, (int) ids.size(), sp, err)) return false;
                for (int r = 0; r < sp.rows; ++r) ids.push_back(-1 - (sp.iid * KEY_ROWS + r));
                if (spans) spans->push_back(std::move(sp));
            } else { err = "unknown segment"; return false; }
            first = false;
        }
        return true;
    }
    std::string cache_json() const {
        if (!vision) return "null";
        return sj::Obj().integer("images", (long long) icache.size()).num("mib", icache_bytes / 1048576.0).num("cap_mib", icache_cap / 1048576.0)
            .integer("known_images", (long long) iid_of.size()).integer("encoded_total", n_encoded_total).done();
    }
    // the embedding rows of an image span: cache hit, or decode + encode (inserted, LRU-evicted beyond the cap)
    std::shared_ptr<q4vis::Image> image_rows(const ImgSpan& sp, bool& hit, std::string& err) {
        auto it = icache.find(sp.iid);
        if (it != icache.end()) {
            lru.erase(it->second.lru); lru.push_front(sp.iid); it->second.lru = lru.begin();
            hit = true; return it->second.im;
        }
        hit = false;
        auto im = std::make_shared<q4vis::Image>();
        if (!q4vis::encode_bytes(sp.bytes.data(), sp.bytes.size(), *im, &err, sp.cap)) return nullptr;
        if (im->rows != sp.rows || im->grid_x != sp.gx) { err = "image layout mismatch"; return nullptr; }
        ++n_encoded_total;
        fprintf(stderr, "serve: image %dx%d px -> %dx%d px, grid %d x %d = %d tokens, prep %.0f ms, tower %.0f ms\n", im->src_w, im->src_h,
                im->w, im->h, im->grid_x, im->grid_y, im->rows, im->prep_ms, im->encode_ms);
        lru.push_front(sp.iid);
        icache[sp.iid] = ImgEnt{im, lru.begin()};
        icache_bytes += im->emb.size() * 4;
        while (icache_bytes > icache_cap && lru.size() > 1) {   // the request holds its own shared_ptr
            const int old = lru.back(); lru.pop_back();
            auto o = icache.find(old);
            icache_bytes -= o->second.im->emb.size() * 4;
            icache.erase(o);
        }
        return im;
    }
    void status(const std::string& rid) {
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        const std::string pcj = pc ? pc->json() : "null";
        emit(sj::Obj().str("ev", "status").str("rid", rid).boolean("busy", !cur_id.empty()).str("current", cur_id).integer("gen_tokens", cur_gen)
                 .integer("pos", (long long) e.seq.size()).integer("ctx", ctx()).integer("queued", (long long) pending.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0).boolean("vision", vision)
                 .raw("image_cache", cache_json()).raw("speculation", spec_info()).raw("checkpoints", "[]").raw("prefix_cache", pcj).done());
    }
    bool immediate(const sj::Value& r) {
        const std::string op = r.str("op");
        if (op == "tokenize") {
            std::vector<int> ids; std::string err;
            const sj::Value& in = r.has("input") ? r.get("input") : r.get("text");
            if (!input_ids(in, ids, err)) { error("rid", r.str("rid"), "bad_request", err); return true; }
            long long ni = 0;
            for (int t : ids) ni += t < 0;
            emit(sj::Obj().str("ev", "tokens").str("rid", r.str("rid")).raw("ids", sj::int_array(ids)).integer("image_tokens", ni).done());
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
    void reset() { e.reset(); mtp_ok = true; pkeys.clear(); }
    // reuse decision: the live keys are a strict prefix of keys
    int reusable(const std::vector<int>& keys, bool allow_reuse, bool with_mtp) const {
        const size_t n = keys.size(), L = e.seq.size();
        if (!allow_reuse || L == 0 || L >= n || (with_mtp && !mtp_ok)) return 0;
        for (size_t i = 0; i < L; ++i) if (live_key(i) != keys[i]) return 0;
        return (int) L;
    }
    // the state holds keys (logits / pred of the last position on the device); returns the reused positions. On cancel
    // the state holds a prefix of keys. S: the prompt with its rope positions and image rows (q4_mm.h).
    int prefill(const std::vector<int>& keys, const q4mm::Seq& S, int reuse, bool with_mtp, const char*& src, PrefixEntry* from = nullptr,
                bool cache_ok = true) {
        const size_t n = keys.size();
        const bool restored = from != nullptr;
        bool from_has_mtp = false;
        src = restored ? "prefix" : (reuse ? "live" : "cold");
        if (restored) {
            from_has_mtp = from->has_mtp;
            if (from->len != reuse) { fprintf(stderr, "prefill: prefix cache length mismatch\n"); exit(1); }
            pc->restore(from);
            from = nullptr;   // restore may be followed by begin(), which can evict entries
            pkeys = keys;
            e.mtp_prompt = with_mtp;
            mtp_ok = e.mtp_on ? (with_mtp && from_has_mtp) : true;
        } else {
            if (!reuse) reset();
            pkeys = keys;
            e.mtp_prompt = with_mtp;
            if (e.mtp_on && !with_mtp) mtp_ok = false;
        }
        if (e.seq.size() < n) {
            PrefixPlan plan;
            if (pc && pc->cap && cache_ok) {
                const int hint = pc->lcp_hint(keys, (int) e.seq.size());
                plan = pc->begin(keys, S.toks, (int) e.seq.size(), (int) n, with_mtp, hint);
            }
            while (e.seq.size() < n) {
                poll();
                if (cancel_cur) break;
                const size_t i = e.seq.size();
                int T = (int) std::min(n - i, (size_t) pf::PF_TMAX);
                if (plan.active()) {
                    const int nc = pc->next_ckpt(plan, (int) i);
                    if (nc < (int) i + T) T = nc - (int) i;
                }
                if (T <= 0) { fprintf(stderr, "prefill: bad chunk %d at %zu\n", T, i); exit(1); }
                bool want_logits = i + T == n;
                if (plan.active() && pc->at_ckpt(plan, (int) (i + T))) want_logits = true;
                if (!e.prefill_handles((int) i, T)) { fprintf(stderr, "prefill: chunk %d at %zu refused\n", T, i); exit(1); }
                e.prefill_seq(S, (int) i, T, want_logits);
                if (plan.active()) pc->after_chunk(plan, (int) i, (int) (i + T));
            }
            if (plan.active()) pc->abort(plan);
        }
        if (restored && e.seq.size() == n) e.head_from_saved();
        e.mtp_prompt = true;
        return reuse;
    }
    // optional server-start warmup (--prefix-warm FILE): prefill a saved prompt into the cache and leave its state
    // parked in the engine (the next prompt that extends it can reuse the live state; any other matches the cache)
    bool warmup_tokens(const std::vector<int>& ids) {
        if (ids.empty()) { fprintf(stderr, "serve: --prefix-warm: empty token file\n"); return false; }
        if ((int) ids.size() >= ctx()) { fprintf(stderr, "serve: --prefix-warm: %zu tokens >= ctx %d\n", ids.size(), ctx()); return false; }
        q4mm::Seq S;
        S.add_tokens(ids);
        const bool with_mtp = e.mtp_on && sp != nullptr;
        const char* src = "cold";
        auto t0 = std::chrono::steady_clock::now();
        prefill(ids, S, 0, with_mtp, src, nullptr);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "serve: warmup %zu tokens in %.2f s, source %s, %s\n", ids.size(), s, src, pc ? pc->json().c_str() : "prefix cache off");
        return true;
    }
    int first_token(Sampler& smp) {
        int x;
        if (smp.temp <= 0.f) CK(cudaMemcpy(&x, e.s.pred, 4, cudaMemcpyDeviceToHost));
        else { CK(cudaDeviceSynchronize()); smp.dists(e.s.logits, 1, e.st, hl, &dd); x = smp.draw(dd); }
        return x;
    }
    void generate(const sj::Value& r) {
        const std::string id = r.str("id");
        std::vector<int> ids; std::string err;
        std::vector<ImgSpan> spans;
        if (!input_ids(r.get("input"), ids, err, &spans)) { error("id", id, "bad_request", err); return; }
        if (ids.empty()) { error("id", id, "bad_request", "empty input"); return; }
        if ((int) ids.size() >= ctx()) { error("id", id, "context_overflow", "prompt of " + std::to_string(ids.size()) + " tokens exceeds ctx"); return; }
        const std::string default_spec = spec_mode == "auto" ? "auto" : spec_mode == "adaptive" ? "adaptive" : "off";
        const std::string spec_req = r.str("speculation", default_spec);
        const bool use_spec = sp && spec_req != "off";
        const int maxn = (int) r.num("max_tokens", 512);
        // If the whole request stays below the sparse-attention threshold, the QSA indexer is dead work (dense
        // attention only).  Its cache rows are not written, so this request neither reuses nor stores prefix-cache
        // state and the engine state is reset afterwards.
        const bool qsa_off = (int) ids.size() + maxn <= IDX_TOPK;
        // the prompt as a mixed sequence; image rows of spans outside the reused prefix from the cache / the tower
        // (before touching the state, so a bad image leaves it as it was)
        const bool allow_cache = r.boolean("cache", true) && !qsa_off;
        const int live_reuse = reusable(ids, allow_cache, use_spec);
        PrefixEntry* from = nullptr;
        int pc_reuse = 0;
        if (pc && allow_cache) {
            from = pc->find(ids, use_spec && e.mtp_on);
            if (from) pc_reuse = from->len;
        }
        const bool from_prefix = pc_reuse > live_reuse;
        const int reuse = from_prefix ? pc_reuse : live_reuse;
        if (!from_prefix) from = nullptr;
        q4mm::Seq S;
        std::vector<std::shared_ptr<q4vis::Image>> held;
        int n_enc = 0, n_hit = 0, n_inprefix = 0; long long img_tokens = 0;
        double enc_s = 0;
        {
            auto te0 = std::chrono::steady_clock::now();
            size_t at = 0;
            for (const ImgSpan& sp : spans) {
                S.add_tokens(ids.data() + at, sp.pos - (int) at);
                img_tokens += sp.rows;
                const float* rows = nullptr;
                if (sp.pos + sp.rows <= reuse) ++n_inprefix;
                else {
                    bool hit = false;
                    auto im = image_rows(sp, hit, err);
                    if (!im) { error("id", id, "bad_image", err); return; }
                    hit ? ++n_hit : ++n_enc;
                    held.push_back(im);
                    rows = im->emb.data();
                }
                S.add_image(rows, sp.gx, sp.gy, q4vis::EMB_DIM);
                at = sp.pos + sp.rows;
            }
            S.add_tokens(ids.data() + at, (int) (ids.size() - at));
            enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        }
        const std::string vis_json = spans.empty() ? std::string("null") :
            sj::Obj().integer("images", (long long) spans.size()).integer("image_tokens", img_tokens).integer("images_encoded", n_enc)
                .integer("images_cached", n_hit).integer("images_in_reused_prefix", n_inprefix).num("encode_s", enc_s).done();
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
        cur_id = id; cur_gen = 0; cancel_cur = false;
        auto t0 = std::chrono::steady_clock::now();
        const char* src = "cold";
        e.ensure_idx_off(qsa_off);
        const int reused = prefill(ids, S, reuse, use_spec, src, from, allow_cache);
        if (pc && allow_cache && !from_prefix) ++pc->misses;
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        if (e.seq.size() < ids.size()) {   // cancelled during the prompt
            emit(sj::Obj().str("ev", "done").str("id", id).str("reason", "cancel").integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                     .str("source", src).integer("prefilled", (long long) e.seq.size() - reused).integer("gen_tokens", 0).num("prefill_s", pf_s + enc_s)
                     .num("decode_s", 0).integer("pos", (long long) e.seq.size()).raw("vision", vis_json).raw("spec", "{\"mode\":\"off\"}").done());
            if (qsa_off) reset();
            cur_id.clear(); ++served;
            return;
        }
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused).str("source", src)
                 .boolean("swa_restored", false).num("prefill_s", pf_s + enc_s).raw("vision", vis_json).done());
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
            sp->mode = spec_req == "auto" ? -1 : spec_req == "adaptive" ? Spec::ADAPT :
                (spec_req.size() == 2 && spec_req[0] == 'k' && spec_req[1] >= '0' && spec_req[1] <= '3') ? spec_req[1] - '0' : -1;
            const int mode_req = sp->mode;
            sp->rounds = sp->drafted = sp->accepted = sp->plain_steps = sp->emitted = 0;
            // the gate learns acceptance only from drafting rounds: once it chooses plain steps it stays there, so
            // estimates from an earlier request must not carry over
            std::copy(acc0, acc0 + Spec::DMAX + 1, sp->acc);
            sp->reset_sacc();
            for (int i = 0; i <= Spec::DMAX; ++i) { sp->adapt_hist[i] = 0; sp->pos_att[i] = sp->pos_acc[i] = 0; }
            sp->suf_calls = sp->suf_rounds = sp->suf_drafted = sp->suf_accepted = 0;
            for (int i = 0; i < 7; ++i) sp->suf_att[i] = sp->suf_acc[i] = sp->suf_depth[i] = 0;
            for (int i = 0; i < 4; ++i) sp->suf_len[i] = 0;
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
                    smp.dists(e.s.logits, 1, e.st, hl, &dd); x = smp.draw(dd);
                }
                go = handle(x);
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", (long long) ids.size() - reused).integer("gen_tokens", cur_gen).num("prefill_s", pf_s + enc_s)
                 .num("decode_s", dc_s).num("prefill_tps", (ids.size() - reused) / std::max(pf_s, 1e-9)).num("decode_tps", cur_gen / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) e.seq.size()).integer("seed", (long long) seed).raw("vision", vis_json).raw("spec", spec_json).done());
        if (qsa_off) reset();
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit(sj::Obj().str("ev", "ready").str("model", "qwen4").integer("ctx", ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", sj::int_array(qwfe::eog_ids())).integer("pid", getpid()).integer("prefill_chunk", pf::PF_TMAX).boolean("vision", vision)
                 .integer("image_max_tokens", vision ? q4vis::token_cap() : 0).num("image_cache_mib", icache_cap / 1048576.0)
                 .num("image_max_mpix", max_mpix).boolean("add_bos", false).raw("speculation", spec_info())
                 .num("prefix_cache_mib", pc ? pc->cap / 1048576.0 : 0.0).done());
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

// q4 serve --model M [--ctx N (32768, <= 1048576)] [--kv f16|fp8|i8|q3|q2 [--kv-idx fmt]] [--spec none|off|auto|adaptive] [--dh-rank F [--dh-n 65536]] [--dh-lo nv4|screen|screen2|screen3|screen4] [--ple F]
//          [--prefix-memory-gib G (2.0; 0 = off)] [--prefix-warm FILE.i32]
//          [--mmproj F [--image-max-tokens N (0 = 4096)] [--image-cache-mb N (512)] [--image-max-mpix N (50)]]
static int cmd_serve(const Args& a) {
    const int proto = dup(1);   // the protocol owns stdout: everything else goes to stderr
    dup2(2, 1);
    FILE* out = fdopen(proto, "w");
    auto t0 = std::chrono::steady_clock::now();
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL), mode = a.str("spec", "none");
    if (mode != "none" && mode != "off" && mode != "auto" && mode != "adaptive") { fprintf(stderr, "--spec: none | off | auto | adaptive\n"); return 1; }
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    const int ctx = (int) a.num("ctx", 32768);
    if (ctx < 256 || ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "--ctx: 256 .. %d\n", qsa::MAX_SEL_CTX); return 1; }
    Engine e;
    set_kv(e, a);
    if (mode != "none") e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), ctx, a.str("ple"));
    e.capture(0);
    Spec* sp = nullptr;
    if (mode != "none") {
        e.capture_verify();
        if (a.has("dh-rank")) e.make_draft_head(a.str("dh-rank"), (int) a.num("dh-n", 65536));
        if (a.has("dh-lo")) {   // low-bit head for the MTP draft step: nv4 (4-bit argmax) | screen (2-bit screen, exact rescore)
            const std::string lo = a.str("dh-lo");
            if (lo == "nv4") e.make_lo_head(1, 0);
            else if (lo == "screen" || lo == "screen2") e.make_lo_head(3, (int) a.num("dh-cap", 512));
            else if (lo == "screen3") e.make_lo_head(4, (int) a.num("dh-cap", 512));
            else if (lo == "screen4") e.make_lo_head(2, (int) a.num("dh-cap", 512));
            else { fprintf(stderr, "dh-lo: nv4|screen|screen2|screen3|screen4\n"); return 1; }
        }
        e.capture_mtp();
        e.capture_round();
        sp = new Spec(e);
        if (a.has("adapt-thr")) { sp->adapt_thr = atof(a.str("adapt-thr").c_str()); sp->thr_set = true; }
        sp->calibrate();
        if (mode == "adaptive") fprintf(stderr, "serve: speculation adaptive (greedy acceptance-gated confidence stop; sampled cap 6 floor %.3f; DMAX %d)\n",
                                        sp ? sp->stop_floor_sample : 0.0, Spec::DMAX);
    }
    e.reset();
    const double pfx_gib = atof(a.str("prefix-memory-gib", "2.0").c_str());
    if (!(pfx_gib >= 0.0)) { fprintf(stderr, "--prefix-memory-gib: must be >= 0\n"); return 1; }
    std::unique_ptr<PrefixCache> pfx;
    if (pfx_gib > 0) pfx = std::make_unique<PrefixCache>(e, (size_t) (pfx_gib * 1073741824.0));
    if (pfx) fprintf(stderr, "serve: prefix cache %.2f GiB (%.1f MiB per interval checkpoint, block %d tokens)\n",
                     pfx_gib, pfx->entry_bytes / 1048576.0, PFX_BLOCK);
    Server srv(e, sp, out, mode, pfx.get());
    if (a.has("prefix-warm")) {
        auto wt = read_i32(a.str("prefix-warm"));
        if (!srv.warmup_tokens(wt)) return 1;
    }
    if (a.has("mmproj") && a.str("mmproj") != "none") {
        if (!q4vis::init(a.str("mmproj").c_str(), (int) a.num("image-max-tokens", 0))) return 1;
        srv.vision = true;
        srv.icache_cap = (size_t) (atof(a.str("image-cache-mb", "512").c_str()) * 1048576.0);
        srv.max_mpix = atof(a.str("image-max-mpix", "50").c_str());
        fprintf(stderr, "serve: vision on (image cap %d tokens, embedding cache %.0f MiB, max %.0f MP)\n", q4vis::token_cap(),
                srv.icache_cap / 1048576.0, srv.max_mpix);
    }
    srv.run(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
