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
// Concurrent mode (--agents N > 1): the MTP state (scratch, hprev/hin, the three graphs) and the gate are per session
// (STATUS-concurrent.md, "Speculation (per session)"). A request may speculate only while it is the only decoder; its
// prompt fills the MTP rows when it is admitted alone, and the first plain step ends its speculation for good.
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
    std::string spec_mode;       // --spec: none (MTP not loaded) | off | auto (the request default)
    Sampler own;                 // sampler of plain steps
    float* hl = nullptr;         // pinned [VOCAB] logits (sampled plain steps)
    std::vector<std::pair<float, int>> dd;
    bool mtp_ok = true;          // MTP rows + hprev cover the live sequence
    std::string cur_id; int cur_gen = 0; long long served = 0;
    std::deque<sj::Value> pending;
    bool cancel_cur = false;
    double acc0[Spec::DMAX + 1] = {};   // the gate's prior acceptance estimates, restored for every request
    // ---- concurrent mode (--agents N): one request per session, round-robin rounds (run_conc below)
    int agents = 1, pf_slice = 128;
    bool batch_on = true;
    bool pf_batch_on = true;   // several sessions' prompt slices through one chunk pass (--pf-batch 0 disables)
    const bool dbg = getenv("Q4_CONC_DBG") != nullptr;
    double t_dbg0 = 0;   // run_conc start, for the dlog timeline
    void dlog(const char* f, ...) {
        if (!dbg) return;
        if (t_dbg0 == 0) t_dbg0 = now_s();
        fprintf(stderr, "[%8.3f] ", now_s() - t_dbg0);
        va_list ap; va_start(ap, f); vfprintf(stderr, f, ap); va_end(ap); fputc('\n', stderr); fflush(stderr);
    }
    struct Req {
        std::string id, src = "cold", vis_json = "null", spec_json = "{\"mode\":\"off\"}", reason = "length";
        std::vector<int> ids, stop;
        q4mm::Seq S;
        std::vector<std::shared_ptr<q4vis::Image>> held;
        Sampler smp;
        std::vector<std::pair<float, int>> dd;
        bool ignore_eos = false;
        int maxn = 0, reuse = 0, gen = 0, sid = -1, x = -1;
        bool pf_done = false, cancel = false, done = false;
        bool mtp_rows = false;   // this prompt fills the MTP rows (only when the request is alone at admission)
        bool spec_ok = false;    // may keep speculating: MTP rows cover every live position (a plain step clears it)
        int spec_rounds = 0;     // speculation rounds run for this request (reported in the done event)
        std::string spec_req = "off";
        qwfe::Utf8Stream u8;
        uint64_t seed = 1;
        double t_req = 0, t_pf0 = 0, t_pf = 0, prefill_s = 0;   // host seconds / reported prefill time
    };
    std::list<Req> act;                 // live requests, the front one is what status reports as current
    std::vector<int> free_sess;
    std::vector<std::unique_ptr<Spec>> spec_agent;   // concurrent mode: one gate / sampler state per session
    std::vector<std::vector<int>> spkeys;   // per session: keys of the live prompt (images) for prefix reuse
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    int seq_len(int sid) const {
        if (sid == e.loaded) return (int) e.seq.size();
        const int w = e.where[sid];
        return w >= 0 ? (int) e.sess[w].seq.size() : 0;
    }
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
        const int cur_gen_ = agents > 1 ? (act.empty() ? 0 : act.front().gen) : cur_gen;
        const long long pos_ = agents > 1 ? (act.empty() ? 0 : seq_len(act.front().sid)) : (long long) e.seq.size();
        const int nact = agents > 1 ? (int) act.size() : 0;
        emit(sj::Obj().str("ev", "status").str("rid", rid).boolean("busy", agents > 1 ? !act.empty() : !cur_id.empty())
                 .str("current", agents > 1 ? (act.empty() ? std::string() : act.front().id) : cur_id).integer("gen_tokens", cur_gen_)
                 .integer("pos", pos_).integer("ctx", ctx()).integer("queued", (long long) pending.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0).boolean("vision", vision)
                 .raw("image_cache", cache_json()).raw("speculation", spec_info()).raw("checkpoints", "[]")
                 .integer("agents", agents).integer("active", nact).done());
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
            if (agents > 1) {   // concurrent: the current request, or by id, active or still queued
                const std::string cid = act.empty() ? std::string() : act.front().id;
                for (auto& q : act) if (q.sid >= 0 && (id.empty() ? q.id == cid : q.id == id)) q.cancel = true;
                for (auto it = pending.begin(); it != pending.end(); ++it)
                    if (it->str("op") == "generate" && it->str("id") == id) { pending.erase(it); break; }
                return true;
            }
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
    // --------------------------------------------------------------------------------------- concurrent mode
    // prefix reuse against one session's live sequence (same rule as reusable(): the live keys are a strict prefix)
    int sp_reuse(int sid, const std::vector<int>& keys, bool allow) const {
        if (!allow) return 0;
        const std::vector<int>& live = sid == e.loaded ? e.seq : e.sess[e.where[sid]].seq;
        const size_t L = live.size(), n = keys.size();
        if (L == 0 || L >= n) return 0;
        const std::vector<int>& pk = spkeys[sid];
        for (size_t i = 0; i < L; ++i) { const int k = i < pk.size() ? pk[i] : live[i]; if (k != keys[i]) return 0; }
        return (int) L;
    }
    void give_back(Req& q) { if (q.sid >= 0) { free_sess.push_back(q.sid); q.sid = -1; } }
    // tokenize + images + sampling parameters, bind a session, reset the state or keep the reusable prefix
    bool begin(Req& q, const sj::Value& r) {
        q.id = r.str("id");
        std::vector<ImgSpan> spans;
        std::string err;
        if (!input_ids(r.get("input"), q.ids, err, &spans)) { error("id", q.id, "bad_request", err); return false; }
        if (q.ids.empty()) { error("id", q.id, "bad_request", "empty input"); return false; }
        if ((int) q.ids.size() >= ctx()) {
            error("id", q.id, "context_overflow", "prompt of " + std::to_string(q.ids.size()) + " tokens exceeds ctx");
            return false;
        }
        if (free_sess.empty()) { error("id", q.id, "bad_request", "no free session"); return false; }
        q.sid = free_sess.front();
        free_sess.erase(free_sess.begin());
        dlog("begin %s sid %d prompt %zu", q.id.c_str(), q.sid, q.ids.size());
        q.t_req = q.t_pf0 = now_s();
        e.select(q.sid);
        q.reuse = sp_reuse(q.sid, q.ids, r.boolean("cache", true));
        q.src = q.reuse ? "live" : "cold";
        // the prompt as a mixed sequence; image rows outside the reused prefix come from the cache / the tower
        int n_enc = 0, n_hit = 0, n_inprefix = 0;
        long long img_tokens = 0;
        {
            size_t at = 0;
            for (const ImgSpan& sp : spans) {
                q.S.add_tokens(q.ids.data() + at, sp.pos - (int) at);
                img_tokens += sp.rows;
                const float* rows = nullptr;
                if (sp.pos + sp.rows <= q.reuse) ++n_inprefix;
                else {
                    bool hit = false;
                    auto im = image_rows(sp, hit, err);
                    if (!im) { error("id", q.id, "bad_image", err); give_back(q); return false; }
                    hit ? ++n_hit : ++n_enc;
                    q.held.push_back(im);
                    rows = im->emb.data();
                }
                q.S.add_image(rows, sp.gx, sp.gy, q4vis::EMB_DIM);
                at = sp.pos + sp.rows;
            }
            q.S.add_tokens(q.ids.data() + at, (int) (q.ids.size() - at));
        }
        q.vis_json = spans.empty() ? std::string("null") :
            sj::Obj().integer("images", (long long) spans.size()).integer("image_tokens", img_tokens).integer("images_encoded", n_enc)
                .integer("images_cached", n_hit).integer("images_in_reused_prefix", n_inprefix).num("encode_s", 0.0).done();
        q.smp.temp = (float) r.num("temperature", 0);
        q.smp.top_k = (int) r.num("top_k", 0);
        if (q.smp.top_k < 0 || q.smp.top_k >= VOCAB) q.smp.top_k = 0;
        q.smp.top_p = (float) r.num("top_p", 1);
        if (!(q.smp.top_p > 0.f && q.smp.top_p <= 1.f)) q.smp.top_p = 1.f;
        q.seed = r.has("seed") ? (uint64_t) r.num("seed", 1) : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        q.smp.rng.seed(q.seed);
        for (const auto& v : r.get("stop_ids").a) q.stop.push_back((int) v.n);
        q.ignore_eos = r.boolean("ignore_eos", false);
        q.maxn = (int) r.num("max_tokens", 512);
        if (!q.reuse) e.reset();
        spkeys[q.sid] = q.ids;
        // Speculation (concurrent mode): the MTP rows of the prompt are filled by this request's prefill slices, so a
        // request may speculate only if it is alone when it starts (a cold prompt: a reused prefix's rows are not ours).
        // The first plain step clears spec_ok: a plain step does not write the MTP row of its position, so the rows
        // would no longer cover the live sequence.
        q.spec_req = r.str("speculation", spec_mode == "auto" ? "auto" : "off");
        q.mtp_rows = sp && e.mtp_on && q.reuse == 0 && q.spec_req != "off" && act.size() == 1 && pending.empty();
        q.spec_ok = q.mtp_rows;
        q.spec_rounds = 0;
        if (q.spec_ok) {
            Spec* s = spec_agent[q.sid].get();
            s->smp.temp = q.smp.temp; s->smp.top_k = q.smp.top_k; s->smp.top_p = q.smp.top_p;
            s->smp.rng.seed(q.seed);
            s->rounds = s->drafted = s->accepted = s->plain_steps = s->emitted = 0;
            std::copy(acc0, acc0 + Spec::DMAX + 1, s->acc);
        }
        return true;
    }
    // one prefill slice (chunks of the shared chunk path); true when the prompt is in
    bool pf_step(Req& q, int budget) {
        e.select(q.sid);
        const int n = (int) q.ids.size();
        const int i0 = (int) e.seq.size();
        if (i0 >= n) return true;
        const int T = (int) std::min<size_t>(n - i0, (size_t) budget);
        if (!e.prefill_handles(i0, T)) { q.reason = "context"; q.done = true; return true; }
        dlog("prefill %s sid %d [%d, %d)", q.id.c_str(), q.sid, i0, i0 + T);
        e.mtp_prompt = q.mtp_rows;
        e.prefill_seq(q.S, i0, T, i0 + T == n);
        e.mtp_prompt = true;
        return e.seq.size() >= (size_t) n;
    }
    // rows this request absorbs in this round: its slice budget, at most `room` rows of the chunk
    int pf_rows(const Req& q, int room) const {
        const int i0 = seq_len(q.sid), n = (int) q.ids.size();
        const int budget = act.size() > 1 ? pf_slice : pf::PF_TMAX;
        return std::max(0, std::min(std::min(n - i0, budget), room));
    }
    // a slice that needs the single-session path: image rows, or rows past the QSA selection threshold
    bool pf_solo(const Req& q, int T) const {
        const int i0 = seq_len(q.sid);
        for (int t = 0; t < T; ++t) if (q.S.rowp[i0 + t]) return true;
        return (i0 + T) / KPOOL > IDX_TOPB;
    }
    bool handle(Req& q, int t) {   // emit t; false: the generation ends here
        ++q.gen;
        const bool is_stop = std::find(q.stop.begin(), q.stop.end(), t) != q.stop.end() || (!q.ignore_eos && qwfe::is_eog(t));
        if (is_stop) {
            emit(sj::Obj().str("ev", "tok").str("id", q.id).integer("t", t).str("s", q.u8.flush()).boolean("sp", true).boolean("final", true).done());
            q.reason = "stop";
            return false;
        }
        emit(sj::Obj().str("ev", "tok").str("id", q.id).integer("t", t).str("s", q.u8.push(qwfe::piece(t))).boolean("sp", qwfe::is_control(t)).done());
        if (q.gen >= q.maxn) { q.reason = "length"; return false; }
        return true;
    }
    void finish(Req& q, const char* why) {
        const double t = now_s();
        const double dc = std::max(0.0, t - q.t_pf);
        std::string spec_json = "{\"mode\":\"off\"}";
        if (q.spec_rounds && q.sid >= 0 && q.sid < (int) spec_agent.size() && spec_agent[q.sid]) {
            Spec* s = spec_agent[q.sid].get();
            char b[320];
            snprintf(b, sizeof b, "{\"mode\":\"%s\",\"drafter\":\"mtp\",\"rounds\":%ld,\"plain_steps\":%ld,\"drafted\":%ld,"
                     "\"accepted\":%ld,\"accept_rate\":%.4f,\"tokens_per_round\":%.3f}", q.spec_req.c_str(), s->rounds, s->plain_steps,
                     s->drafted, s->accepted, (double) s->accepted / std::max(1L, s->drafted),
                     (double) s->emitted / std::max(1L, s->rounds));
            spec_json = b;
        }
        const int pref = std::max(0, seq_len(q.sid) - q.reuse);
        emit(sj::Obj().str("ev", "done").str("id", q.id).str("reason", why).integer("prompt_tokens", (long long) q.ids.size())
                 .integer("reused", q.reuse).str("source", q.src).integer("prefilled", pref).integer("gen_tokens", q.gen)
                 .num("prefill_s", q.prefill_s).num("decode_s", dc).num("prefill_tps", pref / std::max(q.prefill_s, 1e-9))
                 .num("decode_tps", std::max(q.gen - 1, 0) / std::max(dc, 1e-9)).integer("pos", seq_len(q.sid))
                 .integer("seed", (long long) q.seed).raw("vision", q.vis_json).raw("spec", spec_json).done());
        give_back(q);
        ++served;
        q.done = true;
    }
    void first_req(Req& q, int r = 0) {   // the prompt is in: report it and take the first token (logits row r)
        e.select(q.sid);
        q.prefill_s = now_s() - q.t_pf0;
        emit(sj::Obj().str("ev", "prefill").str("id", q.id).integer("prompt_tokens", (long long) q.ids.size()).integer("reused", q.reuse)
                 .str("source", q.src).boolean("swa_restored", false).num("prefill_s", q.prefill_s).raw("vision", q.vis_json).done());
        q.t_pf = now_s();
        q.pf_done = true;
        dlog("first %s sid %d", q.id.c_str(), q.sid);
        q.x = first_token_at(q.smp, r);
        const bool go = q.maxn > 0 && handle(q, q.x);
        if (!go) finish(q, q.reason.c_str());
    }
    bool decode_one(Req& q) {
        q.spec_ok = false;   // a plain step does not write the MTP row of its position
        e.select(q.sid);
        if ((int) e.seq.size() >= ctx()) { q.reason = "context"; return false; }
        e.step_tok(q.x);
        int y;
        if (q.smp.temp <= 0.f) {
            CK(cudaMemcpyAsync(hl, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            y = *(int*) hl;
        } else {
            q.smp.dists(e.s.logits, 1, e.st, hl, &q.dd);
            y = q.smp.draw(q.dd);
        }
        q.x = y;
        return handle(q, y);
    }
    // R independent sequences, one pass over the weights (Engine::batch_step); attention / GDN per row
    void batch_decode(const std::vector<Req*>& ds) {
        const int R = (int) ds.size();
        for (int r = 0; r < R; ++r) ds[r]->spec_ok = false;   // a batched plain step leaves the MTP rows stale
        e.unload();
        SessionState* ss[RMAX] = {};
        int toks[RMAX] = {}, poses[RMAX] = {};
        for (int r = 0; r < R; ++r) {
            ss[r] = e.slot_of(ds[r]->sid);
            if (!ss[r]) { fprintf(stderr, "batch_decode: session %d has no slot\n", ds[r]->sid); exit(1); }
            toks[r] = ds[r]->x;
            poses[r] = (int) ss[r]->seq.size();
        }
        dlog("batch R=%d pos %d %d %d %d", R, poses[0], R > 1 ? poses[1] : 0, R > 2 ? poses[2] : 0, R > 3 ? poses[3] : 0);
        e.batch_step(ss, toks, poses, R);
        int pred[RMAX] = {};
        bool greedy = true;
        for (int r = 0; r < R; ++r) greedy &= ds[r]->smp.temp <= 0.f;
        if (greedy) {
            CK(cudaMemcpyAsync(pred, e.s.pred, (size_t) R * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        } else {
            for (int r = 0; r < R; ++r) {
                if (ds[r]->smp.temp <= 0.f) {
                    CK(cudaMemcpyAsync(pred + r, e.s.pred + r, 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                } else {   // sampled row: its logits through the host sampler (the device pre-filter is per temperature)
                    CK(cudaMemcpyAsync(hl, e.s.logits + (size_t) r * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    ds[r]->smp.dist(hl, ds[r]->dd);
                    pred[r] = ds[r]->smp.draw(ds[r]->dd);
                }
            }
        }
        for (int r = 0; r < R; ++r) {   // the batch step wrote the scratch positions; keep the sessions' own in sync
            int p1[2] = {poses[r] + 1, poses[r] + 1 + ss[r]->rdelta};
            CK(cudaMemcpyAsync(ss[r]->dpos, p1, 4, cudaMemcpyHostToDevice, e.st));
            CK(cudaMemcpyAsync(ss[r]->drpos, p1 + 1, 4, cudaMemcpyHostToDevice, e.st));
        }
        CK(cudaStreamSynchronize(e.st));
        for (int r = 0; r < R; ++r) {
            ds[r]->x = pred[r];
            if (!handle(*ds[r], pred[r])) finish(*ds[r], ds[r]->reason.c_str());
        }
    }
    // one speculation round for a request whose MTP rows cover every live position (it is the only decoder)
    void spec_round(Req& q) {
        Spec* s = spec_agent[q.sid].get();
        e.select(q.sid);
        const int p = (int) e.seq.size();
        if (p >= ctx()) { finish(q, "context"); return; }
        const int mode_req = q.spec_req == "auto" ? -1 : (q.spec_req.size() == 2 && q.spec_req[0] == 'k' && q.spec_req[1] >= '0' && q.spec_req[1] <= '3') ? q.spec_req[1] - '0' : -1;
        s->mode = p + RMAX > ctx() ? 0 : mode_req;   // near the end of the context: plain rounds
        std::vector<int> outv;
        int x = q.x;
        s->round(x, outv);
        q.x = x;
        ++q.spec_rounds;
        dlog("spec %s sid %d pos %d -> %d tokens", q.id.c_str(), q.sid, p, (int) outv.size());
        for (int t : outv) if (!handle(q, t)) { finish(q, q.reason.c_str()); return; }
    }
    void sweep() { for (auto it = act.begin(); it != act.end();) it = it->done ? act.erase(it) : std::next(it); }
    void admit() {
        for (auto it = pending.begin(); it != pending.end();) {
            const std::string op = it->str("op");
            if (op == "quit") { emit("{\"ev\":\"bye\"}"); fflush(nullptr); _exit(0); }
            if (op == "reset") { for (int i = 0; i < agents; ++i) e.reset_session(i); it = pending.erase(it); continue; }
            if (op != "generate") { error("rid", it->str("rid"), "bad_request", "unknown op " + op); it = pending.erase(it); continue; }
            ++it;
        }
        while (!pending.empty() && !free_sess.empty()) {   // FIFO admission into the free sessions
            sj::Value r = pending.front();
            pending.pop_front();
            act.emplace_back();
            if (!begin(act.back(), r)) act.pop_back();
        }
    }
    // one round's prompt work. The requests still absorbing their prompts give one slice each, and up to RMAX of those
    // slices go through one pass of the weight kernels (Engine::prefill_multi): the chunk's rows are the slices back to
    // back, so a round now absorbs four prompts at once instead of serializing them. A slice with image rows or past the
    // QSA selection threshold goes alone through the old single-session chunk path (the front request gets it first).
    void round() {
        dlog("round act %zu pending %zu", act.size(), pending.size());
        for (auto it = act.begin(); it != act.end();) {   // cancelled requests end here
            if (it->cancel) { finish(*it, "cancel"); it = act.erase(it); }
            else ++it;
        }
        if (act.empty()) return;
        std::vector<Req*> pfq;
        for (auto& q : act) if (!q.pf_done && !q.done) pfq.push_back(&q);
        if (!pfq.empty()) {
            Req* q0 = pfq[0];
            const int T0 = pf_rows(*q0, pf::PF_TMAX);
            if (pfq.size() < 2 || !pf_batch_on || pf_solo(*q0, T0)) {
                if (pf_step(*q0, act.size() > 1 ? pf_slice : pf::PF_TMAX)) {
                    if (q0->done) finish(*q0, q0->reason.c_str());
                    else first_req(*q0);
                }
            } else {
                e.unload();   // the batched chunk writes every session's slot, so all of them must be there
                Engine::PfIn in[RMAX];
                int k = 0, rows = 0;
                for (Req* q : pfq) {
                    if (k >= RMAX) break;
                    const int i0 = seq_len(q->sid), n = (int) q->ids.size();
                    const int T = pf_rows(*q, pf::PF_TMAX - rows);
                    if (T <= 0 || pf_solo(*q, T)) break;
                    in[k].sid = q->sid; in[k].toks = q->ids.data() + i0; in[k].n = T; in[k].last = (i0 + T == n);
                    rows += T; ++k;
                }
                if (k < 2) {   // nothing to combine after the checks: the ordinary single-session slice
                    if (pf_step(*q0, act.size() > 1 ? pf_slice : pf::PF_TMAX)) {
                        if (q0->done) finish(*q0, q0->reason.c_str());
                        else first_req(*q0);
                    }
                } else {
                    dlog("prefill batch %d slices %d rows", k, rows);
                    e.prefill_multi(in, k);
                    for (int g = 0, r = 0; g < k; ++g) {
                        if (!in[g].last) continue;
                        first_req(*pfq[g], r++);
                    }
                }
            }
        }
        dlog("prefill end");
        sweep();
        std::vector<Req*> ds;
        for (auto& q : act) if (q.pf_done && !q.done) ds.push_back(&q);
        if (ds.size() == 1 && ds[0]->spec_ok && !spec_agent.empty()) {
            spec_round(*ds[0]);
        } else if (ds.size() >= 2 && batch_on) {
            if (ds.size() > RMAX) ds.resize(RMAX);
            batch_decode(ds);
        } else {
            for (Req* q : ds) if (!decode_one(*q)) finish(*q, q->reason.c_str());
        }
        dlog("decode end");
        sweep();
    }
    void emit_ready(double load_s) {
        emit(sj::Obj().str("ev", "ready").str("model", "qwen4").integer("ctx", ctx()).integer("vocab", VOCAB).num("load_s", load_s)
                 .raw("eog", sj::int_array(qwfe::eog_ids())).integer("pid", getpid()).integer("prefill_chunk", pf::PF_TMAX)
                 .boolean("vision", vision).integer("image_max_tokens", vision ? q4vis::token_cap() : 0)
                 .num("image_cache_mib", icache_cap / 1048576.0).num("image_max_mpix", max_mpix).boolean("add_bos", false)
                 .raw("speculation", spec_info()).integer("agents", agents).integer("batch", batch_on ? 1 : 0).done());
    }
    void run_conc(double load_s) {
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit_ready(load_s);
        spkeys.assign(agents, {});
        for (int i = 0; i < agents; ++i) free_sess.push_back(i);
        if (sp) {   // one gate and sampler per session; the costs are the ones calibrated once at startup
            for (int i = 0; i < agents; ++i) {
                auto s = std::make_unique<Spec>(e);
                s->t_plain = sp->t_plain; s->t_draft = sp->t_draft; s->t_catch = sp->t_catch; s->t_commit = sp->t_commit;
                for (int r = 0; r <= RMAX; ++r) s->t_ver[r] = sp->t_ver[r];
                s->n_sel = sp->n_sel; s->n_att = sp->n_att;
                for (int k = 0; k < Spec::NSELP; ++k) { s->sel_pos[k] = sp->sel_pos[k]; s->sel_ms[k] = sp->sel_ms[k]; }
                std::copy(sp->acc, sp->acc + Spec::DMAX + 1, s->acc);
                spec_agent.push_back(std::move(s));
            }
        }
        for (;;) {
            poll();
            admit();
            if (act.empty() && pending.empty()) {
                std::string line;
                if (!lq.pop(line, true)) { fflush(nullptr); _exit(0); }   // EOF
                sj::Value r; std::string err;
                if (!sj::parse(line, r, err)) { error("rid", "", "bad_json", err); continue; }
                if (!immediate(r)) pending.push_back(r);
                continue;
            }
            round();
        }
    }
    // reuse decision: the live keys are a strict prefix of keys
    int reusable(const std::vector<int>& keys, bool allow_reuse, bool with_mtp) const {
        const size_t n = keys.size(), L = e.seq.size();
        if (!allow_reuse || L == 0 || L >= n || (with_mtp && !mtp_ok)) return 0;
        for (size_t i = 0; i < L; ++i) if (live_key(i) != keys[i]) return 0;
        return (int) L;
    }
    // the state holds keys (logits / pred of the last position on the device); returns the reused positions. On cancel
    // the state holds a prefix of keys. S: the prompt with its rope positions and image rows (q4_mm.h).
    int prefill(const std::vector<int>& keys, const q4mm::Seq& S, int reuse, bool with_mtp, const char*& src) {
        const size_t n = keys.size();
        src = reuse ? "live" : "cold";
        if (!reuse) reset();
        pkeys = keys;
        e.mtp_prompt = with_mtp;
        if (e.mtp_on && !with_mtp) mtp_ok = false;
        while (e.seq.size() < n) {
            poll();
            if (cancel_cur) break;
            const size_t i = e.seq.size();
            const int T = (int) std::min(n - i, (size_t) pf::PF_TMAX);
            if (!e.prefill_handles((int) i, T)) { fprintf(stderr, "prefill: chunk %d at %zu refused\n", T, i); exit(1); }
            e.prefill_seq(S, (int) i, T, i + T == n);
        }
        e.mtp_prompt = true;
        return reuse;
    }
    int first_token_at(Sampler& smp, int r) {   // first token of logits row r (a batched prefill's completing slice)
        int x;
        if (smp.temp <= 0.f) CK(cudaMemcpy(&x, e.s.pred + r, 4, cudaMemcpyDeviceToHost));
        else { CK(cudaDeviceSynchronize()); smp.dists(e.s.logits + (size_t) r * VOCAB, 1, e.st, hl, &dd); x = smp.draw(dd); }
        return x;
    }
    int first_token(Sampler& smp) { return first_token_at(smp, 0); }
    void generate(const sj::Value& r) {
        const std::string id = r.str("id");
        std::vector<int> ids; std::string err;
        std::vector<ImgSpan> spans;
        if (!input_ids(r.get("input"), ids, err, &spans)) { error("id", id, "bad_request", err); return; }
        if (ids.empty()) { error("id", id, "bad_request", "empty input"); return; }
        if ((int) ids.size() >= ctx()) { error("id", id, "context_overflow", "prompt of " + std::to_string(ids.size()) + " tokens exceeds ctx"); return; }
        const std::string spec_req = r.str("speculation", spec_mode == "auto" ? "auto" : "off");
        const bool use_spec = sp && spec_req != "off";
        // the prompt as a mixed sequence; image rows of spans outside the reused prefix from the cache / the tower
        // (before touching the state, so a bad image leaves it as it was)
        const int reuse = reusable(ids, r.boolean("cache", true), use_spec);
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
        const int maxn = (int) r.num("max_tokens", 512);
        cur_id = id; cur_gen = 0; cancel_cur = false;
        auto t0 = std::chrono::steady_clock::now();
        const char* src = "cold";
        const int reused = prefill(ids, S, reuse, use_spec, src);
        auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        if (e.seq.size() < ids.size()) {   // cancelled during the prompt
            emit(sj::Obj().str("ev", "done").str("id", id).str("reason", "cancel").integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                     .str("source", src).integer("prefilled", (long long) e.seq.size() - reused).integer("gen_tokens", 0).num("prefill_s", pf_s + enc_s)
                     .num("decode_s", 0).integer("pos", (long long) e.seq.size()).raw("vision", vis_json).raw("spec", "{\"mode\":\"off\"}").done());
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
                    smp.dists(e.s.logits, 1, e.st, hl, &dd); x = smp.draw(dd);
                }
                go = handle(x);
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        const double dc_s = std::chrono::duration<double>(t2 - t1).count();
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", (long long) ids.size()).integer("reused", reused)
                 .str("source", src).integer("prefilled", (long long) ids.size() - reused).integer("gen_tokens", cur_gen).num("prefill_s", pf_s + enc_s)
                 .num("decode_s", dc_s).num("prefill_tps", (ids.size() - reused) / std::max(pf_s, 1e-9)).num("decode_tps", std::max(cur_gen - 1, 0) / std::max(dc_s, 1e-9))
                 .integer("pos", (long long) e.seq.size()).integer("seed", (long long) seed).raw("vision", vis_json).raw("spec", spec_json).done());
        cur_id.clear(); ++served;
    }
    void run(double load_s) {
        if (agents > 1) { run_conc(load_s); return; }
        std::thread rd([&] { lq.reader(); });
        rd.detach();
        emit_ready(load_s);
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

// q4 serve --model M [--ctx N (32768, <= 262144)] [--spec none|off|auto] [--dh-rank F [--dh-n 65536]] [--ple F]
//          [--agents N (1: one sequence at a time; 2..4: N sessions, round-robin, batched decode)]
//          [--pf-slice N (128: prompt tokens per round while several requests are active)] [--batch 0|1]
//          [--pf-batch 0|1 (1: the round's slices of several sessions in one chunk pass; 0: one at a time)]
//          [--mmproj F [--image-max-tokens N (0 = 4096)] [--image-cache-mb N (512)] [--image-max-mpix N (50)]]
static int cmd_serve(const Args& a) {
    const int proto = dup(1);   // the protocol owns stdout: everything else goes to stderr
    dup2(2, 1);
    FILE* out = fdopen(proto, "w");
    auto t0 = std::chrono::steady_clock::now();
    apply_flags(a);
    const std::string model = a.str("model", DEF_MODEL);
    std::string mode = a.str("spec", "none");
    const int agents = (int) a.num("agents", 1);
    if (mode != "none" && mode != "off" && mode != "auto") { fprintf(stderr, "--spec: none | off | auto\n"); return 1; }
    if (agents < 1 || agents > RMAX) { fprintf(stderr, "--agents: 1 .. %d\n", RMAX); return 1; }
    if (!qwfe::init(model.c_str())) { fprintf(stderr, "tokenizer: cannot load %s\n", model.c_str()); return 1; }
    const int ctx = (int) a.num("ctx", 32768);
    if (ctx < 256 || ctx > qsa::MAX_SEL_CTX) { fprintf(stderr, "--ctx: 256 .. %d\n", qsa::MAX_SEL_CTX); return 1; }
    Engine e;
    if (mode != "none") e.load_mask = ALL_LAYERS;
    e.init(model.c_str(), ctx, a.str("ple"));
    if (agents > 1) {
        int n_att = 0;   // the attention layers of a state set (10, plus the MTP layer when the MTP block is loaded)
        for (int il = 0; il < NL + (e.mtp_on ? 1 : 0); ++il) n_att += is_attn(il);
        const size_t per = (size_t) e.max_ctx * ((size_t) n_att * (ATT_KV * ATT_D * 2 * 2 + IDX_D * 4 + IDX_D) + sizeof(int4))
                         + (size_t) NL * (GDN_S_BYTES + GDN_CONV_BYTES) + (size_t) PLE_RING * HCD * 4;
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        if (per * (size_t) (agents - 1) + (size_t) 2 * (1u << 30) > fr) {
            fprintf(stderr, "serve: --agents %d at ctx %d needs %.1f GB of session state, %.1f GB free\n", agents, ctx,
                    per * (double) (agents - 1) / 1e9, fr / 1e9);
            return 1;
        }
        e.init_agents(agents);
        e.capture_agents();
    } else {
        e.capture(0);
    }
    Spec* sp = nullptr;
    if (mode != "none") {
        if (agents == 1) e.capture_verify();
        if (a.has("dh-rank")) e.make_draft_head(a.str("dh-rank"), (int) a.num("dh-n", 65536));
        if (agents == 1) e.capture_mtp();
        else e.capture_agents_spec();   // one verify + two MTP graphs per session (after the draft head)
        sp = new Spec(e);
        sp->calibrate();
    }
    e.reset();
    Server srv(e, sp, out, mode);
    srv.agents = agents;
    srv.pf_slice = (int) std::max(1L, a.num("pf-slice", 128));
    srv.batch_on = a.num("batch", 1) != 0;
    srv.pf_batch_on = a.num("pf-batch", 1) != 0;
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
