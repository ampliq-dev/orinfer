// serve.cuh — `orinfer <model.gguf> serve [--ctx N] [--ckpts N] [--snap-every N]`
//
// A resident engine process: the model is loaded once, then driven by JSON lines on stdin; events go out
// as JSON lines on stdout. All logging goes to stderr (fd 1 is re-pointed at stderr at startup, so stray
// printf()s from the engine cannot corrupt the protocol). The protocol is documented in serve/README.md.
//
// Included by ink_engine.cu after the Engine definition (same translation unit, so Engine stays internal), and after
// vision.h / mm.h.
//
// Prefix reuse. The engine records the token at every position whose state is valid (`kv`). The model's
// per-sequence state is: full-attention KV (position p at row p, never overwritten by other positions),
// the sliding-window KV ring (position p at row p % SWA_RING; a query reads the last NSWA positions) and
// the short-conv ring (last CONV_RING positions of four channels per slot). A new prompt can start from:
//   - the live state, when the prompt extends kv exactly;
//   - a checkpoint at position P: a snapshot of the conv ring (5 MiB) and, for "prompt" checkpoints taken at
//     the end of every prefill, also of the SWA window [P-NSWA, P) (168 MiB) and the logits at P. It is
//     valid while kv[0, P) still equals the checkpoint's tokens (so the full-attention rows are intact) and
//     the SWA window is either still in the ring or in the snapshot;
//   - "decode" checkpoints (conv only) every --snap-every generated positions, usable while their SWA
//     window is still in the ring (within SWA_RING - NSWA = 2048 positions of the newest write).
// Only the suffix after the restored position is prefilled.
//
// Speculative decoding (spec.cuh). Generation runs through Spec::generate in both modes ("speculation": "auto" =
// DSpark drafts verified by the decode arithmetic, "off" = plain decode steps); sampling is the GPU sampler in both
// (spec_sample.cuh), with min_p, logit_bias and presence / frequency penalties applied on the GPU. The drafter's
// context rows are positional like the full-attention KV: rows [0, sp.inj_upto) belong to kv. Every path that
// truncates kv (cold start, checkpoint restore, reset) rewinds inj_upto; every prefill chunk is injected as it is
// written; the end of a request injects the generated tail, so inj_upto == kv.size() between requests and any
// valid checkpoint (P <= kv.size()) finds its drafter rows in place. Prompt checkpoints also keep the drafter's
// Markov context (E floats) for a restore that is not followed by a prefill. Verify calls write K/V for rejected
// rows beyond the state; their SWA ring rows are marked as holding no position (ring_pos = -1).
//
// Images. An input segment {"image": {"data": BASE64, "sha256": HEX, "max_tokens": N}} becomes `rows` embedding
// positions (rows from the image header and the size policy in vision.h). Every position has an int key in kv: a
// token id (>= 0) or, for row r of an image, -1 - (iid * KEY_ROWS + r), where iid is a small id assigned once per
// (image hash, encoding settings). Prefix reuse therefore compares image spans by hash, exactly like tokens.
// Embeddings live in a bounded LRU cache in host memory with the same key; an image is encoded only when some
// of its rows lie after the reuse point and it is not in the cache.
#pragma once
#include "../core/serve_json.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>

namespace serve {

using sj::Value;

int g_out_fd = -1;
std::mutex g_out_mu, g_tok_mu;

void emit(const std::string& line) {
    std::lock_guard<std::mutex> g(g_out_mu);
    std::string l = line;
    l += '\n';
    const char* p = l.data();
    size_t n = l.size();
    while (n) {
        ssize_t w = write(g_out_fd, p, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) _exit(0);  // the server is gone
        p += w; n -= (size_t) w;
    }
}

void emit_error(const std::string& id, const std::string& code, const std::string& msg) {
    emit(sj::Obj().str("ev", "error").str("id", id).str("code", code).str("msg", msg).done());
}

// ----------------------------------------------------------------------------- tokenizer (thread-safe)
// segments are tokenized like llama-server tokenizes a rendered chat prompt: add_special=true (this vocab adds
// no BOS/EOS) and special-token parsing on
std::vector<int> tok_text(const std::string& text) {
    std::lock_guard<std::mutex> g(g_tok_mu);
    return fe::tokenize(text, true);
}
std::string piece(int t) {
    std::lock_guard<std::mutex> g(g_tok_mu);
    return fe::piece(t);
}
bool is_eog(int t) {
    std::lock_guard<std::mutex> g(g_tok_mu);
    return fe::is_eog(t);
}
bool is_special(int t) { return t >= 199998 && t < VOCAB; }  // the control tokens sit at the end of the vocab

// ----------------------------------------------------------------------------- images
constexpr int KEY_ROWS = 8192;      // > any image's rows (the model's cap is 4096 tokens)
constexpr int MAX_IID = (INT_MAX - 1) / KEY_ROWS - 1;

bool b64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static int8_t T[256];
    static std::once_flag once;
    std::call_once(once, [] {
        memset(T, -1, sizeof T);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t) a[i]] = (int8_t) i;
        T[(uint8_t) '-'] = 62; T[(uint8_t) '_'] = 63;  // base64url too
    });
    out.clear();
    out.reserve(in.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0, pad = 0;
    for (unsigned char c : in) {
        if (c == '=') { ++pad; continue; }
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        if (pad || T[c] < 0) return false;  // data after padding, or not a base64 character
        acc = (acc << 6) | (uint32_t) T[c];
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t) (acc >> bits)); }
    }
    return bits < 6 && pad <= 2;
}

std::string hash_hex(const std::vector<uint8_t>& b) {  // engine-side content hash when the server sends none
    uint64_t h1 = 1469598103934665603ULL, h2 = 0x9E3779B97F4A7C15ULL ^ b.size();
    for (uint8_t c : b) { h1 = (h1 ^ c) * 1099511628211ULL; h2 = (h2 + c) * 0xff51afd7ed558ccdULL; h2 ^= h2 >> 29; }
    char o[40];
    snprintf(o, sizeof o, "fnv%016llx%016llx", (unsigned long long) h1, (unsigned long long) h2);
    return o;
}

struct ImgCfg {
    bool on = false;
    int cap = 0;                 // process-wide token cap (vis::token_cap())
    double max_mpix = 50;        // larger images are refused before decoding
    size_t cache_bytes = 512ull << 20;
    std::string backend = "native";
};
ImgCfg g_img;

struct ImgMeta { int iid = 0, rows = 0, w = 0, h = 0, cap = 0; };
struct ImgEmb { std::shared_ptr<const std::vector<float>> e; uint64_t stamp = 0; };
struct ImgCache {
    std::mutex mu;
    std::unordered_map<std::string, ImgMeta> meta;   // key -> layout (never evicted: tiny)
    std::unordered_map<std::string, ImgEmb> emb;     // key -> embeddings, LRU-bounded by bytes
    size_t bytes = 0;
    int next_iid = 0;
    uint64_t clock = 0;
    long long hits = 0, misses = 0, encodes = 0, evictions = 0;
    double encode_s = 0;

    std::shared_ptr<const std::vector<float>> get(const std::string& k) {
        std::lock_guard<std::mutex> g(mu);
        auto it = emb.find(k);
        if (it == emb.end()) { ++misses; return nullptr; }
        ++hits;
        it->second.stamp = ++clock;
        return it->second.e;
    }
    void put(const std::string& k, std::shared_ptr<const std::vector<float>> e, double enc_s) {
        std::lock_guard<std::mutex> g(mu);
        ++encodes;
        encode_s += enc_s;
        const size_t nb = e->size() * sizeof(float);
        if (nb > g_img.cache_bytes) return;  // larger than the whole cache: use once, do not keep
        auto old = emb.find(k);
        if (old != emb.end()) { bytes -= old->second.e->size() * sizeof(float); emb.erase(old); }
        while (bytes + nb > g_img.cache_bytes && !emb.empty()) {
            auto lru = emb.begin();
            for (auto it = emb.begin(); it != emb.end(); ++it) if (it->second.stamp < lru->second.stamp) lru = it;
            bytes -= lru->second.e->size() * sizeof(float);
            emb.erase(lru);  // a request still using it holds its own shared_ptr
            ++evictions;
        }
        ImgEmb& slot = emb[k];
        slot.e = std::move(e);
        slot.stamp = ++clock;
        bytes += nb;
    }
    void clear() {
        std::lock_guard<std::mutex> g(mu);
        emb.clear();
        bytes = 0;
    }
    std::string json() {
        std::lock_guard<std::mutex> g(mu);
        return sj::Obj().integer("entries", (long long) emb.size()).num("mib", bytes / 1048576.0)
            .num("cap_mib", g_img.cache_bytes / 1048576.0).integer("known_images", (long long) meta.size())
            .integer("hits", hits).integer("misses", misses).integer("encodes", encodes).integer("evictions", evictions)
            .num("encode_s", encode_s).done();
    }
};
ImgCache g_imgs;

struct ImgSpan {
    int pos = 0, rows = 0, cap = 0;
    std::string key;
    const std::string* b64 = nullptr;             // the segment's base64 text (lives in the request)
    std::vector<uint8_t> bytes;                   // decoded, if building the layout had to decode the header
    std::shared_ptr<const std::vector<float>> emb;
};

// one image segment -> its span (layout only: the header is read, no pixel decode, no encode)
bool image_span(const Value& seg, int pos, ImgSpan& sp, int& iid, std::string& err) {
    if (!g_img.on) { err = "this engine was started without vision (no mmproj): image input is disabled"; return false; }
    const Value& im = seg.get("image");
    const Value* data = nullptr;
    std::string sha;
    int cap = g_img.cap;
    if (im.type == Value::STR) data = &im;
    else if (im.type == Value::OBJ) {
        data = &im.get("data");
        sha = im.str("sha256");
        const int mt = (int) im.num("max_tokens", 0);
        if (mt > 0) cap = std::min(cap, mt);
    }
    if (!data || data->type != Value::STR || data->s.empty()) { err = "image segment needs base64 'data'"; return false; }
    if (sha.empty() || sha.size() > 128) {
        if (!b64_decode(data->s, sp.bytes)) { err = "image data is not valid base64"; return false; }
        sha = hash_hex(sp.bytes);
    }
    sp.key = sha + "/cap" + std::to_string(cap) + "/" + g_img.backend;
    sp.pos = pos; sp.cap = cap; sp.b64 = &data->s;
    {
        std::lock_guard<std::mutex> g(g_imgs.mu);
        auto it = g_imgs.meta.find(sp.key);
        if (it != g_imgs.meta.end()) { sp.rows = it->second.rows; iid = it->second.iid; return true; }
    }
    if (sp.bytes.empty() && !b64_decode(data->s, sp.bytes)) { err = "image data is not valid base64"; return false; }
    int w = 0, h = 0;
    if (!vis::probe_bytes(sp.bytes.data(), sp.bytes.size(), w, h, &err)) return false;
    if ((double) w * h > g_img.max_mpix * 1e6) {
        char b[200];
        snprintf(b, sizeof b, "image too large: %d x %d px (%.1f megapixels); the limit is %.0f megapixels", w, h,
                 w * (double) h / 1e6, g_img.max_mpix);
        err = b;
        return false;
    }
    std::lock_guard<std::mutex> g(g_imgs.mu);
    auto it = g_imgs.meta.find(sp.key);  // another thread may have added it meanwhile
    if (it == g_imgs.meta.end()) {
        if (g_imgs.next_iid >= MAX_IID) { err = "image id space exhausted; restart the engine"; return false; }
        ImgMeta m;
        m.iid = g_imgs.next_iid++; m.w = w; m.h = h; m.cap = cap; m.rows = vis::tokens_for_size(w, h, cap);
        it = g_imgs.meta.emplace(sp.key, m).first;
    }
    sp.rows = it->second.rows;
    iid = it->second.iid;
    return true;
}

// input: [{"ids":[...]}, {"text":"..."}, {"image":{"data":BASE64,"sha256":HEX,"max_tokens":N}}] -> keys (token ids;
// image rows < 0) plus the image spans; false + msg on error
bool build_input(const Value& req, std::vector<int>& ids, std::string& err, std::vector<ImgSpan>* spans = nullptr) {
    const Value& in = req.get("input");
    if (in.type != Value::ARR) {
        if (req.get("text").type == Value::STR) { ids = tok_text(req.str("text")); return true; }
        err = "missing 'input' array";
        return false;
    }
    for (const Value& seg : in.a) {
        if (seg.type != Value::OBJ) { err = "input segments must be objects"; return false; }
        if (seg.has("ids")) {
            const Value& a = seg.get("ids");
            if (a.type != Value::ARR) { err = "'ids' must be an array"; return false; }
            for (const Value& x : a.a) {
                if (x.type != Value::NUM || x.n < 0 || x.n >= VOCAB || x.n != (int) x.n) { err = "token id out of range"; return false; }
                ids.push_back((int) x.n);
            }
        } else if (seg.has("text")) {
            auto t = tok_text(seg.str("text"));
            ids.insert(ids.end(), t.begin(), t.end());
        } else if (seg.has("image")) {
            ImgSpan sp;
            int iid = 0;
            if (!image_span(seg, (int) ids.size(), sp, iid, err)) return false;
            for (int r = 0; r < sp.rows; ++r) ids.push_back(-1 - (iid * KEY_ROWS + r));
            if (spans) spans->push_back(std::move(sp));
        } else {
            err = "unknown input segment";
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------- UTF-8 streaming
struct Utf8 {
    std::string pend;
    static constexpr const char* REPL = "\xEF\xBF\xBD";
    std::string push(const std::string& bytes) {
        pend += bytes;
        std::string out;
        size_t i = 0;
        while (i < pend.size()) {
            const unsigned char c = pend[i];
            const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (len == 0) { out += REPL; ++i; continue; }
            bool ok = true;
            const size_t have = std::min(pend.size() - i, (size_t) len);
            for (size_t j = 1; j < have; ++j) if ((pend[i + j] & 0xC0) != 0x80) ok = false;
            if (!ok) { out += REPL; ++i; continue; }
            if (have < (size_t) len) break;  // incomplete: wait for the next token
            out.append(pend, i, len);
            i += len;
        }
        pend.erase(0, i);
        return out;
    }
    std::string flush() { std::string o = pend.empty() ? "" : REPL; pend.clear(); return o; }
};

// ----------------------------------------------------------------------------- checkpoints
constexpr int SNAP_ROWS = NSWA;  // a query at P reads keys P-NSWA+1 .. P

struct Ckpt {
    bool used = false, big = false, has_logits = false;
    int pos = 0;
    std::vector<int> toks;  // tokens [0, pos)
    float* conv = nullptr;
    float* logits = nullptr;
    float* frnn = nullptr;  // big only: the drafter's Markov context at pos (features of position pos - 1)
    half* swa = nullptr;    // big only: [nswa][K|V][SNAP_ROWS][KVD]
    uint64_t stamp = 0;
};

// speculation totals since the engine started (status)
struct SpecTotals {
    long long requests = 0, auto_requests = 0, tokens = 0, rounds = 0, round_tokens = 0, plain = 0, drafted = 0, accepted = 0;
    long long wasted = 0, capped = 0, tokens_auto = 0;
    double decode_s_auto = 0;
};

struct Server {
    Engine& eng;
    Spec& sp;
    int ctx;
    int spec_default = SPEC_AUTO;
    std::string drafter_path;
    SpecTotals tot;
    size_t conv_bytes = (size_t) NSLOT * CONV_RING * C_TOT * 4;
    std::vector<int> kv;           // tokens whose state is valid, positions [0, kv.size()); the live state sits at kv.size()
    bool live_ok = false, logits_ok = false;
    std::vector<int> ring_pos;     // absolute position held by each SWA ring row (-1 = none)
    std::vector<int> swa_slots;
    std::vector<Ckpt> big, small;
    int snap_every;
    uint64_t clock = 0;

    // cross-thread
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Value> q;
    std::atomic<bool> cancel{false};
    std::set<std::string> cancelled_ids;
    std::string cur_id;
    int cur_gen = 0, cur_pos = 0;
    long long served = 0;

    Server(Engine& e, Spec& s, int c, int nbig, int snap) : eng(e), sp(s), ctx(c), ring_pos(SWA_RING, -1), snap_every(snap) {
        for (int sl = 0; sl < NSLOT; ++sl) {
            const int il = sl < NPHYS ? sl : CORE0 + (sl - NPHYS) % (CORE1 - CORE0);
            if (is_swa(il)) swa_slots.push_back(sl);
        }
        big.resize(nbig);
        for (auto& c : big) {
            c.big = true;
            CK(cudaMalloc(&c.conv, conv_bytes));
            CK(cudaMalloc(&c.logits, (size_t) VOCAB * 4));
            CK(cudaMalloc(&c.swa, swa_bytes()));
            CK(cudaMalloc(&c.frnn, (size_t) E * 4));
        }
        small.resize(snap > 0 ? (SWA_RING - NSWA) / snap + 1 : 0);
        for (auto& c : small) CK(cudaMalloc(&c.conv, conv_bytes));
        fprintf(stderr, "serve: %d prompt checkpoints (%.0f MiB each), %d decode checkpoints every %d positions\n", nbig,
                (swa_bytes() + conv_bytes + VOCAB * 4.0) / 1048576.0, (int) small.size(), snap);
    }
    size_t swa_bytes() const { return swa_slots.size() * 2 * (size_t) SNAP_ROWS * KVD * sizeof(half); }

    bool window_intact(int P) const {
        for (int qp = std::max(0, P - SNAP_ROWS); qp < P; ++qp) if (ring_pos[qp % SWA_RING] != qp) return false;
        return true;
    }
    bool prefix_eq(const std::vector<int>& a, const std::vector<int>& b, int n) const {
        return (int) a.size() >= n && (int) b.size() >= n && std::equal(a.begin(), a.begin() + n, b.begin());
    }
    bool ck_valid(const Ckpt& c) const {
        return c.used && prefix_eq(kv, c.toks, c.pos) && (c.big || window_intact(c.pos));
    }

    // copy SWA rows of positions [a, a+n) between the ring and a linear buffer (to_ring: buffer -> ring)
    void swa_copy(half* buf, int a, int n, bool to_ring) {
        const size_t row = (size_t) KVD * sizeof(half);
        for (size_t j = 0; j < swa_slots.size(); ++j) {
            const int sl = swa_slots[j];
            for (int kvi = 0; kvi < 2; ++kvi) {
                half* ring = kvi ? eng.V[sl] : eng.K[sl];
                half* lin = buf + ((j * 2 + kvi) * (size_t) SNAP_ROWS) * KVD;
                int done = 0;
                while (done < n) {
                    const int r = (a + done) % SWA_RING;
                    const int len = std::min(n - done, SWA_RING - r);
                    half* rp = ring + (size_t) r * KVD;
                    half* lp = lin + (size_t) done * KVD;
                    CK(cudaMemcpyAsync(to_ring ? rp : lp, to_ring ? lp : rp, len * row, cudaMemcpyDeviceToDevice, eng.st));
                    done += len;
                }
            }
        }
    }

    void save(Ckpt& c, bool with_big) {
        c.used = true;
        c.pos = (int) kv.size();
        c.toks = kv;
        c.stamp = ++clock;
        CK(cudaMemcpyAsync(c.conv, eng.s.conv, conv_bytes, cudaMemcpyDeviceToDevice, eng.st));
        if (with_big) {
            CK(cudaMemcpyAsync(c.logits, eng.s.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, eng.st));
            c.has_logits = true;
            const int a = std::max(0, c.pos - SNAP_ROWS);
            swa_copy(c.swa, a, c.pos - a, false);
            sp.save_frnn(c.frnn);  // taken right after a prefill: inj_upto == pos, frnn = features of pos - 1
        }
    }

    void save_prompt_ckpt() {
        if (big.empty()) return;
        Ckpt* t = nullptr;
        for (auto& c : big) if (c.used && c.pos == (int) kv.size() && prefix_eq(kv, c.toks, c.pos)) t = &c;  // refresh
        if (!t) for (auto& c : big) if (!c.used || !ck_valid(c)) { t = &c; break; }                       // free / stale
        if (!t) { t = &big[0]; for (auto& c : big) if (c.stamp < t->stamp) t = &c; }                    // LRU
        save(*t, true);
    }
    void save_decode_ckpt() {
        if (small.empty()) return;
        Ckpt* t = &small[0];
        for (auto& c : small) {
            if (!c.used || !ck_valid(c)) { t = &c; break; }
            if (c.stamp < t->stamp) t = &c;
        }
        save(*t, false);
    }

    bool restore(Ckpt& c) {  // returns whether the SWA window had to come from the snapshot
        CK(cudaMemcpyAsync(eng.s.conv, c.conv, conv_bytes, cudaMemcpyDeviceToDevice, eng.st));
        const bool from_snap = !window_intact(c.pos);
        if (from_snap) {  // only prompt checkpoints get here (ck_valid)
            const int a = std::max(0, c.pos - SNAP_ROWS);
            swa_copy(c.swa, a, c.pos - a, true);
            for (int qp = a; qp < c.pos; ++qp) ring_pos[qp % SWA_RING] = qp;
        }
        kv.resize(c.pos);
        sp.rewind(c.pos);
        if (c.big && sp.inj_upto == c.pos) sp.load_frnn(c.frnn);
        CK(cudaMemcpyAsync(eng.s.pos, &c.pos, 4, cudaMemcpyHostToDevice, eng.st));
        logits_ok = false;
        if (c.has_logits) {
            CK(cudaMemcpyAsync(eng.s.logits, c.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, eng.st));
            k_argmax<<<AM_BLOCKS, 256, 0, eng.st>>>(eng.s, 0);  // s.tok = s.pred = argmax, pos unchanged
            logits_ok = true;
        }
        c.stamp = ++clock;
        CK(cudaStreamSynchronize(eng.st));
        return from_snap;
    }

    void note_written(int p, int tok) {  // position p now holds tok (kv.size() == p before the call)
        kv.push_back(tok);
        ring_pos[p % SWA_RING] = p;
    }

    std::string ckpt_json() {
        std::string s = "[";
        bool first = true;
        for (auto* pool : {&big, &small})
            for (auto& c : *pool) {
                if (!c.used) continue;
                if (!first) s += ',';
                first = false;
                s += sj::Obj().str("kind", c.big ? "prompt" : "decode").integer("pos", c.pos).boolean("valid", ck_valid(c)).done();
            }
        return s + "]";
    }

    // static facts + totals since start (status, ready)
    std::string spec_json() {
        const SpecTotals& t = this->tot;
        return sj::Obj().str("default", spec_default == SPEC_AUTO ? "auto" : "off").str("drafter", drafter_path)
            .str("gate_costs", sp.cm_fixed ? sp.cm.file : "default table (no table for this file)")
            .num("calibration_deviation", sp.cal_dev).boolean("calibration_warning", sp.cal_dev > 0.05)
            .integer("drafter_ctx", sp.inj_upto).integer("drafter_ctx_cap", sp.dr.cap).integer("drafter_ctx_holes", sp.ctx_holes)
            .integer("requests", t.requests).integer("auto_requests", t.auto_requests).integer("tokens", t.tokens)
            .integer("rounds", t.rounds).integer("plain_steps", t.plain).integer("drafted", t.drafted).integer("accepted", t.accepted)
            .integer("wasted_drafts", t.wasted).integer("capped_steps", t.capped)
            .num("accept_rate", t.drafted ? (double) t.accepted / t.drafted : 0.0)
            .num("tokens_per_round", t.rounds ? (double) t.round_tokens / t.rounds : 0.0)
            .num("decode_tps_auto", t.decode_s_auto > 0 ? t.tokens_auto / t.decode_s_auto : 0.0).done();
    }

    void status(const std::string& rid) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::lock_guard<std::mutex> g(mu);
        emit(sj::Obj().str("ev", "status").str("rid", rid).boolean("busy", !cur_id.empty()).str("current", cur_id)
                 .integer("gen_tokens", cur_gen).integer("pos", cur_pos).integer("ctx", ctx).integer("queued", (long long) q.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0)
                 .boolean("vision", g_img.on).raw("image_cache", g_imgs.json()).raw("speculation", spec_json()).done());
    }

    // ------------------------------------------------------------------------- generate
    void generate(const Value& r) {
        const std::string id = r.str("id");
        {  // cur_id was set and `cancel` cleared when this request left the queue (run())
            std::lock_guard<std::mutex> g(mu);
            if (cancelled_ids.erase(id)) {
                emit(sj::Obj().str("ev", "done").str("id", id).str("reason", "cancel").integer("prompt_tokens", 0).integer("gen_tokens", 0).done());
                cur_id.clear();
                return;
            }
        }
        std::vector<int> ids;
        std::vector<ImgSpan> spans;
        std::string err;
        if (!build_input(r, ids, err, &spans)) { emit_error(id, "bad_request", err); finish_req(); return; }
        const int n = (int) ids.size();
        int img_tokens = 0;
        for (auto& sp : spans) img_tokens += sp.rows;
        if (n == 0) { emit_error(id, "bad_request", "empty prompt"); finish_req(); return; }
        if (n >= ctx) {
            std::string m = "prompt has " + std::to_string(n) + " tokens";
            if (img_tokens) m += " (" + std::to_string(img_tokens) + " of them for " + std::to_string(spans.size()) + " image" + (spans.size() > 1 ? "s" : "") + ")";
            emit_error(id, "context_overflow", m + ", the context holds " + std::to_string(ctx));
            finish_req();
            return;
        }
        const int max_new = (int) r.num("max_tokens", 1024);
        // ---- sampling (GPU sampler, spec_sample.cuh) and speculation
        SpecCfg c;
        c.temp = (float) r.num("temperature", 0.0);
        c.top_k = (int) r.num("top_k", 0);
        c.top_p = (float) r.num("top_p", 1.0);
        c.min_p = (float) r.num("min_p", 0.0);
        c.presence = (float) r.num("presence_penalty", 0.0);
        c.frequency = (float) r.num("frequency_penalty", 0.0);
        if (c.top_k < 0 || c.top_k >= VOCAB) c.top_k = 0;  // no truncation
        if (c.top_k > smp::KC) err = "top_k above " + std::to_string(smp::KC) + " is not supported (the GPU sampler keeps at most " +
                                     std::to_string(smp::KC) + " candidates); use 0 for no top-k truncation";
        {
            std::unordered_map<int, float> bias;
            for (const Value& x : r.get("logit_bias").a) {
                if (x.type != Value::ARR || x.a.size() != 2 || x.a[0].type != Value::NUM || x.a[1].type != Value::NUM ||
                    x.a[0].n < 0 || x.a[0].n >= VOCAB || x.a[0].n != (int) x.a[0].n || !std::isfinite(x.a[1].n)) { err = "logit_bias: entries must be [token id, bias]"; break; }
                bias[(int) x.a[0].n] = (float) x.a[1].n;
            }
            if ((int) bias.size() > Spec::MAX_BIAS) err = "logit_bias: at most " + std::to_string(Spec::MAX_BIAS) + " tokens";
            for (auto& kv2 : bias) if (kv2.second != 0.f) c.bias.push_back(kv2);
            std::sort(c.bias.begin(), c.bias.end());
        }
        const std::string sm = r.str("speculation");
        c.mode = sm.empty() ? spec_default : sm == "auto" ? SPEC_AUTO : sm == "off" ? SPEC_OFF : -1;
        if (c.mode < 0) err = "speculation must be \"auto\" or \"off\"";
        const bool use_cache = r.boolean("cache", true), keep_ckpt = r.boolean("checkpoint", true);
        const bool ignore_eos = r.boolean("ignore_eos", false);
        std::set<int> stop_ids;
        for (const Value& x : r.get("stop_ids").a) if (x.type == Value::NUM) stop_ids.insert((int) x.n);
        const unsigned long long seed = r.get("seed").type == Value::NUM ? (unsigned long long) r.num("seed", 0) : std::random_device{}();
        c.seed = seed;
        c.align = snap_every;  // decode checkpoints land on multiples of snap_every in both modes (like-for-like reuse)
        c.plain_first = 1;     // the first visible token of a chat reply (after its marker) as fast as with plain decoding
        const std::string logits_out = r.str("logits_out");
        const int logits_n = (int) r.num("logits_n", 1);
        std::string spec_fallback;
        if (!logits_out.empty() && c.mode != SPEC_OFF) { c.mode = SPEC_OFF; spec_fallback = "logits_out"; }  // debug dump: plain steps
        // min_p with temperature > 0: stest's end-to-end comparison (plain vs 3-draft rounds, 2 x 1,000 seeds) flagged
        // the last of 6 positions (p 0.005 / 3e-5) while 1-draft rounds, top-p 0.9 and the other settings pass; until
        // that is explained such requests run plain steps (same GPU sampler; greedy is unaffected by min_p)
        if (c.min_p > 0.f && c.temp > 0.f && c.mode != SPEC_OFF) { c.mode = SPEC_OFF; spec_fallback = "min_p"; }
        if (!err.empty()) { emit_error(id, "bad_request", err); finish_req(); return; }
        FILE* lfp = logits_out.empty() ? nullptr : fopen(logits_out.c_str(), "wb");

        const auto t0 = std::chrono::steady_clock::now();
        // ---- choose where to start
        int reuse = 0;
        const char* src = "cold";
        Ckpt* from = nullptr;
        if (use_cache) {
            const int L = (int) kv.size();
            if (live_ok && L > 0 && L <= n && prefix_eq(kv, ids, L) && (L < n || logits_ok)) { reuse = L; src = "live"; }
            for (auto* pool : {&big, &small})
                for (auto& c : *pool)
                    if (c.pos > reuse && c.pos <= n && ck_valid(c) && prefix_eq(c.toks, ids, c.pos) && (c.pos < n || c.has_logits)) {
                        reuse = c.pos; from = &c; src = c.big ? "prompt_ckpt" : "decode_ckpt";
                    }
        }
        // ---- image embeddings for the spans that are not entirely inside the reused prefix (before touching
        // the state, so a bad image leaves it as it was)
        int n_enc = 0, n_hit = 0, n_inprefix = 0;
        double enc_s = 0;
        for (auto& sp : spans) {
            if (sp.pos + sp.rows <= reuse) { ++n_inprefix; continue; }
            if (cancel) break;
            if ((sp.emb = g_imgs.get(sp.key))) { ++n_hit; continue; }
            if (sp.bytes.empty() && !b64_decode(*sp.b64, sp.bytes)) { err = "image data is not valid base64"; break; }
            vis::Image im;
            const auto te0 = std::chrono::steady_clock::now();
            if (!vis::encode_bytes(sp.bytes.data(), sp.bytes.size(), im, &err, sp.cap)) break;
            const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();  // decode + resize + tower
            if (im.rows != sp.rows) { err = "image layout mismatch (" + std::to_string(im.rows) + " vs " + std::to_string(sp.rows) + " rows)"; break; }
            fprintf(stderr, "serve: image %dx%d px -> %dx%d grid = %d tokens, tower %.0f ms, decode+resize+tower %.0f ms\n", im.src_w, im.src_h,
                    im.grid_x, im.grid_y, im.rows, im.encode_ms, wall_s * 1000);
            enc_s += wall_s;
            ++n_enc;
            sp.emb = std::make_shared<const std::vector<float>>(std::move(im.emb));
            g_imgs.put(sp.key, sp.emb, wall_s);
            sp.bytes.clear(); sp.bytes.shrink_to_fit();
        }
        if (!err.empty()) {
            emit_error(id, "bad_request", err);
            if (lfp) fclose(lfp);
            finish_req();
            return;
        }
        bool swa_restored = false;
        if (from) swa_restored = restore(*from);
        else if (reuse == 0) { eng.reset(); kv.clear(); logits_ok = false; sp.rewind(0); }
        else sp.rewind(reuse);  // live: reuse == kv.size() == inj_upto
        live_ok = true;  // from here on the live state always matches kv
        // ---- prefill the suffix in chunks (cancel is checked between chunks)
        bool cancelled = false;
        mm::Seq q;
        size_t si = 0;
        for (int c0 = reuse; c0 < n;) {
            if (cancel) { cancelled = true; break; }
            const int T = std::min(n - c0, (int) PF_TMAX);
            if (spans.empty()) {
                eng.prefill(ids.data() + c0, T, c0, T, nullptr);
            } else {  // mixed chunk: token ids plus the image rows of the spans it overlaps
                q.clear();
                for (int p = c0; p < c0 + T;) {
                    if (ids[p] >= 0) { q.add_token(ids[p++]); continue; }
                    while (spans[si].pos + spans[si].rows <= p) ++si;
                    const ImgSpan& sp = spans[si];
                    const int r = p - sp.pos, cnt = std::min(sp.pos + sp.rows, c0 + T) - p;
                    q.add_embeddings(sp.emb->data() + (size_t) r * mm::EMB_DIM, cnt);
                    p += cnt;
                }
                eng.prefill_seq(q, c0, T, nullptr);
            }
            sp.fed_chunk(c0, T);  // the chunk's features into the drafter context before the next chunk reuses the ring
            for (int i = 0; i < T; ++i) note_written(c0 + i, ids[c0 + i]);
            logits_ok = true;
            c0 += T;
            std::lock_guard<std::mutex> g(mu);
            cur_pos = (int) kv.size();
        }
        if (!cancelled && keep_ckpt && reuse < n) { save_prompt_ckpt(); CK(cudaStreamSynchronize(eng.st)); }
        const auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        const std::string img_json = sj::Obj().integer("images", (long long) spans.size()).integer("image_tokens", img_tokens)
                                         .integer("images_encoded", n_enc).integer("images_cached", n_hit)
                                         .integer("images_in_reused_prefix", n_inprefix).num("encode_s", enc_s).done();
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", n).integer("reused", reuse).str("source", src)
                 .boolean("swa_restored", swa_restored).num("prefill_s", pf_s).raw("vision", img_json).done());

        // ---- decode through the speculative engine (mode auto or off; GPU sampler in both)
        std::string reason = cancelled ? "cancel" : "length";
        int ng = 0, last = -1, n_start = (int) kv.size(), dumped = 0;
        bool stopped = false;
        Utf8 u8;
        SpecStats st;
        std::vector<float> lg;
        auto dump = [&]() {  // debug: f32 logits of the first logits_n sampled positions (raw, before bias / penalties)
            if (!lfp || dumped >= logits_n) return;
            lg.resize(VOCAB);
            CK(cudaMemcpyAsync(lg.data(), eng.s.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost, eng.st));
            CK(cudaStreamSynchronize(eng.st));
            fwrite(lg.data(), 4, VOCAB, lfp);
            ++dumped;
        };
        if (!cancelled) {
            const int n_max = std::max(0, std::min(max_new, ctx - 1 - n_start));
            sp.reset_gate_keep_ctx();
            sp.seed(seed);
            sp.begin_adjust(c);
            dump();
            int tok = sp.first_token(c);
            if (c.temp > 0.f) st.capped += sp.first_capped;
            int pos = n_start;
            auto emitf = [&](int t) -> int {
                if (cancel) { reason = "cancel"; return EMIT_STOP_UNFED; }
                last = t;
                if ((!ignore_eos && is_eog(t)) || stop_ids.count(t)) {  // not fed back (as before speculation)
                    stopped = true;
                    emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                    ++ng;
                    return EMIT_STOP_UNFED;
                }
                const std::string txt = u8.push(piece(t));
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", t).str("s", txt).boolean("sp", is_special(t)).done());
                ++ng;
                return EMIT_CONT;
            };
            auto fedf = [&](int p0, const int* toks, int nf, int rows) {
                for (int i = 0; i < nf; ++i) note_written(p0 + i, toks[i]);
                for (int q2 = p0 + nf; q2 < p0 + rows; ++q2) ring_pos[q2 % SWA_RING] = -1;  // rejected verify rows: junk K/V
                const int L = (int) kv.size();
                if (snap_every > 0 && L / snap_every > (L - nf) / snap_every) save_decode_ckpt();
                if (lfp) dump();
                std::lock_guard<std::mutex> g(mu);
                cur_gen = ng; cur_pos = L;
            };
            if (n_max > 0) sp.generate(tok, pos, n_max, c, emitf, st, fedf);
            sp.sync_ctx(pos);  // the generated tail into the drafter context: inj_upto == kv.size() between requests
            sp.end_adjust();
            CK(cudaStreamSynchronize(eng.st));
            if (pos != (int) kv.size()) fprintf(stderr, "serve: BUG: spec position %d != kv %zu\n", pos, kv.size());
            if (reason != "cancel") reason = stopped ? "stop" : ng >= max_new ? "length" : "context";
        }
        logits_ok = true;  // s.logits belongs to the state at kv.size() (generate() leaves it so)
        if (lfp) fclose(lfp);
        const auto t2 = std::chrono::steady_clock::now();
        const double dec_s = std::chrono::duration<double>(t2 - t1).count();
        const int prefilled = cancelled ? (int) kv.size() - reuse : n - reuse;
        const int fed = (int) kv.size() - n_start;
        // speculation report
        std::string widths = "{";
        for (int R = 2; R <= vr::RMAX; ++R) if (st.width[R]) widths += (widths.size() > 1 ? ",\"" : "\"") + std::to_string(R - 1) + "\":" + std::to_string(st.width[R]);
        widths += "}";
        const std::string spec_js = sj::Obj().str("mode", c.mode == SPEC_AUTO ? "auto" : "off").str("fallback", spec_fallback)
            .integer("rounds", st.rounds).integer("round_tokens", st.kept)
            .num("tokens_per_round", st.rounds ? (double) st.kept / st.rounds : 0.0).integer("plain_steps", st.plain)
            .integer("drafted", st.drafted).integer("accepted", st.accepted).num("accept_rate", st.drafted ? (double) st.accepted / st.drafted : 0.0)
            .integer("wasted_drafts", st.wasted_drafts).raw("drafts_per_round", widths).integer("capped_steps", st.capped)
            .integer("lookup_rounds", st.rounds_l).integer("lookup_round_tokens", st.kept_l).integer("lookup_drafted", st.drafted_l)
            .integer("lookup_accepted", st.accepted_l)
            .num("draft_ms", st.ms_draft).num("verify_ms", st.ms_verify).num("plain_ms", st.ms_plain).done();
        {
            std::lock_guard<std::mutex> g(mu);
            ++tot.requests; tot.tokens += ng; tot.rounds += st.rounds; tot.round_tokens += st.kept; tot.plain += st.plain;
            tot.drafted += st.drafted; tot.accepted += st.accepted; tot.wasted += st.wasted_drafts; tot.capped += st.capped;
            if (c.mode == SPEC_AUTO) { ++tot.auto_requests; tot.tokens_auto += fed; tot.decode_s_auto += dec_s; }
        }
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", n).integer("reused", reuse)
                 .str("source", src).integer("prefilled", prefilled).integer("gen_tokens", ng).integer("last", last)
                 .num("prefill_s", pf_s).num("decode_s", dec_s).num("prefill_tps", prefilled / std::max(pf_s - enc_s, 1e-9))
                 .raw("vision", img_json)
                 .num("decode_tps", fed / std::max(dec_s, 1e-9)).integer("pos", (long long) kv.size())
                 .integer("seed", (long long) seed).raw("spec", spec_js).done());
        finish_req();
    }

    void finish_req() {
        std::lock_guard<std::mutex> g(mu);
        cur_id.clear(); cur_gen = 0; cur_pos = (int) kv.size(); ++served;
    }

    // ------------------------------------------------------------------------- stdin reader
    // one protocol line from fd 0, read in large blocks: std::getline on a stdio-synced std::cin goes through
    // getc() per character, ~0.6 s for one 8 MB base64 image
    static bool read_line(std::string& line) {
        static std::string buf;
        static size_t pos = 0;
        line.clear();
        while (true) {
            const size_t nl = buf.find('\n', pos);
            if (nl != std::string::npos) {
                line.append(buf, pos, nl - pos);
                pos = nl + 1;
                return true;
            }
            line.append(buf, pos, std::string::npos);
            buf.clear(); pos = 0;
            char tmp[1 << 16];
            ssize_t n = read(0, tmp, sizeof tmp);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return !line.empty();
            buf.assign(tmp, (size_t) n);
        }
    }

    void reader() {
        std::string line;
        while (read_line(line)) {
            if (line.empty()) continue;
            Value v;
            std::string err;
            if (!sj::parse(line, v, err) || v.type != Value::OBJ) { emit_error("", "bad_json", err.empty() ? "not an object" : err); continue; }
            const std::string op = v.str("op"), rid = v.str("rid");
            if (op == "cancel") {
                const std::string id = v.str("id");
                std::lock_guard<std::mutex> g(mu);
                if (id.empty() || id == cur_id) cancel = true;
                else {
                    bool queued = false;
                    for (auto& x : q) if (x.str("id") == id) queued = true;
                    if (queued) cancelled_ids.insert(id);
                }
            } else if (op == "tokenize") {
                std::vector<int> ids;
                if (build_input(v, ids, err)) {
                    int ni = 0;
                    for (int k : ids) ni += k < 0;
                    emit(sj::Obj().str("ev", "tokens").str("rid", rid).raw("ids", sj::int_array(ids)).integer("image_tokens", ni).done());
                }
                else emit(sj::Obj().str("ev", "error").str("rid", rid).str("code", "bad_request").str("msg", err).done());
            } else if (op == "detokenize") {
                std::string s;
                for (const Value& x : v.get("ids").a) if (x.type == Value::NUM && x.n >= 0 && x.n < VOCAB) s += piece((int) x.n);
                Utf8 u;
                s = u.push(s) + u.flush();
                emit(sj::Obj().str("ev", "text").str("rid", rid).str("text", s).done());
            } else if (op == "status") {
                status(rid);
            } else {
                std::lock_guard<std::mutex> g(mu);
                q.push_back(v);
                cv.notify_one();
            }
        }
        std::lock_guard<std::mutex> g(mu);  // EOF: the server went away
        cancel = true;
        Value quit;
        quit.type = Value::OBJ;
        quit.o["op"].type = Value::STR;
        quit.o["op"].s = "quit";
        q.push_back(quit);
        cv.notify_one();
    }

    int run() {
        std::thread(&Server::reader, this).detach();
        while (true) {
            Value v;
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [&] { return !q.empty(); });
                v = q.front();
                q.pop_front();
                if (v.str("op") == "generate") {  // from here a cancel for this id hits the running generation
                    cur_id = v.str("id");
                    cur_gen = 0;
                    cancel = false;
                }
            }
            const std::string op = v.str("op");
            if (op == "generate") generate(v);
            else if (op == "reset") {
                kv.clear(); live_ok = false; logits_ok = false; sp.rewind(0);
                std::fill(ring_pos.begin(), ring_pos.end(), -1);
                for (auto* pool : {&big, &small}) for (auto& c : *pool) c.used = false;
                if (v.boolean("images", false)) g_imgs.clear();
                emit(sj::Obj().str("ev", "reset").str("rid", v.str("rid")).done());
            } else if (op == "quit") {
                emit(sj::Obj().str("ev", "bye").done());
                fflush(stdout);
                fflush(stderr);
                _exit(0);  // skip CUDA/static teardown; the reader thread may still sit in getline()
            } else emit_error(v.str("id"), "bad_request", "unknown op '" + op + "'");
        }
    }
};

int serve_main(int argc, char** argv) {
    // protocol on the original stdout; everything else (engine printf()s included) goes to stderr
    g_out_fd = dup(1);
    dup2(2, 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::ios::sync_with_stdio(true);
    const char* model = argv[1];
    const int ctx = atoi(arg(argc, argv, "--ctx", "32768"));
    const int nbig = atoi(arg(argc, argv, "--ckpts", "4"));
    const int snap = atoi(arg(argc, argv, "--snap-every", "256"));
    const auto t0 = std::chrono::steady_clock::now();
    size_t fr0 = 0, fr1 = 0, fr2 = 0, frt = 0;
    cudaMemGetInfo(&fr0, &frt);  // device memory accounting (free memory is system-wide on Tegra: other processes count too)
    if (!fe::init(model)) { emit_error("", "load_failed", "tokenizer load failed"); return 1; }
    Engine eng(model, ctx, false);
    eng.alloc_prefill(PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    // speculative engine: drafter, verify graphs, GPU sampler. --drafter F, --spec auto|off (the default for requests
    // without a "speculation" field), --spec-calibrate 0|1 (startup timing vs the gate's fixed cost table: report only)
    const std::string dpath = arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    if (access(dpath.c_str(), R_OK) != 0) { emit_error("", "load_failed", "drafter not found: " + dpath); return 1; }
    cudaMemGetInfo(&fr1, &frt);
    Spec spec(eng, dpath.c_str(), ctx, model, drafter2_arg(argc, argv));   // --drafter2 PATH: the DFlash2 drafter
    cudaMemGetInfo(&fr2, &frt);
    fprintf(stderr, "serve: speculative engine (drafter, its context cache for %d positions, feature ring, verify scratch, graphs) %.0f MiB\n",
            ctx, (fr1 - fr2) / 1048576.0);
    spec.scale_unknown = false;  // decisions never depend on startup timing (seeded requests stay reproducible)
    if (atoi(arg(argc, argv, "--spec-calibrate", "1"))) spec.calibrate();
    Server srv(eng, spec, ctx, nbig, snap);
    spec.ext_hist = &srv.kv;  // lookup drafting reads the live token sequence (image rows are negative: never matched)
    srv.drafter_path = dpath;
    srv.spec_default = std::string(arg(argc, argv, "--spec", "auto")) == "off" ? SPEC_OFF : SPEC_AUTO;
    // vision: --mmproj F (default: mmproj-Inkling-2-Mini-Q8_0.gguf next to the model; "none" = off),
    // --vision-encoder native|mtmd, --image-max-tokens N (process cap, 0 = the model's 4096),
    // --image-cache-mb N (embedding cache, default 512), --image-max-mpix N (refuse larger images, default 50)
    {
        std::string mp = arg(argc, argv, "--mmproj", "");
        if (mp.empty()) {
            const std::string m(model);
            const size_t sl = m.rfind('/');
            mp = (sl == std::string::npos ? std::string() : m.substr(0, sl + 1)) + "mmproj-Inkling-2-Mini-Q8_0.gguf";
        }
        vis::Options vo;
        g_img.backend = arg(argc, argv, "--vision-encoder", "native");
        vo.backend = g_img.backend == "mtmd" ? vis::Backend::MTMD : vis::Backend::NATIVE;
        vo.max_tokens = atoi(arg(argc, argv, "--image-max-tokens", "0"));
        g_img.cache_bytes = (size_t) atof(arg(argc, argv, "--image-cache-mb", "512")) * 1048576.0;
        g_img.max_mpix = atof(arg(argc, argv, "--image-max-mpix", "50"));
        if (mp != "none" && access(mp.c_str(), R_OK) == 0) {
            g_img.on = vis::init(mp.c_str(), vo);
            g_img.cap = vis::token_cap();
        }
        fprintf(stderr, "serve: vision %s (%s, encoder %s, image cap %d tokens, embedding cache %.0f MiB, max %.0f MP)\n",
                g_img.on ? "on" : "OFF", mp.c_str(), g_img.backend.c_str(), g_img.cap, g_img.cache_bytes / 1048576.0, g_img.max_mpix);
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t fr3 = 0;
    cudaMemGetInfo(&fr3, &frt);
    fprintf(stderr, "serve: device memory taken while loading %.0f MiB (model + caches + checkpoints + speculation %.0f + vision)\n",
            (fr0 - fr3) / 1048576.0, (fr1 - fr2) / 1048576.0);
    std::vector<int> eog;
    for (int t = 199998; t < VOCAB; ++t) if (fe::is_eog(t)) eog.push_back(t);
    emit(sj::Obj().str("ev", "ready").str("model", model).integer("ctx", ctx).integer("vocab", VOCAB).num("load_s", load_s)
             .raw("eog", sj::int_array(eog)).integer("pid", getpid()).integer("prefill_chunk", PF_TMAX).boolean("vision", g_img.on)
             .integer("image_max_tokens", g_img.cap).num("image_cache_mib", g_img.cache_bytes / 1048576.0)
             .num("image_max_mpix", g_img.max_mpix).raw("speculation", srv.spec_json())
             .num("load_mib", (fr0 - fr3) / 1048576.0).num("spec_mib", (fr1 - fr2) / 1048576.0).done());
    return srv.run();
}

}  // namespace serve
