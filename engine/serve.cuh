// serve.cuh — `orinfer <model.gguf> serve [--ctx N] [--ckpts N] [--snap-every N]`
//
// A resident engine process: the model is loaded once, then driven by JSON lines on stdin; events go out
// as JSON lines on stdout. All logging goes to stderr (fd 1 is re-pointed at stderr at startup, so stray
// printf()s from the engine cannot corrupt the protocol). The protocol is documented in serve/README.md.
//
// Included by orinfer.cu after the Engine definition (same translation unit, so Engine stays internal).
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
#pragma once
#include "serve_json.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <deque>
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

// input: [{"ids":[...]}, {"text":"..."}, {"image":...}] -> ids; false + msg on error
bool build_input(const Value& req, std::vector<int>& ids, std::string& err) {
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
            err = "image segments are not supported by this engine build";
            return false;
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

// ----------------------------------------------------------------------------- sampling
struct SampleParams {
    float temp = 0.f, top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    int top_k = 0;
    bool host() const { return temp > 0.f || presence != 0.f || frequency != 0.f; }
};

int sample_host(std::vector<float>& lg, const SampleParams& sp, std::mt19937_64& rng, const std::unordered_map<int, int>& counts) {
    for (auto& kv : counts) lg[kv.first] -= sp.presence * (kv.second > 0) + sp.frequency * kv.second;
    const int n = (int) lg.size();
    if (sp.temp <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const float m = *std::max_element(lg.begin(), lg.end());
    const float thr = m - 30.f * sp.temp;  // exp(-30) relative probability and below are dropped
    std::vector<int> c;
    c.reserve(4096);
    for (int i = 0; i < n; ++i) if (lg[i] >= thr) c.push_back(i);
    auto by = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
    if (sp.top_k > 0 && (int) c.size() > sp.top_k) {
        std::partial_sort(c.begin(), c.begin() + sp.top_k, c.end(), by);
        c.resize(sp.top_k);
    } else {
        std::sort(c.begin(), c.end(), by);
    }
    std::vector<double> p(c.size());
    double sum = 0;
    for (size_t i = 0; i < c.size(); ++i) { p[i] = std::exp((double) (lg[c[i]] - m) / sp.temp); sum += p[i]; }
    size_t keep = c.size();
    if (sp.top_p < 1.f) {
        double cum = 0;
        for (size_t i = 0; i < c.size(); ++i) { cum += p[i] / sum; if (cum >= sp.top_p) { keep = i + 1; break; } }
    }
    if (sp.min_p > 0.f) {
        size_t k2 = 1;
        while (k2 < keep && p[k2] >= sp.min_p * p[0]) ++k2;
        keep = k2;
    }
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (size_t i = 0; i < keep; ++i) { r -= p[i]; if (r <= 0) return c[i]; }
    return c[keep - 1];
}

// ----------------------------------------------------------------------------- checkpoints
constexpr int SNAP_ROWS = NSWA;  // a query at P reads keys P-NSWA+1 .. P

struct Ckpt {
    bool used = false, big = false, has_logits = false;
    int pos = 0;
    std::vector<int> toks;  // tokens [0, pos)
    float* conv = nullptr;
    float* logits = nullptr;
    half* swa = nullptr;    // big only: [nswa][K|V][SNAP_ROWS][KVD]
    uint64_t stamp = 0;
};

struct Server {
    Engine& eng;
    int ctx;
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

    Server(Engine& e, int c, int nbig, int snap) : eng(e), ctx(c), ring_pos(SWA_RING, -1), snap_every(snap) {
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

    void status(const std::string& rid) {
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        std::lock_guard<std::mutex> g(mu);
        emit(sj::Obj().str("ev", "status").str("rid", rid).boolean("busy", !cur_id.empty()).str("current", cur_id)
                 .integer("gen_tokens", cur_gen).integer("pos", cur_pos).integer("ctx", ctx).integer("queued", (long long) q.size())
                 .integer("served", served).num("gpu_free_mib", fr / 1048576.0).num("gpu_total_mib", tot / 1048576.0).done());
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
        std::string err;
        if (!build_input(r, ids, err)) { emit_error(id, "bad_request", err); finish_req(); return; }
        const int n = (int) ids.size();
        if (n == 0) { emit_error(id, "bad_request", "empty prompt"); finish_req(); return; }
        if (n >= ctx) {
            emit_error(id, "context_overflow", "prompt has " + std::to_string(n) + " tokens, the context holds " + std::to_string(ctx));
            finish_req();
            return;
        }
        const int max_new = (int) r.num("max_tokens", 1024);
        SampleParams sp;
        sp.temp = (float) r.num("temperature", 0.0);
        sp.top_k = (int) r.num("top_k", 0);
        sp.top_p = (float) r.num("top_p", 1.0);
        sp.min_p = (float) r.num("min_p", 0.0);
        sp.presence = (float) r.num("presence_penalty", 0.0);
        sp.frequency = (float) r.num("frequency_penalty", 0.0);
        const bool use_cache = r.boolean("cache", true), keep_ckpt = r.boolean("checkpoint", true);
        const bool ignore_eos = r.boolean("ignore_eos", false);
        std::set<int> stop_ids;
        for (const Value& x : r.get("stop_ids").a) if (x.type == Value::NUM) stop_ids.insert((int) x.n);
        const unsigned long long seed = r.get("seed").type == Value::NUM ? (unsigned long long) r.num("seed", 0) : std::random_device{}();
        std::mt19937_64 rng(seed);
        const std::string logits_out = r.str("logits_out");
        const int logits_n = (int) r.num("logits_n", 1);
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
        bool swa_restored = false;
        if (from) swa_restored = restore(*from);
        else if (reuse == 0) { eng.reset(); kv.clear(); logits_ok = false; }
        live_ok = true;  // from here on the live state always matches kv
        // ---- prefill the suffix in chunks (cancel is checked between chunks)
        bool cancelled = false;
        for (int c0 = reuse; c0 < n;) {
            if (cancel) { cancelled = true; break; }
            const int T = std::min(n - c0, (int) PF_TMAX);
            eng.prefill(ids.data() + c0, T, c0, T, nullptr);
            for (int i = 0; i < T; ++i) note_written(c0 + i, ids[c0 + i]);
            logits_ok = true;
            c0 += T;
            std::lock_guard<std::mutex> g(mu);
            cur_pos = (int) kv.size();
        }
        if (!cancelled && keep_ckpt && reuse < n) { save_prompt_ckpt(); CK(cudaStreamSynchronize(eng.st)); }
        const auto t1 = std::chrono::steady_clock::now();
        const double pf_s = std::chrono::duration<double>(t1 - t0).count();
        emit(sj::Obj().str("ev", "prefill").str("id", id).integer("prompt_tokens", n).integer("reused", reuse).str("source", src)
                 .boolean("swa_restored", swa_restored).num("prefill_s", pf_s).done());

        // ---- decode
        std::string reason = cancelled ? "cancel" : "length";
        int ng = 0, last = -1, steps = 0;
        Utf8 u8;
        std::unordered_map<int, int> counts;
        std::vector<float> lg;
        const bool host = sp.host() || lfp;
        while (!cancelled) {
            if (cancel) { reason = "cancel"; break; }
            if (ng >= max_new) { reason = "length"; break; }
            if ((int) kv.size() >= ctx - 1) { reason = "context"; break; }
            CK(cudaStreamSynchronize(eng.st));
            int tok;
            if (host) {
                lg.resize(VOCAB);
                CK(cudaMemcpy(lg.data(), eng.s.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
                if (lfp && ng < logits_n) fwrite(lg.data(), 4, VOCAB, lfp);
                tok = sample_host(lg, sp, rng, counts);
                CK(cudaMemcpy(eng.s.tok, &tok, 4, cudaMemcpyHostToDevice));
            } else {
                CK(cudaMemcpy(&tok, eng.s.pred, 4, cudaMemcpyDeviceToHost));  // argmax; s.tok already holds it
            }
            last = tok;
            if ((!ignore_eos && is_eog(tok)) || stop_ids.count(tok)) {
                reason = "stop";
                emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", tok).str("s", u8.flush()).boolean("sp", true).boolean("final", true).done());
                ++ng;
                break;
            }
            const std::string txt = u8.push(piece(tok));
            emit(sj::Obj().str("ev", "tok").str("id", id).integer("t", tok).str("s", txt).boolean("sp", is_special(tok)).done());
            ++ng;
            ++counts[tok];
            const int p = (int) kv.size();
            eng.step(false);
            ++steps;
            note_written(p, tok);
            if (snap_every > 0 && (int) kv.size() % snap_every == 0) save_decode_ckpt();
            std::lock_guard<std::mutex> g(mu);
            cur_gen = ng; cur_pos = (int) kv.size();
        }
        CK(cudaStreamSynchronize(eng.st));
        logits_ok = true;  // s.logits belongs to the state at kv.size()
        if (lfp) fclose(lfp);
        const auto t2 = std::chrono::steady_clock::now();
        const double dec_s = std::chrono::duration<double>(t2 - t1).count();
        const int prefilled = cancelled ? (int) kv.size() - reuse : n - reuse;
        emit(sj::Obj().str("ev", "done").str("id", id).str("reason", reason).integer("prompt_tokens", n).integer("reused", reuse)
                 .str("source", src).integer("prefilled", prefilled).integer("gen_tokens", ng).integer("last", last)
                 .num("prefill_s", pf_s).num("decode_s", dec_s).num("prefill_tps", prefilled / std::max(pf_s, 1e-9))
                 .num("decode_tps", steps / std::max(dec_s, 1e-9)).integer("pos", (long long) kv.size())
                 .integer("seed", (long long) seed).done());
        finish_req();
    }

    void finish_req() {
        std::lock_guard<std::mutex> g(mu);
        cur_id.clear(); cur_gen = 0; cur_pos = (int) kv.size(); ++served;
    }

    // ------------------------------------------------------------------------- stdin reader
    void reader() {
        std::string line;
        while (std::getline(std::cin, line)) {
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
                if (build_input(v, ids, err)) emit(sj::Obj().str("ev", "tokens").str("rid", rid).raw("ids", sj::int_array(ids)).done());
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
                kv.clear(); live_ok = false; logits_ok = false;
                std::fill(ring_pos.begin(), ring_pos.end(), -1);
                for (auto* pool : {&big, &small}) for (auto& c : *pool) c.used = false;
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
    if (!fe::init(model)) { emit_error("", "load_failed", "tokenizer load failed"); return 1; }
    Engine eng(model, ctx, false);
    eng.alloc_prefill(PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Server srv(eng, ctx, nbig, snap);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> eog;
    for (int t = 199998; t < VOCAB; ++t) if (fe::is_eog(t)) eog.push_back(t);
    emit(sj::Obj().str("ev", "ready").str("model", model).integer("ctx", ctx).integer("vocab", VOCAB).num("load_s", load_s)
             .raw("eog", sj::int_array(eog)).integer("pid", getpid()).integer("prefill_chunk", PF_TMAX).done());
    return srv.run();
}

}  // namespace serve
