// orn_spec.cuh — speculative decoding for Ornith-1.5 (both files): the MTP block drafts, the verify pass (orn_vr.cuh /
// orn_vr8.cuh, rows byte-identical to plain steps) checks, a deterministic gate picks the drafts per round. Adapted from
// engine/gigachat4/g4_spec.cuh (branch g4-spec 617c4db): Spec::generate, Gate, sampler_dist and the server binding are
// that design; what differs is the MTP side:
//   - catch-up of MTP pairs (h_{q-1}, x_q) runs through the chunk path's layer code (orn_prefill.cuh pf::layer on
//     blk.40 with the MTP's own KV cache; inputs [enorm(embd x_q) | hnorm(h_{q-1})] eh_proj per row), any number of rows
//     (prompts included) in passes of up to PF_TMAX; chunk-size independent, so the MTP cache does not depend on how
//     rows were batched;
//   - the draft entry and chained drafts run the single-row graphs of orn_mtp.cuh (Mtp::g_ext / g_chain), with the cheap
//     draft head (DraftHead: IQ4_NL copy of the trunk head, optionally a vocabulary subset; proposals only);
//   - trunk hiddens (output-normed states) of prompt rows come from the chunk path's final residual rows.
// Validity of the stored hiddens / MTP rows follows the tokens they were computed from (stoks): at the start of each
// request both are cut to the longest common prefix with the session's tokens, so drafts (and with them the random
// stream of sampled requests) never depend on earlier requests.
#pragma once
#include <numeric>

namespace orn {
namespace spk {
// T rows of MTP inputs: cat row t = [RMSNorm(embd(tok_t)) enorm | RMSNorm(h_t) hnorm] (f16, [T][2E])
template <bool BF>
__global__ void __launch_bounds__(pf::RT) k_mtp_in_rows(const int* toks, WQ emb, const float* __restrict__ h, const float* we, const float* wh,
                                                        half* cat) {
    __shared__ float red[pf::RT / 32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    const long row = toks[t];
    float v[8], y[8];
    if constexpr (BF) {
        const uint16_t* r = (const uint16_t*) emb.p[0] + row * E + i0;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __uint_as_float((unsigned) r[k] << 16);
    } else {
        const int sb = i0 / 256, j = (i0 % 256) / 32, l0 = i0 % 32;
        const uint8_t* meta = (const uint8_t*) emb.p[1] + (row * (E / 256) + sb) * 16;
        const uint8_t* qs = (const uint8_t*) emb.p[0] + (row * (E / 256) + sb) * 128 + (j >> 1) * 32;
        const float d = __half2float(*(const half*) meta), dmin = __half2float(*(const half*) (meta + 2));
        int sc, mm;
        mv::q4k_sm(j, meta + 4, sc, mm);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = (j & 1) ? (qs[l0 + k] >> 4) : (qs[l0 + k] & 0xF);
            v[k] = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) sc), (float) c), __fmul_rn(dmin, (float) mm));
        }
    }
    pf::rms8(v, we, y, red);
    pf::store8h(cat + (size_t) t * 2 * E + i0, y);
    __syncthreads();
    pf::load8f(h + (size_t) t * E + i0, v);
    pf::rms8(v, wh, y, red);
    pf::store8h(cat + (size_t) t * 2 * E + E + i0, y);
}
// trunk hiddens of chunk rows: RMSNorm(x_t) out_norm (f32)
__global__ void __launch_bounds__(pf::RT) k_hidden_rows(const float* __restrict__ x, const float* w, float* __restrict__ y) {
    __shared__ float red[pf::RT / 32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[8], o[8];
    pf::load8f(x + (size_t) t * E + i0, v);
    pf::rms8(v, w, o, red);
    pf::store8f(y + (size_t) t * E + i0, o);
}
__global__ void k_copy_pred(const int* pred, int* dst, int i) { dst[i] = *pred; }
}  // namespace spk

struct SpecStats {
    int rounds = 0, plain = 0, drafted = 0, accepted = 0, emitted = 0, catchup = 0;
    int width[vr::RMAX + 1] = {};
    double ms_draft = 0, ms_verify = 0, ms_plain = 0, ms_total = 0;
    std::string json() const {
        char b[512];
        snprintf(b, sizeof b,
                 "{\"rounds\":%d,\"plain_steps\":%d,\"drafted\":%d,\"accepted\":%d,\"accept_rate\":%.4f,\"tokens_per_round\":%.3f,\"draft_ms\":%.1f,"
                 "\"verify_ms\":%.1f,\"plain_ms\":%.1f}",
                 rounds, plain, drafted, accepted, drafted ? (double) accepted / drafted : 0.0, rounds ? (double) (accepted + rounds) / rounds : 0.0,
                 ms_draft, ms_verify, ms_plain);
        return b;
    }
};
struct SpecCfg {
    int k = -1;                  // drafts per round: > 0 fixed, 0 = plain steps only, -1 = the gate (up to kmax)
    int kmax = 3;
    ornfe::SamplerCfg sc;
};

// Cost (ms) of a plain step, a draft entry (with the loop's catch-up share) and a verify pass of R rows + commit, by
// depth (vbench / mtpbench on each file, exclusive). Linear interpolation, flat beyond the last column. The gate only
// compares these numbers with each other: no wall clock enters a decision.
constexpr int CM_ND = 6;
constexpr int CM_DEPTH[CM_ND] = {0, 2048, 8192, 30000, 65536, 262144};
struct CostModel {
    const char* name;
    double plain[CM_ND], draft[CM_ND];
    double ver[vr::RMAX + 1][CM_ND];
    // sampling at T > 0 (GPU candidate step + host draw, gpu_sample.cuh): one row (a plain step or a draft), and the
    // verify rows of a round (one launch for all rows, then the host distributions of the rows consulted)
    double samp1 = 0, sampv = 0;
    static double at(const double* y, int pos) {
        if (pos <= CM_DEPTH[0]) return y[0];
        for (int i = 1; i < CM_ND; ++i)
            if (pos <= CM_DEPTH[i]) return y[i - 1] + (y[i] - y[i - 1]) * (pos - CM_DEPTH[i - 1]) / (double) (CM_DEPTH[i] - CM_DEPTH[i - 1]);
        return y[CM_ND - 1];
    }
};
#include "orn_spec_costs.h"

// acceptance priors of drafts 1..3 (conditional on the earlier ones), offline (mtpeval, 8 prompts, draft head q4:65536)
static const double kAccPrior[3][3] = {{0.78, 0.66, 0.47},    // greedy
                                       {0.80, 0.67, 0.55},    // T <= 0.75
                                       {0.79, 0.65, 0.44}};   // T > 0.75
struct Gate {
    const CostModel* cm = nullptr;
    double n[vr::RMAX] = {}, acc[vr::RMAX] = {};
    const double* prior = kAccPrior[0];
    double w = 16;               // prior weight (pseudo-observations). Lower values adapt faster to a bad prompt but
                                 // give up on the noise of the first rounds: at 5 the 1k cell saw 1 draft in 6 and
                                 // stopped (69.4 tok/s against 76.3), while the acceptance recovers a few rounds later
    int backoff = 8, plain_left = 0;
    bool probe_next = false, probed = false;
    bool sampled = false;
    void reset(const ornfe::SamplerCfg& sc) {
        sampled = sc.temp > 0.f;
        for (int i = 0; i < vr::RMAX; ++i) n[i] = acc[i] = 0;
        prior = kAccPrior[sc.temp <= 0.f ? 0 : sc.temp <= 0.75f ? 1 : 2];
        backoff = 8; plain_left = 0; probe_next = false; probed = false;
    }
    // acceptance of draft i given drafts 0..i-1 accepted: prior pseudo-counts + this request's counts; the prior of a
    // deeper draft follows the request's own first-draft rate
    double a(int i) const {
        const double p0 = prior[0];
        if (i == 0) return (p0 * w + acc[0]) / (w + n[0]);
        const double p = std::min(0.98, (i < 3 ? prior[i] : prior[2]) * a(0) / p0);
        return (p * w + acc[i]) / (w + n[i]);
    }
    // the best k the tables would choose at pos, without touching the backoff state (used to decide whether to fill
    // the drafter's cache before the first token)
    int peek(int pos, int kmax) const {
        const double s1 = sampled ? cm->samp1 : 0.0, sv = sampled ? cm->sampv : 0.0;
        double best = 1.05 / (CostModel::at(cm->plain, pos) + s1);
        int bk = 0;
        double ek = 1, pr = 1;
        for (int k = 1; k <= kmax && k + 1 <= vr::RMAX; ++k) {
            pr *= a(k - 1); ek += pr;
            const double cost = k * (CostModel::at(cm->draft, pos) + s1) + CostModel::at(cm->ver[k + 1], pos) + sv;
            if (ek / cost > best) { best = ek / cost; bk = k; }
        }
        return bk;
    }
    bool may_probe = true;   // false when the drafter's cache was not filled for this request
    int pick(int pos, int kmax) {
        if (plain_left > 0) { if (--plain_left == 0) probe_next = true; return 0; }
        if (probe_next) {
            probe_next = false;
            // A probe costs the MTP catch-up (0.35 s at 256k) and only pays if the drafts are accepted often: skip it
            // when even a 95 % first draft would not beat a plain step (at 262k an extra verify row re-reads the cache).
            const double s1p = sampled ? cm->samp1 : 0.0, svp = sampled ? cm->sampv : 0.0;
            const double best1 = (1.0 + 0.95) /
                (CostModel::at(cm->draft, pos) + CostModel::at(cm->ver[2], pos) + s1p + svp) * CostModel::at(cm->plain, pos);
            if (best1 > 1.02 && !probed && may_probe) { probed = true; return 1; }   // one probe per request: its catch-up costs a
                                                                       // fixed ~55 ms at depth (a chunk pass over
                                                                       // the MTP layer) and the answer rarely changes
        }
        const double s1 = sampled ? cm->samp1 : 0.0, sv = sampled ? cm->sampv : 0.0;
        // 5 % safety margin: the tables are measured to +-5-10 %, and a round that only ties a plain step loses 5-10 %
        // when the acceptance comes in below the prior (the 65k 4-bit cell did: 1.6 % predicted, -6 % measured).
        double best = 1.05 / (CostModel::at(cm->plain, pos) + s1);
        int bk = 0;
        double ek = 1, pr = 1;
        for (int k = 1; k <= kmax && k + 1 <= vr::RMAX; ++k) {
            pr *= a(k - 1); ek += pr;
            const double cost = k * (CostModel::at(cm->draft, pos) + s1) + CostModel::at(cm->ver[k + 1], pos) + sv;
            if (ek / cost > best) { best = ek / cost; bk = k; }
        }
        if (bk == 0) { plain_left = backoff; backoff = std::min(256, backoff * 2); }
        else backoff = 8;
        return bk;
    }
    void update(int k, int accepted) {
        for (int i = 0; i < k && i <= accepted; ++i) { n[i] += 1; if (i < accepted) acc[i] += 1; }
    }
};

// the target distribution of the plain sampler (ornfe::Sampler::sample) as a sparse list: logits after bias and
// penalties, top_k or the 1024 largest, softmax at T, min_p, top_p
#include "../spec_sample.h"
#include "../gpu_sample.cuh"
using specs::SDist; using specs::dist_at;
static void sampler_dist(const ornfe::SamplerCfg& c, const std::vector<int>& counts, const float* lg0, SDist& D) {
    specs::sampler_dist(c, counts, lg0, VOCAB, D);
}

struct Spec {
    Engine& e;
    Session& ses;
    Mtp M;
    DraftHead dh;
    VScr V;
    float* hall = nullptr;       // [ctx][E] trunk hiddens by position, valid for [0, hall_n)
    float* h_in = nullptr;       // the draft entry's h (input of M.g_ext)
    half* cat = nullptr;         // [PF_TMAX][2E] MTP catch-up inputs
    int *d_n = nullptr, *d_drafts = nullptr, *d_ctok = nullptr, *d_cpos = nullptr, *d_crpos = nullptr;
    int hall_n = 0;
    // The drafter's own KV cache is a sliding window: cache row r holds the pair q = mtp_base + 1 + r, so its own
    // attention costs O(MTP_WIN) instead of O(P). Without it the first draft after a 256k prompt ran the MTP layer over
    // the whole prompt (quadratic: ~41 s at 256k, ~7 s at 65k) inside generation. Drafts are proposals only, so a
    // window cannot change the output; it just sees less history when proposing. MTP_ALLOC leaves room for a whole
    // generation before the window has to slide (a slide recomputes the window from scratch).
    static constexpr int MTP_WIN = 16384, MTP_ALLOC = MTP_WIN + 8192;
    int mtp_base = 0;            // absolute position of cache row 0
    int mtp_n = 1;               // next pair q to compute: rows [0, mtp_n - 1 - mtp_base) hold pairs [mtp_base + 1, mtp_n)
    std::vector<int> stoks;      // tokens the hiddens / MTP rows were computed from
    cudaGraphExec_t gv[2][vr::RMAX + 1] = {}, gc = nullptr;   // [screened head][R]
    std::mt19937_64 rng;
    gsamp::GSampler G;         // GPU candidate step of the sampler (gpu_sample.cuh)
    Gate gate;
    const CostModel* cm = nullptr;

    Spec(Session& s, const Args& a) : e(s.e), ses(s) {
        if (!e.m.mtp_eh.p[0]) { fprintf(stderr, "spec: blk.40 not loaded\n"); exit(1); }
        hall = zalloc<float>((size_t) e.max_ctx * E);
        h_in = zalloc<float>(E);
        cat = zalloc<half>((size_t) pf::PF_TMAX * 2 * E);
        d_n = zalloc<int>(1); d_drafts = zalloc<int>(vr::RMAX); d_ctok = zalloc<int>(pf::PF_TMAX); d_cpos = zalloc<int>(1); d_crpos = zalloc<int>(1);
        M.out_q8 = e.out_q8;
        M.init(e.m, MTP_ALLOC, e.st);
        e.ast[MTP_LAYER] = M.ast;
        Args da = a;
        if (!a.has("dh")) { da.kv["dh"] = "q4"; if (!a.has("dh-n")) da.kv["dh-n"] = "65536"; }
        if (!da.has("dh-rank") && da.str("dh", "full") != "full") da.kv["dh-rank"] = "/data/orinfer-orns-out/vocab/soft_rank.i32";
        dh_from_args(dh, e.m, da, e.st);
        dh.scatter = true;   // sampled drafts read the full-vocabulary row (-inf outside the subset)
        M.dh = &dh;
        vr_alloc_spec(e);
        V.init();
        CK(cudaDeviceSynchronize());
        ses.on_fed = [this](int a0, int T, bool chunk) { fed_hook(a0, T, chunk); };
        cm = cost_model_for(e.m.L[0].gate.fmt == F_F8);
        // warm-ups outside any capture (attributes, weight-range caches), then the graphs; state is reset afterwards
        e.reset();
        CK(cudaMemsetAsync(V.tok, 0, vr::RMAX * 4, e.st));
        M.set_tok(0); M.set_pos(0, 1);
        M.capture(h_in);
        for (int R = 1; R <= vr::RMAX; ++R) { vr_enqueue(e, V, R); CK(cudaStreamSynchronize(e.st)); }
        for (int hm = 0; hm < (e.hs_on ? 2 : 1); ++hm) {
            vr8::vr_screen() = hm == 1;
            if (hm) for (int R = 1; R <= vr::RMAX; ++R) { vr_enqueue(e, V, R); CK(cudaStreamSynchronize(e.st)); }
            for (int R = 1; R <= vr::RMAX; ++R) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal)); vr_enqueue(e, V, R); CK(cudaStreamEndCapture(e.st, &g));
                CK(cudaGraphInstantiate(&gv[hm][R], g, 0)); CK(cudaGraphDestroy(g));
            }
        }
        vr8::vr_screen() = false;
        {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(e.st, cudaStreamCaptureModeThreadLocal)); vr_commit(e, d_n); CK(cudaStreamEndCapture(e.st, &g));
            CK(cudaGraphInstantiate(&gc, g, 0)); CK(cudaGraphDestroy(g));
        }
        int zero = 0; CK(cudaMemcpy(d_ctok, &zero, 4, cudaMemcpyHostToDevice));
        mtp_rows(0, 1);   // weight-range caches of the chunk GEMMs
        CK(cudaStreamSynchronize(e.st));
        e.reset();
        hall_n = 0; mtp_base = 0; mtp_n = 1; stoks.clear();
        CK(cudaDeviceSynchronize());
        fprintf(stderr, "spec: MTP drafter, head %s, cost table %s\n", dh.fmt == DH_FULL ? "full" : "IQ4_NL copy", cm->name);
    }
    // positions [a, a + T) were (re)fed (tokens in ses.fed): their trunk hiddens into hall; later state is stale
    void fed_hook(int a, int T, bool chunk) {
        hall_n = std::min(hall_n, a);
        mtp_n = std::min(mtp_n, a + 1);
        if ((int) stoks.size() > a) stoks.resize(a);
        if ((int) stoks.size() == a) stoks.insert(stoks.end(), ses.fed.begin() + a, ses.fed.begin() + a + T);
        if (hall_n < a) return;   // a gap without hiddens (token-path prompt rows): drafts wait, output unchanged
        if (chunk) spk::k_hidden_rows<<<T, pf::RT, 0, e.st>>>(pf::buf().x, e.m.out_norm, hall + (size_t) a * E);
        else if (T == 1) CK(cudaMemcpyAsync(hall + (size_t) a * E, e.s.hout, E * 4, cudaMemcpyDeviceToDevice, e.st));
        else return;
        CK(cudaGetLastError());
        hall_n = a + T;
    }
    // the session's tokens may have changed without fed_hook (checkpoint restore): keep the common prefix only
    void sync_valid() {
        const int n = (int) std::min(stoks.size(), ses.fed.size());
        int c = 0;
        while (c < n && stoks[c] == ses.fed[c]) ++c;
        stoks.resize(c);
        hall_n = std::min(hall_n, c);
        mtp_n = std::min(mtp_n, c + 1);
    }
    // MTP pairs q = q0 .. q0 + T - 1 (tokens d_ctok[0..T), hiddens hall[q0 - 1 ..]) through the chunk path's layer code
    void mtp_rows(int q0, int T) {
        const int c0 = std::max(q0 - 1, 0);                 // absolute hidden row
        const int cpos = std::max(q0 - 1, 0) - mtp_base;    // cache row (window relative)
        const int crpos = q0 - mtp_base;                    // rope position: only differences matter, the shift is free
        CK(cudaMemcpyAsync(d_cpos, &cpos, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(d_crpos, &crpos, 4, cudaMemcpyHostToDevice, e.st));
        pf::Buf& B = pf::buf();
        const float* hr = hall + (size_t) c0 * E;
        if (e.m.tok_embd.fmt == F_BF16) spk::k_mtp_in_rows<true><<<T, pf::RT, 0, e.st>>>(d_ctok, e.m.tok_embd, hr, e.m.mtp_enorm, e.m.mtp_hnorm, cat);
        else spk::k_mtp_in_rows<false><<<T, pf::RT, 0, e.st>>>(d_ctok, e.m.tok_embd, hr, e.m.mtp_enorm, e.m.mtp_hnorm, cat);
        CK(cudaGetLastError());
        pfg::dense(e.m.mtp_eh, 2 * E, cat, 2 * E, T, B.x, E, e.st);
        pf::k_norm_rows<<<T, pf::RT, 0, e.st>>>(B.x, e.m.L[MTP_LAYER].attn_norm, B.ah);
        pf::Ctx c{&e.m, e.gst, e.ast, d_cpos, d_crpos, nullptr};
        pf::layer(c, B, MTP_LAYER, T, nullptr, e.st);
        CK(cudaGetLastError());
    }
    // catch-up of the pairs q = mtp_n .. P - 1 (P = positions fed); returns rows run
    int catch_up() {
        const int P = (int) ses.fed.size();
        const int qend = std::min(P, hall_n + 1);   // pair q needs h_{q-1}
        if (mtp_n > qend) mtp_n = qend;             // rows past the sequence are stale
        if (mtp_n < mtp_base + 1 || qend - 1 - mtp_base > MTP_ALLOC) {
            // the window no longer covers the rows we need (a new prompt, or a generation longer than the slack):
            // restart it at the last MTP_WIN pairs and recompute from scratch
            mtp_base = std::max(0, qend - 1 - MTP_WIN);
            mtp_n = mtp_base + 1;
        }
        int done = 0;
        while (mtp_n < qend) {
            const int T = std::min(qend - mtp_n, pf::PF_TMAX);
            CK(cudaMemcpyAsync(d_ctok, ses.fed.data() + mtp_n, (size_t) T * 4, cudaMemcpyHostToDevice, e.st));
            mtp_rows(mtp_n, T);
            CK(cudaStreamSynchronize(e.st));   // d_ctok reused
            mtp_n += T; done += T;
        }
        return done;
    }
    // Generation from token y (already sampled from ses.logits and handled by the caller; not fed). emit(t) for each
    // further token (it must call smp.accept(t)); false ends the turn (t is then not fed). Returns tokens emitted.
    int generate(int y, int maxn, const SpecCfg& c, ornfe::Sampler& smp, const std::function<bool(int)>& emit, SpecStats& S) {
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
        const auto t_start = clk::now();
        const bool greedy = c.sc.temp <= 0.f;
        rng.seed(c.sc.seed ^ 0x9E3779B97F4A7C15ull);
        gate.reset(c.sc);
        gate.cm = cm;
        sync_valid();
        std::vector<float> lg(VOCAB), ml(VOCAB);
        if (!G.n) G.init(VOCAB, vr::RMAX);
        const bool gs = gsamp::usable(c.sc, VOCAB);   // sampling on the GPU (same stream as the host sampler)
        std::vector<SDist> qd(vr::RMAX);
        int n_emit = 0;
        // The drafter's cache costs ~0.35 s to fill at depth (a pass over its window). Fill it before the first token
        // when the gate expects to draft there, so the cost lands in the prompt's tail instead of the first rounds;
        // otherwise never fill it and never probe (a probe would pay that 0.35 s for a decision that rarely changes).
        {
            const int P0 = (int) ses.fed.size();
            gate.may_probe = c.k != 0 && (c.k > 0 || gate.peek(P0, c.kmax) > 0);
            if (gate.may_probe) catch_up();
        }
        while (n_emit < maxn) {
            const int P = (int) ses.fed.size();
            const int room = ses.ctx() - P;
            if (room <= 0) break;
            const bool host_greedy = greedy && (!c.sc.bias.empty() || c.sc.presence != 0.f || c.sc.frequency != 0.f);
            int k = c.k >= 0 ? c.k : gate.pick(P, c.kmax);
            k = std::min({k, vr::RMAX - 1, room - 1, maxn - n_emit - 1});
            if (k <= 0 || hall_n < P || P < 1 || host_greedy) {
                const auto t0 = clk::now();
                int nx;
                if (greedy && !host_greedy) nx = ses.feed_greedy(y);
                else if (gs) { ses.feed(y, true, false); nx = gsamp::draw(smp, G, e.s.logits, e.st); }
                else { ses.feed(y, true); lg = ses.logits; nx = smp.sample(lg); }
                ++S.plain;
                S.ms_plain += ms_since(t0);
                ++n_emit;
                if (!emit(nx)) break;
                y = nx;
                continue;
            }
            // ---- draft: catch-up, then the draft entry (h_{P-1}, y) at cache P - 1 and chained entries
            const auto t0 = clk::now();
            S.catchup += catch_up();
            CK(cudaMemcpyAsync(h_in, hall + (size_t) (P - 1) * E, E * 4, cudaMemcpyDeviceToDevice, e.st));
            M.set_pos(P - 1 - mtp_base, P - mtp_base);
            M.set_tok(y);
            CK(cudaGraphLaunch(M.g_ext, e.st));
            mtp_n = P + 1;
            std::vector<int> d(k);
            if (greedy) {
                for (int i = 0; i < k; ++i) {
                    spk::k_copy_pred<<<1, 1, 0, e.st>>>(M.s.pred, d_drafts, i);
                    if (i + 1 < k) CK(cudaGraphLaunch(M.g_chain, e.st));   // the entry fed pred as its next token
                }
                CK(cudaMemcpyAsync(d.data(), d_drafts, k * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
            } else {
                for (int i = 0; i < k; ++i) {
                    if (gs) gsamp::dist(c.sc, smp.counts, G, M.s.logits, e.st, qd[i]);
                    else {
                        CK(cudaMemcpyAsync(ml.data(), M.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                        CK(cudaStreamSynchronize(e.st));
                        sampler_dist(c.sc, smp.counts, ml.data(), qd[i]);
                    }
                    d[i] = specs::draw(qd[i], rng);
                    if (i + 1 < k) { M.set_tok(d[i]); CK(cudaGraphLaunch(M.g_chain, e.st)); }
                }
            }
            S.ms_draft += ms_since(t0);
            // ---- verify
            const auto t1 = clk::now();
            const int R = k + 1;
            std::vector<int> vt(R);
            vt[0] = y;
            for (int i = 0; i < k; ++i) vt[i + 1] = d[i];
            CK(cudaMemcpyAsync(V.tok, vt.data(), R * 4, cudaMemcpyHostToDevice, e.st));
            CK(cudaGraphLaunch(gv[e.head_mode && e.hs_on ? 1 : 0][R], e.st));
            int a = 0, nx = -1;
            if (greedy) {
                std::vector<int> pr(R);
                CK(cudaMemcpyAsync(pr.data(), V.pred, R * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
                while (a < k && pr[a] == d[a]) ++a;
                nx = pr[a];
            } else {
                const int K = gs ? gsamp::rows(c.sc, smp.counts, d.data(), G, V.row[0].logits, VOCAB, R, e.st) : 0;
                a = specs::accept_round(k, d.data(), qd.data(), [&](int r, SDist& pd) {
                    if (gs) { specs::dist_from_cands(c.sc, G.h_id + (size_t) r * K, G.h_v + (size_t) r * K, K, pd); return; }
                    CK(cudaMemcpyAsync(lg.data(), V.row[r].logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                    CK(cudaStreamSynchronize(e.st));
                    sampler_dist(c.sc, smp.counts, lg.data(), pd);
                }, smp.counts, rng, nx);
            }
            S.ms_verify += ms_since(t1);
            ++S.rounds; S.drafted += k; S.accepted += a; ++S.width[R];
            if (c.k < 0) gate.update(k, a);
            int n_commit = a + 1;
            bool stop = false;
            for (int i = 0; i <= a; ++i) {
                const int t = i < a ? d[i] : nx;
                ++n_emit;
                const bool cont = emit(t) && n_emit < maxn;
                if (!cont) { n_commit = i + 1; stop = true; break; }
            }
            CK(cudaMemcpyAsync(d_n, &n_commit, 4, cudaMemcpyHostToDevice, e.st));
            CK(cudaGraphLaunch(gc, e.st));
            CK(cudaMemcpyAsync(hall + (size_t) P * E, V.row[0].hout, (size_t) n_commit * E * 4, cudaMemcpyDeviceToDevice, e.st));
            const bool contiguous = hall_n == P;
            ses.push_fed(y);
            for (int i = 0; i + 1 < n_commit; ++i) ses.push_fed(d[i]);
            stoks.resize(std::min((int) stoks.size(), P));
            if ((int) stoks.size() == P) stoks.insert(stoks.end(), ses.fed.begin() + P, ses.fed.end());
            if (contiguous) hall_n = P + n_commit;
            if (mtp_n > P + 1) mtp_n = P + 1;   // rows of the chained drafts are speculative
            CK(cudaStreamSynchronize(e.st));
            if (stop) break;
            y = nx;
        }
        ses.logits_ok = false;
        S.emitted += n_emit;
        S.ms_total += ms_since(t_start);
        return n_emit;
    }
};

// ------------------------------------------------------------------------------------------ orn hscheck
// Screened head (orn_hs.cuh) against the full BF16 head on the file's head (globals only): R = 1..4 rows of
// x = out_norm * g (g standard normal: the shape of an output-normed state), half of them with a planted peak along a
// head row; for K = 1, 40, 1024: every row's K largest full-head logits must be finite in the screened output and
// bit-equal, every finite screened value bit-equal to the full head, and no other row finite above the K-th value.
static int cmd_hscheck(const Args& a) {
    Model m;
    load_model(a.str("model", DEF_MODEL).c_str(), m, 0, true);
    if (m.head.fmt != F_BF16) { fprintf(stderr, "hscheck: head is not BF16\n"); return 1; }
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    hs::HeadScreen H; hs::build(H, m.head.p[0], st);
    std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> wn(E); CK(cudaMemcpy(wn.data(), m.out_norm, E * 4, cudaMemcpyDeviceToHost));
    std::vector<uint16_t> hrow(E);
    auto hb = [](uint16_t u) { const uint32_t v = (uint32_t) u << 16; float f; memcpy(&f, &v, 4); return f; };
    float *X, *Yf, *Ys; CK(cudaMalloc(&X, 4 * E * 4)); CK(cudaMalloc(&Yf, (size_t) 4 * VOCAB * 4)); CK(cudaMalloc(&Ys, (size_t) 4 * VOCAB * 4));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    long bad = 0; double tf = 0, ts = 0; int nt = 0; long ncand = 0, nrow = 0;
    const int trials = (int) a.num("trials", 6);
    for (int tr = 0; tr < trials; ++tr)
        for (int R = 1; R <= 4; ++R) {
            std::vector<float> xh(4 * E);
            for (int r = 0; r < R; ++r) {
                const bool peak = (tr + r) % 2 == 1;
                const long pr = rng() % VOCAB;
                if (peak) CK(cudaMemcpy(hrow.data(), (const uint16_t*) m.head.p[0] + pr * E, E * 2, cudaMemcpyDeviceToHost));
                double n2 = 0; for (int i = 0; i < E && peak; ++i) { const float w = hb(hrow[i]); n2 += (double) w * w; }
                for (int i = 0; i < E; ++i) {
                    float g = nd(rng);
                    if (peak) g += 4.f * std::sqrt((float) E) * hb(hrow[i]) / (float) std::sqrt(n2) / std::max(1e-3f, std::fabs(wn[i]));
                    xh[r * E + i] = wn[i] * g;
                }
            }
            CK(cudaMemcpy(X, xh.data(), (size_t) R * E * 4, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(e0, st));
            for (int r = 0; r < R; ++r) wf8::k_mv_bf16<E, NW_HEAD, 1, 1, BF_SPLIT><<<VOCAB / 16, NW_HEAD * 32, 0, st>>>(bfw(m.head), X + r * E, E, Yf + (size_t) r * VOCAB, 0);
            CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); tf += ms / R;
            std::vector<float> yf((size_t) R * VOCAB), ys((size_t) R * VOCAB);
            CK(cudaMemcpy(yf.data(), Yf, yf.size() * 4, cudaMemcpyDeviceToHost));
            for (int K : {1, 40, 1024}) {
                CK(cudaMemcpyAsync(H.k, &K, 4, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(e0, st));
                hs::enqueue(H, m.head.p[0], X, E, R, Ys, VOCAB, st);
                CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (K == 1) { ts += ms; ++nt; }
                CK(cudaMemcpy(ys.data(), Ys, ys.size() * 4, cudaMemcpyDeviceToHost));
                std::vector<int> nc(4); CK(cudaMemcpy(nc.data(), H.ncand, 16, cudaMemcpyDeviceToHost));
                for (int r = 0; r < R; ++r) {
                    const float* f = yf.data() + (size_t) r * VOCAB; const float* q = ys.data() + (size_t) r * VOCAB;
                    std::vector<int> idx(VOCAB); std::iota(idx.begin(), idx.end(), 0);
                    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int x, int y) { return f[x] > f[y] || (f[x] == f[y] && x < y); });
                    const float kth = f[idx[K - 1]];
                    for (int j = 0; j < K; ++j) bad += memcmp(&f[idx[j]], &q[idx[j]], 4) != 0;
                    for (int i = 0; i < VOCAB; ++i) if (std::isfinite(q[i])) { bad += memcmp(&f[i], &q[i], 4) != 0; } else if (f[i] > kth) ++bad;
                    if (K == 1) { ncand += nc[r]; ++nrow; }
                }
            }
        }
    printf("hscheck: %d calls; full head %.3f ms per row, screened (K = 1) %.3f ms per call; candidates per row (K = 1) %.1f; %ld violations -> %s\n",
           nt, tf / nt, ts / nt, (double) ncand / std::max(1L, nrow), bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

// ------------------------------------------------------------------------------------------ server binding
struct SpecServe : SpecIface {
    Spec sp;
    SpecServe(Session& s, const Args& a) : sp(s, a) {}
    int generate(int y, int maxn, const ornfe::SamplerCfg& sc, ornfe::Sampler& smp, const std::function<bool(int)>& emit, std::string& stats) override {
        SpecCfg c; c.sc = sc; c.k = sc.spec_k;
        SpecStats S;
        const int n = sp.generate(y, maxn, c, smp, emit, S);
        stats = "{\"mode\":\"auto\",\"drafter\":\"mtp\"," + S.json().substr(1);
        return n;
    }
};
static const bool g_spec_bound = [] { g_make_spec = [](Session& s, const Args& a) -> SpecIface* { return new SpecServe(s, a); }; return true; }();

}  // namespace orn
