// q4_spec.h — speculative decoding with the MTP block (included by q4.cu after Engine).
//
// Round at trunk position p with the next token x (not yet fed), hprev = trunk hidden of p - 1, MTP rows < p done:
//   D = 0 (plain): MTP row p (x, hprev) without head (keeps the MTP cache complete), plain step of x -> y.
//   D >= 1: MTP row p with head -> d1, chained MTP rows (draft, MTP residual) -> d2 .. dD; verify [x, d1 .. dD] in one
//   pass (rows byte-identical to plain steps); accept the leading drafts that the rows confirm; commit; MTP rows for
//   the accepted drafts' positions from the verify rows' hiddens (catch-up, no head).
// Greedy: a draft is confirmed when it equals the row's argmax: output identical to plain greedy.
// Sampled: T=0 drafts are greedy (point mass); at T>0 the MTP draft token d at row i is drawn from the draft head's
// temperature/top-k/top-p distribution q_i (exact rescored screen candidates), accepted with min(1, p_i(d)/q_i(d)),
// and on rejection the row's token is drawn from norm(max(0, p_i - q_i)) over the target support; after D accepted
// drafts the last row is sampled from p_D. Every emitted token then has exactly the plain sampler's distribution.
// Gate: per round the D in 0..DMAX maximizing expected tokens / expected time, from running acceptance estimates per
// chain position and costs measured at start (calibrate()).
#pragma once
// (included inside namespace qw by q4.cu; <random> comes from there)

// Device candidate pre-filter for sampled decoding: per row the maximum logit, then every logit >= max - 30.5 T
// (a superset of the host cut max - 30 T) compacted as (value, id) on the device; the host applies the exact cut to
// those, so Sampler::dist sees the same candidate set as from the full row (order-free: it sorts by a total order).
constexpr int SMP_NB = 128, SMP_CAP = 16384;
struct SmpCand { float v; int i; };
__global__ void __launch_bounds__(256) k_smp_max(const float* __restrict__ l, float* part) {
    const float* x = l + (size_t) blockIdx.y * VOCAB;
    constexpr int PER = (VOCAB + SMP_NB - 1) / SMP_NB;
    const int i0 = blockIdx.x * PER, i1 = min(VOCAB, i0 + PER);
    float m = -INFINITY;
    for (int i = i0 + threadIdx.x; i < i1; i += 256) m = fmaxf(m, x[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    __shared__ float w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < 8; ++k) m = fmaxf(m, w[k]);
        part[blockIdx.y * SMP_NB + blockIdx.x] = m;
    }
}
// row max of the partials (every block of a row computes the same value the same way), the loose cut and the bin map
constexpr int SMP_BINS = 1024;
__device__ __forceinline__ float smp_rowmax(const float* __restrict__ part, int row) {
    __shared__ float smx;
    if (threadIdx.x < 32) {
        float m = -INFINITY;
        for (int k = threadIdx.x; k < SMP_NB; k += 32) m = fmaxf(m, part[row * SMP_NB + k]);
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
        if (threadIdx.x == 0) smx = m;
    }
    __syncthreads();
    return smx;
}
__device__ __forceinline__ int smp_bin(float v, float thr, float mx) {   // monotone in v
    if (!(mx > thr)) return SMP_BINS - 1;
    const float f = (v - thr) * ((float) SMP_BINS / (mx - thr));
    return min(SMP_BINS - 1, max(0, (int) f));
}
__global__ void __launch_bounds__(256) k_smp_hist(const float* __restrict__ l, const float* __restrict__ part, float temp, int* hist) {
    const int row = blockIdx.y;
    const float* x = l + (size_t) row * VOCAB;
    __shared__ int h[SMP_BINS];
    for (int k = threadIdx.x; k < SMP_BINS; k += 256) h[k] = 0;
    const float mx = smp_rowmax(part, row), thr = mx - 30.5f * temp;
    constexpr int PER = (VOCAB + SMP_NB - 1) / SMP_NB;
    const int i0 = blockIdx.x * PER, i1 = min(VOCAB, i0 + PER);
    for (int i = i0 + threadIdx.x; i < i1; i += 256) { const float v = x[i]; if (v >= thr) atomicAdd(&h[smp_bin(v, thr, mx)], 1); }
    __syncthreads();
    for (int k = threadIdx.x; k < SMP_BINS; k += 256) if (h[k]) atomicAdd(&hist[row * SMP_BINS + k], h[k]);
}
// candidates: v >= thr and bin(v) >= b*, b* = the highest bin with at least `keep` values at or above it (0 when the
// cut holds fewer): every value in the host's top `keep` of the cut set is included (bin is monotone)
__global__ void __launch_bounds__(256) k_smp_filt(const float* __restrict__ l, const float* __restrict__ part, float temp, int keep,
                                                  const int* __restrict__ hist, int* cnt, SmpCand* cand) {
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    const float* x = l + (size_t) row * VOCAB;
    const float mx = smp_rowmax(part, row), thr = mx - 30.5f * temp;
    __shared__ int sb;
    if (threadIdx.x == 0) {
        int c = 0, b = SMP_BINS - 1;
        for (; b > 0; --b) { c += hist[row * SMP_BINS + b]; if (c >= keep) break; }
        sb = b;
    }
    __syncthreads();
    const int bs = sb;
    constexpr int PER = (VOCAB + SMP_NB - 1) / SMP_NB;
    const int i0 = blockIdx.x * PER, i1 = min(VOCAB, i0 + PER);
    for (int b = i0; b < i1; b += 256) {
        const int i = b + threadIdx.x;
        const float v = i < i1 ? x[i] : -INFINITY;
        const bool p = i < i1 && v >= thr && smp_bin(v, thr, mx) >= bs;
        const unsigned mk = __ballot_sync(~0u, p);
        if (!mk) continue;
        int base = 0;
        if (lane == 0) base = atomicAdd(cnt + row, __popc(mk));
        base = __shfl_sync(~0u, base, 0);
        const int pos = base + __popc(mk & ((1u << lane) - 1));
        if (p && pos < SMP_CAP) cand[(size_t) row * SMP_CAP + pos] = SmpCand{v, i};
    }
}

struct Sampler {
    float temp = 0.f, top_p = 1.f;
    int top_k = 0;
    std::mt19937_64 rng{11};
    std::vector<std::pair<float, int>> buf;
    // candidate distribution of logits l (temperature, top-k, top-p), probabilities sum to 1
    void dist(const float* l, std::vector<std::pair<float, int>>& out) {
        float mx = -INFINITY;
        for (int i = 0; i < VOCAB; ++i) mx = std::max(mx, l[i]);
        buf.clear();
        const float cut = mx - 30.f * temp;   // exp(-30) relative: negligible
        for (int i = 0; i < VOCAB; ++i) if (l[i] >= cut) buf.push_back({l[i], i});
        finish(mx, out);
    }
    // the same from the device candidates c[0..n) (a superset of the cut set, any order)
    void dist_cand(const SmpCand* c, int n, std::vector<std::pair<float, int>>& out) {
        float mx = -INFINITY;
        for (int k = 0; k < n; ++k) mx = std::max(mx, c[k].v);
        buf.clear();
        const float cut = mx - 30.f * temp;
        for (int k = 0; k < n; ++k) if (c[k].v >= cut) buf.push_back({c[k].v, c[k].i});
        finish(mx, out);
    }
    void finish(float mx, std::vector<std::pair<float, int>>& out) {
        auto gt = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
        const int keep = top_k > 0 ? top_k : 4096;   // without top-k: the 4096 largest (the rest is below exp(-30) or cut by top-p)
        if ((int) buf.size() > keep) { std::nth_element(buf.begin(), buf.begin() + keep, buf.end(), gt); buf.resize(keep); }
        std::sort(buf.begin(), buf.end(), gt);
        double sum = 0;
        for (auto& c : buf) { c.first = expf((c.first - mx) / temp); sum += c.first; }
        out.clear();
        double acc = 0;
        for (auto& c : buf) {
            out.push_back({(float) (c.first / sum), c.second});
            acc += c.first / sum;
            if (acc >= top_p) break;
        }
        double s2 = 0;
        for (auto& c : out) s2 += c.first;
        for (auto& c : out) c.first = (float) (c.first / s2);
    }
    // distributions of R device logits rows dl[R][VOCAB] through the device pre-filter; a row with more than SMP_CAP
    // candidates falls back to the full row (copied to hl, pinned [R][VOCAB]). Q4_SMP_CHECK=1: every row also through
    // the full-row path, the two lists compared byte for byte (counted in dev_mismatch).
    float* d_part = nullptr; int* d_cnt = nullptr; int* d_hist = nullptr; SmpCand* d_cand = nullptr; int* h_cnt = nullptr; SmpCand* h_cand = nullptr;
    long dev_rows = 0, dev_fallback = 0, dev_mismatch = 0;
    const bool dev_check = getenv("Q4_SMP_CHECK") != nullptr;
    std::vector<std::pair<float, int>> chk;
    void dists(const float* dl, int R, cudaStream_t st, float* hl, std::vector<std::pair<float, int>>* outs) {
        if (!d_part) {
            CK(cudaMalloc(&d_part, (size_t) RMAX * SMP_NB * 4)); CK(cudaMalloc(&d_cnt, RMAX * 4)); CK(cudaMalloc(&d_hist, (size_t) RMAX * SMP_BINS * 4));
            CK(cudaMalloc(&d_cand, (size_t) RMAX * SMP_CAP * sizeof(SmpCand)));
            CK(cudaHostAlloc(&h_cnt, RMAX * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&h_cand, (size_t) RMAX * SMP_CAP * sizeof(SmpCand), cudaHostAllocDefault));
        }
        CK(cudaMemsetAsync(d_cnt, 0, R * 4, st));
        k_smp_max<<<dim3(SMP_NB, R), 256, 0, st>>>(dl, d_part);
        CK(cudaMemsetAsync(d_hist, 0, (size_t) R * SMP_BINS * 4, st));
        k_smp_hist<<<dim3(SMP_NB, R), 256, 0, st>>>(dl, d_part, temp, d_hist);
        k_smp_filt<<<dim3(SMP_NB, R), 256, 0, st>>>(dl, d_part, temp, top_k > 0 ? top_k : 4096, d_hist, d_cnt, d_cand);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(h_cnt, d_cnt, R * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int nmax = 0;
        for (int r = 0; r < R; ++r) nmax = std::max(nmax, std::min(h_cnt[r], SMP_CAP));
        for (int r = 0; r < R; ++r)
            CK(cudaMemcpyAsync(h_cand + (size_t) r * SMP_CAP, d_cand + (size_t) r * SMP_CAP, (size_t) nmax * sizeof(SmpCand), cudaMemcpyDeviceToHost, st));
        bool full = dev_check;
        for (int r = 0; r < R; ++r) full |= h_cnt[r] > SMP_CAP;
        if (full) CK(cudaMemcpyAsync(hl, dl, (size_t) R * VOCAB * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < R; ++r) {
            ++dev_rows;
            if (h_cnt[r] > SMP_CAP) { ++dev_fallback; dist(hl + (size_t) r * VOCAB, outs[r]); continue; }
            dist_cand(h_cand + (size_t) r * SMP_CAP, h_cnt[r], outs[r]);
            if (dev_check) {
                dist(hl + (size_t) r * VOCAB, chk);
                if (chk.size() != outs[r].size() || memcmp(chk.data(), outs[r].data(), chk.size() * sizeof(chk[0]))) ++dev_mismatch;
            }
        }
    }
    int draw(const std::vector<std::pair<float, int>>& d, int skip = -1) {
        double tot = 0;
        for (auto& c : d) if (c.second != skip) tot += c.first;
        double u = std::uniform_real_distribution<double>(0, tot)(rng), a = 0;
        int last = -1;
        for (auto& c : d) { if (c.second == skip) continue; last = c.second; a += c.first; if (u < a) return c.second; }
        return last;
    }
    double uni() { return std::uniform_real_distribution<double>(0, 1)(rng); }
};

// Host suffix / n-gram proposer: indexes 8-grams of the committed sequence in a direct-mapped table (latest
// occurrence per bucket) and, at each round, looks up the 8-gram ending at the current token (seq + x). A match of
// at least suffix_min tokens proposes up to 4 continuation tokens without touching the MTP draft head; the target
// still verifies them, so greedy output is unchanged.
struct Ngram {
    static constexpr int K = 8, LOG = 19, SZ = 1 << LOG;
    uint64_t keys[SZ];
    int pos[SZ];
    size_t ng_len = 0;
    int first_tok = -1, last_tok = -1;
    Ngram() { memset(keys, 0, sizeof keys); memset(pos, 0, sizeof pos); }
    void clear() { memset(keys, 0, sizeof keys); ng_len = 0; first_tok = last_tok = -1; }
    static uint64_t hash_ctx(const int* a, int end, int x, int L) {
        // tokens [end-K+1 .. end] of context (a[0..L-1], ctx[L]=x)
        uint64_t h = 1469598103934665603ull;
        for (int i = end - K + 1; i <= end; ++i) {
            const uint32_t v = (uint32_t) ((i == L) ? x : a[i]);
            h ^= (uint64_t) v + 0x9e3779b97f4a7c15ull;
            h *= 1099511628211ull;
            h ^= h >> 29;
        }
        return h ? h : 1;
    }
    void update(const std::vector<int>& seq) {
        const size_t L = seq.size();
        if (L < ng_len || (ng_len && (seq[ng_len - 1] != last_tok || seq[0] != first_tok))) clear();
        size_t j0 = std::max<size_t>(ng_len, (size_t) K - 1);
        for (size_t j = j0; j < L; ++j) {
            uint64_t h = hash_ctx(seq.data(), (int) j, 0, (int) L);   // i == L never hit here (end <= L-1)
            const size_t b = h & (SZ - 1);
            keys[b] = h; pos[b] = (int) j;
        }
        ng_len = L;
        if (L) { first_tok = seq[0]; last_tok = seq[L - 1]; }
    }
    int propose(const std::vector<int>& seq, int x, int* out, int maxn, int min_len, int* mlen, int* dout = nullptr) {
        const int L = (int) seq.size();
        if (L + 1 < K) return 0;
        const uint64_t h = hash_ctx(seq.data(), L, x, L);
        const size_t b = h & (SZ - 1);
        if (keys[b] != h) return 0;
        const int j = pos[b];
        if (j < 0 || j >= L) return 0;
        int match = 0;
        const int lim = std::min(j + 1, 256);
        while (match < lim) {
            const int c = (L - match == L) ? x : seq[L - match];
            if (c != seq[j - match]) break;
            ++match;
        }
        if (match < min_len) return 0;
        if (mlen) *mlen = match;
        const int d = L - j;   // period / distance between the two occurrences (>= 1)
        if (dout) *dout = d;
        for (int k = 0; k < maxn; ++k) {
            int src = j + (k % d) + 1;
            out[k] = (src == L) ? x : seq[src];
        }
        return maxn;
    }
};

struct Spec {
    static constexpr int DMAX = RMAX - 1;
    static constexpr int ADAPT = -2;   // per-round adaptive stop (online acceptance EMA + cost model; --adapt-thr = legacy)
    Engine& e;
    Sampler smp;
    int mode = -1;               // -1 auto (gate), 0..DMAX fixed
    int dmax = 6;                // greedy depth cap (R = dmax + 1); --dmax overrides both temperature policies
    double t_plain = 0, t_ver[RMAX + 1] = {}, t_draft = 0, t_catch = 0, t_commit = 0;   // ms
    double acc[DMAX + 1] = {0, 0.75, 0.6, 0.5, 0.5, 0.5, 0.5};   // running conditional acceptance per chain position (auto gate)
    double sacc[DMAX + 1] = {};   // optimistic EMA for the adaptive stop (explores deep, adapts per prompt)
    double stop_margin = 1.00, stop_margin_sample = 1.00, stop_alpha = 0.15, stop_init = 0.9;
    double stop_floor = 0.65, stop_floor_sample = 0.60; // draft-head chain confidence floor (greedy / sampled; 0 = cost model only)
    void reset_sacc() { for (int i = 0; i <= DMAX; ++i) sacc[i] = i == 0 ? 0.0 : stop_init; }
    double adapt_thr = 0.65;    // legacy explicit --adapt-thr stop: P_k = prod(draft head token probs) < thr
    // Q4_SPEC_PROF=1 host-side phase accumulators (ms/round in print), default zero
    double p_draft = 0, p_wall = 0, p_samp_ver = 0, p_samp_sampler = 0, p_samp_commit = 0, p_samp_catch = 0;
    long p_draft_n = 0, p_samp_rounds = 0;
    static double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // T>0 defaults retuned for the temperature-matched sampled draft (q(d) is the sampled token's proposal
    // probability); explicit --adapt-thr/--dmax override both temperature policies.
    int dmax_sample = 6;
    double adapt_thr_sample = 0.45;
    bool dmax_set = false, thr_set = false;
    int depth_cap() const { return smp.temp > 0.f && !dmax_set ? dmax_sample : dmax; }
    double threshold() const { return smp.temp > 0.f && !thr_set ? adapt_thr_sample : adapt_thr; }
    long rounds = 0, drafted = 0, accepted = 0, plain_steps = 0, emitted = 0;
    long adapt_hist[DMAX + 1] = {};   // adaptive rounds by number of drafts made
    long pos_att[DMAX + 1] = {}, pos_acc[DMAX + 1] = {};   // exact per-chain-position attempts / accepts
    // suffix/n-gram proposer (adaptive greedy/sampled; fixed/auto greedy): replaces an MTP draft chain when a long context match exists
    int suffix_min = 16, suffix_max = 4;
    Ngram ng;
    long suf_calls = 0, suf_rounds = 0, suf_drafted = 0, suf_accepted = 0;
    long suf_att[5] = {}, suf_acc[5] = {}, suf_depth[5] = {}, suf_len[4] = {};
    double suf_prop_s = 0;
    float* hl = nullptr;         // pinned [RMAX][VOCAB] logits rows (sampled mode)
    std::vector<std::pair<float, int>> dd, dr[RMAX];
    std::vector<std::pair<float, int>> dprop[RMAX];   // draft proposal distributions (screen path, T>0)
    std::vector<SmpCand> cand_buf;
    explicit Spec(Engine& en) : e(en) {
        if (const char* v = getenv("Q4_STOP_MARGIN")) stop_margin = atof(v);
        if (const char* v = getenv("Q4_STOP_MARGIN_S")) stop_margin_sample = atof(v);
        if (!getenv("Q4_STOP_MARGIN_S")) stop_margin_sample = stop_margin;
        if (const char* v = getenv("Q4_STOP_ALPHA")) stop_alpha = atof(v);
        if (const char* v = getenv("Q4_STOP_INIT")) stop_init = atof(v);
        if (const char* v = getenv("Q4_STOP_FLOOR")) { stop_floor = stop_floor_sample = atof(v); }
        if (const char* v = getenv("Q4_STOP_FLOOR_G")) stop_floor = atof(v);
        if (const char* v = getenv("Q4_STOP_FLOOR_S")) stop_floor_sample = atof(v);
        reset_sacc();
        CK(cudaHostAlloc(&hl, (size_t) RMAX * VOCAB * 4, cudaHostAllocDefault));
    }

    template <class Fn> double time_ms(int n, Fn&& f) {
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, e.st));
        for (int i = 0; i < n; ++i) f();
        CK(cudaEventRecord(b, e.st)); CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        return ms / n;
    }
    // costs of the pieces at a short depth (state is reset afterwards)
    void calibrate() {
        e.reset();
        std::vector<int> t(64);
        for (int i = 0; i < 64; ++i) t[i] = 1000 + i * 37;
        e.prefill(t.data(), 64, true);
        CK(cudaStreamSynchronize(e.st));
        t_plain = time_ms(6, [&] { CK(cudaGraphLaunch(e.graph, e.st)); });
        for (int R = 2; R <= RMAX; ++R) t_ver[R] = time_ms(4, [&] { CK(cudaGraphLaunch(e.vgraph[R], e.st)); });
        t_ver[1] = t_plain;
        t_draft = time_ms(6, [&] { CK(cudaGraphLaunch(e.g_mdraft, e.st)); });
        t_catch = time_ms(6, [&] { CK(cudaGraphLaunch(e.g_mcatch, e.st)); });
        t_commit = time_ms(3, [&] { CK(cudaGraphLaunch(e.vgraph[2], e.st)); e.seq.resize(e.seq.size() + 2); e.commit(2, 2); }) - t_ver[2];
        calibrate_sel();
        e.reset();
        printf("spec costs (ms): plain %.2f, verify R=2..%d", t_plain, RMAX);
        for (int R = 2; R <= RMAX; ++R) printf(" %.2f", t_ver[R]);
        printf(", draft %.2f, catch-up %.2f, commit %.2f; QSA selection per attention row at depth", t_draft, t_catch, t_commit);
        for (int k = 0; k < n_sel; ++k) printf(" %dk %.3f", sel_pos[k] / 1024, sel_ms[k]);
        printf("\n");
    }
    // Depth: the token / verify / MTP rows of an attention layer past 2048 positions run the QSA selection over all
    // visible blocks (k_sc_tok + k_sel_tok, the only per-row cost that grows with depth: attention reads 2048 + tail
    // keys). Timed here at synthetic depths (pooled-key rows beyond the prompt filled with pseudo-random values) and
    // interpolated: a plain step adds NATT x sel(p), a verify pass of R rows R x NATT x sel(p), an MTP row sel(p).
    static constexpr int NSELP = 8;
    int n_sel = 0, sel_pos[NSELP] = {}, n_att = 0;
    double sel_ms[NSELP] = {};
    void calibrate_sel() {
        n_att = 0;
        for (int il = 0; il < NL; ++il) n_att += is_attn(il);
        int il = 0;
        while (!is_attn(il)) ++il;
        const AttState& a = e.ast[il];
        int *d_pos, *d_list, *d_nsel; float* d_iq;
        CK(cudaMalloc(&d_pos, 4)); CK(cudaMalloc(&d_list, (IDX_TOPB + 1) * KPOOL * 4)); CK(cudaMalloc(&d_nsel, 4)); CK(cudaMalloc(&d_iq, IDX_H * IDX_D * 4));
        std::vector<float> hq(IDX_H * IDX_D);
        for (int i = 0; i < IDX_H * IDX_D; ++i) hq[i] = (float) ((i * 7919) % 1000) / 1000.f - 0.3f;
        CK(cudaMemcpy(d_iq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        const int nfill = a.max_ctx / KPOOL, b0 = (int) (e.seq.size() / KPOOL) + 1;
        if (nfill > b0) {
            if (a.idx_fmt == 0) qsa::k_fill_ikp<<<256, 256, 0, e.st>>>(a.ikp, b0, nfill);
            else {
                auto fill = [&](auto tag) {
                    constexpr int F = decltype(tag)::value;
                    qsa::k_fill_ikp_q<F><<<256, IDX_D, 0, e.st>>>(a.q.ikp, a.q.ikpsc, b0, nfill);
                };
                switch (a.idx_fmt) {
                    case KV_FP8: fill(std::integral_constant<int, KV_FP8>{}); break;
                    case KV_I8: fill(std::integral_constant<int, KV_I8>{}); break;
                    case KV_Q3: fill(std::integral_constant<int, KV_Q3>{}); break;
                    case KV_Q2: fill(std::integral_constant<int, KV_Q2>{}); break;
                    case KV_Q4: fill(std::integral_constant<int, KV_Q4>{}); break;
                }
            }
        }
        const int pts[NSELP] = {4096, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
        n_sel = 0;
        for (int k = 0; k < NSELP; ++k) {
            const int p = std::min(pts[k], a.max_ctx) - 1;
            if (k > 0 && p + 1 <= sel_pos[n_sel - 1]) break;
            CK(cudaMemcpyAsync(d_pos, &p, 4, cudaMemcpyHostToDevice, e.st));
            sel_ms[n_sel] = time_ms(4, [&] {
                if (a.idx_fmt == 0) qsa::k_sc_tok<<<qsa::TOK_SC_B, 256, 0, e.st>>>(d_iq, a.ikp, d_pos, qsa::tok_sc());
                else {
                    auto scan = [&](auto tag) {
                        constexpr int F = decltype(tag)::value;
                        qsa::k_sc_tok_q<F><<<qsa::TOK_SC_B, 256, 0, e.st>>>(d_iq, a.q.ikp, a.q.ikpsc, d_pos, qsa::tok_sc());
                    };
                    switch (a.idx_fmt) {
                        case KV_FP8: scan(std::integral_constant<int, KV_FP8>{}); break;
                        case KV_I8: scan(std::integral_constant<int, KV_I8>{}); break;
                        case KV_Q3: scan(std::integral_constant<int, KV_Q3>{}); break;
                        case KV_Q2: scan(std::integral_constant<int, KV_Q2>{}); break;
                        case KV_Q4: scan(std::integral_constant<int, KV_Q4>{}); break;
                    }
                }
                qsa::k_sel_tok<<<1, qsa::SEL_T, 0, e.st>>>(qsa::tok_sc(), d_pos, d_list, d_nsel);
            });
            sel_pos[n_sel++] = p + 1;
        }
        CK(cudaStreamSynchronize(e.st));
        cudaFree(d_pos); cudaFree(d_list); cudaFree(d_nsel); cudaFree(d_iq);
    }
    double sel_at(int pos) const {   // ms of one selecting row at position pos (0 while dense)
        if ((pos + 1) / KPOOL <= IDX_TOPB || n_sel == 0) return 0.0;
        if (pos < sel_pos[0]) return sel_ms[0] * pos / sel_pos[0];
        for (int k = 1; k < n_sel; ++k)
            if (pos < sel_pos[k]) return sel_ms[k - 1] + (sel_ms[k] - sel_ms[k - 1]) * (pos - sel_pos[k - 1]) / (sel_pos[k] - sel_pos[k - 1]);
        return sel_ms[n_sel - 1];
    }
    // Verify cost at the prompt's actual depth: t_ver[] is calibrated at 64 tokens (small context); from ~512
    // tokens on, every verify row pays the longer attention read too (~1.05 ms/row - 1.1 ms measured at 1k..8k).
    double ver_ms(int R, int pos) const {
        double v = t_ver[R];
        if (pos >= 512) {
            const double e = 1.05 * R - 1.1;
            if (e > 0) v += e;
        }
        return v;
    }
    int choose(int pos) const {
        if (mode >= 0) return mode;
        const double sl = sel_at(pos), dl = n_att * sl;   // per MTP row, per trunk row
        double best = 1.0 / (t_plain + dl + t_catch + sl);
        int bd = 0;
        const int dm = depth_cap();
        double pr = 1, en = 1;
        for (int D = 1; D <= dm; ++D) {
            pr *= acc[D]; en += pr;
            const double tm = D * (t_draft + sl) + ver_ms(D + 1, pos) + (D + 1) * dl + t_commit + (en - 1) * (t_catch + sl);
            if (en / tm > best) { best = en / tm; bd = D; }
        }
        return bd;
    }
    void observe(int pos_i, bool ok) {
        acc[pos_i] = 0.92 * acc[pos_i] + 0.08 * (ok ? 1.0 : 0.0);
        sacc[pos_i] = (1.0 - stop_alpha) * sacc[pos_i] + stop_alpha * (ok ? 1.0 : 0.0);
    }
    // Online acceptance-EMA stop: expected tokens / expected time for depth d from the per-depth conditional
    // acceptance EMAs and the measured per-step costs; continue drafting iff depth D+1 beats depth D. The draft
    // head's token probability (P_k) is not used unless --adapt-thr is passed explicitly (legacy threshold rule).
    bool want_more(int D, int pos) const {
        if (D + 2 > RMAX) return false;
        const double sl = sel_at(pos), dl = n_att * sl;
        auto score = [&](int d) {
            double p = 1.0, en = 1.0;
            for (int i = 1; i <= d; ++i) { p *= sacc[i]; en += p; }
            const double tm = d * (t_draft + sl) + ver_ms(d + 1, pos) + (d + 1) * dl + t_commit + (en - 1.0) * (t_catch + sl);
            return en / (tm > 1e-9 ? tm : 1e-9);
        };
        return score(D + 1) > score(D) * (smp.temp > 0.f ? stop_margin_sample : stop_margin);
    }

    // after the prompt: x = first token to feed (the prompt's prediction / sample), hprev and the MTP rows set by the
    // chunk path. One round: appends the emitted tokens to out, updates x.
    // try the suffix proposer for a greedy round; true: handled (verified via the round graph, MTP row p headless)
    bool suffix_round(int& x, std::vector<int>& out) {
        if (suffix_min <= 0 || suffix_max <= 0 || smp.temp > 0.f) return false;
        const auto t0 = std::chrono::steady_clock::now();
        ng.update(e.seq);
        int s[4]; int mlen = 0, md = 0;
        const int nprop = ng.propose(e.seq, x, s, std::min(suffix_max, 4), suffix_min, &mlen, &md);
        suf_prop_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++suf_calls;
        if (nprop <= 0) return false;
        ++suf_rounds;
        ++rounds;
        suf_len[mlen < 16 ? 0 : mlen < 32 ? 1 : mlen < 64 ? 2 : 3]++;
        int toks[RMAX]; toks[0] = x;
        for (int k = 0; k < nprop; ++k) toks[k + 1] = s[k];
        const int R = nprop + 1;
        const int p = (int) e.seq.size();
        // keep the MTP cache complete: row p for x with the trunk hidden of p-1, no head (stream-ordered with verify)
        e.mtp_row(p, x, e.hprev, false);
        int y[RMAX], n = 1;
        e.round_graph(toks, R, y, &n);
        if (getenv("Q4_SUF_LOG")) fprintf(stderr, "SUF mlen=%d d=%d prop=%d n=%d p=%d\n", mlen, md, nprop, n, p);
        drafted += nprop; accepted += n - 1;
        suf_drafted += nprop; suf_accepted += n - 1;
        for (int k = 1; k <= std::min(n, nprop); ++k) {
            ++suf_att[k];
            if (k < n) ++suf_acc[k];
        }
        ++suf_depth[std::min(n - 1, 4)];
        for (int k = 0; k < n; ++k) out.push_back(y[k]);
        emitted += n;
        x = y[n - 1];
        return true;
    }
    static float dist_prob(const std::vector<std::pair<float, int>>& d, int tok) {
        for (auto& c : d) if (c.second == tok) return c.first;
        return 0.f;
    }
    // draw from norm(max(0, p - q)) over the target support p (q is the proposal distribution for this row)
    int draw_residual(const std::vector<std::pair<float, int>>& p, const std::vector<std::pair<float, int>>& q) {
        double sum = 0;
        for (auto& c : p) { const double v = (double) c.first - (double) dist_prob(q, c.second); if (v > 0) sum += v; }
        if (!(sum > 0)) return smp.draw(p);   // numerically unreachable when a rejection with q(d)>p(d) happened
        double u = smp.uni() * sum, acc = 0;
        int last = -1;
        for (auto& c : p) {
            const double v = (double) c.first - (double) dist_prob(q, c.second);
            if (v > 0) { last = c.second; acc += v; if (u < acc) return last; }
        }
        return last;
    }
    // one draft step. T>0 with the screen draft head: sample from the exact rescored candidate distribution at the
    // target's temperature/top-k/top-p; returns true and fills dprop[idx] when the q distribution is available.
    bool draft_step(bool first, int x, int idx, int* tok, float* lp) {
        if (smp.temp > 0.f && e.dh_lo >= 2 && e.dh_cand_pin) {
            e.mtp_adapt_step_sampled(first, x);
            const int n = std::min(e.dh_cnt_pin[0], e.dh_cap);
            if (n > 0) {
                cand_buf.resize(n);
                for (int i = 0; i < n; ++i) {
                    const int row = e.dh_cand_pin[i];
                    const int id = (!e.dh_map_host.empty() && row >= 0 && row < (int) e.dh_map_host.size()) ? e.dh_map_host[row] : row;
                    cand_buf[i] = SmpCand{e.dh_clog_pin[i], id};
                }
                smp.dist_cand(cand_buf.data(), n, dprop[idx]);
                if (!dprop[idx].empty()) {
                    const int d = smp.draw(dprop[idx]);
                    const float qp = dist_prob(dprop[idx], d);
                    if (qp > 0.f) {
                        *tok = d; *lp = logf(qp);
                        e.set_mtp_tok(d);   // next continuation graph feeds this sampled token
                        return true;
                    }
                }
            }
            // candidate path failed: fall back to the graph's argmax and point-mass q
            dprop[idx].clear();
            *tok = e.draft_pin[0]; *lp = e.lp_pin[0];
            return false;
        }
        e.mtp_adapt_step(first, x, tok, lp);
        dprop[idx].clear();
        return false;
    }
    // sampled rejection sampling for R = D + 1 verify rows with per-row proposal distributions dprop[0..D) (empty ->
    // legacy point mass at d[i]); returns accepted rows n (1..R)
    int sampled_accept(const int* d, int D, int* y, bool track = true) {
        int n = 1;
        for (int i = 0; i <= D; ++i) {
            auto& dd = dr[i];
            if (i == D) { y[i] = smp.draw(dd); break; }
            const float pd = dist_prob(dd, d[i]);
            const bool hasq = !dprop[i].empty();
            const float qd = hasq ? dist_prob(dprop[i], d[i]) : 1.f;
            const double acc = qd > 0.f ? std::min(1.0, (double) pd / (double) qd) : 0.0;
            if (smp.uni() < acc) {
                y[i] = d[i];
                if (track) { observe(i + 1, true); ++pos_att[i + 1]; ++pos_acc[i + 1]; }
                ++n; continue;
            }
            if (track) { observe(i + 1, false); ++pos_att[i + 1]; }
            y[i] = hasq ? draw_residual(dd, dprop[i]) : smp.draw(dd, d[i]);
            break;
        }
        return n;
    }
    void round_adaptive(int& x, std::vector<int>& out) {
        const int p = (int) e.seq.size();
        // suffix proposal: checked against the first MTP draft token; if both agree, the suffix takes over as a
        // high-confidence multi-token proposer (the MTP row p was already written by the first draft step)
        int s[4], nprop = 0, mlen = 0, md = 0;
        if (suffix_min > 0 && suffix_max > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            ng.update(e.seq);
            nprop = ng.propose(e.seq, x, s, std::min(suffix_max, 4), suffix_min, &mlen, &md);
            suf_prop_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++suf_calls;
        }
        if (smp.temp > 0.f && nprop > 0) {
            // deterministic suffix drafts under sampled verification: q_i = delta_{s_i}, rejection with
            // accept p_i(s_i) and residual p_i excluding s_i (sampled_accept with empty dprop) is exact.
            ++rounds;
            ++suf_rounds;
            suf_len[mlen < 16 ? 0 : mlen < 32 ? 1 : mlen < 64 ? 2 : 3]++;
            int toks[RMAX]; toks[0] = x;
            for (int k = 0; k < nprop; ++k) toks[k + 1] = s[k];
            const int R = nprop + 1;
            for (int k = 0; k < R; ++k) dprop[k].clear();
            e.mtp_row(p, x, e.hprev, false);   // keep the MTP cache complete (headless row p)
            e.verify(toks, R);
            smp.dists(e.s.logits, R, e.st, hl, dr);
            int y[RMAX];
            const int n = sampled_accept(toks + 1, nprop, y, false);
            drafted += nprop; accepted += n - 1;
            suf_drafted += nprop; suf_accepted += n - 1;
            for (int k = 1; k <= std::min(n, nprop); ++k) { ++suf_att[k]; if (k < n) ++suf_acc[k]; }
            ++suf_depth[std::min(n - 1, 4)];
            e.commit(n, R);
            for (int k = 1; k < n; ++k) e.mtp_row(p + k, toks[k], e.row(k - 1).X, false);
            CK(cudaMemcpyAsync(e.hprev, e.row(n - 1).X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
            for (int k = 0; k < n; ++k) out.push_back(y[k]);
            emitted += n;
            x = y[n - 1];
            return;
        }
        ++rounds;
        int d[DMAX], tok = 0, D = 0;
        float lp = 0.f;
        double logp = 0.0;
        { auto pt0 = std::chrono::steady_clock::now(); draft_step(true, x, 0, &tok, &lp);
          if (e.prof_on) { p_draft += ms_since(pt0); ++p_draft_n; } }
        if (nprop > 0 && tok == s[0]) {
            int toks[RMAX]; toks[0] = x;
            for (int k = 0; k < nprop; ++k) toks[k + 1] = s[k];
            const int R = nprop + 1;
            int y[RMAX], n = 1;
            e.round_graph(toks, R, y, &n);
            if (getenv("Q4_SUF_LOG")) fprintf(stderr, "SUF-h mlen=%d d=%d n=%d p=%d\n", mlen, md, n, p);
            ++suf_rounds;
            suf_len[mlen < 16 ? 0 : mlen < 32 ? 1 : mlen < 64 ? 2 : 3]++;
            drafted += nprop; accepted += n - 1;
            suf_drafted += nprop; suf_accepted += n - 1;
            for (int k = 1; k <= std::min(n, nprop); ++k) { ++suf_att[k]; if (k < n) ++suf_acc[k]; }
            ++suf_depth[std::min(n - 1, 4)];
            for (int k = 0; k < n; ++k) out.push_back(y[k]);
            emitted += n;
            x = y[n - 1];
            return;
        }
        const int dm0 = depth_cap();
        const double thr = threshold();
        int dm = dm0;
        bool per_tok = false;
        double floor_eff = smp.temp > 0.f ? stop_floor_sample : stop_floor;
        // Adaptive confidence policy: greedy uses observed acceptance at the first three chain positions to pick
        // the regime (high: cap 6 and per-token draft confidence >= 0.74; lower: cap 4 and cumulative chain confidence
        // >= 0.69).  Sampled use a deterministic cumulative confidence floor (cap 6, 0.60): the targeted-policy T=1
        // throughput is then independent of context-size calibration and identical between CLI and server.
        const bool dual = !thr_set;
        if (dual) {
            if (smp.temp > 0.f) { dm = std::min(dm0, 6); floor_eff = stop_floor_sample; per_tok = false; }
            else {
                double ca = 0.0, cn = 0.0;
                for (int i = 1; i <= 3; ++i) { ca += pos_acc[i]; cn += pos_att[i]; }
                const double score = (ca + 4.0 * 0.85) / (cn + 4.0);
                if (score >= 0.84) { dm = std::min(dm0, 6); floor_eff = 0.74; per_tok = true; }
                else { dm = std::min(dm0, 4); floor_eff = 0.69; per_tok = false; }
            }
        }
        for (;;) {
            d[D++] = tok;
            logp += lp;
            if (D == dm) break;
            if (thr_set) { if (exp(logp) < thr) break; }      // explicit legacy probability threshold
            else {
                if (exp(per_tok ? lp : logp) < floor_eff) break;  // draft-head confidence floor
                if (!dual && !want_more(D, p)) break;             // online acceptance-EMA + cost model
            }
            { auto pt0 = std::chrono::steady_clock::now(); draft_step(false, 0, D, &tok, &lp);
              if (e.prof_on) { p_draft += ms_since(pt0); ++p_draft_n; } }
        }
        ++adapt_hist[D];
        int toks[RMAX] = {x};
        for (int k = 0; k < D; ++k) toks[k + 1] = d[k];
        const int R = D + 1;
        int y[RMAX], n = 1;
        if (smp.temp > 0.f) {
            // sampled round: same lossless rejection sampling as the fixed/auto paths (point-mass drafts)
            auto sv0 = std::chrono::steady_clock::now();
            e.verify(toks, R);
            auto sv1 = std::chrono::steady_clock::now();
            smp.dists(e.s.logits, R, e.st, hl, dr);
            n = sampled_accept(d, D, y);
            if (e.prof_on) { p_samp_ver += std::chrono::duration<double, std::milli>(sv1 - sv0).count();
                             p_samp_sampler += ms_since(sv1); ++p_samp_rounds; }
        } else {
            e.round_graph(toks, R, y, &n);
        }
        if (smp.temp > 0.f) {
            drafted += D; accepted += n - 1;
            auto sc0 = std::chrono::steady_clock::now();
            e.commit(n, R);
            auto sc1 = std::chrono::steady_clock::now();
            for (int k = 1; k < n; ++k) e.mtp_row(p + k, toks[k], e.row(k - 1).X, false);
            CK(cudaMemcpyAsync(e.hprev, e.row(n - 1).X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
            auto sc2 = std::chrono::steady_clock::now();
            if (e.prof_on) {
                p_samp_commit += std::chrono::duration<double, std::milli>(sc1 - sc0).count();
                p_samp_catch += std::chrono::duration<double, std::milli>(sc2 - sc1).count();
            }
            for (int k = 0; k < n; ++k) out.push_back(y[k]);
            emitted += n;
            x = y[n - 1];
            return;
        }
        int nh = 1;
        while (nh <= D && d[nh - 1] == y[nh - 1]) { observe(nh, true); ++pos_att[nh]; ++pos_acc[nh]; ++nh; }
        if (nh <= D) { observe(nh, false); ++pos_att[nh]; }
        if (nh != n) { fprintf(stderr, "adaptive round: host accepted %d != device %d\n", nh, n); exit(1); }
        drafted += D; accepted += n - 1;
        for (int k = 0; k < n; ++k) out.push_back(y[k]);
        emitted += n;
        x = y[n - 1];
    }
    void round(int& x, std::vector<int>& out) {
        if (mode != 0 && mode != ADAPT && suffix_round(x, out)) return;
        if (mode == ADAPT) { round_adaptive(x, out); return; }
        const int p = (int) e.seq.size();
        int D = choose(p);
        // every 16th round probe the longest chain: the gate can only learn acc[DMAX] from rounds that try it,
        // and the old head's 0.16 initialisation otherwise keeps DMAX from ever being chosen with the new one
        if (mode < 0 && rounds % 16 == 0) D = depth_cap();
        ++rounds;
        if (D == 0) {
            // every 8th plain step also runs the draft head on the catch-up row: its guess for the next token is
            // compared with the emitted one, so the acceptance estimate keeps moving while the gate says plain
            const bool probe = mode < 0 && plain_steps % 8 == 0;
            ++plain_steps;
            e.mtp_row(p, x, e.hprev, probe);
            if (probe) CK(cudaMemcpyAsync(e.hpin + 8, e.sm.pred, 4, cudaMemcpyDeviceToHost, e.st));
            e.step_tok(x);
            int y;
            if (smp.temp <= 0.f) {
                CK(cudaMemcpyAsync(&y, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(e.hprev, e.s.X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
                CK(cudaStreamSynchronize(e.st));
            } else {
                CK(cudaMemcpyAsync(e.hprev, e.s.X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
                smp.dists(e.s.logits, 1, e.st, hl, &dd); y = smp.draw(dd);
            }
            if (probe) observe(1, e.hpin[8] == y);
            out.push_back(y); ++emitted; x = y;
            return;
        }
        int d[DMAX];
        int toks[RMAX] = {x};
        const int R = D + 1;
        int y[RMAX];
        int n = 1;   // accepted rows (row 0 always)
        if (smp.temp <= 0.f && e.rgraph[R]) {
            // greedy round graphs: draft chain (one graph) -> host PLE rows -> verify/accept/commit/catch-up (one graph)
            e.mtp_draft_graph(x, D, d);
            for (int k = 0; k < D; ++k) toks[k + 1] = d[k];
            e.round_graph(toks, R, y, &n);
            int nh = 1;
            while (nh <= D && d[nh - 1] == y[nh - 1]) { observe(nh, true); ++pos_att[nh]; ++pos_acc[nh]; ++nh; }
            if (nh <= D) { observe(nh, false); ++pos_att[nh]; }
            if (nh != n) { fprintf(stderr, "round graph: host accepted %d != device %d\n", nh, n); exit(1); }
            drafted += D; accepted += n - 1;
            for (int k = 0; k < n; ++k) out.push_back(y[k]);
            emitted += n;
            x = y[n - 1];
            return;
        }
        if (smp.temp > 0.f && e.dh_lo >= 2 && e.dh_cand_pin) {
            for (int k = 0; k < D; ++k) {
                int tok = 0; float lp = 0.f;
                draft_step(k == 0, x, k, &tok, &lp);
                d[k] = tok;
            }
        } else {
            e.mtp_draft(p, x, D, d);
            for (int k = 0; k < D; ++k) dprop[k].clear();
        }
        for (int k = 0; k < D; ++k) toks[k + 1] = d[k];
        e.verify(toks, R);
        if (smp.temp <= 0.f) {
            CK(cudaMemcpyAsync(y, e.s.pred, R * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            while (n <= D && d[n - 1] == y[n - 1]) { observe(n, true); ++pos_att[n]; ++pos_acc[n]; ++n; }
            if (n <= D) { observe(n, false); ++pos_att[n]; }
        } else {
            smp.dists(e.s.logits, R, e.st, hl, dr);
            n = sampled_accept(d, D, y);
        }
        drafted += D; accepted += n - 1;
        e.commit(n, R);
        for (int k = 1; k < n; ++k) e.mtp_row(p + k, toks[k], e.row(k - 1).X, false);
        CK(cudaMemcpyAsync(e.hprev, e.row(n - 1).X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
        for (int k = 0; k < n; ++k) out.push_back(y[k]);
        emitted += n;
        x = y[n - 1];

    }

    // Draft-depth study (task B): a plain greedy run that, at every trunk position p, drafts DS = 6 tokens with
    // the MTP head (the same chained mtp_draft the spec round uses), then feeds the target's own greedy token.
    // The tokens fed are e.seq, so draft k made at position p is confirmed iff it equals the token fed at
    // p + 1 + k. Acceptance at depth k is counted only over rounds whose shorter prefix all matched (the spec
    // rule); chain survival is the probability that the first k drafts all match. No R = 5/6 verify is run.
    void dstudy(int N, std::vector<int>& out) {
        constexpr int DS = 6;
        struct Rec { int p; int d[DS]; };
        std::vector<Rec> recs;
        recs.reserve(N);
        double t6 = 0, t1 = 0; long n6 = 0, n1 = 0;
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int i = 0; i < N; ++i) {
            const int p = (int) e.seq.size();
            Rec r; r.p = p;
            const bool probe1 = (i % 8 == 0);   // a one-step chain on the same entry: the marginal step cost
            if (probe1) {
                int d1[1];
                CK(cudaEventRecord(a, e.st));
                e.mtp_draft(p, out.back(), 1, d1);
                CK(cudaEventRecord(b, e.st)); CK(cudaEventSynchronize(b));
                float t = 0; CK(cudaEventElapsedTime(&t, a, b)); t1 += t; ++n1;
            }
            CK(cudaEventRecord(a, e.st));
            e.mtp_draft(p, out.back(), DS, r.d);
            CK(cudaEventRecord(b, e.st)); CK(cudaEventSynchronize(b));
            float t = 0; CK(cudaEventElapsedTime(&t, a, b)); t6 += t; ++n6;
            recs.push_back(r);
            e.mtp_row(p, out.back(), e.hprev, false);   // keep the MTP cache complete, as a plain round does
            e.step_tok(out.back());
            int y;
            CK(cudaMemcpyAsync(&y, e.s.pred, 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaMemcpyAsync(e.hprev, e.s.X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
            CK(cudaStreamSynchronize(e.st));
            out.push_back(y);
        }
        const int T = (int) e.seq.size();
        long att[DS + 1] = {}, acc[DS + 1] = {};
        for (auto& r : recs) {
            bool chain = true;
            for (int k = 0; k < DS && chain; ++k) {
                const int q = r.p + 1 + k;
                if (q >= T) break;
                ++att[k + 1];
                const bool ok = r.d[k] == e.seq[q];
                if (ok) ++acc[k + 1];
                chain = ok;
            }
        }
        double pacc[DS + 1] = {};
        printf("dstudy: %d positions, %d tokens, %s head, greedy\n", (int) recs.size(), T,
               e.dh_lo == 2 ? "nvfp4-screen" : e.dh_lo == 3 ? "nv2-screen" : e.dh_lo == 4 ? "nv3-screen" :
               e.dh_lo == 1 ? "nvfp4" : e.dh_n ? "ranked" : "full");
        for (int k = 1; k <= DS; ++k) {
            pacc[k] = att[k] ? (double) acc[k] / att[k] : 0.0;
            printf("  depth %d: %5.1f%% (%ld/%ld)\n", k, 100.0 * pacc[k], acc[k], att[k]);
        }
        {   // FNV-1a over every drafted token: two runs with the same hash drafted the identical token sequence
            unsigned long long h = 1469598103934665603ull;
            for (auto& r : recs) for (int k = 0; k < DS; ++k) { h ^= (unsigned) r.d[k]; h *= 1099511628211ull; }
            printf("  draft token hash: %016llx\n", h);
        }
        double pr = 1, mean[DS + 1] = {1};
        for (int D = 1; D <= DS; ++D) { pr *= pacc[D]; mean[D] = mean[D - 1] + pr; }
        for (int D = 1; D <= DS; ++D) printf("  mean accepted with D=%d: %.2f\n", D, mean[D] - 1.0);
        const double marg = n1 ? (t6 / n6 - t1 / n1) / (DS - 1) : t_draft;   // ms per extra draft step
        printf("  draft chain: %.2f ms for %d steps, %.2f ms for 1; marginal %.2f ms/step (calibrate %.2f)\n",
               t6 / n6, DS, n1 ? t1 / n1 : 0.0, marg, t_draft);
        if (e.dh_stat) {
            long st[2] = {0, 0};
            CK(cudaMemcpy(st, e.dh_stat, sizeof st, cudaMemcpyDeviceToHost));
            printf("  screen: %.1f candidates/step, the exact rescore changed the nv4 argmax in %ld of %ld steps\n",
                   (double) st[0] / std::max<size_t>(1, recs.size() * DS), st[1], (long) recs.size() * DS);
        }
        // expected effective tok/s of a round at D = 3, 4, 5 (R = 4, 5, 6) with the measured costs, the same model
        // as choose(); verify R > 4 extrapolated at 3.7 ms per row (the brief's curve, R = 4 measured here)
        const int p0 = T - N / 2;
        const double sl = sel_at(p0), dl = n_att * sl;
        printf("  expected tok/s at this depth (plain %.2f ms, sel per row %.3f ms):\n", t_plain + dl, sl);
        for (int D = 3; D <= 5; ++D) {
            const double tv = D + 1 <= RMAX ? t_ver[D + 1] : t_ver[RMAX] + 3.7 * (D + 1 - RMAX);
            const double en = mean[D];
            const double tm = D * (t_draft + sl) + tv + (D + 1) * dl + (en - 1) * (t_catch + sl) + t_commit;
            printf("    R=%d: %.2f tok/s (tokens/round %.2f, round %.2f ms)\n", D + 1, en / tm * 1e3, en, tm);
        }
        (void) p0; (void) dl;
    }
};

