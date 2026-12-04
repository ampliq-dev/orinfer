// q4_spec.h — speculative decoding with the MTP block (included by q4.cu after Engine).
//
// Round at trunk position p with the next token x (not yet fed), hprev = trunk hidden of p - 1, MTP rows < p done:
//   D = 0 (plain): MTP row p (x, hprev) without head (keeps the MTP cache complete), plain step of x -> y.
//   D >= 1: MTP row p with head -> d1, chained MTP rows (draft, MTP residual) -> d2 .. dD; verify [x, d1 .. dD] in one
//   pass (rows byte-identical to plain steps); accept the leading drafts that the rows confirm; commit; MTP rows for
//   the accepted drafts' positions from the verify rows' hiddens (catch-up, no head).
// Greedy: a draft is confirmed when it equals the row's argmax: output identical to plain greedy.
// Sampled: point-mass drafts; draft d at row i is accepted with probability p_i(d) (p_i = the plain sampler's
// distribution of row i); on rejection the row's token is drawn from p_i without d (renormalized); after D accepted
// drafts the last row is sampled from p_D. Every emitted token then has exactly the plain sampler's distribution.
// Gate: per round the D in 0..DMAX maximizing expected tokens / expected time, from running acceptance estimates per
// chain position and costs measured at start (calibrate()).
#pragma once
// (included inside namespace qw by q4.cu; <random> comes from there)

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

struct Spec {
    static constexpr int DMAX = RMAX - 1;
    Engine& e;
    Sampler smp;
    int mode = -1;               // -1 auto (gate), 0..DMAX fixed
    double t_plain = 0, t_ver[RMAX + 1] = {}, t_draft = 0, t_catch = 0, t_commit = 0;   // ms
    double acc[DMAX + 1] = {0, 0.75, 0.6, 0.5};   // running conditional acceptance per chain position
    long rounds = 0, drafted = 0, accepted = 0, plain_steps = 0, emitted = 0;
    float* hl = nullptr;         // pinned [RMAX][VOCAB] logits rows (sampled mode)
    std::vector<std::pair<float, int>> dd;
    explicit Spec(Engine& en) : e(en) { CK(cudaHostAlloc(&hl, (size_t) RMAX * VOCAB * 4, cudaHostAllocDefault)); }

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
        e.reset();
        printf("spec costs (ms): plain %.2f, verify R=2..%d", t_plain, RMAX);
        for (int R = 2; R <= RMAX; ++R) printf(" %.2f", t_ver[R]);
        printf(", draft %.2f, catch-up %.2f, commit %.2f\n", t_draft, t_catch, t_commit);
    }
    int choose() const {
        if (mode >= 0) return mode;
        double best = 1.0 / (t_plain + t_catch);
        int bd = 0;
        double pr = 1, en = 1;
        for (int D = 1; D <= DMAX; ++D) {
            pr *= acc[D]; en += pr;
            const double tm = D * t_draft + t_ver[D + 1] + t_commit + (en - 1) * t_catch;
            if (en / tm > best) { best = en / tm; bd = D; }
        }
        return bd;
    }
    void observe(int pos_i, bool ok) { acc[pos_i] = 0.92 * acc[pos_i] + 0.08 * (ok ? 1.0 : 0.0); }

    // after the prompt: x = first token to feed (the prompt's prediction / sample), hprev and the MTP rows set by the
    // chunk path. One round: appends the emitted tokens to out, updates x.
    void round(int& x, std::vector<int>& out) {
        const int p = (int) e.seq.size();
        const int D = choose();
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
                CK(cudaMemcpyAsync(hl, e.s.logits, VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
                CK(cudaMemcpyAsync(e.hprev, e.s.X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
                CK(cudaStreamSynchronize(e.st));
                smp.dist(hl, dd); y = smp.draw(dd);
            }
            if (probe) observe(1, e.hpin[8] == y);
            out.push_back(y); ++emitted; x = y;
            return;
        }
        int d[DMAX];
        e.mtp_draft(p, x, D, d);
        int toks[RMAX] = {x};
        for (int k = 0; k < D; ++k) toks[k + 1] = d[k];
        const int R = D + 1;
        e.verify(toks, R);
        int y[RMAX];
        int n = 1;   // accepted rows (row 0 always)
        if (smp.temp <= 0.f) {
            CK(cudaMemcpyAsync(y, e.s.pred, R * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            while (n <= D && d[n - 1] == y[n - 1]) { observe(n, true); ++n; }
            if (n <= D) observe(n, false);
        } else {
            CK(cudaMemcpyAsync(hl, e.s.logits, (size_t) R * VOCAB * 4, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            for (int i = 0; i < R; ++i) {
                smp.dist(hl + (size_t) i * VOCAB, dd);
                if (i == D) { y[i] = smp.draw(dd); break; }
                float pd = 0;
                for (auto& c : dd) if (c.second == d[i]) pd = c.first;
                if (smp.uni() < pd) { y[i] = d[i]; observe(i + 1, true); ++n; continue; }
                observe(i + 1, false);
                y[i] = smp.draw(dd, d[i]);
                break;
            }
        }
        drafted += D; accepted += n - 1;
        e.commit(n, R);
        for (int k = 1; k < n; ++k) e.mtp_row(p + k, toks[k], e.row(k - 1).X, false);
        CK(cudaMemcpyAsync(e.hprev, e.row(n - 1).X, HCD * 4, cudaMemcpyDeviceToDevice, e.st));
        for (int k = 0; k < n; ++k) out.push_back(y[k]);
        emitted += n;
        x = y[n - 1];
    }
};

