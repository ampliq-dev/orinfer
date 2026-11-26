// spec_log.cuh — per-position drafter log for offline gate design (tools/spec_sim.py). Included by ink_engine.cu after
// spec.cuh, inside the same namespace.
//
//   orinfer M slog [--prompts code,essay,@edit,...] [--n 256] [--effort 0.0] [--ctx 4096] [--out DIR] [--tag T]
//
// Greedy plain decode of each prompt; before every step the DSpark drafter drafts all 7 positions from the current
// state, and its first and second choice per position are logged with their confidences. Greedy output does not
// depend on the gate, so one log replays any gate policy exactly (spec_sim.py). File DIR/T_<prompt>.slog:
//   P <n> <prompt token ids>
//   S <pos> <pending token> <7 drafts> <7 confidences> <7 second choices> <7 second-choice confidences>
// --feat: also the target features the drafters read (taps: inputs of visits 5, 23, 41, final norm) of every position,
// for offline drafter evaluation (tools/dflash2_offline.py).
#pragma once

namespace slg {
// second choice of draft position i after k_ds_step_b(i): the best candidate other than the draft, its softmax
// probability over the candidates (the drafter's greedy confidence uses the same normalization)
__global__ void __launch_bounds__(256) k_top2(ds::MkP P, int i, int* out_tok, float* out_conf) {
    const int nc = P.ncand[i], d = P.draft[i];
    float bv = -INFINITY, mx = -INFINITY; int bt = 1 << 30;
    for (int k = threadIdx.x; k < nc; k += 256) {
        const float v = __ldcg(P.score + k); const int t = P.cand[i * ds::NCMAX + k];
        mx = fmaxf(mx, v);
        if (t != d && (v > bv || (v == bv && t < bt))) { bv = v; bt = t; }
    }
    __shared__ float sv[256], sm[256]; __shared__ int st[256];
    sv[threadIdx.x] = bv; st[threadIdx.x] = bt; sm[threadIdx.x] = mx;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o]; const int ot = st[threadIdx.x + o];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && ot < st[threadIdx.x])) { sv[threadIdx.x] = ov; st[threadIdx.x] = ot; }
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + o]);
        }
        __syncthreads();
    }
    const float m = sm[0];
    float se = 0.f;
    for (int k = threadIdx.x; k < nc; k += 256) se += __expf(__ldcg(P.score + k) - m);
    __syncthreads();
    sm[threadIdx.x] = se;
    __syncthreads();
    for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o]; __syncthreads(); }
    if (threadIdx.x == 0) { out_tok[i] = st[0] < (1 << 30) ? st[0] : -1; out_conf[i] = st[0] < (1 << 30) ? __expf(sv[0] - m) / sm[0] : 0.f; }
}
}  // namespace slg

int slog_main(const char* model, int argc, char** argv) {
    if (!fe::init(model)) { fprintf(stderr, "tokenizer load failed\n"); return 1; }
    const auto prompts = split(arg(argc, argv, "--prompts", "essay,code,facts"));
    const int n_gen = atoi(arg(argc, argv, "--n", "256"));
    const int ctx = atoi(arg(argc, argv, "--ctx", "4096"));
    const std::string effort = arg(argc, argv, "--effort", "0.0");
    const std::string out = arg(argc, argv, "--out", ".");
    const std::string tag = arg(argc, argv, "--tag", "log");
    const char* dpath = arg(argc, argv, "--drafter", "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf");
    const bool feat_out = flag(argc, argv, "--feat");   // also DIR/T_<prompt>.feat: float32 [position][4 taps][E]
    Engine eng(model, ctx, false);
    eng.alloc_prefill(ink::PF_TMAX, 1, false);
    eng.reset();
    eng.capture();
    Spec sp(eng, dpath, ctx, model, drafter2_arg(argc, argv));   // --drafter2: log the DFlash2 drafts (no second choices)
    Drafter& dr = sp.dr;
    int* d2 = dalloc<int>(ds::KMAX); float* c2 = dalloc<float>(ds::KMAX);
    int mism = 0;
    for (const auto& pid : prompts) {
        const auto toks = fe::tokenize(ink::chat_turn(eval_text(pid), true, "", effort), true);
        const int n = (int) toks.size();
        eng.reset(); sp.reset_gate();
        sp.prefill(toks.data(), n, 0);
        SpecCfg c;
        int tok = sp.first_token(c), pos = n;
        std::string name = pid[0] == '@' ? pid.substr(1) : pid;
        for (auto& ch : name) if (ch == '/' || ch == '.') ch = '_';
        const std::string path = out + "/" + tag + "_" + name + ".slog";
        FILE* f = fopen(path.c_str(), "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
        fprintf(f, "P %d", n); for (int t : toks) fprintf(f, " %d", t); fprintf(f, "\n");
        dr.set_temp(0.f);
        int g = 0;
        for (; g < n_gen && pos + ds::B + 1 < dr.cap && pos + 2 < eng.max_ctx; ++g) {
            if (sp.inj_upto < pos) { dr.inject(sp.inj_upto, pos - sp.inj_upto); sp.inj_upto = pos; }
            dr.draft(tok, pos, sp.h_io + 32, nullptr, ds::KMAX);
            CK(cudaStreamSynchronize(eng.st));
            int d[ds::KMAX]; float cf[ds::KMAX];
            for (int i = 0; i < ds::KMAX; ++i) { d[i] = dr.drafts()[i]; cf[i] = dr.conf(i); }
            int dd[ds::KMAX], s2[ds::KMAX]; float sc[ds::KMAX];
            if (sp.d2) { for (int i = 0; i < ds::KMAX; ++i) { dd[i] = d[i]; s2[i] = -1; sc[i] = 0.f; } }
            else {
            // the Markov chain again, eagerly, with the second choice after every step (same kernels, same inputs)
            const ds::BP p = dr.bp(nullptr);
            ds::k_ds_jst<<<ds::NJ / 8, 256, 0, eng.st>>>(p, dr.jp, dr.jb, dr.frnn, dr.js);
            ds::k_ds_topc<<<ds::KMAX, 1024, 0, eng.st>>>(dr.base, dr.cand, dr.ncand, dr.nct);
            const ds::MkP mp = dr.mkp();
            for (int i = 0; i < ds::KMAX; ++i) {
                ds::k_ds_step_a<<<ds::NJ / 8, 256, 0, eng.st>>>(mp, i);
                ds::k_ds_step_b<<<64, 256, 0, eng.st>>>(mp, i);
                slg::k_top2<<<1, 256, 0, eng.st>>>(mp, i, d2, c2);
            }
            CK(cudaMemcpyAsync(dd, dr.d_draft, sizeof dd, cudaMemcpyDeviceToHost, eng.st));
            CK(cudaMemcpyAsync(s2, d2, sizeof s2, cudaMemcpyDeviceToHost, eng.st));
            CK(cudaMemcpyAsync(sc, c2, sizeof sc, cudaMemcpyDeviceToHost, eng.st));
            CK(cudaStreamSynchronize(eng.st));
            }
            for (int i = 0; i < ds::KMAX; ++i) mism += dd[i] != d[i];
            fprintf(f, "S %d %d", pos, tok);
            for (int i = 0; i < ds::KMAX; ++i) fprintf(f, " %d", d[i]);
            for (int i = 0; i < ds::KMAX; ++i) fprintf(f, " %.4f", cf[i]);
            for (int i = 0; i < ds::KMAX; ++i) fprintf(f, " %d", s2[i]);
            for (int i = 0; i < ds::KMAX; ++i) fprintf(f, " %.4f", sc[i]);
            fprintf(f, "\n");
            if (fe::is_eog(tok)) { ++g; break; }
            // plain step (the decode graph with the feature taps, as Spec::generate)
            sp.h_io[0] = tok;
            CK(cudaMemcpyAsync(eng.s.tok, sp.h_io, 4, cudaMemcpyHostToDevice, eng.st));
            CK(cudaGraphLaunch(sp.graph_tap, eng.st));
            CK(cudaMemcpyAsync(sp.h_io + 1, eng.s.pred, 4, cudaMemcpyDeviceToHost, eng.st));
            CK(cudaStreamSynchronize(eng.st));
            tok = sp.h_io[1];
            ++pos;
        }
        fclose(f);
        if (feat_out && pos <= vr::NRING) {  // the target features of positions [0, pos) (all still in the ring)
            const std::string fp = out + "/" + tag + "_" + name + ".feat";
            std::vector<float> fb((size_t) pos * vr::NTAP * E);
            CK(cudaMemcpy(fb.data(), sp.feat, fb.size() * 4, cudaMemcpyDeviceToHost));
            FILE* ff = fopen(fp.c_str(), "wb");
            if (!ff || fwrite(fb.data(), 4, fb.size(), ff) != fb.size()) { fprintf(stderr, "cannot write %s\n", fp.c_str()); return 1; }
            fclose(ff);
        } else if (feat_out) fprintf(stderr, "slog %s: %d positions exceed the feature ring, no .feat\n", pid.c_str(), pos);
        printf("slog %s: prompt %d tokens, %d positions -> %s\n", pid.c_str(), n, g, path.c_str());
        fflush(stdout);
    }
    printf("slog: %d draft mismatches between the graph and the eager re-run (must be 0)\n", mism);
    return mism ? 1 : 0;
}
