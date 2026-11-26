// g4_gdn_test.cu — unit test, replay tests and microbenchmark of the GigaChat4 Gated DeltaNet block (gdn.cuh).
//
// Inputs are produced by bench/g4_gdn_ref.py (FP64 reference, gigachat4_ref.gdn_layer on the same f32 inputs).
//   g4_gdn_test unit   <refdir> [layer ...]   per-token outputs and states vs the reference, every GDN layer
//   g4_gdn_test drift  <refdir> <case>        long synthetic run: output and state error vs step
//   g4_gdn_test replay <refdir>               determinism, save/restore, speculate k / commit j, T rows in one
//                                             launch vs T launches (all memcmp)
//   g4_gdn_test bench                         ms per call, 24 distinct layer states (each call misses L2)
//
// build: nvcc -O3 -arch=sm_87 -std=c++17 -Iengine bench/g4_gdn_test.cu -o build/g4_gdn_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gigachat4/gdn.cuh"

using namespace g4;

static std::vector<char> rd(const std::string& p, bool must = true) {
    std::vector<char> v;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) {
        if (must) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
        return v;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(n);
    if (n && fread(v.data(), 1, n, f) != (size_t) n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return v;
}
template <class T> static std::vector<T> rdv(const std::string& p, bool must = true) {
    auto b = rd(p, must);
    std::vector<T> v(b.size() / sizeof(T));
    memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}
template <class T> static T* dalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T* dup(const std::vector<T>& v) { T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }

// --------------------------------------------------------------------------------------- a layer on the device
struct Layer {
    GdnW w;
    GdnState st;
    float* wbuf = nullptr;
    void init(const std::vector<float>& wf, int rmax = 8) {  // wf = conv 32768 | a 32 | dt_bias 32 | norm 128
        if (wf.size() != 32768 + 32 + 32 + 128) { fprintf(stderr, "bad weight file size %zu\n", wf.size()); exit(1); }
        wbuf = dup(wf);
        w.conv = wbuf; w.a = wbuf + 32768; w.dt_bias = wbuf + 32768 + 32; w.norm = wbuf + 32768 + 64;
        st.S = dalloc<float>(GDN_S_BYTES / 4);
        st.conv = dalloc<float>(GDN_CONV_BYTES / 4);
        st.spec = dalloc<char>(gdn_spec_bytes(rmax));
    }
    void reset() { CK(cudaMemset(st.S, 0, GDN_S_BYTES)); CK(cudaMemset(st.conv, 0, GDN_CONV_BYTES)); }
};

struct Err {
    double ss_d = 0, ss_r = 0, maxabs = 0, maxref = 0;
    void add(double got, double ref) {
        double d = got - ref;
        ss_d += d * d; ss_r += ref * ref;
        maxabs = std::max(maxabs, std::fabs(d)); maxref = std::max(maxref, std::fabs(ref));
    }
    double rel() const { return ss_r > 0 ? std::sqrt(ss_d / ss_r) : std::sqrt(ss_d); }
    void merge(const Err& o) { ss_d += o.ss_d; ss_r += o.ss_r; maxabs = std::max(maxabs, o.maxabs); maxref = std::max(maxref, o.maxref); }
};

static float q8_val(const int8_t* q8, int K, int i) {
    const half2 ds = reinterpret_cast<const half2*>(q8 + K)[i / 32];
    return __low2float(ds) * (float) q8[i];
}

static std::vector<int> ckpts_of(const std::string& dir) {
    auto v = rdv<int>(dir + "/ckpts.i32");
    return std::vector<int>(v.begin(), v.end());
}

// run T tokens one launch each from a zero state; outputs [T][4096] f32 and [T][4608] q8; optional per-checkpoint
// host copies of S and the ring
struct Run {
    std::vector<float> o; std::vector<int8_t> q8;
    std::vector<std::vector<float>> S, ring;
};
static Run run_tokens(Layer& L, const float* dproj, int T, const int* dpos, const std::vector<int>& ck, bool rows = false) {
    float* of = dalloc<float>((size_t) T * GDN_VD);
    int8_t* oq = dalloc<int8_t>((size_t) T * q8_bytes(GDN_VD));
    L.reset();
    Run r;
    if (rows) {
        gdn_enqueue_rows(L.w, L.st, dproj, GDN_PROJ, T, dpos, oq, of, 0);
    } else {
        size_t ci = 0;
        for (int t = 0; t < T; ++t) {
            GdnIO io;
            io.pos = dpos + t; io.proj = dproj + (size_t) t * GDN_PROJ;
            io.out_q8 = oq + (size_t) t * q8_bytes(GDN_VD); io.out_f32 = of + (size_t) t * GDN_VD;
            gdn_enqueue(L.w, L.st, io, 0);
            if (ci < ck.size() && ck[ci] == t) {
                r.S.push_back(down(L.st.S, GDN_S_BYTES / 4));
                r.ring.push_back(down(L.st.conv, GDN_CONV_BYTES / 4));
                ++ci;
            }
        }
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    r.o = down(of, (size_t) T * GDN_VD);
    r.q8 = down(oq, (size_t) T * q8_bytes(GDN_VD));
    if (rows) { r.S.push_back(down(L.st.S, GDN_S_BYTES / 4)); r.ring.push_back(down(L.st.conv, GDN_CONV_BYTES / 4)); }
    CK(cudaFree(of)); CK(cudaFree(oq));
    return r;
}

static int* positions(int n, int p0 = 0) {
    std::vector<int> p(n);
    for (int i = 0; i < n; ++i) p[i] = p0 + i;
    return dup(p);
}

// --------------------------------------------------------------------------------------- unit
static int cmd_unit(const std::string& dir, std::vector<int> layers) {
    if (layers.empty()) for (int il = 0; il < NL; ++il) if (il % 4 != 3) layers.push_back(il);
    const std::vector<int> ck = ckpts_of(dir);
    int* dpos = positions(4096);
    Err all_o, all_q, all_s;
    bool all_det = true;
    printf("layer  T | out f32 vs ref: relRMS  maxabs (ref max) | q8_1 out relRMS | state S @ckpts relRMS (max abs) | ring | det\n");
    for (int il : layers) {
        const std::string p = dir + "/";
        auto wf = rdv<float>(p + "w-" + std::to_string(il) + ".f32");
        auto proj = rdv<float>(p + "proj-" + std::to_string(il) + ".f32");
        auto ref_o = rdv<double>(p + "ref_o-" + std::to_string(il) + ".f64");
        const int T = (int) (proj.size() / GDN_PROJ);
        Layer L; L.init(wf);
        float* dproj = dup(proj);
        Run a = run_tokens(L, dproj, T, dpos, ck);
        Run b = run_tokens(L, dproj, T, dpos, ck);
        bool det = a.o == b.o && a.q8 == b.q8 && a.S == b.S && a.ring == b.ring;
        all_det &= det;
        Err eo, eq, es;
        bool ring_ok = true;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < GDN_VD; ++i) {
                const double ref = ref_o[(size_t) t * GDN_VD + i];
                eo.add(a.o[(size_t) t * GDN_VD + i], ref);
                eq.add(q8_val(a.q8.data() + (size_t) t * q8_bytes(GDN_VD), GDN_VD, i), ref);
            }
        std::string sdet;
        for (size_t c = 0; c < ck.size() && ck[c] < T; ++c) {
            const int t = ck[c];
            auto rs = rdv<double>(p + "ref_S-" + std::to_string(il) + "-t" + std::to_string(t) + ".f64");
            auto rc = rdv<double>(p + "ref_conv-" + std::to_string(il) + "-t" + std::to_string(t) + ".f64");
            Err e1;
            for (size_t i = 0; i < rs.size(); ++i) e1.add(a.S[c][i], rs[i]);
            es.merge(e1);
            char buf[96];
            snprintf(buf, sizeof buf, " t%d %.2e", t, e1.rel());
            sdet += buf;
            // ring rows of positions t-2, t-1, t must hold exactly (f32) the reference's conv rows (oldest first)
            for (int k = 0; k < 3; ++k) {
                const int pp = t - 2 + k;
                for (int ch = 0; ch < GDN_QKV; ++ch) {
                    const float got = pp >= 0 ? a.ring[c][(pp & 3) * GDN_QKV + ch] : 0.f;
                    if ((double) got != rc[(size_t) k * GDN_QKV + ch]) ring_ok = false;
                }
            }
        }
        printf("%5d %3d | %.3e %.3e (%.3f) | %.3e | %.3e (%.2e)%s | %s | %s\n", il, T, eo.rel(), eo.maxabs, eo.maxref, eq.rel(),
               es.rel(), es.maxabs, sdet.c_str(), ring_ok ? "exact" : "DIFF", det ? "bit-identical" : "DIFF");
        all_o.merge(eo); all_q.merge(eq); all_s.merge(es);
        CK(cudaFree(dproj));
    }
    printf("ALL     | %.3e %.3e | %.3e | %.3e (%.2e) | det %s\n", all_o.rel(), all_o.maxabs, all_q.rel(), all_s.rel(), all_s.maxabs,
           all_det ? "ok" : "FAIL");
    return 0;
}

// --------------------------------------------------------------------------------------- drift
static int cmd_drift(const std::string& dir, const std::string& name) {
    const std::string p = dir + "/drift-" + name + "-";
    auto wf = rdv<float>(p + "w.f32");
    auto proj = rdv<float>(p + "proj.f32");
    auto ck = rdv<int>(p + "ckpts.i32");
    const int N = (int) (proj.size() / GDN_PROJ);
    Layer L; L.init(wf);
    float* dproj = dup(proj);
    int* dpos = positions(N);
    std::vector<int> ckv(ck.begin(), ck.end());
    Run a = run_tokens(L, dproj, N, dpos, ckv);
    // outputs: f64 reference for all steps
    auto ref_o = rdv<double>(p + "ref_o.f64");
    printf("drift %s: N=%d\n  output error by window (relRMS over the window, worst single-step relRMS):\n", name.c_str(), N);
    const int WIN = N >= 2048 ? 512 : 64;
    for (int t0 = 0; t0 < N; t0 += WIN) {
        Err ew; double worst = 0;
        for (int t = t0; t < std::min(N, t0 + WIN); ++t) {
            Err e1;
            for (int i = 0; i < GDN_VD; ++i) e1.add(a.o[(size_t) t * GDN_VD + i], ref_o[(size_t) t * GDN_VD + i]);
            worst = std::max(worst, e1.rel());
            ew.merge(e1);
        }
        printf("    steps %5d-%5d  %.3e  worst %.3e\n", t0, std::min(N, t0 + WIN) - 1, ew.rel(), worst);
    }
    printf("  state error at checkpoints (relRMS, max abs, |S| max):\n");
    for (size_t c = 0; c < ckv.size(); ++c) {
        auto rs = rdv<double>(p + "ref_S-t" + std::to_string(ckv[c]) + ".f64");
        Err e;
        for (size_t i = 0; i < rs.size(); ++i) e.add(a.S[c][i], rs[i]);
        printf("    t=%5d  %.3e  %.3e  %.3f\n", ckv[c], e.rel(), e.maxabs, e.maxref);
    }
    return 0;
}

// --------------------------------------------------------------------------------------- replay
struct Snap {
    std::vector<float> S, ring;
    bool operator==(const Snap& o) const { return S == o.S && ring == o.ring; }
};
static Snap snap(Layer& L) { CK(cudaDeviceSynchronize()); return {down(L.st.S, GDN_S_BYTES / 4), down(L.st.conv, GDN_CONV_BYTES / 4)}; }

static void decode(Layer& L, const float* dproj, const int* dpos, int t0, int n, float* of, int8_t* oq) {
    for (int t = t0; t < t0 + n; ++t) {
        GdnIO io;
        io.pos = dpos + t; io.proj = dproj + (size_t) t * GDN_PROJ;
        io.out_q8 = oq + (size_t) (t - t0) * q8_bytes(GDN_VD); io.out_f32 = of + (size_t) (t - t0) * GDN_VD;
        gdn_enqueue(L.w, L.st, io, 0);
    }
}

static int cmd_replay(const std::string& dir) {
    int fails = 0;
    auto check = [&](bool ok, const char* what) { printf("  %-78s %s\n", what, ok ? "bit-identical" : "DIFF"); fails += !ok; };
    const int il = 4;
    auto wf = rdv<float>(dir + "/w-" + std::to_string(il) + ".f32");
    auto proj = rdv<float>(dir + "/proj-" + std::to_string(il) + ".f32");
    const int T = (int) (proj.size() / GDN_PROJ);
    Layer L; L.init(wf, 8);
    float* dproj = dup(proj);
    int* dpos = positions(8192);
    const int OB = 256;
    float *of1 = dalloc<float>((size_t) OB * GDN_VD), *of2 = dalloc<float>((size_t) OB * GDN_VD);
    int8_t *oq1 = dalloc<int8_t>((size_t) OB * q8_bytes(GDN_VD)), *oq2 = dalloc<int8_t>((size_t) OB * q8_bytes(GDN_VD));
    auto outs = [&](float* of, int8_t* oq, int n) {
        CK(cudaDeviceSynchronize());
        auto a = down(of, (size_t) n * GDN_VD);
        auto b = down(oq, (size_t) n * q8_bytes(GDN_VD));
        std::vector<char> r(a.size() * 4 + b.size());
        memcpy(r.data(), a.data(), a.size() * 4); memcpy(r.data() + a.size() * 4, b.data(), b.size());
        return r;
    };
    printf("replay tests on layer %d real inputs (%d tokens)\n", il, T);

    // 1. determinism of a long run including the q8 outputs
    {
        L.reset(); decode(L, dproj, dpos, 0, T, of1, oq1); auto o1 = outs(of1, oq1, T); Snap s1 = snap(L);
        L.reset(); decode(L, dproj, dpos, 0, T, of2, oq2); auto o2 = outs(of2, oq2, T); Snap s2 = snap(L);
        check(o1 == o2 && s1 == s2, "two runs of 140 tokens: outputs (f32 + q8_1), S, ring");
    }
    // 2. save / restore round trip
    {
        void* ck; CK(cudaMalloc(&ck, GDN_CKPT_BYTES));
        L.reset(); decode(L, dproj, dpos, 0, 60, of1, oq1);
        Snap s0 = snap(L);
        gdn_save(L.st, ck, 0);
        decode(L, dproj, dpos, 60, 50, of1, oq1); auto o1 = outs(of1, oq1, 50); Snap s1 = snap(L);
        gdn_restore(L.st, ck, 0);
        Snap s0b = snap(L);
        decode(L, dproj, dpos, 60, 50, of2, oq2); auto o2 = outs(of2, oq2, 50); Snap s2 = snap(L);
        check(s0 == s0b, "save at 60, run 50, restore: state equals the saved state");
        check(o1 == o2 && s1 == s2, "50 tokens after the restore equal the 50 tokens after the save");
        CK(cudaFree(ck));
    }
    // 3. speculate k rows at position P, commit j, continue M tokens == run j tokens, continue M tokens
    {
        void* base; CK(cudaMalloc(&base, GDN_CKPT_BYTES));
        const int P = 41, M = 6;
        L.reset(); decode(L, dproj, dpos, 0, P, of1, oq1); gdn_save(L.st, base, 0);
        int* dn = dalloc<int>(1);
        GdnState* lp[1] = {&L.st};
        bool ok_rows = true, ok_state = true, ok_cont = true, ok_n0 = true;
        for (int k = 1; k <= 8; ++k) {
            // reference: k plain decode steps from the base (outputs of every speculative row)
            gdn_restore(L.st, base, 0); decode(L, dproj, dpos, P, k, of2, oq2); auto ok_ref = outs(of2, oq2, k);
            for (int j = 0; j <= k; ++j) {
                // A: speculative call + commit j + M plain tokens (the M tokens start at P + j)
                gdn_restore(L.st, base, 0);
                gdn_enqueue_spec(L.w, L.st, 8, dproj + (size_t) P * GDN_PROJ, GDN_PROJ, k, dpos + P, oq1, of1, 0);
                auto spec_o = outs(of1, oq1, k);
                CK(cudaMemcpy(dn, &j, 4, cudaMemcpyHostToDevice));
                gdn_commit(lp, 1, 8, dn, 0);
                Snap a_commit = snap(L);
                decode(L, dproj, dpos, P + j, M, of1, oq1); auto a_cont = outs(of1, oq1, M); Snap a_end = snap(L);
                // B: j plain tokens + the same M tokens
                gdn_restore(L.st, base, 0);
                decode(L, dproj, dpos, P, j, of2, oq2);
                Snap b_commit = snap(L);
                decode(L, dproj, dpos, P + j, M, of2, oq2); auto b_cont = outs(of2, oq2, M); Snap b_end = snap(L);
                ok_rows &= spec_o == ok_ref;
                ok_state &= a_commit == b_commit;
                ok_cont &= a_cont == b_cont && a_end == b_end;
                if (j == 0) {
                    Snap s_base; gdn_restore(L.st, base, 0); s_base = snap(L);
                    ok_n0 &= a_commit == s_base;
                }
            }
        }
        check(ok_rows, "speculative rows (k = 1..8): outputs == k plain decode steps");
        check(ok_state, "after commit j (all 0 <= j <= k <= 8): S and the whole ring == j plain steps");
        check(ok_n0, "commit 0: S and ring untouched (== the base state)");
        check(ok_cont, "M = 6 tokens after the commit: outputs, S, ring == after j plain steps");
        // two rounds back to back (commit 2 of 4, then commit 3 of 5), against 5 plain steps
        gdn_restore(L.st, base, 0);
        gdn_enqueue_spec(L.w, L.st, 8, dproj + (size_t) P * GDN_PROJ, GDN_PROJ, 4, dpos + P, oq1, of1, 0);
        int j = 2; CK(cudaMemcpy(dn, &j, 4, cudaMemcpyHostToDevice)); gdn_commit(lp, 1, 8, dn, 0);
        gdn_enqueue_spec(L.w, L.st, 8, dproj + (size_t) (P + 2) * GDN_PROJ, GDN_PROJ, 5, dpos + P + 2, oq1, of1, 0);
        j = 3; CK(cudaMemcpy(dn, &j, 4, cudaMemcpyHostToDevice)); gdn_commit(lp, 1, 8, dn, 0);
        Snap a2 = snap(L);
        gdn_restore(L.st, base, 0); decode(L, dproj, dpos, P, 5, of2, oq2); Snap b2 = snap(L);
        check(a2 == b2, "two rounds (accept 2 of 4, then 3 of 5) == 5 plain steps");
        CK(cudaFree(base));
    }
    // 4. T rows in one launch vs T launches (from position 0 and from position P after a plain prefix)
    {
        bool ok = true;
        std::string bad;
        for (int p0 : {0, 37}) {
            for (int Tn : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 64, 99}) {
                if (p0 + Tn > T) continue;
                L.reset(); decode(L, dproj, dpos, 0, p0, of1, oq1);
                decode(L, dproj, dpos, p0, Tn, of1, oq1); auto o1 = outs(of1, oq1, Tn); Snap s1 = snap(L);
                L.reset(); decode(L, dproj, dpos, 0, p0, of2, oq2);
                gdn_enqueue_rows(L.w, L.st, dproj + (size_t) p0 * GDN_PROJ, GDN_PROJ, Tn, dpos + p0, oq2, of2, 0);
                auto o2 = outs(of2, oq2, Tn); Snap s2 = snap(L);
                if (!(o1 == o2 && s1 == s2)) { ok = false; bad += " p0=" + std::to_string(p0) + ",T=" + std::to_string(Tn); }
            }
        }
        check(ok, ("T rows in one launch vs T launches, T = 1..99, from pos 0 and 37" + bad).c_str());
    }
    // 5. long chunk on synthetic inputs (drift case 'real' if present): 2048 rows in one launch vs 2048 launches
    {
        auto sp = rdv<float>(dir + "/drift-real-proj.f32", false);
        auto sw = rdv<float>(dir + "/drift-real-w.f32", false);
        if (!sp.empty()) {
            const int N = std::min<int>(2048, sp.size() / GDN_PROJ);
            Layer L2; L2.init(sw, 8);
            float* dsp = dup(std::vector<float>(sp.begin(), sp.begin() + (size_t) N * GDN_PROJ));
            std::vector<int> none;
            Run a = run_tokens(L2, dsp, N, dpos, none);
            Snap s1 = snap(L2);
            Run b = run_tokens(L2, dsp, N, dpos, none, true);
            Snap s2 = snap(L2);
            char what[96]; snprintf(what, sizeof what, "%d rows in one launch vs %d launches (synthetic inputs)", N, N);
            check(a.o == b.o && a.q8 == b.q8 && s1 == s2, what);
        }
    }
    printf("replay: %s\n", fails ? "FAILURES" : "all bit-identical");
    return fails ? 1 : 0;
}

// --------------------------------------------------------------------------------------- bench
__global__ void k_flush(float* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] += 1.f;
}

static int cmd_bench() {
    const int NLY = 24;
    std::vector<float> wf(32768 + 32 + 32 + 128);
    srand(1);
    auto rnd = [] { return (float) rand() / RAND_MAX * 2.f - 1.f; };
    for (int i = 0; i < 32768; ++i) wf[i] = 0.3f * rnd();
    for (int i = 0; i < 32; ++i) { wf[32768 + i] = -0.5f - 0.5f * (rnd() + 1.f); wf[32768 + 32 + i] = rnd(); }
    for (int i = 0; i < 128; ++i) wf[32768 + 64 + i] = 1.f + 0.1f * rnd();
    std::vector<Layer> Ls(NLY);
    for (auto& L : Ls) L.init(wf, 8);
    const int RP = 2048;
    std::vector<float> proj((size_t) RP * GDN_PROJ);
    for (auto& x : proj) x = rnd();
    float* dproj = dup(proj);
    int* dpos = positions(RP + 16, 100);
    float* of = dalloc<float>((size_t) RP * GDN_VD);
    int8_t* oq = dalloc<int8_t>((size_t) RP * q8_bytes(GDN_VD));
    const size_t FL = 16 << 20;  // 64 MB flush buffer (L2 is 4 MiB)
    float* fl = dalloc<float>(FL);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    GdnIO io; io.pos = dpos; io.proj = dproj; io.out_q8 = oq; io.out_f32 = nullptr;

    auto graph_time = [&](auto&& body, int iters) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        body();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        return ms / iters;
    };
    const double MB_CALL = (2.0 * GDN_S_BYTES + 3.0 * GDN_QKV * 4 + GDN_PROJ * 4) / 1e6;  // S r+w, ring rows, proj
    printf("bytes per decode call: S %.2f MB read + %.2f MB written, + %.2f MB ring/proj\n", GDN_S_BYTES / 1e6,
           GDN_S_BYTES / 1e6, (3.0 * GDN_QKV * 4 + GDN_PROJ * 4) / 1e6);

    // a) 24 layers back to back (one graph), each call on its own 2 MiB state: steady state, every read misses
    float t24 = graph_time([&] { for (int i = 0; i < NLY; ++i) gdn_enqueue(Ls[i].w, Ls[i].st, io, s); }, 200);
    printf("decode, 24 distinct layers in one graph: %.3f ms per 24 calls = %.2f us per call, %.1f GB/s (S r+w)\n", t24,
           t24 * 1e3 / NLY, MB_CALL * NLY / t24);
    // b) one call after an L2 flush (cold, isolated): graph [flush, call] minus graph [flush]
    float tf = graph_time([&] { k_flush<<<64, 512, 0, s>>>(fl, FL); }, 50);
    float tfc = graph_time([&] { k_flush<<<64, 512, 0, s>>>(fl, FL); gdn_enqueue(Ls[0].w, Ls[0].st, io, s); }, 50);
    printf("decode, single call after a 64 MB L2 flush: %.2f us (flush alone %.1f us)\n", (tfc - tf) * 1e3, tf * 1e3);
    // c) the same layer repeatedly (state hot in L2) — for contrast only
    float th = graph_time([&] { for (int i = 0; i < NLY; ++i) gdn_enqueue(Ls[0].w, Ls[0].st, io, s); }, 200);
    printf("decode, same layer 24x (state L2-resident, not the real case): %.2f us per call\n", th * 1e3 / NLY);
    // d) read-only variant: speculative call with R = 1 (reads S, no store)
    float tr = graph_time([&] { for (int i = 0; i < NLY; ++i) gdn_enqueue_spec(Ls[i].w, Ls[i].st, 8, dproj, GDN_PROJ, 1, dpos, oq, nullptr, s); }, 200);
    printf("read-only (spec R=1, no store), 24 layers: %.2f us per call, %.1f GB/s read\n", tr * 1e3 / NLY,
           GDN_S_BYTES / 1e6 * NLY / tr);
    // e) verify rows and commit
    for (int R : {2, 4, 8}) {
        float tsp = graph_time([&] { for (int i = 0; i < NLY; ++i) gdn_enqueue_spec(Ls[i].w, Ls[i].st, 8, dproj, GDN_PROJ, R, dpos, oq, nullptr, s); }, 100);
        int* dn = dalloc<int>(1); CK(cudaMemcpy(dn, &R, 4, cudaMemcpyHostToDevice));
        std::vector<GdnState*> lp; for (auto& L : Ls) lp.push_back(&L.st);
        // commit needs a stash written by a spec call of R rows: spec then commit, minus spec alone
        float tsc = graph_time([&] {
            for (int i = 0; i < NLY; ++i) gdn_enqueue_spec(Ls[i].w, Ls[i].st, 8, dproj, GDN_PROJ, R, dpos, oq, nullptr, s);
            gdn_commit(lp.data(), NLY, 8, dn, s);
        }, 100);
        printf("verify R=%d: spec %.2f us per layer-call; commit of %d rows, 24 layers in one launch: %.1f us (%.2f us per layer)\n",
               R, tsp * 1e3 / NLY, R, (tsc - tsp) * 1e3, (tsc - tsp) * 1e3 / NLY);
        CK(cudaFree(dn));
    }
    // f) the T-row scan (prefill-shaped), one layer
    for (int Tn : {64, 512, 2048}) {
        float tt = graph_time([&] { gdn_enqueue_rows(Ls[0].w, Ls[0].st, dproj, GDN_PROJ, Tn, dpos, oq, nullptr, s); }, 10);
        printf("scan of %4d rows in one launch: %.3f ms = %.3f us per row per layer (x24 layers: %.1f ms per %d-token chunk)\n",
               Tn, tt, tt * 1e3 / Tn, tt * 24, Tn);
    }
    return 0;
}

#ifdef GDN_PROF
// phase profile: 24 distinct layers, one decode call each, repeated; marks relative to the earliest block start
static int cmd_prof() {
    const int NLY = 24;
    std::vector<float> wf(32768 + 32 + 32 + 128, 0.1f);
    for (int i = 0; i < 32; ++i) wf[32768 + i] = -0.5f;
    std::vector<Layer> Ls(NLY);
    for (auto& L : Ls) L.init(wf, 8);
    std::vector<float> proj(GDN_PROJ, 0.3f);
    float* dproj = dup(proj);
    int* dpos = positions(16, 100);
    int8_t* oq = dalloc<int8_t>(q8_bytes(GDN_VD));
    GdnIO io; io.pos = dpos; io.proj = dproj; io.out_q8 = oq;
    double acc[8][2] = {};
    int n = 0;
    for (int it = 0; it < 20; ++it)
        for (int i = 0; i < NLY; ++i) {
            gdn_enqueue(Ls[i].w, Ls[i].st, io, 0);
            CK(cudaDeviceSynchronize());
            unsigned long long pr[64][8];
            CK(cudaMemcpyFromSymbol(pr, gdn::g_gdn_prof, sizeof pr));
            if (it < 2) continue;
            unsigned long long t0 = ~0ull;
            for (int b = 0; b < 32; ++b) t0 = std::min(t0, pr[b][0]);
            for (int m = 0; m < 6; ++m) {
                unsigned long long mn = ~0ull, mx = 0;
                for (int b = 0; b < 32; ++b) { mn = std::min(mn, pr[b][m] - t0); mx = std::max(mx, pr[b][m] - t0); }
                acc[m][0] += mn; acc[m][1] += mx;
            }
            ++n;
        }
    const char* nm[6] = {"entry", "phase a done", "after barrier a", "phase b done", "core + S stores", "output done"};
    for (int m = 0; m < 6; ++m) printf("  %-16s first block %6.2f us  last block %6.2f us\n", nm[m], acc[m][0] / n / 1e3, acc[m][1] / n / 1e3);
    return 0;
}
#endif

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: see the header of bench/g4_gdn_test.cu\n"); return 2; }
    std::string c = argv[1];
    if (c == "unit" && argc >= 3) {
        std::vector<int> ls;
        for (int i = 3; i < argc; ++i) ls.push_back(atoi(argv[i]));
        return cmd_unit(argv[2], ls);
    }
    if (c == "drift" && argc >= 4) return cmd_drift(argv[2], argv[3]);
    if (c == "replay" && argc >= 3) return cmd_replay(argv[2]);
    if (c == "bench") return cmd_bench();
    if (c == "scan") {  // per-row cost of the T-row scan alone (quick check, not exclusive-timed)
        std::vector<float> wf(32768 + 32 + 32 + 128, 0.1f);
        for (int i = 0; i < 32; ++i) wf[32768 + i] = -0.5f;
        Layer L; L.init(wf, 8);
        std::vector<float> proj((size_t) 2048 * GDN_PROJ, 0.2f);
        float* dp = dup(proj); int* dpos = positions(2048);
        int8_t* oq = dalloc<int8_t>((size_t) 2048 * q8_bytes(GDN_VD));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int Tn : {1, 8, 2048}) {
            for (int i = 0; i < 3; ++i) gdn_enqueue_rows(L.w, L.st, dp, GDN_PROJ, Tn, dpos, oq, nullptr, 0);
            CK(cudaEventRecord(e0)); const int it = Tn == 2048 ? 5 : 200;
            for (int i = 0; i < it; ++i) gdn_enqueue_rows(L.w, L.st, dp, GDN_PROJ, Tn, dpos, oq, nullptr, 0);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("  T=%4d: %.2f us per launch, %.3f us per row\n", Tn, ms * 1e3 / it, ms * 1e3 / it / Tn);
        }
        return 0;
    }
#ifdef GDN_PROF
    if (c == "prof") return cmd_prof();
#endif
    fprintf(stderr, "bad command\n");
    return 2;
}
