// m5.cu — Mistral 5 Nano engine: whole-token CUDA graph, exact fp32-activation kernels, MTP block.
#include "m5_kernels.cuh"
#include "m5_model.h"
#include "m5_dh.cuh"

#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <unordered_map>
#include <array>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

using namespace m5;
using namespace m5k;

namespace {

template <class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    M5_CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    M5_CK(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

struct LayerState {
    float* S = nullptr;      // [GDN_H][GDN_QK_D][GDN_V_D]
    float* hist = nullptr;   // [GDN_CH][3]
    float* kvk = nullptr;    // [max_ctx][ATT_KVD]
    float* kvv = nullptr;
    float* idxk = nullptr;   // [max_ctx][IDX_D]
};

struct Buf {
    int *tok = nullptr, *pos = nullptr, *argmax = nullptr;
    float *argmax_pv = nullptr; int *argmax_pi = nullptr;
    float *lse_ps = nullptr, *mtp_lp = nullptr;
    float *streams = nullptr, *streams_in = nullptr;
    float *xnorm = nullptr, *xnorm2 = nullptr, *rx = nullptr, *u = nullptr, *u2 = nullptr, *h_out = nullptr;
    float *logits = nullptr;
    float *gdn_qkv = nullptr, *gdn_conv = nullptr, *gdn_gate = nullptr, *gdn_decay = nullptr, *gdn_beta = nullptr, *gdn_o = nullptr;
    float *att_buf = nullptr, *att_o = nullptr, *idx_qin = nullptr, *idx_q = nullptr, *idx_kraw = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    float *rlogits = nullptr, *latent = nullptr, *acc = nullptr, *rnorm = nullptr, *routed = nullptr, *shared = nullptr, *moe_h = nullptr, *moe_part = nullptr;
    int8_t *xq = nullptr; float *xs = nullptr;
    int *moe_ids = nullptr; float *moe_wts = nullptr;
    float *ffn_h = nullptr;
    // MTP (single row)
    int *mtp_tok = nullptr, *d_mtp_pos = nullptr, *mtp_argmax = nullptr;
    float *mtp_hin = nullptr, *mtp_e = nullptr, *mtp_hn = nullptr, *mtp_cat = nullptr, *mtp_x = nullptr, *mtp_rx = nullptr, *mtp_xn = nullptr;
    float *mtp_attbuf = nullptr, *mtp_atto = nullptr, *mtp_y = nullptr;
    float *mtp_idxqin = nullptr, *mtp_idxq = nullptr, *mtp_idxkraw = nullptr, *mtp_idxk = nullptr, *mtp_idxw = nullptr;
    float *mtp_rlogits = nullptr, *mtp_latent = nullptr, *mtp_acc = nullptr, *mtp_rnorm = nullptr, *mtp_routed = nullptr, *mtp_shared = nullptr;
    float *mtp_hall = nullptr, *mtp_ffn_h = nullptr, *mtp_logits = nullptr;
    int *mtp_ids = nullptr; float *mtp_wts = nullptr;
    float *snap_S = nullptr, *snap_hist = nullptr;
    float *scores = nullptr; int *sel = nullptr;
    int *h_tok = nullptr, *h_pos = nullptr;
    int *pf_h_tok = nullptr, *pf_h_pos = nullptr;
    int *ring_tok = nullptr, *ring_pos = nullptr;   // pinned async inputs for benchmark launches
};

struct PfBuf {
    int* tok = nullptr; int* pos = nullptr;
    float *streams = nullptr, *streams_in = nullptr;
    float *xnorm = nullptr, *rx = nullptr, *u = nullptr, *u2 = nullptr, *h_out = nullptr;
    float *gdn_qkv = nullptr, *gdn_conv = nullptr, *gdn_gate = nullptr, *gdn_decay = nullptr, *gdn_beta = nullptr, *gdn_o = nullptr;
    float *att_buf = nullptr, *att_o = nullptr, *idx_qin = nullptr, *idx_q = nullptr, *idx_kraw = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    float *rlogits = nullptr, *latent = nullptr, *acc = nullptr, *rnorm = nullptr, *routed = nullptr, *shared = nullptr;
    float *moe_h = nullptr, *y_flat = nullptr, *ffn_h = nullptr;
    uint16_t *xbf = nullptr, *latent_bf16 = nullptr, *moe_h_bf16 = nullptr;
    int8_t *xi8 = nullptr; float *xsi8 = nullptr;
    MoeJob *moe_jobs = nullptr;
    int *moe_njobs = nullptr;
    int *moe_ids = nullptr; float *moe_wts = nullptr;
    int *exp_counts = nullptr, *exp_start = nullptr, *exp_cursor = nullptr;
    int *flat_tok = nullptr, *flat_slot = nullptr, *slot_pos = nullptr; float *flat_w = nullptr;
    float *scores = nullptr; int *sel = nullptr;
    float *mf_hprev = nullptr, *mf_emb = nullptr, *mf_hn = nullptr, *mf_cat = nullptr, *mf_x = nullptr, *mf_xn = nullptr;
    float *mf_k = nullptr, *mf_v = nullptr, *mf_idxkraw = nullptr, *mf_idxk = nullptr;
    float *mtp_prev_h = nullptr;
    int pf_tmax = 1024;
};

// Host sampler (temperature / top-k / top-p), matching Qwen4's Sampler semantics; used for
// greedy (argmax) or T>0 sampling/rejection sampling in the spec loop.
struct Sampler {
    float temp = 0.f, top_p = 1.f;
    int top_k = 0;
    std::mt19937_64 rng{11};
    std::vector<std::pair<float, int>> buf;
    void dist(const float* l, std::vector<std::pair<float, int>>& out) {
        float mx = -INFINITY;
        for (int i = 0; i < VOCAB; ++i) mx = std::max(mx, l[i]);
        const float cut = mx - 30.f * temp;
        const int keep = top_k > 0 ? top_k : 4096;
        constexpr int NB = 1024;
        int hist[NB];
        for (int b = 0; b < NB; ++b) hist[b] = 0;
        const float scale = (mx > cut) ? (float) NB / (mx - cut) : 0.f;
        int above = 0;
        for (int i = 0; i < VOCAB; ++i) {
            const float v = l[i];
            if (v >= cut) {
                int b = (scale > 0.f) ? (int) ((v - cut) * scale) : (NB - 1);
                if (b < 0) b = 0;
                if (b >= NB) b = NB - 1;
                ++hist[b];
                ++above;
            }
        }
        int thr_bin = 0;
        if (above > keep) {
            int c = 0;
            int b = NB - 1;
            for (; b > 0; --b) {
                c += hist[b];
                if (c >= keep) break;
            }
            thr_bin = b;
        }
        auto gt = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        buf.clear();
        buf.reserve((size_t) std::min(above, keep) + 1024);
        for (int i = 0; i < VOCAB; ++i) {
            const float v = l[i];
            if (v >= cut) {
                int b = (scale > 0.f) ? (int) ((v - cut) * scale) : (NB - 1);
                if (b < 0) b = 0;
                if (b >= NB) b = NB - 1;
                if (b >= thr_bin) buf.push_back({v, i});
            }
        }
        if ((int) buf.size() > keep) {
            std::nth_element(buf.begin(), buf.begin() + keep, buf.end(), gt);
            buf.resize(keep);
        }
        std::sort(buf.begin(), buf.end(), gt);
        double sum = 0.0;
        for (auto& c : buf) { c.first = expf((c.first - mx) / temp); sum += c.first; }
        out.clear();
        double acc = 0.0;
        for (auto& c : buf) {
            out.push_back({(float) (c.first / sum), c.second});
            acc += c.first / sum;
            if (acc >= top_p) break;
        }
        double s2 = 0.0;
        for (auto& c : out) s2 += c.first;
        for (auto& c : out) c.first = (float) (c.first / s2);
    }
    int draw(const std::vector<std::pair<float, int>>& d, int skip = -1) {
        double tot = 0.0;
        for (auto& c : d) if (c.second != skip) tot += c.first;
        double u = std::uniform_real_distribution<double>(0.0, tot)(rng), a = 0.0;
        int last = -1;
        for (auto& c : d) {
            if (c.second == skip) continue;
            last = c.second;
            a += c.first;
            if (u < a) return c.second;
        }
        return last;
    }
    double uni() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
};
static float dist_prob(const std::vector<std::pair<float, int>>& d, int tok) {
    for (auto& c : d) if (c.second == tok) return c.first;
    return 0.f;
}

struct Engine {
    Model m;
    cudaStream_t st = nullptr;
    int max_ctx = 4096;
    // Dual-GPU worker configuration. Defaults are the original single-process engine.
    // The prefix worker executes [first_layer, last_layer) and returns its HC streams;
    // the suffix worker starts from those streams and owns all state of its layers
    // (including each attention layer's KV/indexer cache and each GDN layer's state).
    int first_layer = 0, last_layer = NL;
    bool external_streams = false;    // b.streams already holds the rows to process
    bool skip_head = false;           // prefix worker: stop after last_layer
    int pf_cap = 2048;                // prefill staging capacity (reduced for the 10 GB dGPU)
    Buf b;
    PfBuf pf;
    std::vector<LayerState> ls;
    float *mtp_kvk = nullptr, *mtp_kvv = nullptr, *mtp_idxk = nullptr;
    std::vector<int> gdn_layers;      // layer ids
    std::vector<int> attn_layers;
    cudaGraphExec_t g_plain = nullptr, g_verify2 = nullptr, g_verify3 = nullptr, g_verify4 = nullptr, g_mtp = nullptr, g_mtp_append = nullptr;
    bool verbose = true;
    bool dh_screen = false, dh4_screen = false, mtp_force_full_logits = false;
    bool enable_mtp_prompt = false, pf_fill_mtp = false, use_tc_prefill = false;
    bool adaptive_spec = false;
    float smp_temp = 0.f, smp_topp = 1.f;
    int smp_topk = 0;
    unsigned long long smp_seed = 11;
    std::vector<float> hlog, hdl;
    bool spec_calib = false;
    bool graphs_ready = false, plain_ready = false, graph_dh = false;
    int auto_dhist[4] = {0, 0, 0, 0};
    bool pf_i8_enable = false;
    const float* pf_i8_src = nullptr; int pf_i8_K = 0, pf_i8_T = 0;
    const float* pf_bf_src = nullptr; int pf_bf_K = 0, pf_bf_T = 0, pf_bf_ldx = 0;
    double cal_plain = 0.0, cal_ver[5] = {0, 0, 0, 0, 0}, cal_draft = 0.0, cal_append = 0.0;
    const float* qcache_src = nullptr; int qcache_K = 0;
    int snap_rows = 1, spec_depth = 1;
    uint8_t *dh_codes = nullptr, *dh_scales = nullptr;
    float *dh_logits = nullptr, *dh_cand_logits = nullptr;
    int *dh_cand_idx = nullptr;
    int mtp_pos_host = 0;

    void alloc_all() {
        const int R = RMAX;
        const size_t n22 = (size_t) R * HC * E;
        b.tok = dalloc<int>(R); b.pos = dalloc<int>(R); b.argmax = dalloc<int>(R);
        b.argmax_pv = dalloc<float>((size_t) (R + 1) * 64);
        b.argmax_pi = dalloc<int>((size_t) (R + 1) * 64);
        b.lse_ps = dalloc<float>(64); b.mtp_lp = dalloc<float>(1);
        b.streams = dalloc<float>(n22); b.streams_in = dalloc<float>(n22);
        b.xnorm = dalloc<float>((size_t) R * E); b.xnorm2 = dalloc<float>((size_t) R * E);
        b.rx = dalloc<float>((size_t) R * E); b.u = dalloc<float>((size_t) R * E); b.u2 = dalloc<float>((size_t) R * E);
        b.h_out = dalloc<float>((size_t) R * E);
        b.logits = dalloc<float>((size_t) R * VOCAB);
        b.gdn_qkv = dalloc<float>((size_t) R * GDN_CH); b.gdn_conv = dalloc<float>((size_t) R * GDN_CH);
        b.gdn_gate = dalloc<float>((size_t) R * GDN_OUT); b.gdn_decay = dalloc<float>((size_t) R * GDN_H);
        b.gdn_beta = dalloc<float>((size_t) R * GDN_BETA); b.gdn_o = dalloc<float>((size_t) R * GDN_OUT);
        b.att_buf = dalloc<float>((size_t) R * (ATT_QD + 2 * ATT_KVD));
        b.att_o = dalloc<float>((size_t) R * ATT_QD);
        b.idx_qin = dalloc<float>((size_t) R * E); b.idx_q = dalloc<float>((size_t) R * IDX_H * IDX_D);
        b.idx_kraw = dalloc<float>((size_t) R * IDX_D); b.idx_k = dalloc<float>((size_t) R * IDX_D);
        b.idx_w = dalloc<float>((size_t) R * IDX_H);
        b.rlogits = dalloc<float>((size_t) R * NEXP); b.latent = dalloc<float>((size_t) R * LD);
        b.acc = dalloc<float>((size_t) R * LD); b.rnorm = dalloc<float>((size_t) R * LD);
        b.routed = dalloc<float>((size_t) R * E); b.shared = dalloc<float>((size_t) R * E);
        b.moe_h = dalloc<float>((size_t) R * TOPK * FF_EXP);
        b.moe_part = dalloc<float>((size_t) R * TOPK * LD);
        b.moe_ids = dalloc<int>((size_t) R * TOPK);
        b.xq = dalloc<int8_t>((size_t) R * FF_DENSE);
        b.xs = dalloc<float>((size_t) R * (FF_DENSE / 32)); b.moe_wts = dalloc<float>((size_t) R * TOPK);
        b.ffn_h = dalloc<float>((size_t) R * FF_DENSE);
        b.mtp_tok = dalloc<int>(1); b.d_mtp_pos = dalloc<int>(1); b.mtp_argmax = dalloc<int>(1);
        b.mtp_hin = dalloc<float>(E); b.mtp_e = dalloc<float>(E); b.mtp_hn = dalloc<float>(E);
        b.mtp_cat = dalloc<float>(2 * E); b.mtp_x = dalloc<float>(E); b.mtp_rx = dalloc<float>(E); b.mtp_xn = dalloc<float>(E);
        b.mtp_attbuf = dalloc<float>(ATT_QD + 2 * ATT_KVD); b.mtp_atto = dalloc<float>(ATT_QD); b.mtp_y = dalloc<float>(E);
        b.mtp_idxqin = dalloc<float>(E); b.mtp_idxq = dalloc<float>(IDX_H * IDX_D);
        b.mtp_idxkraw = dalloc<float>(IDX_D); b.mtp_idxk = dalloc<float>(IDX_D); b.mtp_idxw = dalloc<float>(IDX_H);
        b.mtp_rlogits = dalloc<float>(NEXP); b.mtp_latent = dalloc<float>(LD); b.mtp_acc = dalloc<float>(LD);
        b.mtp_rnorm = dalloc<float>(LD); b.mtp_routed = dalloc<float>(E); b.mtp_shared = dalloc<float>(E);
        b.mtp_hall = dalloc<float>((size_t) TOPK * FF_EXP); b.mtp_ffn_h = dalloc<float>(FF_DENSE);
        b.mtp_logits = dalloc<float>(VOCAB);
        b.mtp_ids = dalloc<int>(TOPK); b.mtp_wts = dalloc<float>(TOPK);
        b.scores = dalloc<float>((size_t) RMAX * max_ctx);
        b.sel = dalloc<int>((size_t) RMAX * IDX_TOPK);
        M5_CK(cudaMallocHost(&b.h_tok, RMAX * sizeof(int)));
        M5_CK(cudaMallocHost(&b.h_pos, RMAX * sizeof(int)));
        M5_CK(cudaMallocHost(&b.pf_h_tok, 2048 * sizeof(int)));
        M5_CK(cudaMallocHost(&b.pf_h_pos, 2048 * sizeof(int)));
        M5_CK(cudaMallocHost(&b.ring_tok, 4096 * sizeof(int)));
        M5_CK(cudaMallocHost(&b.ring_pos, 4096 * sizeof(int)));
        ls.resize(NL);
        int gi = 0;
        for (int il = 0; il < NL; ++il) {
            if (!m.L[il].attn) {
                ls[il].S = dalloc<float>(GDN_S_ELEMS);
                ls[il].hist = dalloc<float>(GDN_HIST_ELEMS);
                gdn_layers.push_back(il);
                ++gi;
            } else {
                ls[il].kvk = dalloc<float>((size_t) max_ctx * ATT_KVD);
                ls[il].kvv = dalloc<float>((size_t) max_ctx * ATT_KVD);
                ls[il].idxk = dalloc<float>((size_t) max_ctx * IDX_D);
                attn_layers.push_back(il);
            }
        }
        if (m.has_mtp) {
            mtp_kvk = dalloc<float>((size_t) max_ctx * ATT_KVD);
            mtp_kvv = dalloc<float>((size_t) max_ctx * ATT_KVD);
            mtp_idxk = dalloc<float>((size_t) max_ctx * IDX_D);
        }
    }

    void alloc_pf() {
        const int PT = pf_cap;
        int scored = (16 << 20) / max_ctx;
        if (scored < 1) scored = 1;
        if (scored > PT) scored = PT;
        if (const char* ev = getenv("M5_PF_SCORED")) {
            int x = atoi(ev);
            if (x < 1) x = 1;
            if (x > PT) x = PT;
            scored = x;
        }
        pf.pf_tmax = scored;
        pf.tok = dalloc<int>(PT); pf.pos = dalloc<int>(PT);
        pf.streams = dalloc<float>((size_t) PT * HC * E); pf.streams_in = dalloc<float>((size_t) PT * HC * E);
        pf.xnorm = dalloc<float>((size_t) PT * E); pf.rx = dalloc<float>((size_t) PT * E);
        pf.u = dalloc<float>((size_t) PT * E); pf.u2 = dalloc<float>((size_t) PT * E); pf.h_out = dalloc<float>((size_t) PT * E);
        pf.gdn_qkv = dalloc<float>((size_t) PT * GDN_CH); pf.gdn_conv = dalloc<float>((size_t) PT * GDN_CH);
        pf.gdn_gate = dalloc<float>((size_t) PT * GDN_OUT); pf.gdn_decay = dalloc<float>((size_t) PT * GDN_H);
        pf.gdn_beta = dalloc<float>((size_t) PT * GDN_BETA); pf.gdn_o = dalloc<float>((size_t) PT * GDN_OUT);
        pf.att_buf = dalloc<float>((size_t) PT * (ATT_QD + 2 * ATT_KVD)); pf.att_o = dalloc<float>((size_t) PT * ATT_QD);
        pf.idx_qin = dalloc<float>((size_t) PT * E); pf.idx_q = dalloc<float>((size_t) PT * IDX_H * IDX_D);
        pf.idx_kraw = dalloc<float>((size_t) PT * IDX_D); pf.idx_k = dalloc<float>((size_t) PT * IDX_D);
        pf.idx_w = dalloc<float>((size_t) PT * IDX_H);
        pf.rlogits = dalloc<float>((size_t) PT * NEXP); pf.latent = dalloc<float>((size_t) PT * LD);
        pf.acc = dalloc<float>((size_t) PT * LD); pf.rnorm = dalloc<float>((size_t) PT * LD);
        pf.routed = dalloc<float>((size_t) PT * E); pf.shared = dalloc<float>((size_t) PT * E);
        pf.moe_h = dalloc<float>((size_t) PT * TOPK * FF_EXP);
        pf.y_flat = dalloc<float>((size_t) PT * TOPK * LD);
        pf.ffn_h = dalloc<float>((size_t) PT * FF_DENSE);
        pf.moe_ids = dalloc<int>((size_t) PT * TOPK); pf.moe_wts = dalloc<float>((size_t) PT * TOPK);
        pf.exp_counts = dalloc<int>(NEXP); pf.exp_start = dalloc<int>(NEXP + 1); pf.exp_cursor = dalloc<int>(NEXP);
        pf.flat_tok = dalloc<int>((size_t) PT * TOPK); pf.flat_slot = dalloc<int>((size_t) PT * TOPK);
        pf.slot_pos = dalloc<int>((size_t) PT * TOPK); pf.flat_w = dalloc<float>((size_t) PT * TOPK);
        pf.scores = dalloc<float>((size_t) scored * max_ctx);
        pf.sel = dalloc<int>((size_t) PT * IDX_TOPK);
        pf.xbf = dalloc<uint16_t>((size_t) PT * FF_DENSE);
        pf.xi8 = dalloc<int8_t>((size_t) PT * FF_DENSE);
        pf.xsi8 = dalloc<float>((size_t) PT * (FF_DENSE / 32));
        pf.latent_bf16 = dalloc<uint16_t>((size_t) PT * LD);
        pf.moe_h_bf16 = dalloc<uint16_t>((size_t) PT * TOPK * FF_EXP);
        pf.moe_jobs = dalloc<MoeJob>(2048);
        pf.moe_njobs = dalloc<int>(1);
        if (enable_mtp_prompt && m.has_mtp) {
            pf.mtp_prev_h = dalloc<float>(E);
            pf.mf_hprev = dalloc<float>((size_t) PT * E);
            pf.mf_emb = dalloc<float>((size_t) PT * E);
            pf.mf_hn = dalloc<float>((size_t) PT * E);
            pf.mf_cat = dalloc<float>((size_t) PT * 2 * E);
            pf.mf_x = dalloc<float>((size_t) PT * E);
            pf.mf_xn = dalloc<float>((size_t) PT * E);
            pf.mf_k = dalloc<float>((size_t) PT * ATT_KVD);
            pf.mf_v = dalloc<float>((size_t) PT * ATT_KVD);
            pf.mf_idxkraw = dalloc<float>((size_t) PT * IDX_D);
            pf.mf_idxk = dalloc<float>((size_t) PT * IDX_D);
        }
    }

    void alloc_snap() {
        if (!b.snap_S) {
            b.snap_S = dalloc<float>((size_t) gdn_layers.size() * snap_rows * GDN_S_ELEMS);
            b.snap_hist = dalloc<float>((size_t) gdn_layers.size() * snap_rows * GDN_HIST_ELEMS);
        }
    }

    void init(const char* path, int ctx, uint64_t mask = ALL_LAYERS) {
        max_ctx = ctx;
        M5_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        auto t0 = std::chrono::steady_clock::now();
        {
            cudaDeviceProp dp {};
            M5_CK(cudaGetDeviceProperties(&dp, 0));
            printf("engine device: %s cc=%d.%d pci=%04x:%02x:%02x layers=[%d,%d) pf_cap=%d\n",
                   dp.name, dp.major, dp.minor, dp.pciDomainID, dp.pciBusID, dp.pciDeviceID,
                   first_layer, last_layer, pf_cap);
            fflush(stdout);
        }
        load_model(path, m, mask, 1);
        alloc_all();
        {
            const int sm128 = 2 * (128 + 128) * 72 * 2, sm64 = 2 * (128 + 64) * 72 * 2;
            M5_CK(cudaFuncSetAttribute(k_gemm_bf16_fast<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm128));
            M5_CK(cudaFuncSetAttribute(k_gemm_bf16_fast<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm64));
            const int smq8 = 2 * (128 + 64) * 72 * 2;
            M5_CK(cudaFuncSetAttribute(k_gemm_q8_fast<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smq8));
            M5_CK(cudaFuncSetAttribute(k_gemm_q6_fast<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smq8));
            M5_CK(cudaFuncSetAttribute(k_moe_gemm_tc<0, MOE_TC_BN, 0, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) moe_tc_smem_bytes<0, MOE_TC_BN, 128>()));
            M5_CK(cudaFuncSetAttribute(k_moe_gemm_tc<1, MOE_TC_BN, 0, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) moe_tc_smem_bytes<1, MOE_TC_BN, 128>()));
            M5_CK(cudaFuncSetAttribute((const void*) k_moe_up_job<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) moe_up_job_smem_bytes<32>()));
            M5_CK(cudaFuncSetAttribute(k_moe_down_job<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) moe_down_job_smem_bytes<2>()));
        }
        if (dh_screen) build_dh_screen();
        reset_state();
        if (verbose) {
            size_t ffree = 0, ftotal = 0;
            cudaMemGetInfo(&ffree, &ftotal);
            double kb = 0;
            kb = (double) (attn_layers.size() + (m.has_mtp ? 1 : 0)) * max_ctx * (2 * ATT_KVD + IDX_D) * 4;
            printf("state: %.1f MB KV (ctx %d) + %.1f MB GDN, total %.2f GiB weights; load+alloc %.1f s\n",
                   kb / 1e6, max_ctx, gdn_layers.size() * (GDN_S_ELEMS + GDN_HIST_ELEMS) * 4.0 / 1e6,
                   m.arena_bytes / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            printf("device memory: free %.3f / total %.3f GiB\n", ffree / 1073741824.0, ftotal / 1073741824.0);
            if (FILE* f = fopen("/proc/self/status", "r")) {
                char line[256];
                while (fgets(line, sizeof line, f)) if (!strncmp(line, "VmHWM:", 6) || !strncmp(line, "VmRSS:", 6)) printf("host %s", line);
                fclose(f);
            }
            if (FILE* f = fopen("/proc/meminfo", "r")) {
                char line[256];
                while (fgets(line, sizeof line, f)) if (!strncmp(line, "MemFree:", 8) || !strncmp(line, "MemAvailable:", 13)) printf("%s", line);
                fclose(f);
            }
        }
    }

    void build_dh_screen() {
        if (m.head.fmt != F_BF16 && m.head.fmt != F_FP8) {
            if (verbose) printf("draft head screen: skipped (head fmt %s; full head used)\n", fmt_name(m.head.fmt));
            dh_screen = false;
            return;
        }
        dh4_screen = (m.head.fmt == F_BF16);
        const size_t side_bytes = dh4_screen ? (size_t) VOCAB * (E / 2 + (E / 16) * 2)
                                              : (size_t) VOCAB * (E / 4 + E / 16);
        dh_codes = dalloc<uint8_t>(dh4_screen ? (size_t) VOCAB * (E / 2) : (size_t) VOCAB * (E / 4));
        dh_scales = dalloc<uint8_t>(dh4_screen ? (size_t) VOCAB * (E / 16) * 2 : (size_t) VOCAB * (E / 16));
        dh_logits = dalloc<float>(VOCAB);
        dh_cand_logits = dalloc<float>(m5dh::DH_CAND);
        dh_cand_idx = dalloc<int>(m5dh::DH_CAND);
        auto t0 = std::chrono::steady_clock::now();
        if (dh4_screen)
            m5dh::k_dh_build4<<<(VOCAB + 7) / 8, 256, 0, st>>>((const uint16_t*) m.head.p[0], VOCAB, dh_codes, (uint16_t*) dh_scales);
        else if (m.head.fmt == F_FP8)
            m5dh::k_dh_build2_fp8<<<(VOCAB + 7) / 8, 256, 0, st>>>((const uint8_t*) m.head.p[0], (const uint16_t*) m.head.p[1], VOCAB, dh_codes, dh_scales);
        else
            m5dh::k_dh_build2<<<(VOCAB + 7) / 8, 256, 0, st>>>((const uint16_t*) m.head.p[0], VOCAB, dh_codes, dh_scales);
        M5_CK(cudaGetLastError());
        M5_CK(cudaStreamSynchronize(st));
        if (verbose) printf("draft head screen: %.1f MiB %s side table in %.1f ms\n", side_bytes / 1048576.0, dh4_screen ? "4-bit" : "2-bit",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0);
        dh_screen = true;
        graphs_ready = false; spec_calib = false;
    }

    void reset_state() {
        for (int il : gdn_layers) {
            M5_CK(cudaMemsetAsync(ls[il].S, 0, GDN_S_ELEMS * 4, st));
            M5_CK(cudaMemsetAsync(ls[il].hist, 0, GDN_HIST_ELEMS * 4, st));
        }
        mtp_pos_host = 0;
        M5_CK(cudaMemsetAsync(b.d_mtp_pos, 0, 4, st));
        M5_CK(cudaStreamSynchronize(st));
    }

    // ------------------------------------------------------------------ full token forward (R rows)
    template <int R>
    void gemv_w(const WQ& w, const float* x, int xstride, float* y, int ystride, int K, int rows, int epi) {
        if (w.fmt == F_FP8) k_gemv_fp8<R><<<(rows + 3) / 4, 128, 0, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1], x, xstride, y, ystride, K, rows, epi);
        else if (w.fmt == F_Q8_0) {
            if (qcache_src != x || qcache_K != K) {
                k_quant_q8_x<<<dim3((K / 32 + 7) / 8, R), 256, 0, st>>>(x, xstride, K, R, b.xq, b.xs);
                qcache_src = x; qcache_K = K;
            }
            k_gemv_q8_dp4a<R><<<(rows + 3) / 4, 128, 0, st>>>((const int8_t*) w.p[0], (const uint16_t*) w.p[1],
                                                             b.xq, K, b.xs, K / 32, y, ystride, K, rows, epi);
        }
        else if (w.fmt == F_Q6_0) {
            if (qcache_src != x || qcache_K != K) {
                k_quant_q8_x<<<dim3((K / 32 + 7) / 8, R), 256, 0, st>>>(x, xstride, K, R, b.xq, b.xs);
                qcache_src = x; qcache_K = K;
            }
            k_gemv_q6_dp4a<R><<<(rows + 3) / 4, 128, 0, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1],
                                                             b.xq, K, b.xs, K / 32, y, ystride, K, rows, 0, rows, epi);
        }
        else if (w.fmt == F_BF16) k_gemv_bf16<R><<<(rows + 3) / 4, 128, 0, st>>>((const uint16_t*) w.p[0], x, xstride, y, ystride, K, rows, epi);
        else { fprintf(stderr, "gemv_w: bad fmt %d\n", w.fmt); exit(1); }
    }

    template <int R>
    void forward_body() {
        qcache_src = nullptr;
        if (!external_streams) {
            if (m.tok_embd.fmt == F_FP8) k_embed_fp8<<<R, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.tok, R, b.streams);
            else if (m.tok_embd.fmt == F_Q8_0) k_embed_q8<<<R, 256, 0, st>>>((const int8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.tok, R, b.streams);
            else if (m.tok_embd.fmt == F_Q6_0) k_embed_q6<<<R, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.tok, R, b.streams);
            else k_embed<<<R, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], b.tok, R, b.streams);
        }
        int gidx = 0;
        if (last_layer > first_layer) {
            const Layer& l0 = m.L[first_layer];
            k_wr_read_rms_fast<<<R, 1024, 0, st>>>(b.streams, l0.hc_attn.read, l0.attn_norm, EPS, R, b.xnorm);
            if (l0.ffn == 2)
                k_wr_read_rms_fast<<<R, 1024, 0, st>>>(b.streams, l0.hc_moe.read, l0.pre_exp_norm, EPS, R, b.rx);
        }
        auto fused_b_next = [&](int il, const float* wlog, const float* tlog, const float* up) {
            if (il + 1 < last_layer) {
                const Layer& nl = m.L[il + 1];
                const int next_moe = (nl.ffn == 2) ? 1 : 0;
                k_wr_fused_b<<<R, 1024, 0, st>>>(b.streams, up, wlog, tlog, nl.hc_attn.read, nl.attn_norm,
                                                 next_moe, nl.hc_moe.read, nl.pre_exp_norm, EPS, R, b.xnorm, b.rx);
            } else if (last_layer < NL) {
                // Prefix boundary: persist the updated HC streams for the suffix worker.
                // Its first layer will perform the read/RMSNorm after the PCIe hand-off.
                k_wr_write_fast<<<R, 1024, 0, st>>>(b.streams, up, wlog, tlog, R);
                (void) il;
            } else {
                k_wr_fused_b<<<R, 1024, 0, st>>>(b.streams, up, wlog, tlog, m.out_hc.read, m.out_norm,
                                                 0, nullptr, nullptr, EPS, R, b.h_out, nullptr);
            }
        };
        for (int il = first_layer; il < last_layer; ++il) {
            qcache_src = nullptr;
            const Layer& l = m.L[il];
            float* snapS = (R > 1) ? (b.snap_S + (size_t) gidx * snap_rows * GDN_S_ELEMS) : nullptr;
            float* snapH = (R > 1) ? (b.snap_hist + (size_t) gidx * snap_rows * GDN_HIST_ELEMS) : nullptr;
            const int snap_count = R - 1;
            if (!l.attn) {
                gemv_w<R>(l.gdn.q, b.xnorm, E, b.gdn_qkv, GDN_CH, E, GDN_QD, EPI_NONE);
                gemv_w<R>(l.gdn.k, b.xnorm, E, b.gdn_qkv + GDN_QD, GDN_CH, E, GDN_KD, EPI_NONE);
                gemv_w<R>(l.gdn.v, b.xnorm, E, b.gdn_qkv + GDN_QD + GDN_KD, GDN_CH, E, GDN_VD, EPI_NONE);
                gemv_w<R>(l.gdn.decay, b.xnorm, E, b.gdn_decay, GDN_H, E, GDN_H, EPI_NONE);
                gemv_w<R>(l.gdn.beta, b.xnorm, E, b.gdn_beta, GDN_BETA, E, GDN_BETA, EPI_NONE);
                gemv_w<R>(l.gdn.gate, b.xnorm, E, b.gdn_gate, GDN_OUT, E, GDN_OUT, EPI_NONE);
                k_gdn_conv<<<(GDN_CH + 255) / 256, 256, 0, st>>>(b.gdn_qkv, l.gdn.q_conv, l.gdn.k_conv, l.gdn.v_conv, ls[il].hist, b.gdn_conv, R, snapH, snap_count);
                k_gdn_l2norm<<<(R * 96 + 3) / 4, 128, 0, st>>>(b.gdn_conv, R);
                k_gdn_delta_reg<4><<<GDN_H, 256, 0, st>>>(b.gdn_conv, b.gdn_gate, b.gdn_decay, b.gdn_beta, l.gdn.a, l.gdn.dt_bias,
                                                           l.gdn.o_norm, ls[il].S, b.gdn_o, R, snapS, snap_count);
                gemv_w<R>(l.gdn.out, b.gdn_o, GDN_OUT, b.u, E, GDN_OUT, E, EPI_NONE);
                if (l.ffn > 0)
                    k_wr_fused_a<<<R, 1024, 0, st>>>(b.streams, b.u, l.hc_attn.write, l.hc_attn.retain,
                                                     l.hc_ffn.read, l.ffn_norm, EPS, R, b.xnorm);
            } else {
                gemv_w<R>(l.att.q, b.xnorm, E, b.att_buf, ATT_QD + 2 * ATT_KVD, E, ATT_QD, EPI_NONE);
                gemv_w<R>(l.att.k, b.xnorm, E, b.att_buf + ATT_QD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
                gemv_w<R>(l.att.v, b.xnorm, E, b.att_buf + ATT_QD + ATT_KVD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
                k_layernorm_wb<<<R, 256, 0, st>>>(b.xnorm, l.att.idx_q_norm, l.att.idx_q_norm_b, IDX_EPS, E, R, b.idx_qin);
                gemv_w<R>(l.att.idx_wq, b.idx_qin, E, b.idx_q, IDX_H * IDX_D, E, IDX_H * IDX_D, EPI_NONE);
                gemv_w<R>(l.att.idx_wk, b.xnorm, E, b.idx_kraw, IDX_D, E, IDX_D, EPI_NONE);
                gemv_w<R>(l.att.idx_w, b.xnorm, E, b.idx_w, IDX_H, E, IDX_H, EPI_NONE);
                k_layernorm_wb<<<R, 256, 0, st>>>(b.idx_kraw, l.att.idx_k_norm, l.att.idx_k_norm_b, IDX_EPS, IDX_D, R, b.idx_k);
                for (int r = 0; r < R; ++r) {
                    k_kv_store<<<1, 256, 0, st>>>(b.att_buf + (size_t) r * (ATT_QD + 2 * ATT_KVD), b.idx_k + (size_t) r * IDX_D,
                                                  b.pos + r, ls[il].kvk, ls[il].kvv, ls[il].idxk);
                    const int* selp = nullptr;
                    if (max_ctx > IDX_TOPK) {
                        k_idx_scores_tok<<<16, 256, 0, st>>>(b.idx_q + (size_t) r * IDX_H * IDX_D, b.idx_w + (size_t) r * IDX_H, ls[il].idxk,
                                                             b.pos + r, max_ctx, b.scores + (size_t) r * max_ctx);
                        k_idx_select<<<1, 256, 0, st>>>(b.scores + (size_t) r * max_ctx, max_ctx, b.pos + r, 1, b.sel + (size_t) r * IDX_TOPK);
                        selp = b.sel + (size_t) r * IDX_TOPK;
                    }
                    k_attn_dense<16><<<ATT_H, 512, 0, st>>>(b.att_buf + (size_t) r * (ATT_QD + 2 * ATT_KVD), ls[il].kvk, ls[il].kvv,
                                                       b.pos + r, selp, b.att_o + (size_t) r * ATT_QD);
                }
                gemv_w<R>(l.att.out, b.att_o, ATT_QD, b.u, E, ATT_QD, E, EPI_NONE);
                if (l.ffn > 0)
                    k_wr_fused_a<<<R, 1024, 0, st>>>(b.streams, b.u, l.hc_attn.write, l.hc_attn.retain,
                                                     l.hc_ffn.read, l.ffn_norm, EPS, R, b.xnorm);
            }
            if (l.ffn > 0) {
                if (l.ffn == 1) {
                    gemv_w<R>(l.ffn_up, b.xnorm, E, b.ffn_h, FF_DENSE, E, FF_DENSE, EPI_SQRELU);
                    gemv_w<R>(l.ffn_down, b.ffn_h, FF_DENSE, b.u2, E, FF_DENSE, E, EPI_NONE);
                    fused_b_next(il, l.hc_ffn.write, l.hc_ffn.retain, b.u2);
                } else {
                    // shared expert branch uses b.xnorm (ffn norm); do it before other gemvs overwrite the quant cache
                    gemv_w<R>(l.moe.up_shexp, b.xnorm, E, b.ffn_h, FF_EXP, E, FF_EXP, EPI_SQRELU);
                    gemv_w<R>(l.moe.gate_inp, b.rx, E, b.rlogits, NEXP, E, NEXP, EPI_NONE);
                    k_router_topk2r<<<R, 256, 0, st>>>(b.rlogits, l.moe.exp_b, R, b.moe_ids, b.moe_wts);
                    gemv_w<R>(l.moe.latent_down, b.rx, E, b.latent, LD, E, LD, EPI_NONE);
                    k_moe_up4<<<dim3((FF_EXP + 15) / 16, R), 128, 0, st>>>((const uint8_t*) l.moe.up_exps.p[0], (const uint8_t*) l.moe.up_exps.p[1],
                                                                          b.latent, b.moe_ids, R, b.moe_h);
                    k_moe_down4<<<dim3((LD + 31) / 32, R * TOPK), 256, 0, st>>>((const uint8_t*) l.moe.down_exps.p[0], (const uint8_t*) l.moe.down_exps.p[1],
                                                                           b.moe_h, b.moe_ids, b.moe_wts, R, b.moe_part);
                    k_moe_reduce_rmsnorm<<<R, 256, 0, st>>>(b.moe_part, R, l.moe.routed_norm, EPS, b.rnorm);
                    gemv_w<R>(l.moe.latent_up, b.rnorm, LD, b.u2, E, LD, E, EPI_NONE);
                    gemv_w<R>(l.moe.down_shexp, b.ffn_h, FF_EXP, b.u2, E, FF_EXP, E, EPI_ADD);
                    fused_b_next(il, l.hc_ffn.write, l.hc_ffn.retain, b.u2);
                }
            } else {
                fused_b_next(il, l.hc_attn.write, l.hc_attn.retain, b.u);
            }
            if (!l.attn) ++gidx;
        }
        if (!skip_head) {
            gemv_w<R>(m.head, b.h_out, E, b.logits, VOCAB, E, VOCAB, EPI_NONE);
            for (int r = 0; r < R; ++r) {
                k_argmax_part<<<64, 256, 0, st>>>(b.logits + (size_t) r * VOCAB, VOCAB, b.argmax_pv + r * 64, b.argmax_pi + r * 64);
                k_argmax_final<<<1, 256, 0, st>>>(b.argmax_pv + r * 64, b.argmax_pi + r * 64, 64, b.argmax + r);
            }
        }
    }

    void run_forward(int R) {
        switch (R) {
            case 1: forward_body<1>(); break;
            case 2: forward_body<2>(); break;
            case 3: forward_body<3>(); break;
            case 4: forward_body<4>(); break;
            default: fprintf(stderr, "bad R %d\n", R); exit(1);
        }
        M5_CK(cudaGetLastError());
    }

    void capture_plain() {
        M5_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        forward_body<1>();
        cudaGraph_t g = nullptr;
        M5_CK(cudaStreamEndCapture(st, &g));
        if (g_plain) { cudaGraphExecDestroy(g_plain); g_plain = nullptr; }
        M5_CK(cudaGraphInstantiate(&g_plain, g, 0));
        M5_CK(cudaGraphDestroy(g));
        M5_CK(cudaStreamSynchronize(st));
    }

    // one token through the plain graph (position device-side)
    void step_plain(int tok, int pos) {
        b.h_tok[0] = tok; b.h_pos[0] = pos;
        M5_CK(cudaMemcpyAsync(b.tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaMemcpyAsync(b.pos, b.h_pos, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaGraphLaunch(g_plain, st));
    }
    void step_plain_ring(int slot) {
        M5_CK(cudaMemcpyAsync(b.tok, b.ring_tok + slot, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaMemcpyAsync(b.pos, b.ring_pos + slot, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaGraphLaunch(g_plain, st));
    }

    void logits_to_host(float* dst, int row = 0) {
        M5_CK(cudaMemcpy(dst, b.logits + (size_t) row * VOCAB, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
    }
    int argmax_to_host(int row = 0) {
        int v = -1;
        M5_CK(cudaMemcpy(&v, b.argmax + row, 4, cudaMemcpyDeviceToHost));
        return v;
    }

    void prefill_body(int T, int base_pos) {
        qcache_src = nullptr;
        pf_i8_src = nullptr;
        pf_bf_src = nullptr;
        auto gemm = [&](const WQ& w, const float* x, int ldx, float* y, int ldy, int K, int rows, int epi) {
            dim3 grid((rows + 31) / 32, (T + 255) / 256);
            if (w.fmt == F_BF16 && use_tc_prefill && ldx == K && (K % 64) == 0) {
                if (pf_bf_src != x || pf_bf_K != K || pf_bf_T != T || pf_bf_ldx != ldx) {
                    const int n4 = T * (K / 4);
                    k_f32_to_bf16_rows<<<(n4 + 255) / 256, 256, 0, st>>>(x, ldx, K, T, pf.xbf);
                    pf_bf_src = x; pf_bf_K = K; pf_bf_T = T; pf_bf_ldx = ldx;
                }
                const int sm = 2 * (128 + 128) * 72 * 2;
                dim3 g((T + 127) / 128, (rows + 127) / 128);
                k_gemm_bf16_fast<128><<<g, 256, sm, st>>>(w.p[0], pf.xbf, K, y, ldy, K, rows, T, epi);
                return;
            }
            if (w.fmt == F_Q6_0 && ldx == K && (K % 64) == 0) {
                if (pf_bf_src != x || pf_bf_K != K || pf_bf_T != T || pf_bf_ldx != ldx) {
                    const int n4 = T * (K / 4);
                    k_f32_to_bf16_rows<<<(n4 + 255) / 256, 256, 0, st>>>(x, ldx, K, T, pf.xbf);
                    pf_bf_src = x; pf_bf_K = K; pf_bf_T = T; pf_bf_ldx = ldx;
                }
                const int smq6 = 2 * (128 + 64) * 72 * 2;
                dim3 g((T + 63) / 64, (rows + 127) / 128);
                k_gemm_q6_fast<64><<<g, 256, smq6, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1], pf.xbf, K, y, ldy, K, rows, T, epi);
                return;
            }
            if (w.fmt == F_Q8_0 && ldx == K && (K % 128) == 0 && pf_i8_enable) {
                if (pf_i8_src != x || pf_i8_K != K || pf_i8_T != T) {
                    k_quant_i8_f32<<<dim3((K / 32 + 7) / 8, T), 256, 0, st>>>(x, ldx, K, T, pf.xi8, pf.xsi8);
                    pf_i8_src = x; pf_i8_K = K; pf_i8_T = T;
                }
                if (gemm_i8_q8_dispatch(w, pf.xi8, pf.xsi8, y, ldy, K, T, epi, st)) return;
            }
            if (w.fmt == F_Q8_0 && ldx == K && (K % 64) == 0) {
                if (pf_bf_src != x || pf_bf_K != K || pf_bf_T != T || pf_bf_ldx != ldx) {
                    const int n4 = T * (K / 4);
                    k_f32_to_bf16_rows<<<(n4 + 255) / 256, 256, 0, st>>>(x, ldx, K, T, pf.xbf);
                    pf_bf_src = x; pf_bf_K = K; pf_bf_T = T; pf_bf_ldx = ldx;
                }
                const int smq8 = 2 * (128 + 64) * 72 * 2;
                dim3 g((T + 63) / 64, (rows + 127) / 128);
                k_gemm_q8_fast<64><<<g, 256, smq8, st>>>((const int8_t*) w.p[0], (const uint16_t*) w.p[1], pf.xbf, K, y, ldy, K, rows, T, epi);
            } else if (w.fmt == F_Q8_0) {
                k_gemm_q8<<<grid, 256, 0, st>>>((const int8_t*) w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, T, epi);
            } else if (w.fmt == F_FP8) {
                if (use_tc_prefill) k_gemm_bf16_tc<<<grid, 256, 0, st>>>(w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, T, epi);
                else k_gemm_fp8<<<grid, 256, 0, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, T, epi);
            } else if (use_tc_prefill) {
                dim3 g2((rows + 127) / 128, (T + 127) / 128);
                k_gemm_bf16_tc128<<<g2, 512, 0, st>>>(w.p[0], x, ldx, y, ldy, K, rows, T, epi);
            } else k_gemm_bf16<<<grid, 256, 0, st>>>(w.p[0], x, ldx, y, ldy, K, rows, T, epi);
        };
        if (!external_streams) {
            if (m.tok_embd.fmt == F_FP8) k_embed_fp8<<<T, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, T, pf.streams);
            else if (m.tok_embd.fmt == F_Q8_0) k_embed_q8<<<T, 256, 0, st>>>((const int8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, T, pf.streams);
            else if (m.tok_embd.fmt == F_Q6_0) k_embed_q6<<<T, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, T, pf.streams);
            else k_embed<<<T, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], pf.tok, T, pf.streams);
        }
        for (int il = first_layer; il < last_layer; ++il) {
            const Layer& l = m.L[il];
            if (l.ffn == 2) {
                const int n = T * HC * E;
                k_copy_streams<<<(n + 255) / 256, 256, 0, st>>>(pf.streams, pf.streams_in, n);
            }
            k_wr_read_rms<<<T, 256, 0, st>>>(pf.streams, l.hc_attn.read, l.attn_norm, EPS, T, pf.xnorm);
            if (!l.attn) {
                gemm(l.gdn.q, pf.xnorm, E, pf.gdn_qkv, GDN_CH, E, GDN_QD, EPI_NONE);
                gemm(l.gdn.k, pf.xnorm, E, pf.gdn_qkv + GDN_QD, GDN_CH, E, GDN_KD, EPI_NONE);
                gemm(l.gdn.v, pf.xnorm, E, pf.gdn_qkv + GDN_QD + GDN_KD, GDN_CH, E, GDN_VD, EPI_NONE);
                gemm(l.gdn.decay, pf.xnorm, E, pf.gdn_decay, GDN_H, E, GDN_H, EPI_NONE);
                gemm(l.gdn.beta, pf.xnorm, E, pf.gdn_beta, GDN_BETA, E, GDN_BETA, EPI_NONE);
                gemm(l.gdn.gate, pf.xnorm, E, pf.gdn_gate, GDN_OUT, E, GDN_OUT, EPI_NONE);
                k_gdn_conv<<<(GDN_CH + 255) / 256, 256, 0, st>>>(pf.gdn_qkv, l.gdn.q_conv, l.gdn.k_conv, l.gdn.v_conv, ls[il].hist, pf.gdn_conv, T, nullptr, 0);
                k_gdn_l2norm<<<(T * 96 + 3) / 4, 128, 0, st>>>(pf.gdn_conv, T);
                if (T >= 16)
                    k_gdn_delta_reg<8><<<GDN_H, 512, 0, st>>>(pf.gdn_conv, pf.gdn_gate, pf.gdn_decay, pf.gdn_beta, l.gdn.a, l.gdn.dt_bias,
                                                               l.gdn.o_norm, ls[il].S, pf.gdn_o, T, nullptr, 0);
                else
                    k_gdn_delta<<<GDN_H, 256, 0, st>>>(pf.gdn_conv, pf.gdn_gate, pf.gdn_decay, pf.gdn_beta, l.gdn.a, l.gdn.dt_bias,
                                                       l.gdn.o_norm, ls[il].S, pf.gdn_o, T, nullptr, 0);
                gemm(l.gdn.out, pf.gdn_o, GDN_OUT, pf.u, E, GDN_OUT, E, EPI_NONE);
                k_wr_write<<<T, 256, 0, st>>>(pf.streams, pf.u, l.hc_attn.write, l.hc_attn.retain, T);
            } else {
                const int astride = ATT_QD + 2 * ATT_KVD;
                gemm(l.att.q, pf.xnorm, E, pf.att_buf, astride, E, ATT_QD, EPI_NONE);
                gemm(l.att.k, pf.xnorm, E, pf.att_buf + ATT_QD, astride, E, ATT_KVD, EPI_NONE);
                gemm(l.att.v, pf.xnorm, E, pf.att_buf + ATT_QD + ATT_KVD, astride, E, ATT_KVD, EPI_NONE);
                k_layernorm_wb<<<T, 256, 0, st>>>(pf.xnorm, l.att.idx_q_norm, l.att.idx_q_norm_b, IDX_EPS, E, T, pf.idx_qin);
                gemm(l.att.idx_wq, pf.idx_qin, E, pf.idx_q, IDX_H * IDX_D, E, IDX_H * IDX_D, EPI_NONE);
                gemm(l.att.idx_wk, pf.xnorm, E, pf.idx_kraw, IDX_D, E, IDX_D, EPI_NONE);
                gemm(l.att.idx_w, pf.xnorm, E, pf.idx_w, IDX_H, E, IDX_H, EPI_NONE);
                k_layernorm_wb<<<T, 256, 0, st>>>(pf.idx_kraw, l.att.idx_k_norm, l.att.idx_k_norm_b, IDX_EPS, IDX_D, T, pf.idx_k);
                k_kv_store_pf<<<T, 256, 0, st>>>(pf.att_buf, pf.idx_k, pf.pos, T, ls[il].kvk, ls[il].kvv, ls[il].idxk);
                if (base_pos + T > IDX_TOPK) {
                    k_idx_scores<<<T, 256, 0, st>>>(pf.idx_q, pf.idx_w, ls[il].idxk, pf.pos, T, max_ctx, pf.scores);
                    k_idx_select<<<T, 256, 0, st>>>(pf.scores, max_ctx, pf.pos, T, pf.sel);
                }
                k_attn_pf<<<T, 256, 0, st>>>(pf.att_buf, ls[il].kvk, ls[il].kvv, pf.pos, pf.sel, T, pf.att_o);
                gemm(l.att.out, pf.att_o, ATT_QD, pf.u, E, ATT_QD, E, EPI_NONE);
                k_wr_write<<<T, 256, 0, st>>>(pf.streams, pf.u, l.hc_attn.write, l.hc_attn.retain, T);
            }
            if (l.ffn > 0) {
                k_wr_read_rms<<<T, 256, 0, st>>>(pf.streams, l.hc_ffn.read, l.ffn_norm, EPS, T, pf.xnorm);
                if (l.ffn == 1) {
                    gemm(l.ffn_up, pf.xnorm, E, pf.ffn_h, FF_DENSE, E, FF_DENSE, EPI_SQRELU);
                    gemm(l.ffn_down, pf.ffn_h, FF_DENSE, pf.u2, E, FF_DENSE, E, EPI_NONE);
                    k_wr_write<<<T, 256, 0, st>>>(pf.streams, pf.u2, l.hc_ffn.write, l.hc_ffn.retain, T);
                } else {
                    k_wr_read_rms<<<T, 256, 0, st>>>(pf.streams_in, l.hc_moe.read, l.pre_exp_norm, EPS, T, pf.rx);
                    gemm(l.moe.gate_inp, pf.rx, E, pf.rlogits, NEXP, E, NEXP, EPI_NONE);
                    k_router_topk<<<T, 256, 0, st>>>(pf.rlogits, l.moe.exp_b, T, pf.moe_ids, pf.moe_wts);
                    gemm(l.moe.latent_down, pf.rx, E, pf.latent, LD, E, LD, EPI_NONE);
                    const int ne = T * TOPK;
                    M5_CK(cudaMemsetAsync(pf.exp_counts, 0, NEXP * 4, st));
                    k_moe_hist<<<(ne + 255) / 256, 256, 0, st>>>(pf.moe_ids, T, pf.exp_counts);
                    k_moe_prefix<<<1, 512, 0, st>>>(pf.exp_counts, pf.exp_start, pf.exp_cursor);
                    k_moe_scatter<<<(ne + 255) / 256, 256, 0, st>>>(pf.moe_ids, pf.moe_wts, T, pf.exp_cursor, pf.flat_tok, pf.flat_slot, pf.flat_w, pf.slot_pos);
                    if (use_tc_prefill) {
                        const int n4 = T * (LD / 4);
                        k_f32_to_bf16_rows<<<(n4 + 255) / 256, 256, 0, st>>>(pf.latent, LD, LD, T, pf.latent_bf16);
                        k_moe_jobs<<<1, 1, 0, st>>>(pf.exp_counts, pf.moe_jobs, pf.moe_njobs);
                        k_moe_gemm_tc<0, MOE_TC_BN, 0, 128><<<dim3((FF_EXP + 127) / 128, 2048), 256, moe_tc_smem_bytes<0, MOE_TC_BN, 128>(), st>>>(
                            (const uint8_t*) l.moe.up_exps.p[0], (const uint8_t*) l.moe.up_exps.p[1],
                            pf.moe_jobs, pf.moe_njobs, pf.exp_start, pf.flat_tok, pf.flat_slot, pf.flat_w,
                            pf.latent_bf16, LD, pf.moe_h_bf16, pf.y_flat);
                        k_moe_down_job<2><<<dim3(3, 2048), 256, moe_down_job_smem_bytes<2>(), st>>>(
                            (const uint8_t*) l.moe.down_exps.p[0], (const uint8_t*) l.moe.down_exps.p[1],
                            pf.moe_jobs, pf.moe_njobs, pf.exp_start, pf.flat_tok, pf.flat_slot, pf.flat_w,
                            pf.moe_h_bf16, FF_EXP, pf.y_flat);
                    } else {
                        k_moe_gemm_pf2<0><<<dim3((FF_EXP + 31) / 32, NEXP), 256, 0, st>>>((const uint8_t*) l.moe.up_exps.p[0], (const uint8_t*) l.moe.up_exps.p[1],
                            pf.exp_counts, pf.exp_start, pf.flat_tok, pf.flat_slot, pf.flat_w, pf.latent, pf.moe_h, T);
                        k_moe_gemm_pf2<1><<<dim3((LD + 31) / 32, NEXP), 256, 0, st>>>((const uint8_t*) l.moe.down_exps.p[0], (const uint8_t*) l.moe.down_exps.p[1],
                            pf.exp_counts, pf.exp_start, pf.flat_tok, pf.flat_slot, pf.flat_w, pf.moe_h, pf.y_flat, T);
                    }
                    k_moe_reduce_pf<<<T, 256, 0, st>>>(pf.y_flat, pf.slot_pos, T, pf.acc);
                    k_rmsnorm<<<T, 256, 0, st>>>(pf.acc, l.moe.routed_norm, EPS, LD, T, pf.rnorm);
                    gemm(l.moe.latent_up, pf.rnorm, LD, pf.u2, E, LD, E, EPI_NONE);
                    gemm(l.moe.up_shexp, pf.xnorm, E, pf.ffn_h, FF_EXP, E, FF_EXP, EPI_SQRELU);
                    gemm(l.moe.down_shexp, pf.ffn_h, FF_EXP, pf.u2, E, FF_EXP, E, EPI_ADD);
                    k_wr_write<<<T, 256, 0, st>>>(pf.streams, pf.u2, l.hc_ffn.write, l.hc_ffn.retain, T);
                }
            }
        }
        // A prefix worker returns its final HC streams instead of producing logits.
        if (last_layer < NL) return;
        k_wr_read_rms<<<T, 256, 0, st>>>(pf.streams, m.out_hc.read, m.out_norm, EPS, T, pf.h_out);
        if (pf_fill_mtp && m.has_mtp && pf.mf_emb) {
            const int start = (base_pos == 0) ? 1 : base_pos;
            const int n = base_pos + T - start;
            if (n > 0) {
                const Mtp& M = m.mtp;
                auto gemmN = [&](const WQ& w, const float* x, int ldx, float* y, int ldy, int K, int rows, int epi) {
                    dim3 grid((rows + 31) / 32, (n + 255) / 256);
                    if (w.fmt == F_Q8_0) {
                        k_gemm_q8<<<grid, 256, 0, st>>>((const int8_t*) w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, n, epi);
                    } else if (w.fmt == F_Q6_0 && ldx == K && (K % 64) == 0) {
                        const int n4 = n * (K / 4);
                        k_f32_to_bf16_rows<<<(n4 + 255) / 256, 256, 0, st>>>(x, ldx, K, n, pf.xbf);
                        const int smq6 = 2 * (128 + 64) * 72 * 2;
                        dim3 gq6((n + 63) / 64, (rows + 127) / 128);
                        k_gemm_q6_fast<64><<<gq6, 256, smq6, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1], pf.xbf, K, y, ldy, K, rows, n, epi);
                    } else if (w.fmt == F_FP8) {
                        if (use_tc_prefill) k_gemm_bf16_tc<<<grid, 256, 0, st>>>(w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, n, epi);
                        else k_gemm_fp8<<<grid, 256, 0, st>>>((const uint8_t*) w.p[0], (const uint16_t*) w.p[1], x, ldx, y, ldy, K, rows, n, epi);
                    } else if (use_tc_prefill) {
                        dim3 g2((rows + 127) / 128, (n + 127) / 128);
                        k_gemm_bf16_tc128<<<g2, 512, 0, st>>>(w.p[0], x, ldx, y, ldy, K, rows, n, epi);
                    } else k_gemm_bf16<<<grid, 256, 0, st>>>(w.p[0], x, ldx, y, ldy, K, rows, n, epi);
                };
                if (m.tok_embd.fmt == F_FP8) k_embed_rows_fp8<<<n, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, base_pos, start, n, pf.mf_emb);
                else if (m.tok_embd.fmt == F_Q8_0) k_embed_rows_q8<<<n, 256, 0, st>>>((const int8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, base_pos, start, n, pf.mf_emb);
                else if (m.tok_embd.fmt == F_Q6_0) k_embed_rows_q6<<<n, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], pf.tok, base_pos, start, n, pf.mf_emb);
                else k_embed_rows<<<n, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], pf.tok, base_pos, start, n, pf.mf_emb);
                k_rmsnorm<<<n, 256, 0, st>>>(pf.mf_emb, M.enorm, EPS, E, n, pf.mf_emb);
                k_gather_h_rows<<<n, 256, 0, st>>>(pf.h_out, pf.mtp_prev_h, base_pos, start, n, pf.mf_hprev);
                k_rmsnorm<<<n, 256, 0, st>>>(pf.mf_hprev, M.hnorm, EPS, E, n, pf.mf_hn);
                k_concat2_rows<<<n, 256, 0, st>>>(pf.mf_emb, pf.mf_hn, n, pf.mf_cat);
                gemmN(M.eh_proj, pf.mf_cat, 2 * E, pf.mf_x, E, 2 * E, E, EPI_NONE);
                k_rmsnorm<<<n, 256, 0, st>>>(pf.mf_x, M.attn_norm, EPS, E, n, pf.mf_xn);
                gemmN(M.att.k, pf.mf_xn, E, pf.mf_k, ATT_KVD, E, ATT_KVD, EPI_NONE);
                gemmN(M.att.v, pf.mf_xn, E, pf.mf_v, ATT_KVD, E, ATT_KVD, EPI_NONE);
                gemmN(M.att.idx_wk, pf.mf_xn, E, pf.mf_idxkraw, IDX_D, E, IDX_D, EPI_NONE);
                k_layernorm_wb<<<n, 256, 0, st>>>(pf.mf_idxkraw, M.att.idx_k_norm, M.att.idx_k_norm_b, IDX_EPS, IDX_D, n, pf.mf_idxk);
                k_mtp_store_pf<<<n, 256, 0, st>>>(pf.mf_k, pf.mf_v, pf.mf_idxk, start, n, mtp_kvk, mtp_kvv, mtp_idxk);
            }
            const int newpos = base_pos + T - 1;
            b.h_tok[0] = newpos;
            M5_CK(cudaMemcpyAsync(b.d_mtp_pos, b.h_tok, 4, cudaMemcpyHostToDevice, st));
            M5_CK(cudaMemcpyAsync(pf.mtp_prev_h, pf.h_out + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st));
        }
        // final hidden row -> b.h_out[0]; last-row logits via single-row gemv
        M5_CK(cudaMemcpyAsync(b.h_out, pf.h_out + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st));
        gemv_w<1>(m.head, b.h_out, E, b.logits, VOCAB, E, VOCAB, EPI_NONE);
        k_argmax_part<<<64, 256, 0, st>>>(b.logits, VOCAB, b.argmax_pv, b.argmax_pi);
        k_argmax_final<<<1, 256, 0, st>>>(b.argmax_pv, b.argmax_pi, 64, b.argmax);
    }

    // prefill T tokens at positions [base_pos, base_pos+T); state updated; b.h_out[0]/logits/argmax hold last row
    void prefill_chunk(const int* toks, int T, int base_pos) {
        if (T <= 0) return;
        if (!pf.streams) alloc_pf();
        if (T > 2048 || T > pf.pf_tmax) { fprintf(stderr, "prefill chunk %d > limit %d\n", T, std::min(2048, pf.pf_tmax)); exit(1); }
        for (int i = 0; i < T; ++i) { b.pf_h_tok[i] = toks[i]; b.pf_h_pos[i] = base_pos + i; }
        M5_CK(cudaMemcpyAsync(pf.tok, b.pf_h_tok, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaMemcpyAsync(pf.pos, b.pf_h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        prefill_body(T, base_pos);
        M5_CK(cudaGetLastError());
        // keep the shared pf buffers and pinned input staging safe across chunks
        M5_CK(cudaStreamSynchronize(st));
    }

    // Suffix-worker prefill: the prefix worker already produced the HC streams for
    // positions [base_pos, base_pos+T). No embedding lookup is done here.
    void prefill_external_streams(const float* host_streams, int T, int base_pos) {
        if (T <= 0) return;
        if (!pf.streams) alloc_pf();
        if (T > 2048 || T > pf.pf_tmax) {
            fprintf(stderr, "external prefill chunk %d > limit %d\n", T, std::min(2048, pf.pf_tmax));
            exit(1);
        }
        for (int i = 0; i < T; ++i) b.pf_h_pos[i] = base_pos + i;
        M5_CK(cudaMemcpyAsync(pf.pos, b.pf_h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaMemcpyAsync(pf.streams, host_streams, (size_t) T * HC * E * 4,
                              cudaMemcpyHostToDevice, st));
        prefill_body(T, base_pos);
        M5_CK(cudaGetLastError());
        M5_CK(cudaStreamSynchronize(st));
    }

    void prefill_tokens(const std::vector<int>& toks, int base_pos = 0) {
        if (!pf.streams) alloc_pf();
        const int chunk = std::min(2048, pf.pf_tmax);
        for (size_t i = 0; i < toks.size();) {
            const int n = (int) std::min<size_t>(chunk, toks.size() - i);
            prefill_chunk(toks.data() + i, n, base_pos + (int) i);
            i += (size_t) n;
        }
        M5_CK(cudaStreamSynchronize(st));
    }

    void snapshot_restore_gdn(int row) {
        int gi = 0;
        for (int il : gdn_layers) {
            const float* sS = b.snap_S + ((size_t) gi * snap_rows + row) * GDN_S_ELEMS;
            const float* sH = b.snap_hist + ((size_t) gi * snap_rows + row) * GDN_HIST_ELEMS;
            M5_CK(cudaMemcpyAsync(ls[il].S, sS, GDN_S_ELEMS * 4, cudaMemcpyDeviceToDevice, st));
            M5_CK(cudaMemcpyAsync(ls[il].hist, sH, GDN_HIST_ELEMS * 4, cudaMemcpyDeviceToDevice, st));
            ++gi;
        }
        M5_CK(cudaStreamSynchronize(st));
    }

    template <int R>
    void capture_verify_t(cudaGraphExec_t* dst) {
        M5_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        forward_body<R>();
        cudaGraph_t g = nullptr;
        M5_CK(cudaStreamEndCapture(st, &g));
        if (*dst) { cudaGraphExecDestroy(*dst); *dst = nullptr; }
        M5_CK(cudaGraphInstantiate(dst, g, 0));
        M5_CK(cudaGraphDestroy(g));
        M5_CK(cudaStreamSynchronize(st));
    }
    void capture_verify(int depth) {
        alloc_snap();
        if (depth == 1) capture_verify_t<2>(&g_verify2);
        else if (depth == 2) capture_verify_t<3>(&g_verify3);
        else capture_verify_t<4>(&g_verify4);
    }
    void capture_mtp_graphs() {
        if (!m.has_mtp) return;
        for (int append = 0; append < 2; ++append) {
            M5_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            launch_mtp(append == 1);
            cudaGraph_t g = nullptr;
            M5_CK(cudaStreamEndCapture(st, &g));
            cudaGraphExec_t* dst = append ? &g_mtp_append : &g_mtp;
            if (*dst) { cudaGraphExecDestroy(*dst); *dst = nullptr; }
        M5_CK(cudaGraphInstantiate(dst, g, 0));
            M5_CK(cudaGraphDestroy(g));
            M5_CK(cudaStreamSynchronize(st));
        }
    }
    void calibrate_spec_costs() {
        auto evtime = [&](auto&& fn, int it) -> double {
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            fn(); cudaStreamSynchronize(st);
            cudaEventRecord(a, st);
            for (int i = 0; i < it; ++i) fn();
            cudaEventRecord(b, st); cudaEventSynchronize(b);
            float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return (double) ms / it;
        };
        auto set_toks = [&](int R) {
            for (int r = 0; r < R; ++r) { b.h_tok[r] = r; b.h_pos[r] = r; }
            cudaMemcpy(b.tok, b.h_tok, (size_t) R * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(b.pos, b.h_pos, (size_t) R * 4, cudaMemcpyHostToDevice);
        };
        reset_state(); set_toks(1);
        cal_plain = evtime([&] { cudaGraphLaunch(g_plain, st); }, 2);
        for (int R = 2; R <= 4; ++R) {
            cudaGraphExec_t gr = R == 2 ? g_verify2 : (R == 3 ? g_verify3 : g_verify4);
            if (!gr) continue;
            reset_state(); set_toks(R);
            cal_ver[R] = evtime([&] { cudaGraphLaunch(gr, st); }, 1);
        }
        reset_state();
        b.h_tok[0] = 0; cudaMemcpy(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice);
        cal_draft = evtime([&] { cudaGraphLaunch(g_mtp, st); }, 1);
        reset_state();
        cudaMemcpy(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice);
        cal_append = evtime([&] { cudaGraphLaunch(g_mtp_append, st); }, 1);
        reset_state();
        spec_calib = true;
        if (getenv("M5_DEBUG_ADAPT"))
            fprintf(stderr, "adaptive calib: plain %.2f ver2 %.2f ver3 %.2f ver4 %.2f draft %.2f append %.2f ms\n",
                    cal_plain, cal_ver[2], cal_ver[3], cal_ver[4], cal_draft, cal_append);
    }
    void prepare_spec_runtime() {
        if (!m.has_mtp) {
            if (!g_plain) capture_plain();
            graphs_ready = true; plain_ready = true; graph_dh = dh_screen;
            return;
        }
        if (snap_rows < 3) snap_rows = 3;
        if (!b.snap_S) alloc_snap();
        capture_plain();
        capture_verify_t<2>(&g_verify2);
        capture_verify_t<3>(&g_verify3);
        capture_verify_t<4>(&g_verify4);
        capture_mtp_graphs();
        reset_state();
        graphs_ready = true; plain_ready = true; graph_dh = dh_screen;
        calibrate_spec_costs();
        reset_state();
    }
    void step_verify(int depth, const int* toks, const int* ps) {
        const int R = depth + 1;
        for (int r = 0; r < R; ++r) { b.h_tok[r] = toks[r]; b.h_pos[r] = ps[r]; }
        M5_CK(cudaMemcpyAsync(b.tok, b.h_tok, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaMemcpyAsync(b.pos, b.h_pos, (size_t) R * 4, cudaMemcpyHostToDevice, st));
        cudaGraphExec_t gr = depth == 1 ? g_verify2 : depth == 2 ? g_verify3 : g_verify4;
        M5_CK(cudaGraphLaunch(gr, st));
        M5_CK(cudaStreamSynchronize(st));
    }
    int mtp_draft_step(int hrow, int tok) {
        mtp_copy_hidden(hrow);
        b.h_tok[0] = tok;
        M5_CK(cudaMemcpyAsync(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaGraphLaunch(g_mtp, st));
        M5_CK(cudaStreamSynchronize(st));
        int v = -1;
        M5_CK(cudaMemcpy(&v, b.mtp_argmax, 4, cudaMemcpyDeviceToHost));
        return v;
    }
    void mtp_append_step(int hrow, int tok) {
        mtp_copy_hidden(hrow);
        b.h_tok[0] = tok;
        M5_CK(cudaMemcpyAsync(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
        M5_CK(cudaGraphLaunch(g_mtp_append, st));
        M5_CK(cudaStreamSynchronize(st));
    }

    // ------------------------------------------------------------------ MTP block (single row)
    void mtp_copy_hidden(int hrow) {
        // copy h_out row into mtp_hin (device-to-device)
        M5_CK(cudaMemcpyAsync(b.mtp_hin, b.h_out + (size_t) hrow * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st));
    }
    void mtp_copy_feedback() {
        // previous MTP normalized output (mtp_xn) becomes hidden input of the next draft depth
        M5_CK(cudaMemcpyAsync(b.mtp_hin, b.mtp_xn, (size_t) E * 4, cudaMemcpyDeviceToDevice, st));
    }
    // full draft (with head -> argmax) or append-only (write KV/idx key, advance mtp_pos)
    void launch_mtp(bool append_only) {
        qcache_src = nullptr;
        const Mtp& M = m.mtp;
        if (!M.present) { fprintf(stderr, "MTP block not loaded\n"); exit(1); }
        if (m.tok_embd.fmt == F_FP8) k_embed_row_fp8<<<1, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.mtp_tok, b.mtp_e);
        else if (m.tok_embd.fmt == F_Q8_0) k_embed_row_q8<<<1, 256, 0, st>>>((const int8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.mtp_tok, b.mtp_e);
        else if (m.tok_embd.fmt == F_Q6_0) k_embed_row_q6<<<1, 256, 0, st>>>((const uint8_t*) m.tok_embd.p[0], (const uint16_t*) m.tok_embd.p[1], b.mtp_tok, b.mtp_e);
        else k_embed_row<<<1, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], b.mtp_tok, b.mtp_e);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_e, M.enorm, EPS, E, 1, b.mtp_e);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_hin, M.hnorm, EPS, E, 1, b.mtp_hn);
        k_concat2<<<1, 256, 0, st>>>(b.mtp_e, b.mtp_hn, b.mtp_cat);
        gemv_w<1>(M.eh_proj, b.mtp_cat, 2 * E, b.mtp_x, E, 2 * E, E, EPI_NONE);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.attn_norm, EPS, E, 1, b.mtp_xn);
        // K/V projections
        gemv_w<1>(M.att.k, b.mtp_xn, E, b.mtp_attbuf + ATT_QD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
        gemv_w<1>(M.att.v, b.mtp_xn, E, b.mtp_attbuf + ATT_QD + ATT_KVD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
        gemv_w<1>(M.att.idx_wk, b.mtp_xn, E, b.mtp_idxkraw, IDX_D, E, IDX_D, EPI_NONE);
        k_layernorm_wb<<<1, 256, 0, st>>>(b.mtp_idxkraw, M.att.idx_k_norm, M.att.idx_k_norm_b, IDX_EPS, IDX_D, 1, b.mtp_idxk);
        k_kv_store<<<1, 256, 0, st>>>(b.mtp_attbuf, b.mtp_idxk, b.d_mtp_pos, mtp_kvk, mtp_kvv, mtp_idxk);
        if (append_only) {
            k_mtp_inc_pos<<<1, 1, 0, st>>>(b.d_mtp_pos);
            return;
        }
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.pre_exp_norm, EPS, E, 1, b.mtp_rx);
        gemv_w<1>(M.att.q, b.mtp_xn, E, b.mtp_attbuf, ATT_QD + 2 * ATT_KVD, E, ATT_QD, EPI_NONE);
        gemv_w<1>(M.att.idx_w, b.mtp_xn, E, b.mtp_idxw, IDX_H, E, IDX_H, EPI_NONE);
        k_layernorm_wb<<<1, 256, 0, st>>>(b.mtp_xn, M.att.idx_q_norm, M.att.idx_q_norm_b, IDX_EPS, E, 1, b.mtp_idxqin);
        gemv_w<1>(M.att.idx_wq, b.mtp_idxqin, E, b.mtp_idxq, IDX_H * IDX_D, E, IDX_H * IDX_D, EPI_NONE);
        const int* mtp_sel = nullptr;
        if (max_ctx > IDX_TOPK) {
            k_idx_scores_tok<<<16, 256, 0, st>>>(b.mtp_idxq, b.mtp_idxw, mtp_idxk, b.d_mtp_pos, max_ctx, b.scores);
            k_idx_select<<<1, 256, 0, st>>>(b.scores, max_ctx, b.d_mtp_pos, 1, b.sel);
            mtp_sel = b.sel;
        }
        k_attn_dense<16><<<ATT_H, 512, 0, st>>>(b.mtp_attbuf, mtp_kvk, mtp_kvv, b.d_mtp_pos, mtp_sel, b.mtp_atto);
        gemv_w<1>(M.att.out, b.mtp_atto, ATT_QD, b.mtp_y, E, ATT_QD, E, EPI_NONE);
        k_add_inplace<<<1, 256, 0, st>>>(b.mtp_x, b.mtp_y, E);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.ffn_norm, EPS, E, 1, b.mtp_xn);
        // MoE
        gemv_w<1>(M.moe.gate_inp, b.mtp_rx, E, b.mtp_rlogits, NEXP, E, NEXP, EPI_NONE);
        k_router_topk2<<<1, 256, 0, st>>>(b.mtp_rlogits, M.moe.exp_b, b.mtp_ids, b.mtp_wts);
        gemv_w<1>(M.moe.latent_down, b.mtp_rx, E, b.mtp_latent, LD, E, LD, EPI_NONE);
        k_moe_up4<<<dim3((FF_EXP + 15) / 16, 1), 128, 0, st>>>((const uint8_t*) M.moe.up_exps.p[0], (const uint8_t*) M.moe.up_exps.p[1],
                                                             b.mtp_latent, b.mtp_ids, 1, b.mtp_hall);
        k_moe_down_parts<<<dim3((LD + 31) / 32, TOPK), 256, 0, st>>>((const uint8_t*) M.moe.down_exps.p[0], (const uint8_t*) M.moe.down_exps.p[1],
                                                                   b.mtp_hall, b.mtp_ids, b.mtp_wts, 1, b.moe_part);
        k_moe_reduce_parts<<<1, 256, 0, st>>>(b.moe_part, 1, b.mtp_acc);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_acc, M.moe.routed_norm, EPS, LD, 1, b.mtp_rnorm);
        gemv_w<1>(M.moe.latent_up, b.mtp_rnorm, LD, b.mtp_routed, E, LD, E, EPI_NONE);
        gemv_w<1>(M.moe.up_shexp, b.mtp_xn, E, b.mtp_ffn_h, FF_EXP, E, FF_EXP, EPI_SQRELU);
        gemv_w<1>(M.moe.down_shexp, b.mtp_ffn_h, FF_EXP, b.mtp_shared, E, FF_EXP, E, EPI_NONE);
        k_add_f32<<<(E + 255) / 256, 256, 0, st>>>(b.mtp_routed, b.mtp_shared, b.mtp_y, E);
        k_add_inplace<<<1, 256, 0, st>>>(b.mtp_x, b.mtp_y, E);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.shared_head_norm, EPS, E, 1, b.mtp_xn);
        if (dh_screen && !mtp_force_full_logits) {
            if (dh4_screen) {
                m5dh::k_dh_screen4<<<(VOCAB + 7) / 8, 256, 0, st>>>(dh_codes, (const uint16_t*) dh_scales, b.mtp_xn, dh_logits, VOCAB);
                m5dh::k_topk_generic<<<1, 256, 0, st>>>(dh_logits, VOCAB, m5dh::DH_CAND, dh_cand_idx);
                m5dh::k_dh_rescore<<<(m5dh::DH_CAND + 7) / 8, 256, 0, st>>>((const uint16_t*) m.head.p[0], b.mtp_xn, dh_cand_idx, m5dh::DH_CAND, dh_cand_logits);
            } else {
                m5dh::k_dh_screen2<<<(VOCAB + 7) / 8, 256, 0, st>>>(dh_codes, dh_scales, b.mtp_xn, dh_logits, VOCAB);
                m5dh::k_topk_generic<<<1, 256, 0, st>>>(dh_logits, VOCAB, m5dh::DH_CAND, dh_cand_idx);
                m5dh::k_dh_rescore_fp8<<<(m5dh::DH_CAND + 7) / 8, 256, 0, st>>>((const uint8_t*) m.head.p[0], (const uint16_t*) m.head.p[1],
                                                                                    b.mtp_xn, dh_cand_idx, m5dh::DH_CAND, dh_cand_logits);
            }
            m5dh::k_argmax_cand<<<1, 256, 0, st>>>(dh_cand_logits, dh_cand_idx, m5dh::DH_CAND, b.mtp_argmax);
        } else {
            gemv_w<1>(m.head, b.mtp_xn, E, b.mtp_logits, VOCAB, E, VOCAB, EPI_NONE);
            k_argmax_part<<<64, 256, 0, st>>>(b.mtp_logits, VOCAB, b.argmax_pv + RMAX * 64, b.argmax_pi + RMAX * 64);
            k_argmax_final<<<1, 256, 0, st>>>(b.argmax_pv + RMAX * 64, b.argmax_pi + RMAX * 64, 64, b.mtp_argmax);
            k_lse_part<<<64, 256, 0, st>>>(b.mtp_logits, VOCAB, b.argmax_pv + RMAX * 64, b.lse_ps);
            k_lse_final<<<1, 256, 0, st>>>(b.argmax_pv + RMAX * 64, b.lse_ps, 64, b.mtp_lp);
        }
        k_mtp_inc_pos<<<1, 1, 0, st>>>(b.d_mtp_pos);
    }

    void run_plain_graph_token(int tok, int pos) {
        step_plain(tok, pos);
        M5_CK(cudaStreamSynchronize(st));
    }

    // greedy generation (spec=false plain, spec=true MTP draft/verify); returns generated tokens
    // prompt -> pending token -> one MTP draft, returns mtp logits on host
    void mtp_test(const std::vector<int>& prompt, std::vector<float>& logits_out, int* tok_out) {
        reset_state();
        if (prompt.size() > 8) prefill_tokens(prompt, 0);
        else { capture_plain(); int pos = 0; for (size_t i = 0; i < prompt.size(); ++i) run_plain_graph_token(prompt[i], pos++); }
        const int pending = argmax_to_host(0);
        mtp_force_full_logits = true;
        capture_mtp_graphs();
        const int d = mtp_draft_step(0, pending);
        logits_out.resize(VOCAB);
        M5_CK(cudaMemcpy(logits_out.data(), b.mtp_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
        if (tok_out) *tok_out = d;
    }

    long long spec_rounds = 0, spec_accept = 0, spec_plain_rounds = 0;
    std::vector<int> generate(const std::vector<int>& prompt, int ngen, bool spec, bool prefill_done = false) {
        spec_rounds = spec_accept = spec_plain_rounds = 0;
        auto_dhist[0] = auto_dhist[1] = auto_dhist[2] = auto_dhist[3] = 0;
        const bool sampling = smp_temp > 0.f;
        Sampler smp;
        if (sampling) {
            smp.temp = smp_temp; smp.top_p = smp_topp; smp.top_k = smp_topk; smp.rng.seed(smp_seed);
            if (hlog.size() < (size_t) RMAX * VOCAB) hlog.resize((size_t) RMAX * VOCAB);
            hdl.resize(VOCAB);
        }
        if (!prefill_done) {
            reset_state();
            if (!graphs_ready || graph_dh != dh_screen || !g_plain) prepare_spec_runtime();
            if (spec && !m.has_mtp) { fprintf(stderr, "spec requested but MTP block not loaded\n"); exit(1); }
            if (spec && adaptive_spec && !spec_calib) calibrate_spec_costs();
        }
        const double t_plain = cal_plain, t_draft = cal_draft, t_append = cal_append;
        const double* t_ver = cal_ver;
        qcache_src = nullptr;
        std::vector<int> out;
        int pos = 0;
        if (prefill_done) {
            pos = (int) prompt.size();
            pf_fill_mtp = false;
        } else {
            pf_fill_mtp = spec && enable_mtp_prompt;
            if (prompt.size() > 8) {
                prefill_tokens(prompt, 0);
                pos = (int) prompt.size();
                pf_fill_mtp = false;
            } else {
                for (size_t i = 0; i < prompt.size(); ++i) { run_plain_graph_token(prompt[i], pos++); }
            }
            pf_fill_mtp = false;
        }
        auto sample_current = [&]() -> int {
            if (sampling) {
                M5_CK(cudaMemcpy(hlog.data(), b.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
                std::vector<std::pair<float, int>> d;
                smp.dist(hlog.data(), d);
                return smp.draw(d);
            }
            return argmax_to_host(0);
        };
        int pending = sample_current();
        out.push_back(pending);
        if (!spec || (sampling && adaptive_spec)) {
            // T>0 adaptive gate: with the host sampler + full-row verify, sampled MTP verify is
            // slower than plain on the measured prompts (host dists + rejection overhead), so the
            // adaptive policy selects exact plain sampling with zero speculative overhead.
            while ((int) out.size() < ngen) {
                if (pos >= max_ctx) break;
                run_plain_graph_token(pending, pos++);
                pending = sample_current();
                out.push_back(pending);
            }
            if (spec) spec_plain_rounds = (long long) out.size() - 1;
            return out;
        }
        int L = (int) prompt.size();
        int hrow = 0;
        int mtp_base = (enable_mtp_prompt && prompt.size() > 8) ? (int) prompt.size() - 1 : 0;
        double sacc[4] = {0.0, sampling ? 0.25 : 0.85, sampling ? 0.20 : 0.45, sampling ? 0.15 : 0.35};
        double spatt[4] = {0.0, 6.0, 4.0, 3.0};
        const double alpha = 0.0; (void) alpha;
        bool spec_stopped = false;
        auto draw_residual = [&](const std::vector<std::pair<float, int>>& pp,
                                 const std::vector<std::pair<float, int>>& qq) -> int {
            double sum = 0.0;
            for (auto& c : pp) {
                const double v = (double) c.first - (double) dist_prob(qq, c.second);
                if (v > 0.0) sum += v;
            }
            if (!(sum > 0.0)) return smp.draw(pp);
            const double u = smp.uni() * sum;
            double a = 0.0;
            int last = -1;
            for (auto& c : pp) {
                const double v = (double) c.first - (double) dist_prob(qq, c.second);
                if (v > 0.0) {
                    last = c.second; a += v;
                    if (u < a) return last;
                }
            }
            return last;
        };
        while ((int) out.size() < ngen) {
            if (L >= max_ctx) break;
            if (sampling && adaptive_spec && spec_stopped) {
                b.h_tok[0] = pending; b.h_pos[0] = L;
                M5_CK(cudaMemcpyAsync(b.tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
                M5_CK(cudaMemcpyAsync(b.pos, b.h_pos, 4, cudaMemcpyHostToDevice, st));
                M5_CK(cudaGraphLaunch(g_plain, st));
                M5_CK(cudaStreamSynchronize(st));
                const int nxt = sample_current();
                out.push_back(nxt);
                ++spec_plain_rounds;
                pending = nxt; L += 1; hrow = 0; mtp_base += 1;
                continue;
            }
            const int maxD_avail = std::min(spec_depth, max_ctx - 1 - L);
            if (maxD_avail < 0) break;
            int D = 0;
            if (adaptive_spec) {
                const double plain_cost = t_plain + t_append + (sampling ? 1.5 : 0.0);
                const double plain_score = 1.0 / plain_cost;
                double best_spec = 0.0;
                int bd = 0;
                for (int d = 1; d <= maxD_avail; ++d) {
                    double p = 1.0, en = 1.0;
                    for (int i = 1; i <= d; ++i) { p *= sacc[i]; en += p; }
                    const double tv = (d + 1 <= 4) ? t_ver[d + 1] : 0.0;
                    const double host_extra = sampling ? ((2.0 * (double) d + 1.0) * 1.5) : 0.0;
                    const double tm = d * t_draft + tv + (en - 1.0) * t_append + host_extra;
                    const double sc = en / (tm > 1e-9 ? tm : 1e-9);
                    if (sc > best_spec) { best_spec = sc; bd = d; }
                }
                if (best_spec > plain_score * 0.95) D = bd;
                else if (maxD_avail >= 1 && (spec_rounds % 16) == 15 && best_spec > plain_score * 0.80) D = 1;
            } else {
                D = maxD_avail;
            }
            if (adaptive_spec) ++auto_dhist[D & 3];
            if (D == 0) {
                ++spec_rounds; ++spec_plain_rounds;
                if (sampling && adaptive_spec) {
                    spec_stopped = true;
                } else {
                    // keep the MTP cache complete: append the pending token headless with its hidden row
                    mtp_copy_hidden(hrow);
                    b.h_tok[0] = pending;
                    M5_CK(cudaMemcpyAsync(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
                    M5_CK(cudaGraphLaunch(g_mtp_append, st));
                    M5_CK(cudaStreamSynchronize(st));
                }
                // plain target step
                b.h_tok[0] = pending; b.h_pos[0] = L;
                M5_CK(cudaMemcpyAsync(b.tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
                M5_CK(cudaMemcpyAsync(b.pos, b.h_pos, 4, cudaMemcpyHostToDevice, st));
                M5_CK(cudaGraphLaunch(g_plain, st));
                M5_CK(cudaStreamSynchronize(st));
                const int nxt = sample_current();
                out.push_back(nxt);
                if ((int) out.size() >= ngen) { out.resize(ngen); break; }
                pending = nxt; L += 1; hrow = 0; mtp_base += 1;
                continue;
            }
            std::vector<int> drafts(D), vtoks(D + 1), vpos(D + 1);
            std::vector<std::vector<std::pair<float, int>>> qdist(D);
            double cum_lp = 0.0;
            const double cfloor = sampling ? 0.60 : 0.65;
            for (int i = 0; i < D; ++i) {
                if (i == 0) mtp_copy_hidden(hrow);
                else mtp_copy_feedback();
                const int tok = (i == 0) ? pending : drafts[i - 1];
                b.h_tok[0] = tok;
                M5_CK(cudaMemcpyAsync(b.mtp_tok, b.h_tok, 4, cudaMemcpyHostToDevice, st));
                M5_CK(cudaGraphLaunch(g_mtp, st));
                M5_CK(cudaStreamSynchronize(st));
                double lp_i = 0.0;
                if (sampling) {
                    M5_CK(cudaMemcpy(hdl.data(), b.mtp_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
                    smp.dist(hdl.data(), qdist[i]);
                    const int d = smp.draw(qdist[i]);
                    if (d < 0) { fprintf(stderr, "sampler: empty draft distribution\n"); exit(1); }
                    drafts[i] = d;
                    double qp = 0.0;
                    for (auto& c : qdist[i]) if (c.second == d) { qp = c.first; break; }
                    lp_i = qp > 0.0 ? log(qp) : -80.0;
                } else {
                    int v = -1;
                    M5_CK(cudaMemcpy(&v, b.mtp_argmax, 4, cudaMemcpyDeviceToHost));
                    drafts[i] = v;
                    if (!dh_screen) {
                        float lpf = 0.f;
                        M5_CK(cudaMemcpy(&lpf, b.mtp_lp, 4, cudaMemcpyDeviceToHost));
                        lp_i = (double) lpf;
                    }
                }
                cum_lp += lp_i;
                if (adaptive_spec && (i + 1 < D) && exp(cum_lp) < cfloor) {
                    D = i + 1;
                    break;
                }
            }
            drafts.resize(D); qdist.resize(D); vtoks.resize(D + 1); vpos.resize(D + 1);
            ++spec_rounds;
            vtoks[0] = pending;
            for (int i = 0; i < D; ++i) vtoks[i + 1] = drafts[i];
            for (int i = 0; i <= D; ++i) vpos[i] = L + i;
            step_verify(D, vtoks.data(), vpos.data());
            int k = 0, newtok = -1;
            if (sampling) {
                M5_CK(cudaMemcpy(hlog.data(), b.logits, (size_t) (D + 1) * VOCAB * 4, cudaMemcpyDeviceToHost));
                std::vector<std::vector<std::pair<float, int>>> pd(D + 1);
                for (int i = 0; i <= D; ++i) smp.dist(hlog.data() + (size_t) i * VOCAB, pd[i]);
                for (int i = 0; i <= D; ++i) {
                    if (i == D) { newtok = smp.draw(pd[D]); break; }
                    const float pdd = dist_prob(pd[i], drafts[i]);
                    const float qdd = dist_prob(qdist[i], drafts[i]);
                    const double ac = qdd > 0.f ? std::min(1.0, (double) pdd / (double) qdd) : 0.0;
                    if (smp.uni() < ac) { ++k; continue; }
                    newtok = draw_residual(pd[i], qdist[i]);
                    break;
                }
                if (newtok < 0) { fprintf(stderr, "sampler: residual draw failed\n"); exit(1); }
            } else {
                int a[4];
                for (int i = 0; i <= D; ++i) a[i] = argmax_to_host(i);
                while (k < D && a[k] == drafts[k]) ++k;
                newtok = a[k];
            }
            spec_accept += k;
            for (int i = 0; i < k; ++i) out.push_back(drafts[i]);
            out.push_back(newtok);
            if (adaptive_spec) {
                for (int i = 0; i < D; ++i) {
                    const bool ok = (i < k);
                    const double n0 = spatt[i + 1];
                    sacc[i + 1] = (sacc[i + 1] * n0 + (ok ? 1.0 : 0.0)) / (n0 + 1.0);
                    spatt[i + 1] = n0 + 1.0;
                    if (!ok) break;
                }
            }
            if ((int) out.size() >= ngen) { out.resize(ngen); break; }
            if (k < D) snapshot_restore_gdn(k);
            const int new_base = mtp_base + 1 + k;
            b.h_pos[0] = mtp_base + 1;
            M5_CK(cudaMemcpyAsync(b.d_mtp_pos, b.h_pos, 4, cudaMemcpyHostToDevice, st));
            for (int i = 0; i < k; ++i) mtp_append_step(i, drafts[i]);
            mtp_base = new_base;
            L += k + 1;
            pending = newtok;
            hrow = k;
        }
        if (adaptive_spec && getenv("M5_DEBUG_ADAPT"))
            fprintf(stderr, "adaptive end: rounds %lld accepted %lld plain_rounds %lld Dhist [%d %d %d %d]\n",
                    spec_rounds, spec_accept, spec_plain_rounds, auto_dhist[0], auto_dhist[1], auto_dhist[2], auto_dhist[3]);
        return out;
    }

};

// ---------------------------------------------------------------------------------------------
// Experimental two-process bridge. Each CUDA driver stack gets its own process and address space.
// Wire payloads are little-endian host floats/ints on an AF_UNIX socket (same machine).
// The prefix worker returns HC streams streamed in float32; the suffix worker returns argmax
// (and, in the *_LOGITS opcodes, the full fp32 logits row for numerical validation).
namespace egpu {
constexpr uint32_t WIRE_MAGIC = 0x4d354547u;  // "M5GE"
enum WireOp : uint32_t {
    OP_STEP = 1,
    OP_PREFILL = 2,
    OP_RESET = 3,
    OP_STEP_LOGITS = 4,
    OP_PREFILL_LOGITS = 5,
    OP_QUIT = 99,
};
struct Header {
    uint32_t magic;
    uint32_t op;
    int32_t a;
    int32_t b;
    uint32_t nfloats;
};

static bool read_full(int fd, void* dst, size_t n) {
    uint8_t* p = (uint8_t*) dst;
    while (n) {
        ssize_t r = ::read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= (size_t) r;
    }
    return true;
}

static bool write_full(int fd, const void* src, size_t n) {
    const uint8_t* p = (const uint8_t*) src;
    while (n) {
        ssize_t r = ::write(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r;
        n -= (size_t) r;
    }
    return true;
}

static int listen_unix(const char* path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return -1; }
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { fprintf(stderr, "socket path too long\n"); ::close(fd); return -1; }
    strcpy(addr.sun_path, path);
    ::unlink(path);
    if (::bind(fd, (struct sockaddr*) &addr, sizeof(addr)) != 0) { perror("bind"); ::close(fd); return -1; }
    ::chmod(path, 0777);
    if (::listen(fd, 1) != 0) { perror("listen"); ::close(fd); return -1; }
    return fd;
}

static int serve_prefix(Engine& e, const char* path) {
    int lfd = listen_unix(path);
    if (lfd < 0) return 1;
    printf("EGPU prefix ready socket=%s layers=[%d,%d)\n", path, e.first_layer, e.last_layer);
    fflush(stdout);
    int fd = ::accept(lfd, nullptr, nullptr);
    if (fd < 0) { perror("accept prefix"); ::close(lfd); return 1; }
    std::vector<int> toks;
    std::vector<float> payload;
    Header h {};
    int rc = 0;
    while (read_full(fd, &h, sizeof(h))) {
        if (h.magic != WIRE_MAGIC || h.op == OP_QUIT) break;
        if (h.op == OP_RESET) {
            e.reset_state();
            int32_t ok = 0;
            if (!write_full(fd, &ok, sizeof(ok))) break;
        } else if (h.op == OP_STEP) {
            if (h.nfloats != (uint32_t) (HC * E)) { rc = 2; break; }
            e.step_plain(h.a, h.b);
            M5_CK(cudaStreamSynchronize(e.st));
            payload.resize((size_t) HC * E);
            M5_CK(cudaMemcpy(payload.data(), e.b.streams, payload.size() * 4, cudaMemcpyDeviceToHost));
            if (!write_full(fd, payload.data(), payload.size() * 4)) break;
        } else if (h.op == OP_PREFILL) {
            const int T = h.a;
            if (T <= 0 || T > 2048 || h.nfloats != (uint32_t) ((size_t) T * HC * E)) { rc = 3; break; }
            toks.resize((size_t) T);
            if (!read_full(fd, toks.data(), toks.size() * 4)) break;
            e.prefill_chunk(toks.data(), T, h.b);
            payload.resize((size_t) T * HC * E);
            M5_CK(cudaMemcpy(payload.data(), e.pf.streams, payload.size() * 4, cudaMemcpyDeviceToHost));
            if (!write_full(fd, payload.data(), payload.size() * 4)) break;
        } else {
            fprintf(stderr, "prefix: bad op %u\n", h.op);
            rc = 4;
            break;
        }
    }
    ::close(fd);
    ::close(lfd);
    ::unlink(path);
    return rc;
}

static int serve_suffix(Engine& e, const char* path) {
    int lfd = listen_unix(path);
    if (lfd < 0) return 1;
    printf("EGPU suffix ready socket=%s layers=[%d,%d)\n", path, e.first_layer, e.last_layer);
    fflush(stdout);
    int fd = ::accept(lfd, nullptr, nullptr);
    if (fd < 0) { perror("accept suffix"); ::close(lfd); return 1; }
    std::vector<float> payload;
    std::vector<float> logits(VOCAB);
    Header h {};
    int rc = 0;
    while (read_full(fd, &h, sizeof(h))) {
        if (h.magic != WIRE_MAGIC || h.op == OP_QUIT) break;
        if (h.op == OP_RESET) {
            e.reset_state();
            int32_t ok = 0;
            if (!write_full(fd, &ok, sizeof(ok))) break;
        } else if (h.op == OP_STEP || h.op == OP_STEP_LOGITS) {
            if (h.nfloats != (uint32_t) (HC * E)) { rc = 2; break; }
            payload.resize((size_t) HC * E);
            if (!read_full(fd, payload.data(), payload.size() * 4)) break;
            M5_CK(cudaMemcpyAsync(e.b.streams, payload.data(), payload.size() * 4,
                                  cudaMemcpyHostToDevice, e.st));
            e.step_plain(h.a, h.b);
            M5_CK(cudaStreamSynchronize(e.st));
            int32_t arg = e.argmax_to_host();
            if (!write_full(fd, &arg, sizeof(arg))) break;
            if (h.op == OP_STEP_LOGITS) {
                M5_CK(cudaMemcpy(logits.data(), e.b.logits, logits.size() * 4, cudaMemcpyDeviceToHost));
                if (!write_full(fd, logits.data(), logits.size() * 4)) break;
            }
        } else if (h.op == OP_PREFILL || h.op == OP_PREFILL_LOGITS) {
            const int T = h.a;
            const size_t nf = (size_t) T * HC * E;
            if (T <= 0 || T > 2048 || h.nfloats != (uint32_t) nf) { rc = 3; break; }
            payload.resize(nf);
            if (!read_full(fd, payload.data(), nf * 4)) break;
            e.prefill_external_streams(payload.data(), T, h.b);
            int32_t arg = e.argmax_to_host();
            if (!write_full(fd, &arg, sizeof(arg))) break;
            if (h.op == OP_PREFILL_LOGITS) {
                M5_CK(cudaMemcpy(logits.data(), e.b.logits, logits.size() * 4, cudaMemcpyDeviceToHost));
                if (!write_full(fd, logits.data(), logits.size() * 4)) break;
            }
        } else {
            fprintf(stderr, "suffix: bad op %u\n", h.op);
            rc = 4;
            break;
        }
    }
    ::close(fd);
    ::close(lfd);
    ::unlink(path);
    return rc;
}
}  // namespace egpu

static std::vector<int> read_tokens_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    std::vector<int> v((size_t) n / 4);
    if (fread(v.data(), 4, v.size(), f) != v.size()) { fprintf(stderr, "short tokens read\n"); exit(1); }
    fclose(f);
    return v;
}
static std::vector<int> parse_csv(const char* s) {
    std::vector<int> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e; long x = strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int) x); s = e;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, tokfile, logits_out;
    std::vector<int> prompt;
    int ctx = 4096, gen = 0, bench = 0, depth = 0;
    bool load_only = false, use_graph = false, pp = false; int spec_n = -1; int post_gen = 0;
    std::string mtp_logits_out; bool mtp_test_mode = false, dh_screen = false, mtp_prompt = false, tc_prefill = true;
    bool smpcheck_mode = false;
    int spec_depth_cli = 1;
    float temp_cli = 0.f, top_p_cli = 1.f; int top_k_cli = 0; unsigned long long seed_cli = 11;
    std::string mode_cli;
    bool mode_explicit_depth = false;
    bool suite = false;
    std::string tokfile2, tokfile3;
    uint64_t mask = ALL_LAYERS;
    std::string worker_role, worker_socket;
    int split_layer = 33, worker_pf_cap = 2048;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", a); exit(1); } return argv[++i]; };
        if (!strcmp(a, "--model") || !strcmp(a, "-m")) model = next();
        else if (!strcmp(a, "--ctx")) ctx = atoi(next());
        else if (!strcmp(a, "--tokens")) tokfile = next();
        else if (!strcmp(a, "--tokens2")) tokfile2 = next();
        else if (!strcmp(a, "--tokens3")) tokfile3 = next();
        else if (!strcmp(a, "--suite")) suite = true;
        else if (!strcmp(a, "--tokens-csv")) prompt = parse_csv(next());
        else if (!strcmp(a, "--logits-out")) logits_out = next();
        else if (!strcmp(a, "--gen")) gen = atoi(next());
        else if (!strcmp(a, "--bench")) bench = atoi(next());
        else if (!strcmp(a, "--post-prefill-gen")) post_gen = atoi(next());
        else if (!strcmp(a, "--depth")) depth = atoi(next());
        else if (!strcmp(a, "--load-only")) load_only = true;
        else if (!strcmp(a, "--graph")) use_graph = true;
        else if (!strcmp(a, "--spec")) { spec_n = atoi(next()); }
        else if (!strcmp(a, "--pp")) pp = true;
        else if (!strcmp(a, "--mtp-test")) mtp_test_mode = true;
        else if (!strcmp(a, "--dh-screen")) dh_screen = true;
        else if (!strcmp(a, "--mtp-prompt")) mtp_prompt = true;
        else if (!strcmp(a, "--tc-prefill")) tc_prefill = true;
        else if (!strcmp(a, "--no-tc-prefill")) tc_prefill = false;
        else if (!strcmp(a, "--spec-depth")) { spec_depth_cli = atoi(next()); mode_explicit_depth = true; }
        else if (!strcmp(a, "--temp")) temp_cli = (float) atof(next());
        else if (!strcmp(a, "--top-k")) top_k_cli = atoi(next());
        else if (!strcmp(a, "--top-p")) top_p_cli = (float) atof(next());
        else if (!strcmp(a, "--seed")) seed_cli = strtoull(next(), nullptr, 10);
        else if (!strcmp(a, "--mode")) mode_cli = next();
        else if (!strcmp(a, "--smpcheck")) smpcheck_mode = true;
        else if (!strcmp(a, "--patch")) setenv("M5_PATCH", next(), 1);
        else if (!strcmp(a, "--mtp")) setenv("M5_MTP", next(), 1);
        else if (!strcmp(a, "--mtp-logits-out")) mtp_logits_out = next();
        else if (!strcmp(a, "--layers")) mask = strtoull(next(), nullptr, 0);
        else if (!strcmp(a, "--egpu-worker")) worker_role = next();
        else if (!strcmp(a, "--egpu-socket")) worker_socket = next();
        else if (!strcmp(a, "--egpu-split")) split_layer = atoi(next());
        else if (!strcmp(a, "--egpu-pf-cap")) worker_pf_cap = atoi(next());
        else { fprintf(stderr, "unknown arg %s\n", a); return 1; }
    }
    if (model.empty()) { fprintf(stderr, "usage: nc --model PATH [--ctx N] --tokens FILE | --tokens-csv LIST ...\n"); return 1; }
    bool mode_auto = false, mode_plain = false;
    int mode_depth = 0;
    if (!mode_cli.empty()) {
        if (mode_cli == "auto") mode_auto = true;
        else if (mode_cli == "plain") mode_plain = true;
        else { mode_depth = atoi(mode_cli.c_str()); if (mode_depth < 1 || mode_depth > 3) { fprintf(stderr, "bad --mode %s\n", mode_cli.c_str()); return 1; } }
    }
    if (mode_depth > 0) spec_depth_cli = mode_depth;
    if (mode_plain) spec_n = -1;
    if ((mode_auto || mode_depth > 0) && spec_n <= 0) spec_n = gen;
    if (mode_auto && !mode_explicit_depth) spec_depth_cli = 3;
    if (spec_depth_cli < 1) spec_depth_cli = 1;
    if (spec_depth_cli > 3) spec_depth_cli = 3;
    if (temp_cli > 0.f && dh_screen) { printf("draft head screen disabled for T>0 sampling (full head used)\n"); dh_screen = false; }
    Engine e;
    e.dh_screen = dh_screen;
    e.enable_mtp_prompt = mtp_prompt;
    e.use_tc_prefill = tc_prefill;
    e.spec_depth = spec_depth_cli;
    e.adaptive_spec = mode_auto && !suite;
    e.smp_temp = temp_cli; e.smp_topk = top_k_cli; e.smp_topp = top_p_cli; e.smp_seed = seed_cli;
    e.snap_rows = suite ? 3 : spec_depth_cli;
    if (suite) e.dh_screen = false;   // suite enables screen after baseline tests
    const bool worker = !worker_role.empty();
    if (worker) {
        if (worker_role != "prefix" && worker_role != "suffix") {
            fprintf(stderr, "--egpu-worker must be prefix or suffix\n");
            return 1;
        }
        if (worker_socket.empty()) { fprintf(stderr, "--egpu-worker needs --egpu-socket\n"); return 1; }
        if (split_layer < 1 || split_layer >= NL) { fprintf(stderr, "bad --egpu-split %d\n", split_layer); return 1; }
        const uint64_t low = (1ull << split_layer) - 1, high = TRUNK_LAYERS & ~low;
        const uint64_t expect_mask = worker_role == "prefix" ? low : high;
        if (mask != expect_mask) {
            fprintf(stderr, "--egpu-worker %s needs --layers 0x%llx (got 0x%llx)\n",
                    worker_role.c_str(), (unsigned long long) expect_mask, (unsigned long long) mask);
            return 1;
        }
        if (worker_pf_cap < 1 || worker_pf_cap > 2048) { fprintf(stderr, "bad --egpu-pf-cap\n"); return 1; }
        e.pf_cap = worker_pf_cap;
        e.first_layer = worker_role == "prefix" ? 0 : split_layer;
        e.last_layer = worker_role == "prefix" ? split_layer : NL;
        e.external_streams = worker_role == "suffix";
        e.skip_head = worker_role == "prefix";
        e.adaptive_spec = false;
        e.enable_mtp_prompt = false;
        e.smp_temp = 0.f;
    }
    e.init(model.c_str(), ctx, mask);
    if (worker) {
        e.capture_plain();
        return worker_role == "prefix" ? egpu::serve_prefix(e, worker_socket.c_str())
                                       : egpu::serve_suffix(e, worker_socket.c_str());
    }
    if (e.m.has_mtp) e.prepare_spec_runtime();
    if (load_only) return 0;
    if (!tokfile.empty()) prompt = read_tokens_file(tokfile);
    if (prompt.empty()) { fprintf(stderr, "no prompt tokens (--tokens/--tokens-csv)\n"); return 1; }
    if (prompt.size() > (size_t) ctx) { fprintf(stderr, "prompt longer than ctx\\n"); return 1; }
    if (smpcheck_mode) {
        if (!(temp_cli > 0.f)) { fprintf(stderr, "smpcheck needs --temp > 0\n"); return 1; }
        e.hlog.resize((size_t) RMAX * VOCAB); e.hdl.resize(VOCAB);
        e.smp_temp = temp_cli; e.smp_topk = top_k_cli; e.smp_topp = top_p_cli; e.smp_seed = seed_cli;
        e.mtp_force_full_logits = true;
        e.reset_state();
        e.capture_plain();
        int pos = 0;
        if (prompt.size() > 8) e.prefill_tokens(prompt, 0);
        else for (size_t i = 0; i < prompt.size(); ++i) e.run_plain_graph_token(prompt[i], pos++);
        e.capture_mtp_graphs();
        int pending = e.argmax_to_host(0);
        M5_CK(cudaMemcpy(e.hlog.data(), e.b.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
        e.mtp_draft_step(0, pending);
        M5_CK(cudaMemcpy(e.hdl.data(), e.b.mtp_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
        Sampler smp, sim;
        smp.temp = temp_cli; smp.top_p = top_p_cli; smp.top_k = top_k_cli; smp.rng.seed(seed_cli);
        sim.temp = temp_cli; sim.top_p = top_p_cli; sim.top_k = top_k_cli; sim.rng.seed(987654321);
        std::vector<std::pair<float, int>> pd, qd;
        smp.dist(e.hlog.data(), pd);
        smp.dist(e.hdl.data(), qd);
        double ps = 0; for (auto& c : pd) ps += c.first;
        std::unordered_map<int, float> pm, qm;
        for (auto& c : pd) pm[c.second] = c.first;
        for (auto& c : qd) qm[c.second] = c.first;
        std::unordered_map<int, long long> cnt;
        const long trials = 100000;
        for (long t = 0; t < trials; ++t) {
            const int d = sim.draw(qd);
            const float pdd = pm.count(d) ? pm[d] : 0.f;
            const float qdd = qm.count(d) ? qm[d] : 0.f;
            const double ac = qdd > 0.f ? std::min(1.0, (double) pdd / (double) qdd) : 0.0;
            int tok;
            if (sim.uni() < ac) tok = d;
            else {
                double sum = 0.0;
                for (auto& c : pd) { double v = (double) c.first - (qm.count(c.second) ? (double) qm[c.second] : 0.0); if (v > 0) sum += v; }
                if (!(sum > 0)) tok = sim.draw(pd);
                else {
                    double u = sim.uni() * sum, a = 0.0;
                    tok = -1;
                    for (auto& c : pd) {
                        double v = (double) c.first - (qm.count(c.second) ? (double) qm[c.second] : 0.0);
                        if (v > 0) { a += v; if (u < a) { tok = c.second; break; } }
                    }
                    if (tok < 0) tok = pd.back().second;
                }
            }
            ++cnt[tok];
        }
        double tv = 0, md = 0;
        for (auto& c : pd) {
            const double pe = (double) (cnt.count(c.second) ? cnt[c.second] : 0) / (double) trials;
            tv += fabs(pe - c.first);
            md = std::max(md, fabs(pe - c.first));
        }
        for (auto& kv : cnt) if (!pm.count(kv.first)) tv += (double) kv.second / (double) trials;
        tv *= 0.5;
        printf("smpcheck: temp %.2f top-k %d top-p %.3f candidates p=%zu q=%zu |sum p-1|=%.3g trials=%ld TV=%.5f max|dP|=%.5f\n",
               temp_cli, top_k_cli, top_p_cli, pd.size(), qd.size(), fabs(ps - 1.0), trials, tv, md);
        if (!logits_out.empty()) {
            FILE* f = fopen(logits_out.c_str(), "wb");
            if (f) { fwrite(e.hlog.data(), 4, VOCAB, f); fclose(f); }
        }
        return 0;
    }
    if (suite) {
        const int N = 32;
        const float saved_suite_temp = e.smp_temp;
        const unsigned long long saved_suite_seed = e.smp_seed;
        e.smp_temp = 0.f;
        e.adaptive_spec = false;
        auto tnow = []() { return std::chrono::steady_clock::now(); };
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        // 1) eager sequential logits for prompt
        e.reset_state();
        {
            auto t0 = tnow();
            std::vector<float> all(prompt.size() * (size_t) VOCAB);
            for (size_t i = 0; i < prompt.size(); ++i) {
                e.b.h_tok[0] = prompt[i]; e.b.h_pos[0] = (int) i;
                M5_CK(cudaMemcpyAsync(e.b.tok, e.b.h_tok, 4, cudaMemcpyHostToDevice, e.st));
                M5_CK(cudaMemcpyAsync(e.b.pos, e.b.h_pos, 4, cudaMemcpyHostToDevice, e.st));
                e.forward_body<1>(); M5_CK(cudaStreamSynchronize(e.st));
                M5_CK(cudaMemcpy(all.data() + i * (size_t) VOCAB, e.b.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            }
            auto t1 = tnow();
            int am = 0; for (int v = 1; v < VOCAB; ++v) if (all[(prompt.size() - 1) * (size_t) VOCAB + v] > all[(prompt.size() - 1) * (size_t) VOCAB + am]) am = v;
            printf("suite logits: %zu tokens, %.2f ms/tok, last argmax %d\n", prompt.size(), secs(t0, t1) * 1000.0 / prompt.size(), am);
            if (!logits_out.empty()) { FILE* f = fopen(logits_out.c_str(), "wb"); if (f) { fwrite(all.data(), 4, all.size(), f); fclose(f); } }
        }
        // 1b) MTP draft logits (parity vs CPU reference)
        if (!mtp_logits_out.empty()) {
            std::vector<float> ml; int dt = -1;
            e.mtp_test(prompt, ml, &dt);
            int am = 0; for (int v = 1; v < VOCAB; ++v) if (ml[v] > ml[am]) am = v;
            printf("suite mtp: draft %d argmax %d logit %.4f\n", dt, am, ml[am]);
            FILE* f = fopen(mtp_logits_out.c_str(), "wb"); if (f) { fwrite(ml.data(), 4, VOCAB, f); fclose(f); }
            e.mtp_force_full_logits = false;
        }
        // 2) plain greedy
        e.enable_mtp_prompt = mtp_prompt;
        e.spec_depth = 1;
        auto t0 = tnow();
        auto base = e.generate(prompt, N, false);
        auto t1 = tnow();
        printf("suite plain: %zu tok in %.1f ms (%.2f tok/s) first %d last %d\n", base.size(), secs(t0, t1) * 1000.0, base.size() / secs(t0, t1), base[0], base.back());
        printf("suite plain toks:"); for (int v : base) printf(" %d", v); printf("\n");
        // 3) spec depths
        for (int d = 1; d <= 3; ++d) {
            e.spec_depth = d;
            auto s0 = tnow();
            auto seq = e.generate(prompt, N, true);
            auto s1 = tnow();
            int same = 0; for (size_t i = 0; i < seq.size() && i < base.size(); ++i) same += seq[i] == base[i];
            printf("suite spec d=%d: %zu tok in %.1f ms (%.2f tok/s) identical %d/%zu rounds %lld accepted %lld t/round %.2f\n",
                   d, seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1), same, seq.size(),
                   e.spec_rounds, e.spec_accept, e.spec_rounds ? (double) (e.spec_accept + e.spec_rounds) / e.spec_rounds : 0.0);
            printf("suite spec d=%d toks:", d); for (int v : seq) printf(" %d", v); printf("\n");
        }
        // 3b) greedy adaptive gate (auto mode, max depth 3)
        {
            e.adaptive_spec = true;
            e.spec_depth = 3;
            auto s0 = tnow();
            auto seq = e.generate(prompt, N, true);
            auto s1 = tnow();
            int same = 0; for (size_t i = 0; i < seq.size() && i < base.size(); ++i) same += seq[i] == base[i];
            printf("suite auto greedy: %zu tok in %.1f ms (%.2f tok/s) identical %d/%zu rounds %lld accepted %lld plain_rounds %lld\n",
                   seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1), same, seq.size(),
                   e.spec_rounds, e.spec_accept, e.spec_plain_rounds);
            e.adaptive_spec = false;
            e.spec_depth = 1;
        }
        // 4) draft head screen (if requested)
        if (dh_screen) {
            e.build_dh_screen();
            if (!e.dh_screen) printf("suite screen: skipped (head fmt %s; full head used)\n", fmt_name(e.m.head.fmt));
            for (int d = 1; d <= 3 && e.dh_screen; ++d) {
                e.spec_depth = d;
                auto s0 = tnow();
                auto seq = e.generate(prompt, N, true);
                auto s1 = tnow();
                int same = 0; for (size_t i = 0; i < seq.size() && i < base.size(); ++i) same += seq[i] == base[i];
                printf("suite screen d=%d: %zu tok in %.1f ms (%.2f tok/s) identical %d/%zu rounds %lld accepted %lld t/round %.2f\n",
                       d, seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1), same, seq.size(),
                       e.spec_rounds, e.spec_accept, e.spec_rounds ? (double) (e.spec_accept + e.spec_rounds) / e.spec_rounds : 0.0);
            }
        }
        // 4b) sampled T>0 checks (plain vs adaptive rejection sampling)
        if (saved_suite_temp > 0.f) {
            e.smp_temp = saved_suite_temp; e.smp_seed = saved_suite_seed;
            e.adaptive_spec = false;
            {
                e.spec_depth = 1;
                auto s0 = tnow();
                auto seq = e.generate(prompt, N, false);
                auto s1 = tnow();
                printf("suite sampled plain T=%.2f: %zu tok in %.1f ms (%.2f tok/s) first %d last %d\n",
                       saved_suite_temp, seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1), seq[0], seq.back());
                printf("suite sampled plain toks:");
                for (int v : seq) printf(" %d", v);
                printf("\n");
            }
            {
                e.adaptive_spec = true; e.spec_depth = 3;
                e.smp_seed = saved_suite_seed;
                auto s0 = tnow();
                auto seq = e.generate(prompt, N, true);
                auto s1 = tnow();
                printf("suite sampled auto T=%.2f: %zu tok in %.1f ms (%.2f tok/s) rounds %lld accepted %lld plain_rounds %lld\n",
                       saved_suite_temp, seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1),
                       e.spec_rounds, e.spec_accept, e.spec_plain_rounds);
                printf("suite sampled auto toks:");
                for (int v : seq) printf(" %d", v);
                printf("\n");
            }
            for (int d = 1; d <= 2; ++d) {
                e.adaptive_spec = false; e.spec_depth = d;
                e.smp_seed = saved_suite_seed;
                auto s0 = tnow();
                auto seq = e.generate(prompt, N, true);
                auto s1 = tnow();
                printf("suite sampled fixed d=%d T=%.2f: %zu tok in %.1f ms (%.2f tok/s) rounds %lld accepted %lld\n",
                       d, saved_suite_temp, seq.size(), secs(s0, s1) * 1000.0, seq.size() / secs(s0, s1),
                       e.spec_rounds, e.spec_accept);
            }
            e.adaptive_spec = false; e.smp_temp = 0.f;
        }
        // 5) long prompt prefill and decode timings
        const std::string longs[2] = {tokfile2, tokfile3};
        for (int li = 0; li < 2; ++li) {
            if (longs[li].empty()) continue;
            auto toks = read_tokens_file(longs[li]);
            if ((int) toks.size() > e.max_ctx) { printf("suite long%d: %zu tokens > ctx %d, skipped\n", li + 2, toks.size(), e.max_ctx); continue; }
            e.spec_depth = 1;
            e.reset_state();
            auto s0 = tnow();
            e.prefill_tokens(toks, 0);
            auto s1 = tnow();
            int am = e.argmax_to_host();
            printf("suite prefill long%d: %zu tok in %.1f ms (%.2f tok/s) last argmax %d\n", li + 2, toks.size(), secs(s0, s1) * 1000.0, toks.size() / secs(s0, s1), am);
            // decode 32 tokens from the prefilled state (fixed token id, queued plain graphs)
            if ((int) toks.size() + 34 < e.max_ctx) {
                e.capture_plain();
                const int B = 32;
                for (int i = 0; i < B + 1; ++i) { e.b.ring_tok[i] = toks.back(); e.b.ring_pos[i] = (int) toks.size() + i; }
                e.step_plain_ring(0); M5_CK(cudaStreamSynchronize(e.st));
                auto d0 = tnow();
                for (int i = 0; i < B; ++i) e.step_plain_ring(i + 1);
                M5_CK(cudaStreamSynchronize(e.st));
                auto d1 = tnow();
                printf("suite decode long%d at %zu: %.2f ms/tok (%.2f tok/s)\n", li + 2, toks.size(), secs(d0, d1) * 1000.0 / B, B / secs(d0, d1));
            }
        }
        return 0;
    }
    if (post_gen > 0) {
        auto tnow = []() { return std::chrono::steady_clock::now(); };
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        e.adaptive_spec = false;
        e.spec_depth = 1;
        e.reset_state();
        auto p0 = tnow();
        e.prefill_tokens(prompt, 0);
        auto p1 = tnow();
        int am = e.argmax_to_host();
        // Back up the state that plain decode changes in place: GDN S/hist, HC streams, logits.
        size_t gtot = 0;
        for (int il : e.gdn_layers) gtot += GDN_S_ELEMS + GDN_HIST_ELEMS;
        float* gbak = nullptr; float* sbak = nullptr; float* lbak = nullptr;
        M5_CK(cudaMalloc(&gbak, gtot * 4));
        M5_CK(cudaMalloc(&sbak, (size_t) RMAX * HC * E * 4));
        M5_CK(cudaMalloc(&lbak, (size_t) VOCAB * 4));
        size_t goff = 0;
        for (int il : e.gdn_layers) {
            M5_CK(cudaMemcpy(gbak + goff, e.ls[il].S, GDN_S_ELEMS * 4, cudaMemcpyDeviceToDevice));
            goff += GDN_S_ELEMS;
            M5_CK(cudaMemcpy(gbak + goff, e.ls[il].hist, GDN_HIST_ELEMS * 4, cudaMemcpyDeviceToDevice));
            goff += GDN_HIST_ELEMS;
        }
        M5_CK(cudaMemcpy(sbak, e.b.streams, (size_t) RMAX * HC * E * 4, cudaMemcpyDeviceToDevice));
        M5_CK(cudaMemcpy(lbak, e.b.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice));
        auto restore = [&]() {
            size_t off2 = 0;
            for (int il : e.gdn_layers) {
                M5_CK(cudaMemcpy(e.ls[il].S, gbak + off2, GDN_S_ELEMS * 4, cudaMemcpyDeviceToDevice));
                off2 += GDN_S_ELEMS;
                M5_CK(cudaMemcpy(e.ls[il].hist, gbak + off2, GDN_HIST_ELEMS * 4, cudaMemcpyDeviceToDevice));
                off2 += GDN_HIST_ELEMS;
            }
            M5_CK(cudaMemcpy(e.b.streams, sbak, (size_t) RMAX * HC * E * 4, cudaMemcpyDeviceToDevice));
            M5_CK(cudaMemcpy(e.b.logits, lbak, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice));
            M5_CK(cudaStreamSynchronize(e.st));
        };
        e.smp_temp = 0.f; e.smp_topk = 0; e.smp_topp = 1.f; e.smp_seed = 11;
        auto d0 = tnow();
        auto seqg = e.generate(prompt, post_gen, false, true);
        auto d1 = tnow();
        restore();
        e.smp_temp = 1.0f; e.smp_topk = 20; e.smp_topp = 0.95f; e.smp_seed = 11;
        auto s0 = tnow();
        auto seqs = e.generate(prompt, post_gen, false, true);
        auto s1 = tnow();
        const double pt = secs(p0, p1), dg = secs(d0, d1), ds = secs(s0, s1);
        printf("postprefill: ctx %d prompt %zu prefill %.1f ms (%.2f tok/s) argmax %d | greedy %zu tok %.1f ms (%.2f tok/s, %.2f ms/tok) tpr 1.00 | T1 %zu tok %.1f ms (%.2f tok/s, %.2f ms/tok) tpr 1.00\n",
               e.max_ctx, prompt.size(), pt * 1000.0, prompt.size() / pt, am,
               seqg.size(), dg * 1000.0, seqg.size() / dg, dg * 1000.0 / seqg.size(),
               seqs.size(), ds * 1000.0, seqs.size() / ds, ds * 1000.0 / seqs.size());
        cudaFree(gbak); cudaFree(sbak); cudaFree(lbak);
        return 0;
    }
    e.reset_state();
    if (!logits_out.empty() && !pp) {
        FILE* fo = fopen(logits_out.c_str(), "wb");
        if (!fo) { fprintf(stderr, "cannot write %s\n", logits_out.c_str()); return 1; }
        std::vector<float> lg(VOCAB);
        for (size_t i = 0; i < prompt.size(); ++i) {
            e.b.h_tok[0] = prompt[i]; e.b.h_pos[0] = (int) i;
            M5_CK(cudaMemcpyAsync(e.b.tok, e.b.h_tok, 4, cudaMemcpyHostToDevice, e.st));
            M5_CK(cudaMemcpyAsync(e.b.pos, e.b.h_pos, 4, cudaMemcpyHostToDevice, e.st));
            e.run_forward(1);
           M5_CK(cudaStreamSynchronize(e.st));
            e.logits_to_host(lg.data());
            fwrite(lg.data(), 4, VOCAB, fo);
            int am = 0; for (int v = 1; v < VOCAB; ++v) if (lg[v] > lg[am]) am = v;
            fprintf(stderr, "pos %zu tok %d -> argmax %d logit %.4f\n", i, prompt[i], am, lg[am]);
        }
        fclose(fo);
        return 0;
    }
    if (mtp_test_mode) {
        std::vector<float> ml; int dtok = -1;
        auto t0 = std::chrono::steady_clock::now();
        e.mtp_test(prompt, ml, &dtok);
        auto t1 = std::chrono::steady_clock::now();
        int am = 0; for (int v = 1; v < VOCAB; ++v) if (ml[v] > ml[am]) am = v;
        printf("mtp test: draft %d argmax %d logit %.4f (%.1f ms)\n", dtok, am, ml[am],
               std::chrono::duration<double>(t1 - t0).count() * 1000.0);
        if (!mtp_logits_out.empty()) { FILE* f = fopen(mtp_logits_out.c_str(), "wb"); if (!f) { perror("mtp"); return 1; } fwrite(ml.data(), 4, VOCAB, f); fclose(f); }
        return 0;
    }
    if (pp) {
        e.reset_state();
        auto t0 = std::chrono::steady_clock::now();
        e.prefill_tokens(prompt, 0);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        int am = e.argmax_to_host();
        printf("prefill: %zu tokens in %.1f ms -> %.2f tok/s (last row argmax %d)\n", prompt.size(), dt * 1000.0, prompt.size() / dt, am);
        if (!logits_out.empty()) {
            std::vector<float> lg(VOCAB);
            e.logits_to_host(lg.data());
            FILE* f = fopen(logits_out.c_str(), "wb"); if (!f) { perror("logits"); return 1; }
            fwrite(lg.data(), 4, VOCAB, f); fclose(f);
        }
        return 0;
    }
    if (gen > 0 || spec_n > 0) {
        const bool spec = spec_n > 0;
        const int n = spec ? spec_n : gen;
        auto t0 = std::chrono::steady_clock::now();
        auto toks = e.generate(prompt, n, spec);
        auto t1 = std::chrono::steady_clock::now();
        printf("tokens:");
        for (int t : toks) printf(" %d", t);
        printf("\n");
        fprintf(stderr, "%s: %zu tokens in %.1f ms (%.2f tok/s)\n", spec ? "spec" : "plain", toks.size(),
                std::chrono::duration<double>(t1 - t0).count() * 1000.0,
                toks.size() / std::chrono::duration<double>(t1 - t0).count());
        if (spec) fprintf(stderr, "spec rounds %lld, accepted drafts %lld (%.1f%%), tokens/round %.2f\n",
                          e.spec_rounds, e.spec_accept, e.spec_rounds ? 100.0 * e.spec_accept / e.spec_rounds : 0.0,
                          e.spec_rounds ? (double) (e.spec_accept + e.spec_rounds) / e.spec_rounds : 0.0);
        return 0;
    }
    if (bench > 0) {
        // capture graph with one warmup token
        e.b.h_tok[0] = prompt[0]; e.b.h_pos[0] = depth;
        M5_CK(cudaMemcpyAsync(e.b.tok, e.b.h_tok, 4, cudaMemcpyHostToDevice, e.st));
        M5_CK(cudaMemcpyAsync(e.b.pos, e.b.h_pos, 4, cudaMemcpyHostToDevice, e.st));
        e.forward_body<1>();
        M5_CK(cudaStreamSynchronize(e.st));
        e.reset_state();
        e.capture_plain();
        int pos = depth;
        cudaEvent_t ev0, ev1;
        M5_CK(cudaEventCreate(&ev0)); M5_CK(cudaEventCreate(&ev1));
        if (bench + 2 >= 4096) { fprintf(stderr, "bench count too large\n"); return 1; }
        for (int i = 0; i < bench + 2; ++i) { e.b.ring_tok[i] = prompt[0]; e.b.ring_pos[i] = depth + i; }
        e.step_plain_ring(0);
        M5_CK(cudaStreamSynchronize(e.st));
        M5_CK(cudaEventRecord(ev0, e.st));
        for (int i = 0; i < bench; ++i) e.step_plain_ring(i + 1);
        M5_CK(cudaEventRecord(ev1, e.st));
        M5_CK(cudaEventSynchronize(ev1));
        float ms = 0; M5_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        printf("decode: %d tokens in %.2f ms -> %.2f tok/s (%.3f ms/token)\n", bench, ms, bench * 1000.0 / ms, ms / bench);
        return 0;
    }
    fprintf(stderr, "nothing to do\n");
    return 1;
}
