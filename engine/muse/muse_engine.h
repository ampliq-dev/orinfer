// muse_engine.h — host-side model loader, forward, graphs and drafter for Muse Glimmer 1.5 30B.
#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>
#include <random>
#include <map>
#include <string>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "muse_cfg.h"

namespace muse {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

struct LayerW {
    const float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm, *q_norm, *k_norm;
    const uint8_t *wq, *wk, *wv, *wgate, *wo, *wff_gate, *wff_up, *wff_down;
};
struct DfLayerW {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm;
    const float *attn_conv_base, *ffn_conv_base;
    const uint16_t *attn_conv_proj, *ffn_conv_proj;   // bf16 [1664][E]
    const uint8_t *wq, *wk, *wv, *wo, *wff_gate, *wff_up, *wff_down; // q4k
};
struct Weights {
    const uint8_t* tok_embd;
    const uint8_t* output;
    const float* output_norm;
    LayerW L[NL];
};
struct DfWeights {
    const uint8_t* fc;                 // q4k [E][5E]
    const float* enc_output_norm;
    const float* output_norm;
    const uint16_t *sel_hidden, *sel_prev, *sel_next; // bf16
    DfLayerW L[DF_NL];
};

struct Engine {
    int ctx_cap = 131072;
    int tmax = TMAX_PF;
    cudaStream_t st = nullptr;
    bool use_spec = false;
    bool has_dflash = false;
    // Experimental eGPU range worker. Defaults are the original whole-model engine.
    // prefix: executes [first_layer,last_layer) from token ids, returns final x.
    // suffix: external_x=true, starts with x from prefix, includes output head.
    int first_layer = 0;
    int last_layer = NL;
    bool external_x = false;
    bool skip_head = false;

    Weights m{};
    DfWeights dw{};
    uint8_t* wbase = nullptr;
    size_t wbytes = 0;
    uint8_t* dwbase = nullptr;
    size_t dwbytes = 0;

    // target scratch
    float *x = nullptr, *gate = nullptr, *qg = nullptr, *kg = nullptr, *vg = nullptr, *og = nullptr;
    float *ff_gate = nullptr, *ff_up = nullptr, *down = nullptr, *feature = nullptr;
    float *logits = nullptr;          // [RMAX][VOCAB]
    float *part = nullptr;            // [32][RMAX][NH][2+HD]
    half *h16 = nullptr, *q16 = nullptr, *attn16 = nullptr, *swiglu16 = nullptr, *resnorm16 = nullptr;
    half *Kstage = nullptr, *Vstage = nullptr; // [NL][NKV][tmax][HD]
    half *Kl = nullptr, *Vl = nullptr;         // [NLOC][NKV][WIN][HD]
    half *Kg = nullptr, *Vg = nullptr;         // [NGLB][NKV][ctx_cap][HD]
    int *d_tok = nullptr, *d_pos = nullptr, *d_argmax = nullptr;
    int *topk_ids = nullptr; float *topk_vals = nullptr;
    int8_t *aq_h = nullptr, *aq_o = nullptr, *aq_ff = nullptr, *aq_fc = nullptr;
    float2 *ads_h = nullptr, *ads_o = nullptr, *ads_ff = nullptr, *ads_fc = nullptr;
    float *as_h = nullptr, *au_h = nullptr, *as_o = nullptr, *au_o = nullptr;
    float *as_ff = nullptr, *au_ff = nullptr, *as_fc = nullptr, *au_fc = nullptr;
    double *d_invf = nullptr;
    int *h_args = nullptr; // pinned small host buffer

    // drafter scratch (only allocated when dflash loaded)
    half *fc_act = nullptr;   // [tmax][DF_FC_K]
    float *fc_y = nullptr;    // [tmax][E]
    half *c_half = nullptr;   // [tmax][E]
    float *dkproj = nullptr, *dvproj = nullptr; // [tmax][DF_DKV]
    float *df_x = nullptr, *df_norm_f = nullptr;
    half *df_norm_h = nullptr, *df_conv16 = nullptr;
    uint16_t *df_norm_bf = nullptr;
    float *df_q = nullptr, *df_k = nullptr, *df_v = nullptr;
    half *df_q16 = nullptr, *df_ks = nullptr, *df_vs = nullptr, *df_attn16 = nullptr;
    float *df_o = nullptr, *df_ff_inp = nullptr;
    float *df_gg = nullptr, *df_uu = nullptr, *df_down = nullptr;
    half *df_sw16 = nullptr;
    float *df_dyn_a = nullptr, *df_dyn_m = nullptr;
    float *df_hid = nullptr, *df_hp = nullptr;
    half *df_hid_h = nullptr; uint16_t* df_hid_bf = nullptr;
    float *df_logits = nullptr; // [15][VOCAB]
    int *df_cand = nullptr; float *df_unary = nullptr, *df_scores = nullptr;
    int *df_anchor = nullptr, *df_pos0 = nullptr;
    half *df_kctx = nullptr, *df_vctx = nullptr; // [DF_NL][DF_NKV][WIN][HD]
    void *h_draft = nullptr; // pinned host: cand[240] + scores[3840]
    int *h_draft_i = nullptr; float *h_draft_f = nullptr;

    // state snapshot for multi-mode measurements (KV, feature ring, drafter context, logits row 0)
    uint8_t* snap_kg = nullptr; uint8_t* snap_vg = nullptr;
    uint8_t* snap_kl = nullptr; uint8_t* snap_vl = nullptr;
    uint8_t* snap_feat = nullptr;
    uint8_t* snap_dfk = nullptr; uint8_t* snap_dfv = nullptr;
    float* snap_logits = nullptr;
    size_t snap_bytes = 0;

    // graphs
    std::map<int, cudaGraphExec_t> g_dec;
    cudaGraphExec_t g_draft = nullptr;
    size_t last_nodes = 0;

    Engine() {}
    ~Engine();
    void init(int ctx_cap_, bool spec, const char* model_path, const char* dflash_path);
    void alloc_target();
    void alloc_drafter();
    void load_weights(const char* path, bool draft);
    void capture_decode(int R);
    void capture_draft();
    void snapshot_save();
    void snapshot_load();
    void snapshot_free();
    void launch_target(int R, int pos0, const int* toks);
    void prefill(const int* toks, int N, int pos0);
    void commit_kv(int pos0, int kept);
    void inject_draft(int base, int m);
    void enqueue_forward(int T, int bn, bool prefill, bool want_logits, bool tap);
    void enqueue_draft();
    void launch_draft(int anchor, int pos0, int* cand_out, float* scores_out);
    void sync() { CK(cudaStreamSynchronize(st)); }
};

// host sampler helpers shared by CLI
struct SamplerCfg {
    float temp = 0.f;
    int top_k = 20;
    float top_p = 0.95f;
    uint64_t seed = 11;
};
struct HostDist {
    std::vector<int> id;
    std::vector<double> p;
};
void launch_topk_rows(float* L, int stride, int nrows, int K, int* ids, float* vals, int consume, cudaStream_t st);
void launch_argmax_rows(const float* L, int stride, int nrows, int* out, cudaStream_t st);

void finish_probs(const SamplerCfg& c, const float* vals, int K, std::vector<double>& p);
void make_dist(const SamplerCfg& c, const int* ids, const float* vals, int K, HostDist& D);
int draw_dist(const HostDist& D, std::mt19937_64& rng);
int run_egpu_worker(Engine& e, const char* role, const char* socket_path);

} // namespace muse
