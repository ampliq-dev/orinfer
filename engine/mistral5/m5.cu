// m5.cu — Mistral 5 Nano engine: whole-token CUDA graph, exact fp32-activation kernels, MTP block.
#include "m5_kernels.cuh"
#include "m5_model.h"

#include <chrono>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <random>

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
constexpr size_t GDN_S_ELEMS = (size_t) GDN_H * GDN_QK_D * GDN_V_D;
constexpr size_t GDN_HIST_ELEMS = (size_t) GDN_CH * 3;

struct Buf {
    int *tok = nullptr, *pos = nullptr, *argmax = nullptr;
    float *streams = nullptr, *streams_in = nullptr;
    float *xnorm = nullptr, *xnorm2 = nullptr, *rx = nullptr, *u = nullptr, *u2 = nullptr, *h_out = nullptr;
    float *logits = nullptr;
    float *gdn_qkv = nullptr, *gdn_conv = nullptr, *gdn_gate = nullptr, *gdn_decay = nullptr, *gdn_beta = nullptr, *gdn_o = nullptr;
    float *att_buf = nullptr, *att_o = nullptr, *idx_qin = nullptr, *idx_q = nullptr, *idx_kraw = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    float *rlogits = nullptr, *latent = nullptr, *acc = nullptr, *rnorm = nullptr, *routed = nullptr, *shared = nullptr, *moe_h = nullptr;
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
    int *h_tok = nullptr, *h_pos = nullptr;
};

struct Engine {
    Model m;
    cudaStream_t st = nullptr;
    int max_ctx = 4096;
    Buf b;
    std::vector<LayerState> ls;
    float *mtp_kvk = nullptr, *mtp_kvv = nullptr, *mtp_idxk = nullptr;
    std::vector<int> gdn_layers;      // layer ids
    std::vector<int> attn_layers;
    cudaGraphExec_t g_plain = nullptr;
    bool verbose = true;
    int mtp_pos_host = 0;

    void alloc_all() {
        const int R = RMAX;
        const size_t n22 = (size_t) R * HC * E;
        b.tok = dalloc<int>(R); b.pos = dalloc<int>(R); b.argmax = dalloc<int>(R);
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
        b.moe_ids = dalloc<int>((size_t) R * TOPK); b.moe_wts = dalloc<float>((size_t) R * TOPK);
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
        b.snap_S = dalloc<float>((size_t) gdn_layers.size() * GDN_S_ELEMS);
        b.snap_hist = dalloc<float>((size_t) gdn_layers.size() * GDN_HIST_ELEMS);
        M5_CK(cudaMallocHost(&b.h_tok, RMAX * sizeof(int)));
        M5_CK(cudaMallocHost(&b.h_pos, RMAX * sizeof(int)));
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

    void init(const char* path, int ctx, uint64_t mask = ALL_LAYERS) {
        max_ctx = ctx;
        M5_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        auto t0 = std::chrono::steady_clock::now();
        load_model(path, m, mask, 1);
        alloc_all();
        reset_state();
        if (verbose) {
            double kb = 0;
            for (int il : attn_layers) kb += 3.0 * max_ctx * (2 * ATT_KVD + IDX_D) * 4;
            if (m.has_mtp) kb += (double) max_ctx * (2 * ATT_KVD + IDX_D) * 4;
            printf("state: %.1f MB KV (ctx %d) + %.1f MB GDN, total %.2f GiB weights; load+alloc %.1f s\n",
                   kb / 1e6, max_ctx, gdn_layers.size() * (GDN_S_ELEMS + GDN_HIST_ELEMS) * 4.0 / 1e6,
                   m.arena_bytes / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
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
    void forward_body() {
        k_embed<<<R, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], b.tok, R, b.streams);
        for (int il = 0; il < NL; ++il) {
            const Layer& l = m.L[il];
            if (l.ffn == 2) {
                const int n = R * HC * E;
                k_copy_streams<<<(n + 255) / 256, 256, 0, st>>>(b.streams, b.streams_in, n);
            }
            k_wr_read_rms<<<R, 256, 0, st>>>(b.streams, l.hc_attn.read, l.attn_norm, EPS, R, b.xnorm);
            if (!l.attn) {
                k_gemv_bf16<R><<<(GDN_QD + 3) / 4, 128, 0, st>>>(l.gdn.q.p[0], b.xnorm, E, b.gdn_qkv, GDN_CH, E, GDN_QD, EPI_NONE);
                k_gemv_bf16<R><<<(GDN_KD + 3) / 4, 128, 0, st>>>(l.gdn.k.p[0], b.xnorm, E, b.gdn_qkv + GDN_QD, GDN_CH, E, GDN_KD, EPI_NONE);
                k_gemv_bf16<R><<<(GDN_VD + 3) / 4, 128, 0, st>>>(l.gdn.v.p[0], b.xnorm, E, b.gdn_qkv + GDN_QD + GDN_KD, GDN_CH, E, GDN_VD, EPI_NONE);
                k_gemv_bf16<R><<<(GDN_H + 3) / 4, 128, 0, st>>>(l.gdn.decay.p[0], b.xnorm, E, b.gdn_decay, GDN_H, E, GDN_H, EPI_NONE);
                k_gemv_bf16<R><<<(GDN_BETA + 3) / 4, 128, 0, st>>>(l.gdn.beta.p[0], b.xnorm, E, b.gdn_beta, GDN_BETA, E, GDN_BETA, EPI_NONE);
                k_gemv_bf16<R><<<(GDN_OUT + 3) / 4, 128, 0, st>>>(l.gdn.gate.p[0], b.xnorm, E, b.gdn_gate, GDN_OUT, E, GDN_OUT, EPI_NONE);
                k_gdn_conv<<<(GDN_CH + 255) / 256, 256, 0, st>>>(b.gdn_qkv, l.gdn.q_conv, l.gdn.k_conv, l.gdn.v_conv, ls[il].hist, b.gdn_conv, R);
                k_gdn_l2norm<<<(R * 96 + 3) / 4, 128, 0, st>>>(b.gdn_conv, R);
                k_gdn_delta<<<GDN_H, 256, 0, st>>>(b.gdn_conv, b.gdn_gate, b.gdn_decay, b.gdn_beta, l.gdn.a, l.gdn.dt_bias,
                                                   l.gdn.o_norm, ls[il].S, b.gdn_o, R);
                k_gemv_bf16<R><<<(E + 3) / 4, 128, 0, st>>>(l.gdn.out.p[0], b.gdn_o, GDN_OUT, b.u, E, GDN_OUT, E, EPI_NONE);
                k_wr_write<<<R, 256, 0, st>>>(b.streams, b.u, l.hc_attn.write, l.hc_attn.retain, R);
            } else {
                k_gemv_bf16<R><<<(ATT_QD + 3) / 4, 128, 0, st>>>(l.att.q.p[0], b.xnorm, E, b.att_buf, ATT_QD + 2 * ATT_KVD, E, ATT_QD, EPI_NONE);
                k_gemv_bf16<R><<<(ATT_KVD + 3) / 4, 128, 0, st>>>(l.att.k.p[0], b.xnorm, E, b.att_buf + ATT_QD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
                k_gemv_bf16<R><<<(ATT_KVD + 3) / 4, 128, 0, st>>>(l.att.v.p[0], b.xnorm, E, b.att_buf + ATT_QD + ATT_KVD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
                k_layernorm_wb<<<R, 256, 0, st>>>(b.xnorm, l.att.idx_q_norm, l.att.idx_q_norm_b, IDX_EPS, E, R, b.idx_qin);
                k_gemv_bf16<R><<<(IDX_H * IDX_D + 3) / 4, 128, 0, st>>>(l.att.idx_wq.p[0], b.idx_qin, E, b.idx_q, IDX_H * IDX_D, E, IDX_H * IDX_D, EPI_NONE);
                k_gemv_bf16<R><<<(IDX_D + 3) / 4, 128, 0, st>>>(l.att.idx_wk.p[0], b.xnorm, E, b.idx_kraw, IDX_D, E, IDX_D, EPI_NONE);
                k_gemv_bf16<R><<<(IDX_H + 3) / 4, 128, 0, st>>>(l.att.idx_w.p[0], b.xnorm, E, b.idx_w, IDX_H, E, IDX_H, EPI_NONE);
                k_layernorm_wb<<<R, 256, 0, st>>>(b.idx_kraw, l.att.idx_k_norm, l.att.idx_k_norm_b, IDX_EPS, IDX_D, R, b.idx_k);
                for (int r = 0; r < R; ++r) {
                    k_kv_store<<<1, 256, 0, st>>>(b.att_buf + (size_t) r * (ATT_QD + 2 * ATT_KVD), b.idx_k + (size_t) r * IDX_D,
                                                  b.pos + r, ls[il].kvk, ls[il].kvv, ls[il].idxk);
                    k_attn_dense<<<ATT_H, 32, 0, st>>>(b.att_buf + (size_t) r * (ATT_QD + 2 * ATT_KVD), ls[il].kvk, ls[il].kvv,
                                                       b.pos + r, b.att_o + (size_t) r * ATT_QD);
                }
                k_gemv_bf16<R><<<(E + 3) / 4, 128, 0, st>>>(l.att.out.p[0], b.att_o, ATT_QD, b.u, E, ATT_QD, E, EPI_NONE);
                k_wr_write<<<R, 256, 0, st>>>(b.streams, b.u, l.hc_attn.write, l.hc_attn.retain, R);
            }
            if (l.ffn > 0) {
                k_wr_read_rms<<<R, 256, 0, st>>>(b.streams, l.hc_ffn.read, l.ffn_norm, EPS, R, b.xnorm);
                if (l.ffn == 1) {
                    k_gemv_bf16<R><<<(FF_DENSE + 3) / 4, 128, 0, st>>>(l.ffn_up.p[0], b.xnorm, E, b.ffn_h, FF_DENSE, E, FF_DENSE, EPI_SQRELU);
                    k_gemv_bf16<R><<<(E + 3) / 4, 128, 0, st>>>(l.ffn_down.p[0], b.ffn_h, FF_DENSE, b.u2, E, FF_DENSE, E, EPI_NONE);
                    k_wr_write<<<R, 256, 0, st>>>(b.streams, b.u2, l.hc_ffn.write, l.hc_ffn.retain, R);
                } else {
                    k_wr_read_rms<<<R, 256, 0, st>>>(b.streams_in, l.hc_moe.read, l.pre_exp_norm, EPS, R, b.rx);
                    k_gemv_bf16<R><<<(NEXP + 3) / 4, 128, 0, st>>>(l.moe.gate_inp.p[0], b.rx, E, b.rlogits, NEXP, E, NEXP, EPI_NONE);
                    k_router_topk<<<R, 256, 0, st>>>(b.rlogits, l.moe.exp_b, R, b.moe_ids, b.moe_wts);
                    k_gemv_bf16<R><<<(LD + 3) / 4, 128, 0, st>>>(l.moe.latent_down.p[0], b.rx, E, b.latent, LD, E, LD, EPI_NONE);
                    k_moe_up<<<dim3((FF_EXP + 3) / 4, R), 128, 0, st>>>((const uint8_t*) l.moe.up_exps.p[0], (const uint8_t*) l.moe.up_exps.p[1],
                                                                         b.latent, b.moe_ids, R, b.moe_h);
                    k_moe_down<<<dim3((LD + 3) / 4, R), 128, 0, st>>>((const uint8_t*) l.moe.down_exps.p[0], (const uint8_t*) l.moe.down_exps.p[1],
                                                                       b.moe_h, b.moe_ids, b.moe_wts, R, b.acc);
                    k_rmsnorm<<<R, 256, 0, st>>>(b.acc, l.moe.routed_norm, EPS, LD, R, b.rnorm);
                    k_gemv_bf16<R><<<(E + 3) / 4, 128, 0, st>>>(l.moe.latent_up.p[0], b.rnorm, LD, b.u2, E, LD, E, EPI_NONE);
                    k_gemv_bf16<R><<<(FF_EXP + 3) / 4, 128, 0, st>>>(l.moe.up_shexp.p[0], b.xnorm, E, b.ffn_h, FF_EXP, E, FF_EXP, EPI_SQRELU);
                    k_gemv_bf16<R><<<(E + 3) / 4, 128, 0, st>>>(l.moe.down_shexp.p[0], b.ffn_h, FF_EXP, b.u2, E, FF_EXP, E, EPI_ADD);
                    k_wr_write<<<R, 256, 0, st>>>(b.streams, b.u2, l.hc_ffn.write, l.hc_ffn.retain, R);
                }
            }
        }
        k_wr_read_rms<<<R, 256, 0, st>>>(b.streams, m.out_hc.read, m.out_norm, EPS, R, b.h_out);
        k_gemv_bf16<R><<<(VOCAB + 3) / 4, 128, 0, st>>>((const uint16_t*) m.head.p[0], b.h_out, E, b.logits, VOCAB, E, VOCAB, EPI_NONE);
        for (int r = 0; r < R; ++r)
            k_argmax<<<1, 256, 0, st>>>(b.logits + (size_t) r * VOCAB, VOCAB, b.argmax + r);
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

    void logits_to_host(float* dst, int row = 0) {
        M5_CK(cudaMemcpy(dst, b.logits + (size_t) row * VOCAB, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
    }
    int argmax_to_host(int row = 0) {
        int v = -1;
        M5_CK(cudaMemcpy(&v, b.argmax + row, 4, cudaMemcpyDeviceToHost));
        return v;
    }

    // ------------------------------------------------------------------ MTP block (single row)
    void mtp_copy_hidden(int hrow) {
        // copy h_out row into mtp_hin (device-to-device)
        M5_CK(cudaMemcpyAsync(b.mtp_hin, b.h_out + (size_t) hrow * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st));
    }
    // full draft (with head -> argmax) or append-only (write KV/idx key, advance mtp_pos)
    void launch_mtp(bool append_only) {
        const Mtp& M = m.mtp;
        if (!M.present) { fprintf(stderr, "MTP block not loaded\n"); exit(1); }
        k_embed_row<<<1, 256, 0, st>>>((const uint16_t*) m.tok_embd.p[0], b.mtp_tok, b.mtp_e);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_e, M.enorm, EPS, E, 1, b.mtp_e);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_hin, M.hnorm, EPS, E, 1, b.mtp_hn);
        k_concat2<<<1, 256, 0, st>>>(b.mtp_e, b.mtp_hn, b.mtp_cat);
        k_gemv_bf16<1><<<(E + 3) / 4, 128, 0, st>>>(M.eh_proj.p[0], b.mtp_cat, 2 * E, b.mtp_x, E, 2 * E, E, EPI_NONE);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.attn_norm, EPS, E, 1, b.mtp_xn);
        // K/V projections
        k_gemv_bf16<1><<<(ATT_KVD + 3) / 4, 128, 0, st>>>(M.att.k.p[0], b.mtp_xn, E, b.mtp_attbuf + ATT_QD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
        k_gemv_bf16<1><<<(ATT_KVD + 3) / 4, 128, 0, st>>>(M.att.v.p[0], b.mtp_xn, E, b.mtp_attbuf + ATT_QD + ATT_KVD, ATT_QD + 2 * ATT_KVD, E, ATT_KVD, EPI_NONE);
        k_gemv_bf16<1><<<(IDX_D + 3) / 4, 128, 0, st>>>(M.att.idx_wk.p[0], b.mtp_xn, E, b.mtp_idxkraw, IDX_D, E, IDX_D, EPI_NONE);
        k_layernorm_wb<<<1, 256, 0, st>>>(b.mtp_idxkraw, M.att.idx_k_norm, M.att.idx_k_norm_b, IDX_EPS, IDX_D, 1, b.mtp_idxk);
        k_kv_store<<<1, 256, 0, st>>>(b.mtp_attbuf, b.mtp_idxk, b.d_mtp_pos, mtp_kvk, mtp_kvv, mtp_idxk);
        if (append_only) {
            k_mtp_inc_pos<<<1, 1, 0, st>>>(b.d_mtp_pos);
            return;
        }
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.pre_exp_norm, EPS, E, 1, b.mtp_rx);
        k_gemv_bf16<1><<<(ATT_QD + 3) / 4, 128, 0, st>>>(M.att.q.p[0], b.mtp_xn, E, b.mtp_attbuf, ATT_QD + 2 * ATT_KVD, E, ATT_QD, EPI_NONE);
        k_gemv_bf16<1><<<(IDX_H + 3) / 4, 128, 0, st>>>(M.att.idx_w.p[0], b.mtp_xn, E, b.mtp_idxw, IDX_H, E, IDX_H, EPI_NONE);
        k_layernorm_wb<<<1, 256, 0, st>>>(b.mtp_xn, M.att.idx_q_norm, M.att.idx_q_norm_b, IDX_EPS, E, 1, b.mtp_idxqin);
        k_gemv_bf16<1><<<(IDX_H * IDX_D + 3) / 4, 128, 0, st>>>(M.att.idx_wq.p[0], b.mtp_idxqin, E, b.mtp_idxq, IDX_H * IDX_D, E, IDX_H * IDX_D, EPI_NONE);
        k_attn_dense<<<ATT_H, 32, 0, st>>>(b.mtp_attbuf, mtp_kvk, mtp_kvv, b.d_mtp_pos, b.mtp_atto);
        k_gemv_bf16<1><<<(E + 3) / 4, 128, 0, st>>>(M.att.out.p[0], b.mtp_atto, ATT_QD, b.mtp_y, E, ATT_QD, E, EPI_NONE);
        k_add_inplace<<<1, 256, 0, st>>>(b.mtp_x, b.mtp_y, E);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.ffn_norm, EPS, E, 1, b.mtp_xn);
        // MoE
        k_gemv_bf16<1><<<(NEXP + 3) / 4, 128, 0, st>>>(M.moe.gate_inp.p[0], b.mtp_rx, E, b.mtp_rlogits, NEXP, E, NEXP, EPI_NONE);
        k_router_topk<<<1, 256, 0, st>>>(b.mtp_rlogits, M.moe.exp_b, 1, b.mtp_ids, b.mtp_wts);
        k_gemv_bf16<1><<<(LD + 3) / 4, 128, 0, st>>>(M.moe.latent_down.p[0], b.mtp_rx, E, b.mtp_latent, LD, E, LD, EPI_NONE);
        k_moe_up<<<dim3((FF_EXP + 3) / 4, 1), 128, 0, st>>>((const uint8_t*) M.moe.up_exps.p[0], (const uint8_t*) M.moe.up_exps.p[1],
                                                            b.mtp_latent, b.mtp_ids, 1, b.mtp_hall);
        k_moe_down<<<dim3((LD + 3) / 4, 1), 128, 0, st>>>((const uint8_t*) M.moe.down_exps.p[0], (const uint8_t*) M.moe.down_exps.p[1],
                                                           b.mtp_hall, b.mtp_ids, b.mtp_wts, 1, b.mtp_acc);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_acc, M.moe.routed_norm, EPS, LD, 1, b.mtp_rnorm);
        k_gemv_bf16<1><<<(E + 3) / 4, 128, 0, st>>>(M.moe.latent_up.p[0], b.mtp_rnorm, LD, b.mtp_routed, E, LD, E, EPI_NONE);
        k_gemv_bf16<1><<<(FF_EXP + 3) / 4, 128, 0, st>>>(M.moe.up_shexp.p[0], b.mtp_xn, E, b.mtp_ffn_h, FF_EXP, E, FF_EXP, EPI_SQRELU);
        k_gemv_bf16<1><<<(E + 3) / 4, 128, 0, st>>>(M.moe.down_shexp.p[0], b.mtp_ffn_h, FF_EXP, b.mtp_shared, E, FF_EXP, E, EPI_NONE);
        k_add_f32<<<(E + 255) / 256, 256, 0, st>>>(b.mtp_routed, b.mtp_shared, b.mtp_y, E);
        k_add_inplace<<<1, 256, 0, st>>>(b.mtp_x, b.mtp_y, E);
        k_rmsnorm<<<1, 256, 0, st>>>(b.mtp_x, M.shared_head_norm, EPS, E, 1, b.mtp_xn);
        k_gemv_bf16<1><<<(VOCAB + 3) / 4, 128, 0, st>>>((const uint16_t*) m.head.p[0], b.mtp_xn, E, b.mtp_logits, VOCAB, E, VOCAB, EPI_NONE);
        k_argmax<<<1, 256, 0, st>>>(b.mtp_logits, VOCAB, b.mtp_argmax);
        k_mtp_inc_pos<<<1, 1, 0, st>>>(b.d_mtp_pos);
    }
};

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
    bool load_only = false, use_graph = false, want_spec = false;
    uint64_t mask = ALL_LAYERS;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { fprintf(stderr, "missing arg for %s\n", a); exit(1); } return argv[++i]; };
        if (!strcmp(a, "--model") || !strcmp(a, "-m")) model = next();
        else if (!strcmp(a, "--ctx")) ctx = atoi(next());
        else if (!strcmp(a, "--tokens")) tokfile = next();
        else if (!strcmp(a, "--tokens-csv")) prompt = parse_csv(next());
        else if (!strcmp(a, "--logits-out")) logits_out = next();
        else if (!strcmp(a, "--gen")) gen = atoi(next());
        else if (!strcmp(a, "--bench")) bench = atoi(next());
        else if (!strcmp(a, "--depth")) depth = atoi(next());
        else if (!strcmp(a, "--load-only")) load_only = true;
        else if (!strcmp(a, "--graph")) use_graph = true;
        else if (!strcmp(a, "--spec")) want_spec = true;
        else if (!strcmp(a, "--layers")) mask = strtoull(next(), nullptr, 0);
        else { fprintf(stderr, "unknown arg %s\n", a); return 1; }
    }
    if (model.empty()) { fprintf(stderr, "usage: nc --model PATH [--ctx N] --tokens FILE | --tokens-csv LIST ...\n"); return 1; }
    Engine e;
    e.init(model.c_str(), ctx, mask);
    if (load_only) return 0;
    if (!tokfile.empty()) prompt = read_tokens_file(tokfile);
    if (prompt.empty()) { fprintf(stderr, "no prompt tokens (--tokens/--tokens-csv)\n"); return 1; }
    if (prompt.size() > (size_t) ctx) { fprintf(stderr, "prompt longer than ctx\n"); return 1; }
    e.reset_state();
    if (!logits_out.empty()) {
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
    if (gen > 0) {
        std::vector<float> lg(VOCAB);
        int pos = 0;
        printf("tokens:");
        for (size_t i = 0; i < prompt.size(); ++i) {
            e.b.h_tok[0] = prompt[i]; e.b.h_pos[0] = pos++;
            M5_CK(cudaMemcpyAsync(e.b.tok, e.b.h_tok, 4, cudaMemcpyHostToDevice, e.st));
            M5_CK(cudaMemcpyAsync(e.b.pos, e.b.h_pos, 4, cudaMemcpyHostToDevice, e.st));
            e.run_forward(1);
            M5_CK(cudaStreamSynchronize(e.st));
        }
        int last = prompt.empty() ? 1 : prompt.back();
        for (int i = 0; i < gen; ++i) {
            e.b.h_tok[0] = last; e.b.h_pos[0] = pos++;
            M5_CK(cudaMemcpyAsync(e.b.tok, e.b.h_tok, 4, cudaMemcpyHostToDevice, e.st));
            M5_CK(cudaMemcpyAsync(e.b.pos, e.b.h_pos, 4, cudaMemcpyHostToDevice, e.st));
            e.run_forward(1);
            M5_CK(cudaStreamSynchronize(e.st));
            int am = e.argmax_to_host();
            printf(" %d", am);
            fflush(stdout);
            last = am;
        }
        printf("\n");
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
        e.step_plain(prompt[0], pos++);
        M5_CK(cudaStreamSynchronize(e.st));
        M5_CK(cudaEventRecord(ev0, e.st));
        for (int i = 0; i < bench; ++i) e.step_plain(prompt[0], pos++);
        M5_CK(cudaEventRecord(ev1, e.st));
        M5_CK(cudaEventSynchronize(ev1));
        float ms = 0; M5_CK(cudaEventElapsedTime(&ms, ev0, ev1));
        printf("decode: %d tokens in %.2f ms -> %.2f tok/s (%.3f ms/token)\n", bench, ms, bench * 1000.0 / ms, ms / bench);
        return 0;
    }
    fprintf(stderr, "nothing to do\n");
    return 1;
}
