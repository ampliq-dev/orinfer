// muse_engine.cu — host implementation for Muse Glimmer 1.5 30B (text) + DFlash2 drafter.
#include "muse_engine.h"
#include "muse_kernels.cuh"
#include "../core/gguf.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

namespace muse {


template <class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

static uint8_t* load_data_region(const char* path, const gguf::File& gf, cudaStream_t st, size_t& out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    const uint64_t fsz = (uint64_t) ftell(f);
    if (fsz < gf.data_start) { fprintf(stderr, "bad gguf size\n"); exit(1); }
    out_bytes = (size_t) (fsz - gf.data_start);
    uint8_t* d = nullptr;
    CK(cudaMalloc(&d, out_bytes));
    const size_t CH = 64ull << 20;
    std::vector<uint8_t> buf(CH);
    fseek(f, (long) gf.data_start, SEEK_SET);
    size_t off = 0;
    while (off < out_bytes) {
        const size_t n = std::min(CH, out_bytes - off);
        if (fread(buf.data(), 1, n, f) != n) { fprintf(stderr, "short read %s\n", path); exit(1); }
        CK(cudaMemcpyAsync(d + off, buf.data(), n, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        off += n;
    }
    fclose(f);
    return d;
}

// Compact loader for an eGPU worker: keep only token_embd (prefix) or output head
// (suffix) plus the GGUF tensors of layers [first,last). The original small loader
// maps every tensor by file offset; after this function gf's offsets and data_start
// describe the compact device arena instead.
static uint8_t* load_selected_region(const char* path, gguf::File& gf, cudaStream_t st, size_t& out_bytes,
                                     int first, int last, bool load_embedding, bool load_head) {
    struct Item { std::string name; uint64_t orig; uint64_t bytes; };
    std::vector<Item> items;
    size_t total = 0;
    for (auto it = gf.tensors.begin(); it != gf.tensors.end();) {
        const std::string& n = it->first;
        bool keep = false;
        if (n == "token_embd.weight") keep = load_embedding;
        else if (n == "output.weight" || n == "output_norm.weight") keep = load_head;
        else if (n.rfind("blk.", 0) == 0) {
            size_t dot = n.find('.', 4);
            if (dot != std::string::npos) {
                int il = atoi(n.substr(4, dot - 4).c_str());
                keep = il >= first && il < last;
            }
        }
        if (!keep) {
            it = gf.tensors.erase(it);
            continue;
        }
        const size_t noff = (total + 255) & ~size_t(255);
        items.push_back({n, it->second.offset, it->second.bytes});
        it->second.offset = noff;
        total = noff + it->second.bytes;
        ++it;
    }
    if (total == 0) { fprintf(stderr, "muse partial loader selected no tensors\n"); exit(1); }
    gf.data_start = 0;
    out_bytes = total;
    uint8_t* d = nullptr;
    CK(cudaMalloc(&d, total));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open gguf partial"); exit(1); }
    const size_t CH = 64ull << 20;
    std::vector<uint8_t> buf(CH);
    for (const auto& item : items) {
        const auto& nt = gf.get(item.name);
        size_t done = 0;
        while (done < item.bytes) {
            const size_t n = std::min(CH, (size_t) (item.bytes - done));
            ssize_t r = pread(fd, buf.data(), n, (off_t) (item.orig + done));
            if (r <= 0) { fprintf(stderr, "gguf partial read failed for %s\n", item.name.c_str()); exit(1); }
            CK(cudaMemcpyAsync(d + nt.offset + done, buf.data(), (size_t) r, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));
            done += (size_t) r;
        }
    }
    close(fd);
    fprintf(stderr, "muse partial arena: %.3f GiB, %zu/%llu tensors, layers [%d,%d)\n",
            total / (double) (1ull << 30), items.size(), (unsigned long long) gf.tensors.size(), first, last);
    return d;
}

static const uint8_t* tptr(const gguf::File& gf, const uint8_t* base, const std::string& name,
                           uint32_t ty, int64_t k, int64_t rows) {
    const auto& t = gf.get(name);
    if (t.type != ty) {
        fprintf(stderr, "tensor %s: type %u, expected %u\n", name.c_str(), t.type, ty);
        exit(1);
    }
    if (k >= 0) {
        if (t.ne.size() != 2 || (int64_t) t.ne[0] != k || (int64_t) t.ne[1] != rows) {
            fprintf(stderr, "tensor %s: dims mismatch\n", name.c_str());
            exit(1);
        }
    } else {
        uint64_t n = 1;
        for (auto d : t.ne) n *= d;
        if ((int64_t) n != rows) { fprintf(stderr, "tensor %s: count mismatch (%llu vs %lld)\n", name.c_str(), (unsigned long long) n, (long long) rows); exit(1); }
    }
    return base + (t.offset - gf.data_start);
}

void Engine::load_weights(const char* path, bool draft) {
    gguf::File gf(path);
    size_t bytes = 0;
    if (!draft) {
        if (!gf.str.count("general.architecture") || gf.str["general.architecture"] != "muse-glimmer") {
            fprintf(stderr, "not a muse-glimmer GGUF: %s\n", path); exit(1);
        }
        if ((int) gf.num["muse-glimmer.block_count"] != NL || (int) gf.num["muse-glimmer.embedding_length"] != E ||
            (int) gf.num["muse-glimmer.feed_forward_length"] != FF || (int) gf.num["muse-glimmer.attention.head_count"] != NH ||
            (int) gf.num["muse-glimmer.attention.head_count_kv"] != NKV || (int) gf.num["muse-glimmer.attention.key_length"] != HD) {
            fprintf(stderr, "muse-glimmer: unexpected hyper-parameters\n"); exit(1);
        }
        const bool partial = first_layer != 0 || last_layer != NL || external_x || skip_head;
        wbase = partial ? load_selected_region(path, gf, st, bytes, first_layer, last_layer,
                                               !external_x, !skip_head)
                        : load_data_region(path, gf, st, bytes);
        wbytes = bytes;
        const uint8_t* b = wbase;
        if (!external_x) m.tok_embd = tptr(gf, b, "token_embd.weight", gguf::Q4_K, E, VOCAB);
        if (!skip_head) {
            m.output = tptr(gf, b, "output.weight", gguf::Q4_K, E, VOCAB);
            m.output_norm = (const float*) tptr(gf, b, "output_norm.weight", gguf::F32, -1, E);
        }
        for (int il = first_layer; il < last_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            LayerW& l = m.L[il];
            l.attn_norm = (const float*) tptr(gf, b, p + "attn_norm.weight", gguf::F32, -1, E);
            l.post_attn_norm = (const float*) tptr(gf, b, p + "post_attention_norm.weight", gguf::F32, -1, E);
            l.ffn_norm = (const float*) tptr(gf, b, p + "ffn_norm.weight", gguf::F32, -1, E);
            l.post_ffw_norm = (const float*) tptr(gf, b, p + "post_ffw_norm.weight", gguf::F32, -1, E);
            l.q_norm = (const float*) tptr(gf, b, p + "attn_q_norm.weight", gguf::F32, -1, HD);
            l.k_norm = (const float*) tptr(gf, b, p + "attn_k_norm.weight", gguf::F32, -1, HD);
            l.wq = tptr(gf, b, p + "attn_q.weight", gguf::Q4_K, E, DQ);
            l.wk = tptr(gf, b, p + "attn_k.weight", gguf::Q4_K, E, DKV);
            l.wv = tptr(gf, b, p + "attn_v.weight", gguf::Q4_K, E, DKV);
            l.wgate = tptr(gf, b, p + "attn_gate.weight", gguf::Q4_K, E, DQ);
            l.wo = tptr(gf, b, p + "attn_output.weight", gguf::Q4_K, DQ, E);
            l.wff_gate = tptr(gf, b, p + "ffn_gate.weight", gguf::Q4_K, E, FF);
            l.wff_up = tptr(gf, b, p + "ffn_up.weight", gguf::Q4_K, E, FF);
            l.wff_down = tptr(gf, b, p + "ffn_down.weight", gguf::Q4_K, FF, E);
        }
        fprintf(stderr, "muse: loaded %s, data %.2f GiB\n", path, bytes / (double) (1ull << 30));
    } else {
        if (!gf.str.count("general.architecture") || gf.str["general.architecture"] != "dflash") {
            fprintf(stderr, "not a dflash GGUF: %s\n", path); exit(1);
        }
        if ((int) gf.num["dflash.block_count"] != DF_NL || (int) gf.num["dflash.embedding_length"] != E ||
            (int) gf.num["dflash.feed_forward_length"] != DF_FF || (int) gf.num["dflash.attention.head_count"] != DF_NH ||
            (int) gf.num["dflash.attention.head_count_kv"] != DF_NKV || (int) gf.num["dflash.block_size"] != DF_B ||
            (int) gf.num["dflash.selector_rank"] != DF_RANK || (int) gf.num["dflash.selector_top_k"] != DF_TOPK ||
            (int) gf.num["dflash.conv_kernel_size"] != 2 || (int) gf.num["dflash.conv_group_size"] != 16) {
            fprintf(stderr, "dflash: unexpected hyper-parameters\n"); exit(1);
        }
        dwbase = load_data_region(path, gf, st, bytes);
        dwbytes = bytes;
        const uint8_t* b = dwbase;
        dw.fc = tptr(gf, b, "fc.weight", gguf::Q4_K, DF_FC_K, E);
        dw.enc_output_norm = (const float*) tptr(gf, b, "enc.output_norm.weight", gguf::F32, -1, E);
        dw.output_norm = (const float*) tptr(gf, b, "output_norm.weight", gguf::F32, -1, E);
        dw.sel_hidden = (const uint16_t*) tptr(gf, b, "selector_hidden.weight", gguf::BF16, E, DF_RANK);
        dw.sel_prev = (const uint16_t*) tptr(gf, b, "selector_predecessor.weight", gguf::BF16, DF_RANK, VOCAB);
        dw.sel_next = (const uint16_t*) tptr(gf, b, "selector_successor.weight", gguf::BF16, DF_RANK, VOCAB);
        for (int l = 0; l < DF_NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            DfLayerW& d = dw.L[l];
            d.attn_norm = (const float*) tptr(gf, b, p + "attn_norm.weight", gguf::F32, -1, E);
            d.ffn_norm = (const float*) tptr(gf, b, p + "ffn_norm.weight", gguf::F32, -1, E);
            d.q_norm = (const float*) tptr(gf, b, p + "attn_q_norm.weight", gguf::F32, -1, HD);
            d.k_norm = (const float*) tptr(gf, b, p + "attn_k_norm.weight", gguf::F32, -1, HD);
            d.attn_conv_base = (const float*) tptr(gf, b, p + "attn_conv_base", gguf::F32, -1, 4 * E);
            d.ffn_conv_base = (const float*) tptr(gf, b, p + "ffn_conv_base", gguf::F32, -1, 4 * E);
            d.attn_conv_proj = (const uint16_t*) tptr(gf, b, p + "attn_conv_proj.weight", gguf::BF16, E, DF_CONV_ROWS);
            d.ffn_conv_proj = (const uint16_t*) tptr(gf, b, p + "ffn_conv_proj.weight", gguf::BF16, E, DF_CONV_ROWS);
            d.wq = tptr(gf, b, p + "attn_q.weight", gguf::Q4_K, E, DF_DQ);
            d.wk = tptr(gf, b, p + "attn_k.weight", gguf::Q4_K, E, DF_DKV);
            d.wv = tptr(gf, b, p + "attn_v.weight", gguf::Q4_K, E, DF_DKV);
            d.wo = tptr(gf, b, p + "attn_output.weight", gguf::Q4_K, DF_DQ, E);
            d.wff_gate = tptr(gf, b, p + "ffn_gate.weight", gguf::Q4_K, E, DF_FF);
            d.wff_up = tptr(gf, b, p + "ffn_up.weight", gguf::Q4_K, E, DF_FF);
            d.wff_down = tptr(gf, b, p + "ffn_down.weight", gguf::Q4_K, DF_FF, E);
        }
        fprintf(stderr, "dflash: loaded %s, data %.2f GiB\n", path, bytes / (double) (1ull << 30));
    }
}

void Engine::alloc_target() {
    tmax = TMAX_PF;
    x = dalloc<float>((size_t) tmax * E);
    gate = dalloc<float>((size_t) tmax * DQ);
    qg = dalloc<float>((size_t) tmax * DQ);
    kg = dalloc<float>((size_t) tmax * DKV);
    vg = dalloc<float>((size_t) tmax * DKV);
    og = dalloc<float>((size_t) tmax * E);
    ff_gate = dalloc<float>((size_t) tmax * FF);
    ff_up = dalloc<float>((size_t) tmax * FF);
    down = dalloc<float>((size_t) tmax * E);
    logits = dalloc<float>((size_t) RMAX * VOCAB);
    part = dalloc<float>((size_t) 32 * RMAX * NH * (2 + HD));
    h16 = dalloc<half>((size_t) tmax * E);
    q16 = dalloc<half>((size_t) tmax * DQ);
    attn16 = dalloc<half>((size_t) tmax * DQ);
    swiglu16 = dalloc<half>((size_t) tmax * FF);
    resnorm16 = dalloc<half>((size_t) tmax * E);
    Kstage = dalloc<half>((size_t) NL * NKV * tmax * HD);
    Vstage = dalloc<half>((size_t) NL * NKV * tmax * HD);
    Kl = dalloc<half>((size_t) NLOC * NKV * WIN * HD);
    Vl = dalloc<half>((size_t) NLOC * NKV * WIN * HD);
    Kg = dalloc<half>((size_t) NGLB * NKV * ctx_cap * HD);
    Vg = dalloc<half>((size_t) NGLB * NKV * ctx_cap * HD);
    feature = (use_spec && has_dflash) ? dalloc<float>((size_t) FRING * NTAP * E) : nullptr;
    d_tok = dalloc<int>(tmax);
    d_pos = dalloc<int>(1);
    d_argmax = dalloc<int>(RMAX);
    topk_ids = dalloc<int>(RMAX * 64);
    topk_vals = dalloc<float>(RMAX * 64);
    aq_h = dalloc<int8_t>((size_t) RMAX * E); ads_h = dalloc<float2>((size_t) RMAX * (E / 16));
    aq_o = dalloc<int8_t>((size_t) RMAX * DQ); ads_o = dalloc<float2>((size_t) RMAX * (DQ / 16));
    aq_ff = dalloc<int8_t>((size_t) RMAX * FF); ads_ff = dalloc<float2>((size_t) RMAX * (FF / 16));
    aq_fc = dalloc<int8_t>((size_t) RMAX * DF_FC_K); ads_fc = dalloc<float2>((size_t) RMAX * (DF_FC_K / 16));
    as_h = dalloc<float>((size_t) RMAX * (E / 32)); au_h = dalloc<float>((size_t) RMAX * (E / 32));
    as_o = dalloc<float>((size_t) RMAX * (DQ / 32)); au_o = dalloc<float>((size_t) RMAX * (DQ / 32));
    as_ff = dalloc<float>((size_t) RMAX * (FF / 32)); au_ff = dalloc<float>((size_t) RMAX * (FF / 32));
    as_fc = dalloc<float>((size_t) RMAX * (DF_FC_K / 32)); au_fc = dalloc<float>((size_t) RMAX * (DF_FC_K / 32));
    if (!h_args) CK(cudaMallocHost(&h_args, 4096 * sizeof(int)));
}

void Engine::alloc_drafter() {
    fc_act = dalloc<half>((size_t) tmax * DF_FC_K);
    fc_y = dalloc<float>((size_t) tmax * E);
    c_half = dalloc<half>((size_t) tmax * E);
    dkproj = dalloc<float>((size_t) tmax * DF_DKV);
    dvproj = dalloc<float>((size_t) tmax * DF_DKV);
    df_x = dalloc<float>((size_t) DF_B * E);
    df_norm_f = dalloc<float>((size_t) DF_B * E);
    df_norm_h = dalloc<half>((size_t) DF_B * E);
    df_norm_bf = dalloc<uint16_t>((size_t) DF_B * E);
    df_conv16 = dalloc<half>((size_t) DF_B * E);
    df_q = dalloc<float>((size_t) DF_B * DF_DQ);
    df_k = dalloc<float>((size_t) DF_B * DF_DKV);
    df_v = dalloc<float>((size_t) DF_B * DF_DKV);
    df_q16 = dalloc<half>((size_t) DF_B * DF_DQ);
    df_ks = dalloc<half>((size_t) DF_NKV * DF_B * HD);
    df_vs = dalloc<half>((size_t) DF_NKV * DF_B * HD);
    df_attn16 = dalloc<half>((size_t) DF_B * DF_DQ);
    df_o = dalloc<float>((size_t) DF_B * E);
    df_ff_inp = dalloc<float>((size_t) DF_B * E);
    df_gg = dalloc<float>((size_t) DF_B * DF_FF);
    df_uu = dalloc<float>((size_t) DF_B * DF_FF);
    df_down = dalloc<float>((size_t) DF_B * E);
    df_sw16 = dalloc<half>((size_t) DF_B * DF_FF);
    df_dyn_a = dalloc<float>((size_t) DF_B * DF_CONV_ROWS);
    df_dyn_m = dalloc<float>((size_t) DF_B * DF_CONV_ROWS);
    df_hid = dalloc<float>((size_t) DF_B * E);
    df_hid_h = dalloc<half>((size_t) DF_B * E);
    df_hid_bf = dalloc<uint16_t>((size_t) DF_B * E);
    df_hp = dalloc<float>((size_t) DF_B * DF_RANK);
    df_logits = dalloc<float>((size_t) DF_KMAX * VOCAB);
    df_cand = dalloc<int>(DF_KMAX * DF_TOPK);
    df_unary = dalloc<float>(DF_KMAX * DF_TOPK);
    df_scores = dalloc<float>((size_t) DF_KMAX * DF_TOPK * DF_TOPK);
    df_anchor = dalloc<int>(1);
    df_pos0 = dalloc<int>(1);
    df_kctx = dalloc<half>((size_t) DF_NL * DF_NKV * WIN * HD);
    df_vctx = dalloc<half>((size_t) DF_NL * DF_NKV * WIN * HD);
    CK(cudaMallocHost(&h_draft, 32768));
    h_draft_i = (int*) h_draft;
    h_draft_f = (float*) (h_draft_i + DF_KMAX * DF_TOPK + 16);
}

Engine::~Engine() {
    for (auto& kv : g_dec) if (kv.second) cudaGraphExecDestroy(kv.second);
    g_dec.clear();
    if (g_draft) { cudaGraphExecDestroy(g_draft); g_draft = nullptr; }
}

void Engine::init(int ctx_cap_, bool spec, const char* model_path, const char* dflash_path) {
    ctx_cap = ctx_cap_;
    use_spec = spec;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    set_q4k_attrs();
    set_bf16_attrs();
    CK(cudaFuncSetAttribute(k_attn_flash, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_smem_bytes()));
    {
        std::vector<double> inv(64);
        for (int i = 0; i < 64; ++i) inv[i] = pow((double) ROPE_THETA, -(double) i / 64.0);
        CK(cudaMalloc(&d_invf, 64 * sizeof(double)));
        CK(cudaMemcpy(d_invf, inv.data(), 64 * sizeof(double), cudaMemcpyHostToDevice));
    }
    load_weights(model_path, false);
    has_dflash = false;
    if (spec && dflash_path && dflash_path[0]) {
        load_weights(dflash_path, true);
        has_dflash = true;
    }
    alloc_target();
    if (has_dflash) alloc_drafter();
}

// ------------------------------------------------------------------------------------------------ forward
void Engine::enqueue_forward(int T, int bn, bool prefill, bool want_logits, bool tap) {
    CK(cudaGetLastError());
    const bool use_dp4a = !prefill;
    if (!external_x) k_embed_q4k<<<T, 256, 0, st>>>(m.tok_embd, d_tok, T, x, 1, RMS_EPS, nullptr, 0, 0);
    for (int il = first_layer; il < last_layer; ++il) {
        const LayerW& l = m.L[il];
        const bool local = is_local_layer(il);
        if (tap) {
            const int ti = tap_idx(il);
            if (ti >= 0) k_tap_copy<<<T, 512, 0, st>>>(x, T, d_pos, ti, feature);
        }
        k_rmsnorm_multi<<<T, 512, 0, st>>>(x, E, l.attn_norm, RMS_EPS, E, T, nullptr, h16, nullptr, E);
        if (!use_dp4a) {
            gemm_q4k<E>({l.wq, DQ, h16, E, T, qg, DQ, 0}, bn, st);
            gemm_q4k<E>({l.wk, DKV, h16, E, T, kg, DKV, 0}, bn, st);
            gemm_q4k<E>({l.wv, DKV, h16, E, T, vg, DKV, 0}, bn, st);
            gemm_q4k<E>({l.wgate, DQ, h16, E, T, gate, DQ, 0}, bn, st);
        } else {
            quant_act(h16, E, E, T, aq_h, ads_h, as_h, au_h, st);
            gemm_q4k_i8<E>({l.wq, DQ, aq_h, as_h, au_h, T, qg, DQ, 0}, T <= 8 ? 8 : 16, st);
            gemm_q4k_i8<E>({l.wk, DKV, aq_h, as_h, au_h, T, kg, DKV, 0}, T <= 8 ? 8 : 16, st);
            gemm_q4k_i8<E>({l.wv, DKV, aq_h, as_h, au_h, T, vg, DKV, 0}, T <= 8 ? 8 : 16, st);
            gemm_q4k_i8<E>({l.wgate, DQ, aq_h, as_h, au_h, T, gate, DQ, 0}, T <= 8 ? 8 : 16, st);
        }
        {
            PrepQ pq{qg, l.q_norm, q16, d_pos, d_invf, T, NH, HD, local ? 1 : 0};
            k_prep_q<<<dim3(T, NH), 128, 0, st>>>(pq);
        }
        half* KsL = Kstage + (size_t) il * NKV * tmax * HD;
        half* VsL = Vstage + (size_t) il * NKV * tmax * HD;
        {
            PrepKV pk{kg, vg, l.k_norm, KsL, VsL, d_pos, nullptr, -1, d_invf, T, NKV, HD, local ? 1 : 0, tmax, 0};
            k_prep_kv<<<dim3(T, NKV), 128, 0, st>>>(pk);
        }
        int S = prefill ? 1 : (local ? 4 : 32);
        const half* KcL; const half* VcL; int cap;
        if (local) {
            const int li = local_idx(il);
            KcL = Kl + (size_t) li * NKV * WIN * HD;
            VcL = Vl + (size_t) li * NKV * WIN * HD;
            cap = WIN;
        } else {
            const int gi = global_idx(il);
            KcL = Kg + (size_t) gi * NKV * ctx_cap * HD;
            VcL = Vg + (size_t) gi * NKV * ctx_cap * HD;
            cap = ctx_cap;
        }
        AttnP ap{q16, KcL, VcL, KsL, VsL, gate, (S == 1 ? attn16 : nullptr), (S > 1 ? part : nullptr),
                 d_pos, T, cap, tmax, local ? 1 : 0, S};
        const int gx = (T + BQ - 1) / BQ;
        k_attn_flash<<<dim3(gx, NKV, S), 256, attn_smem_bytes(), st>>>(ap);
        if (S > 1) {
            MergeP mp{part, gate, attn16, T, S};
            k_attn_merge<<<dim3(T), 1024, 0, st>>>(mp);
        }
        if (!use_dp4a) {
            gemm_q4k<DQ>({l.wo, E, attn16, DQ, T, og, E, 0}, bn, st);
        } else {
            quant_act(attn16, DQ, DQ, T, aq_o, ads_o, as_o, au_o, st);
            gemm_q4k_i8<DQ>({l.wo, E, aq_o, as_o, au_o, T, og, E, 0}, T <= 8 ? 8 : 16, st);
        }
        k_postnorm_add<<<T, 512, 0, st>>>(og, E, l.post_attn_norm, POST_NORM_EPS, E, x);
        k_rmsnorm_multi<<<T, 512, 0, st>>>(x, E, l.ffn_norm, RMS_EPS, E, T, nullptr, h16, nullptr, E);
        if (!use_dp4a) {
            gemm_q4k<E>({l.wff_gate, FF, h16, E, T, ff_gate, FF, 0}, bn, st);
            gemm_q4k<E>({l.wff_up, FF, h16, E, T, ff_up, FF, 0}, bn, st);
        } else {
            quant_act(h16, E, E, T, aq_h, ads_h, as_h, au_h, st);
            gemm_q4k_i8<E>({l.wff_gate, FF, aq_h, as_h, au_h, T, ff_gate, FF, 0}, T <= 8 ? 8 : 16, st);
            gemm_q4k_i8<E>({l.wff_up, FF, aq_h, as_h, au_h, T, ff_up, FF, 0}, T <= 8 ? 8 : 16, st);
        }
        k_swiglu_half<<<T, 512, 0, st>>>(ff_gate, ff_up, FF, T, swiglu16);
        if (!use_dp4a) {
            gemm_q4k<FF>({l.wff_down, E, swiglu16, FF, T, down, E, 0}, bn, st);
        } else {
            quant_act(swiglu16, FF, FF, T, aq_ff, ads_ff, as_ff, au_ff, st);
            gemm_q4k_i8<FF>({l.wff_down, E, aq_ff, as_ff, au_ff, T, down, E, 0}, T <= 8 ? 8 : 16, st);
        }
        k_postnorm_add<<<T, 512, 0, st>>>(down, E, l.post_ffw_norm, POST_NORM_EPS, E, x);
    }
    if (want_logits && !skip_head) {
        if (prefill) {
            // only the last row's logits
            k_rmsnorm_multi<<<1, 512, 0, st>>>(x + (size_t) (T - 1) * E, E, m.output_norm, RMS_EPS, E, 1,
                                                nullptr, resnorm16, nullptr, E);
            gemm_q4k<E>({m.output, VOCAB, resnorm16, E, 1, logits, VOCAB, 1}, 16, st);
        } else {
            k_rmsnorm_multi<<<T, 512, 0, st>>>(x, E, m.output_norm, RMS_EPS, E, T, nullptr, resnorm16, nullptr, E);
            if (use_dp4a) {
                quant_act(resnorm16, E, E, T, aq_h, ads_h, as_h, au_h, st);
                gemm_q4k_i8<E>({m.output, VOCAB, aq_h, as_h, au_h, T, logits, VOCAB, 1}, T <= 8 ? 8 : 16, st);
            } else {
                gemm_q4k<E>({m.output, VOCAB, resnorm16, E, T, logits, VOCAB, 1}, 16, st);
            }
            k_argmax_rows<<<T, 1024, 0, st>>>(logits, VOCAB, T, d_argmax);
        }
    }
    CK(cudaGetLastError());
}

void Engine::capture_decode(int R) {
    CK(cudaStreamSynchronize(st));
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    enqueue_forward(R, 16, false, !skip_head, feature != nullptr);
    CK(cudaStreamEndCapture(st, &gr));
    cudaGraphExec_t ex;
    CK(cudaGraphInstantiate(&ex, gr, 0));
    size_t nn = 0;
    cudaGraphGetNodes(gr, nullptr, &nn);
    fprintf(stderr, "muse: captured decode graph R=%d (%zu nodes)\n", R, nn);
    CK(cudaGraphDestroy(gr));
    g_dec[R] = ex;
}

void Engine::launch_target(int R, int pos0, const int* toks) {
    if (!g_dec.count(R)) capture_decode(R);
    CK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, toks, R * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(g_dec[R], st));
}

void Engine::commit_kv(int pos0, int kept) {
    if (kept <= 0) return;
    KVCommitP p{Kstage, Vstage, Kg, Vg, Kl, Vl, tmax, ctx_cap, pos0, kept};
    k_kv_commit<<<dim3(kept, NL, NKV), 128, 0, st>>>(p);
}

void Engine::snapshot_free() {
    if (snap_kg) { cudaFree(snap_kg); snap_kg = nullptr; }
    if (snap_vg) { cudaFree(snap_vg); snap_vg = nullptr; }
    if (snap_kl) { cudaFree(snap_kl); snap_kl = nullptr; }
    if (snap_vl) { cudaFree(snap_vl); snap_vl = nullptr; }
    if (snap_feat) { cudaFree(snap_feat); snap_feat = nullptr; }
    if (snap_dfk) { cudaFree(snap_dfk); snap_dfk = nullptr; }
    if (snap_dfv) { cudaFree(snap_dfv); snap_dfv = nullptr; }
    if (snap_logits) { cudaFree(snap_logits); snap_logits = nullptr; }
}

void Engine::snapshot_save() {
    const size_t kg = (size_t) NGLB * NKV * ctx_cap * HD * sizeof(half);
    const size_t kl = (size_t) NLOC * NKV * WIN * HD * sizeof(half);
    const size_t ft = feature ? (size_t) FRING * NTAP * E * sizeof(float) : 0;
    const size_t dk = df_kctx ? (size_t) DF_NL * DF_NKV * WIN * HD * sizeof(half) : 0;
    if (!snap_kg) {
        snap_bytes = 2 * kg + 2 * kl + ft + 2 * dk + VOCAB * sizeof(float);
        fprintf(stderr, "muse: snapshot %.3f GiB\n", snap_bytes / (double) (1ull << 30));
        CK(cudaMalloc(&snap_kg, kg)); CK(cudaMalloc(&snap_vg, kg));
        CK(cudaMalloc(&snap_kl, kl)); CK(cudaMalloc(&snap_vl, kl));
        if (ft) { CK(cudaMalloc(&snap_feat, ft)); }
        if (dk) { CK(cudaMalloc(&snap_dfk, dk)); CK(cudaMalloc(&snap_dfv, dk)); }
        CK(cudaMalloc(&snap_logits, VOCAB * sizeof(float)));
    }
    CK(cudaMemcpyAsync(snap_kg, Kg, kg, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(snap_vg, Vg, kg, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(snap_kl, Kl, kl, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(snap_vl, Vl, kl, cudaMemcpyDeviceToDevice, st));
    if (feature) CK(cudaMemcpyAsync(snap_feat, feature, ft, cudaMemcpyDeviceToDevice, st));
    if (df_kctx) {
        CK(cudaMemcpyAsync(snap_dfk, df_kctx, dk, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(snap_dfv, df_vctx, dk, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(snap_logits, logits, VOCAB * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::snapshot_load() {
    if (!snap_kg) { fprintf(stderr, "snapshot_load: no snapshot\n"); exit(1); }
    const size_t kg = (size_t) NGLB * NKV * ctx_cap * HD * sizeof(half);
    const size_t kl = (size_t) NLOC * NKV * WIN * HD * sizeof(half);
    const size_t ft = feature ? (size_t) FRING * NTAP * E * sizeof(float) : 0;
    const size_t dk = df_kctx ? (size_t) DF_NL * DF_NKV * WIN * HD * sizeof(half) : 0;
    CK(cudaMemcpyAsync(Kg, snap_kg, kg, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(Vg, snap_vg, kg, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(Kl, snap_kl, kl, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(Vl, snap_vl, kl, cudaMemcpyDeviceToDevice, st));
    if (feature) CK(cudaMemcpyAsync(feature, snap_feat, ft, cudaMemcpyDeviceToDevice, st));
    if (df_kctx) {
        CK(cudaMemcpyAsync(df_kctx, snap_dfk, dk, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(df_vctx, snap_dfv, dk, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(logits, snap_logits, VOCAB * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CK(cudaStreamSynchronize(st));
}

void Engine::prefill(const int* toks, int N, int pos0) {
    const int chunk = tmax;
    for (int c0 = 0; c0 < N; c0 += chunk) {
        const int T = std::min(chunk, N - c0);
        const int p0 = pos0 + c0;
        CK(cudaMemcpy(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, toks + c0, T * sizeof(int), cudaMemcpyHostToDevice));
        const bool last = (c0 + T >= N);
        const int bn = T > 64 ? 128 : (T > 16 ? 64 : 16);
        enqueue_forward(T, bn, true, last, feature != nullptr);
        commit_kv(p0, T);
        if (use_spec) inject_draft(p0, T);
        CK(cudaStreamSynchronize(st));
    }
}

// ------------------------------------------------------------------------------------------------ drafter
void Engine::inject_draft(int base, int m) {
    if (!use_spec || !has_dflash || m <= 0) return;
    const int bn = m <= 16 ? 16 : (m > 64 ? 128 : 64);
    k_pack_feat<<<m, 1024, 0, st>>>(feature, base, m, fc_act);
    if (m <= 16) {
        quant_act(fc_act, DF_FC_K, DF_FC_K, m, aq_fc, ads_fc, as_fc, au_fc, st);
        gemm_q4k_i8<DF_FC_K>({dw.fc, E, aq_fc, as_fc, au_fc, m, fc_y, E, 0}, m <= 8 ? 8 : 16, st);
    } else {
        gemm_q4k<DF_FC_K>({dw.fc, E, fc_act, DF_FC_K, m, fc_y, E, 0}, bn, st);
    }
    k_rmsnorm_multi<<<m, 512, 0, st>>>(fc_y, E, dw.enc_output_norm, RMS_EPS, E, m, nullptr, c_half, nullptr, E);
    if (m <= 16) quant_act(c_half, E, E, m, aq_h, ads_h, as_h, au_h, st);
    for (int l = 0; l < DF_NL; ++l) {
        if (m <= 16) {
            gemm_q4k_i8<E>({dw.L[l].wk, DF_DKV, aq_h, as_h, au_h, m, dkproj, DF_DKV, 0}, m <= 8 ? 8 : 16, st);
            gemm_q4k_i8<E>({dw.L[l].wv, DF_DKV, aq_h, as_h, au_h, m, dvproj, DF_DKV, 0}, m <= 8 ? 8 : 16, st);
        } else {
            gemm_q4k<E>({dw.L[l].wk, DF_DKV, c_half, E, m, dkproj, DF_DKV, 0}, bn, st);
            gemm_q4k<E>({dw.L[l].wv, DF_DKV, c_half, E, m, dvproj, DF_DKV, 0}, bn, st);
        }
        half* Kcl = df_kctx + (size_t) l * DF_NKV * WIN * HD;
        half* Vcl = df_vctx + (size_t) l * DF_NKV * WIN * HD;
        PrepKV pk{dkproj, dvproj, dw.L[l].k_norm, Kcl, Vcl, nullptr, nullptr, base, d_invf, m,
                  DF_NKV, HD, 2, DF_WIN, 1};
        k_prep_kv<<<dim3(m, DF_NKV), 128, 0, st>>>(pk);
    }
    CK(cudaGetLastError());
}

void Engine::enqueue_draft() {
    k_embed_q4k<<<DF_B, 256, 0, st>>>(m.tok_embd, nullptr, DF_B, df_x, 0, 0.f, df_anchor, DF_MASK_TOK, 1);
    for (int l = 0; l < DF_NL; ++l) {
        const DfLayerW& d = dw.L[l];
        k_rmsnorm_multi<<<DF_B, 512, 0, st>>>(df_x, E, d.attn_norm, RMS_EPS, E, DF_B, df_norm_f, nullptr, df_norm_bf, E);
        gemm_bf16(d.attn_conv_proj, df_norm_bf, E, df_dyn_a, DF_CONV_ROWS, E, DF_CONV_ROWS, DF_B, st, 32);
        {
            ConvP cp{df_norm_f, df_dyn_a, d.attn_conv_base, nullptr, nullptr, df_conv16, 0, 0};
            k_conv<<<DF_B, 512, 0, st>>>(cp);
        }
        quant_act(df_conv16, E, E, DF_B, aq_h, ads_h, as_h, au_h, st);
        gemm_q4k_i8<E>({d.wq, DF_DQ, aq_h, as_h, au_h, DF_B, df_q, DF_DQ, 0}, 16, st);
        gemm_q4k_i8<E>({d.wk, DF_DKV, aq_h, as_h, au_h, DF_B, df_k, DF_DKV, 0}, 16, st);
        gemm_q4k_i8<E>({d.wv, DF_DKV, aq_h, as_h, au_h, DF_B, df_v, DF_DKV, 0}, 16, st);
        {
            PrepQ pq{df_q, d.q_norm, df_q16, df_pos0, d_invf, DF_B, DF_NH, HD, 2};
            k_prep_q<<<dim3(DF_B, DF_NH), 128, 0, st>>>(pq);
        }
        {
            PrepKV pk{df_k, df_v, d.k_norm, df_ks, df_vs, nullptr, nullptr, -1, d_invf, DF_B, DF_NKV, HD, 2, DF_B, 0};
            pk.d_pos = df_pos0;
            k_prep_kv<<<dim3(DF_B, DF_NKV), 128, 0, st>>>(pk);
        }
        {
            DraftAttnP ap{df_q16, df_kctx + (size_t) l * DF_NKV * WIN * HD, df_vctx + (size_t) l * DF_NKV * WIN * HD,
                          df_ks, df_vs, df_attn16, df_pos0};
            k_draft_attn<<<dim3(DF_B, DF_NKV), 128, 0, st>>>(ap);
        }
        quant_act(df_attn16, DF_DQ, DF_DQ, DF_B, aq_o, ads_o, as_o, au_o, st);
        gemm_q4k_i8<DF_DQ>({d.wo, E, aq_o, as_o, au_o, DF_B, df_o, E, 0}, 16, st);
        {
            ConvP cp{df_o, df_dyn_a, d.attn_conv_base, df_x, df_ff_inp, nullptr, 0, 1};
            cp.side = 1;
            k_conv<<<DF_B, 512, 0, st>>>(cp);
        }
        k_rmsnorm_multi<<<DF_B, 512, 0, st>>>(df_ff_inp, E, d.ffn_norm, RMS_EPS, E, DF_B, df_norm_f, nullptr, df_norm_bf, E);
        gemm_bf16(d.ffn_conv_proj, df_norm_bf, E, df_dyn_m, DF_CONV_ROWS, E, DF_CONV_ROWS, DF_B, st, 32);
        {
            ConvP cp{df_norm_f, df_dyn_m, d.ffn_conv_base, nullptr, nullptr, df_conv16, 0, 0};
            k_conv<<<DF_B, 512, 0, st>>>(cp);
        }
        quant_act(df_conv16, E, E, DF_B, aq_h, ads_h, as_h, au_h, st);
        gemm_q4k_i8<E>({d.wff_gate, DF_FF, aq_h, as_h, au_h, DF_B, df_gg, DF_FF, 0}, 16, st);
        gemm_q4k_i8<E>({d.wff_up, DF_FF, aq_h, as_h, au_h, DF_B, df_uu, DF_FF, 0}, 16, st);
        k_swiglu_half<<<DF_B, 512, 0, st>>>(df_gg, df_uu, DF_FF, DF_B, df_sw16);
        quant_act(df_sw16, DF_FF, DF_FF, DF_B, aq_ff, ads_ff, as_ff, au_ff, st);
        gemm_q4k_i8<DF_FF>({d.wff_down, E, aq_ff, as_ff, au_ff, DF_B, df_down, E, 0}, 16, st);
        {
            ConvP cp{df_down, df_dyn_m, d.ffn_conv_base, df_ff_inp, df_x, nullptr, 0, 1};
            cp.side = 1;
            k_conv<<<DF_B, 512, 0, st>>>(cp);
        }
    }
    k_rmsnorm_multi<<<DF_B, 512, 0, st>>>(df_x, E, dw.output_norm, RMS_EPS, E, DF_B, nullptr, df_hid_h, df_hid_bf, E);
    // draft rows 1..15 only
    quant_act(df_hid_h + E, E, E, DF_KMAX, aq_h, ads_h, as_h, au_h, st);
    gemm_q4k_i8<E>({m.output, VOCAB, aq_h, as_h, au_h, DF_KMAX, df_logits, VOCAB, 0}, 16, st);
    gemm_bf16(dw.sel_hidden, df_hid_bf + E, E, df_hp, DF_RANK, E, DF_RANK, DF_KMAX, st, 32);
    k_topk_rows<<<DF_KMAX, 1024, 0, st>>>(df_logits, VOCAB, DF_KMAX, DF_TOPK, df_cand, df_unary, 1);
    {
        LatticeP lp{dw.sel_prev, dw.sel_next, df_hp, df_cand, df_unary, df_anchor, df_scores};
        k_lattice<<<dim3(DF_KMAX * DF_TOPK), 512, 0, st>>>(lp);
    }
    CK(cudaGetLastError());
}

void Engine::capture_draft() {
    CK(cudaStreamSynchronize(st));
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    enqueue_draft();
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&g_draft, gr, 0));
    size_t nn = 0;
    cudaGraphGetNodes(gr, nullptr, &nn);
    fprintf(stderr, "muse: captured dflash draft graph (%zu nodes)\n", nn);
    CK(cudaGraphDestroy(gr));
}

void Engine::launch_draft(int anchor, int pos0, int* cand_out, float* scores_out) {
    if (!g_draft) capture_draft();
    CK(cudaMemcpy(df_anchor, &anchor, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(df_pos0, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(g_draft, st));
    const size_t nc = DF_KMAX * DF_TOPK;
    const size_t ns = nc * DF_TOPK;
    CK(cudaMemcpyAsync(h_draft_i, df_cand, nc * sizeof(int), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_draft_f, df_scores, ns * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (cand_out) memcpy(cand_out, h_draft_i, nc * sizeof(int));
    if (scores_out) memcpy(scores_out, h_draft_f, ns * sizeof(float));
}

void launch_topk_rows(float* L, int stride, int nrows, int K, int* ids, float* vals, int consume, cudaStream_t st) {
    k_topk_rows<<<dim3(nrows), 1024, 0, st>>>(L, stride, nrows, K, ids, vals, consume);
}
void launch_argmax_rows(const float* L, int stride, int nrows, int* out, cudaStream_t st) {
    k_argmax_rows<<<dim3(nrows), 1024, 0, st>>>(L, stride, nrows, out);
}

// ------------------------------------------------------------------------------------------------ host sampler helpers
void finish_probs(const SamplerCfg& c, const float* vals, int K, std::vector<double>& p) {
    p.resize(K);
    const double m = vals[0];
    for (int i = 0; i < K; ++i) p[i] = std::exp((vals[i] - m) / c.temp);
    int keep = K;
    if (c.top_p < 1.f) {
        double s2 = 0;
        for (int i = 0; i < keep; ++i) s2 += p[i];
        double cum = 0;
        for (int i = 0; i < keep; ++i) {
            cum += p[i] / s2;
            if (cum >= c.top_p) { keep = i + 1; break; }
        }
    }
    p.resize(keep);
}
void make_dist(const SamplerCfg& c, const int* ids, const float* vals, int K, HostDist& D) {
    std::vector<double> p;
    finish_probs(c, vals, K, p);
    double s = 0;
    for (double v : p) s += v;
    D.id.assign(ids, ids + p.size());
    D.p.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) D.p[i] = p[i] / s;
}
int draw_dist(const HostDist& D, std::mt19937_64& rng) {
    std::discrete_distribution<int> dd(D.p.begin(), D.p.end());
    return D.id[dd(rng)];
}

} // namespace muse
