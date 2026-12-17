// m5_hf.h — official Mistral 5 Nano checkpoint -> engine internal tensor map (host side).
// Derived from params.json and the safetensors headers of the official release.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "m5_cfg.h"
#include "m5_st.h"

namespace m5hf {

struct Layout {
    bool attn[m5::NL] = {};
    int ffn_kind[m5::NL] = {};       // 0 none, 1 dense, 2 MoE
    int mix_idx[m5::NL] = {};        // checkpoint layer id of the mixer tensors
    int ffn_idx[m5::NL] = {};        // checkpoint layer id of the FFN tensors (-1 if none)
};

inline Layout nano_layout() {
    const std::string pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    Layout L;
    int pos = 0, l = 0, n = (int) pat.size();
    while (pos < n) {
        const char ch = pat[pos];
        if (ch == 'M' || ch == '*') {
            if (l >= m5::NL) { fprintf(stderr, "hybrid_layer_pattern: too many mixers\n"); exit(1); }
            L.attn[l] = ch == '*';
            L.mix_idx[l] = pos;
            if (pos + 1 < n && pat[pos + 1] == 'E') { L.ffn_kind[l] = 2; L.ffn_idx[l] = pos; pos += 2; }
            else { L.ffn_kind[l] = 0; L.ffn_idx[l] = -1; pos += 1; }
            ++l;
        } else if (ch == '-') {
            if (l <= 0 || L.ffn_kind[l - 1] != 0) { fprintf(stderr, "hybrid_layer_pattern: bad dense FFN position\n"); exit(1); }
            L.ffn_kind[l - 1] = 1;
            L.ffn_idx[l - 1] = pos;
            ++pos;
        } else { fprintf(stderr, "hybrid_layer_pattern: bad char '%c'\n", ch); exit(1); }
    }
    if (l != m5::NL) { fprintf(stderr, "hybrid_layer_pattern: %d mixers, expected %d\n", l, m5::NL); exit(1); }
    return L;
}

struct TensorSpec {
    std::string internal;
    int fmt = m5::F_NONE;         // F_F32 (vector), F_BF16 (matrix), F_MXFP4 (matrix, codes+scales)
    int K = 0;
    long rows = 0;
    int src_dtype = m5st::DT_OTHER;  // payload source dtype (DT_U8 for MXFP4)
    int src_sc_dtype = m5st::DT_OTHER;
    std::vector<std::string> src;     // payload source tensor name(s)
    std::vector<std::string> src_sc;  // MXFP4 scale source names (512), empty otherwise
    long src_rows_per = 0;            // rows per source tensor (experts)
    long src_K = 0;                   // input dim (source row elements in values; payload row bytes = src_K/2 for MXFP4)
};

inline std::vector<TensorSpec> nano_tensors(bool with_mtp, bool with_vision = false) {
    (void) with_vision;
    const Layout L = nano_layout();
    std::vector<TensorSpec> v;
    auto add_vec = [&](const std::string& name, long count, int dt, const std::string& src) {
        TensorSpec s; s.internal = name; s.fmt = m5::F_F32; s.K = (int) count; s.rows = 1;
        s.src_dtype = dt; s.src = {src};
        v.push_back(s);
    };
    auto add_mat = [&](const std::string& name, int K, long rows, const std::string& src) {
        TensorSpec s; s.internal = name; s.fmt = m5::F_BF16; s.K = K; s.rows = rows;
        s.src_dtype = m5st::DT_BF16; s.src = {src};
        v.push_back(s);
    };
    auto add_mxfp4 = [&](const std::string& name, int K, long out_per, const std::string& prefix, const std::string& wn) {
        TensorSpec s; s.internal = name; s.fmt = m5::F_MXFP4; s.K = K; s.rows = (long) m5::NEXP * out_per;
        s.src_dtype = m5st::DT_U8; s.src_sc_dtype = m5st::DT_U8;
        s.src_rows_per = out_per; s.src_K = K;
        s.src.reserve(m5::NEXP); s.src_sc.reserve(m5::NEXP);
        for (int e = 0; e < m5::NEXP; ++e) {
            const std::string base = prefix + "experts." + std::to_string(e) + "." + wn;
            s.src.push_back(base + ".weight");
            s.src_sc.push_back(base + ".weight_scale");
        }
        v.push_back(s);
    };
    auto add_moe = [&](const std::string& pfx, const std::string& srcp, bool mtp) {
        // pfx: internal prefix ("blk.<il>." or "mtp."); srcp: checkpoint layer prefix
        const std::string src_base = mtp ? std::string("mtp_layers.0.") : srcp;
        add_mat(pfx + "moe_down_proj.weight", m5::E, m5::LD, src_base + "routed_expert_down_proj.weight");
        add_vec(pfx + "moe_up_norm.weight", m5::LD, m5st::DT_BF16, src_base + "routed_expert_norm.weight");
        add_mat(pfx + "moe_up_proj.weight", m5::LD, m5::E, src_base + "routed_expert_up_proj.weight");
        add_mat(pfx + "ffn_up_shexp.weight", m5::E, m5::FF_EXP, src_base + "shared_experts.w1.weight");
        add_mat(pfx + "ffn_down_shexp.weight", m5::FF_EXP, m5::E, src_base + "shared_experts.w2.weight");
        add_mxfp4(pfx + "ffn_up_exps.weight", m5::LD, m5::FF_EXP, src_base, "w1");
        add_mxfp4(pfx + "ffn_down_exps.weight", m5::FF_EXP, m5::LD, src_base, "w2");
    };

    add_mat("token_embd.weight", m5::E, m5::VOCAB, "tok_embeddings.weight");
    add_mat("output.weight", m5::E, m5::VOCAB, "output.weight");
    add_vec("output_norm.weight", m5::E, m5st::DT_BF16, "norm.weight");
    add_vec("output_wide_read.weight", m5::HC, m5st::DT_BF16, "wide_residual_readout.read_logit");

    for (int il = 0; il < m5::NL; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        const std::string mp = "layers." + std::to_string(L.mix_idx[il]) + ".";
        add_vec(bp + "attn_read.weight", m5::HC, m5st::DT_BF16, mp + "attention_connection.reader.read_logit");
        add_vec(bp + "attn_write.weight", m5::HC, m5st::DT_BF16, mp + "attention_connection.writer.write_logit");
        add_vec(bp + "attn_retain.weight", m5::HC, m5st::DT_BF16, mp + "attention_connection.writer.discount.retention_logit");
        add_vec(bp + "attn_norm.weight", m5::E, m5st::DT_BF16, mp + "attention_norm.weight");
        if (L.attn[il]) {
            add_mat(bp + "attn_q.weight", m5::E, m5::ATT_QD, mp + "attention.wq.weight");
            add_mat(bp + "attn_k.weight", m5::E, m5::ATT_KVD, mp + "attention.wk.weight");
            add_mat(bp + "attn_v.weight", m5::E, m5::ATT_KVD, mp + "attention.wv.weight");
            add_mat(bp + "attn_output.weight", m5::ATT_QD, m5::E, mp + "attention.wo.weight");
            add_vec(bp + "idx_q_norm.weight", m5::E, m5st::DT_BF16, mp + "attention.indexer.q_input_norm.weight");
            add_vec(bp + "idx_q_norm.bias", m5::E, m5st::DT_BF16, mp + "attention.indexer.q_input_norm.bias");
            add_mat(bp + "idx_wq_b.weight", m5::E, m5::IDX_H * m5::IDX_D, mp + "attention.indexer.wq_b.weight");
            add_mat(bp + "idx_wk.weight", m5::E, m5::IDX_D, mp + "attention.indexer.wk.weight");
            add_vec(bp + "idx_k_norm.weight", m5::IDX_D, m5st::DT_BF16, mp + "attention.indexer.k_norm.weight");
            add_vec(bp + "idx_k_norm.bias", m5::IDX_D, m5st::DT_BF16, mp + "attention.indexer.k_norm.bias");
            add_mat(bp + "idx_weights.weight", m5::E, m5::IDX_H, mp + "attention.indexer.weights_proj.weight");
        } else {
            add_mat(bp + "gdp_q.weight", m5::E, m5::GDN_QD, mp + "attention.wq.weight");
            add_mat(bp + "gdp_k.weight", m5::E, m5::GDN_KD, mp + "attention.wk.weight");
            add_mat(bp + "gdp_v.weight", m5::E, m5::GDN_VD, mp + "attention.wv.weight");
            add_mat(bp + "gdp_decay.weight", m5::E, m5::GDN_H, mp + "attention.w_decay.weight");
            add_mat(bp + "gdp_beta.weight", m5::E, m5::GDN_BETA, mp + "attention.w_beta.weight");
            add_mat(bp + "gdp_gate.weight", m5::E, m5::GDN_OUT, mp + "attention.wo_gate.weight");
            add_mat(bp + "gdp_out.weight", m5::GDN_OUT, m5::E, mp + "attention.wo.weight");
            add_vec(bp + "gdp_q_conv.weight", m5::GDN_QD * 4, m5st::DT_BF16, mp + "attention.q_conv1d.weight");
            add_vec(bp + "gdp_k_conv.weight", m5::GDN_KD * 4, m5st::DT_BF16, mp + "attention.k_conv1d.weight");
            add_vec(bp + "gdp_v_conv.weight", m5::GDN_VD * 4, m5st::DT_BF16, mp + "attention.v_conv1d.weight");
            add_vec(bp + "gdp_a_log.weight", m5::GDN_H, m5st::DT_BF16, mp + "attention.decay.A_log");
            add_vec(bp + "gdp_dt_bias.weight", m5::GDN_H, m5st::DT_BF16, mp + "attention.decay.dt_bias");
            add_vec(bp + "gdp_o_norm.weight", m5::GDN_OUT, m5st::DT_BF16, mp + "attention.o_norm.weight");
        }
        if (L.ffn_kind[il] > 0) {
            const std::string fp = "layers." + std::to_string(L.ffn_idx[il]) + ".";
            add_vec(bp + "ffn_read.weight", m5::HC, m5st::DT_BF16, fp + "ffn_connection.reader.read_logit");
            add_vec(bp + "ffn_write.weight", m5::HC, m5st::DT_BF16, fp + "ffn_connection.writer.write_logit");
            add_vec(bp + "ffn_retain.weight", m5::HC, m5st::DT_BF16, fp + "ffn_connection.writer.discount.retention_logit");
            add_vec(bp + "ffn_norm.weight", m5::E, m5st::DT_BF16, fp + "ffn_norm.weight");
            if (L.ffn_kind[il] == 1) {
                add_mat(bp + "ffn_up.weight", m5::E, m5::FF_DENSE, fp + "ffn.ffn.w1.weight");
                add_mat(bp + "ffn_down.weight", m5::FF_DENSE, m5::E, fp + "ffn.ffn.w2.weight");
            } else {
                add_vec(bp + "moe_sc_read.weight", m5::HC, m5st::DT_BF16, fp + "shortcut_moe_reader.read_logit");
                add_vec(bp + "moe_sc_norm.weight", m5::E, m5st::DT_BF16, fp + "shortcut_moe_pre_norm.weight");
                add_mat(bp + "ffn_gate_inp.weight", m5::E, m5::NEXP, fp + "gate.weight");
                add_vec(bp + "ffn_exp_probs_b", m5::NEXP, m5st::DT_F32, fp + "router_biases");
                add_moe(bp, fp, false);
            }
        }
    }
    if (with_mtp) {
        add_mat("mtp.eh_proj.weight", 2 * m5::E, m5::E, "mtp_linear.weight");
        add_vec("mtp.enorm.weight", m5::E, m5st::DT_BF16, "mtp_norm_e.weight");
        add_vec("mtp.hnorm.weight", m5::E, m5st::DT_BF16, "mtp_norm_h.weight");
        add_vec("mtp.shared_head_norm.weight", m5::E, m5st::DT_BF16, "mtp_norm.weight");
        add_vec("mtp.attn_norm.weight", m5::E, m5st::DT_BF16, "mtp_layers.0.attention_norm.weight");
        add_vec("mtp.ffn_norm.weight", m5::E, m5st::DT_BF16, "mtp_layers.0.ffn_norm.weight");
        add_vec("mtp.moe_sc_norm.weight", m5::E, m5st::DT_BF16, "mtp_layers.0.shortcut_moe_pre_norm.weight");
        const std::string mp = "mtp_layers.0.";
        add_mat("mtp.attn_q.weight", m5::E, m5::ATT_QD, mp + "attention.wq.weight");
        add_mat("mtp.attn_k.weight", m5::E, m5::ATT_KVD, mp + "attention.wk.weight");
        add_mat("mtp.attn_v.weight", m5::E, m5::ATT_KVD, mp + "attention.wv.weight");
        add_mat("mtp.attn_output.weight", m5::ATT_QD, m5::E, mp + "attention.wo.weight");
        add_vec("mtp.idx_q_norm.weight", m5::E, m5st::DT_BF16, mp + "attention.indexer.q_input_norm.weight");
        add_vec("mtp.idx_q_norm.bias", m5::E, m5st::DT_BF16, mp + "attention.indexer.q_input_norm.bias");
        add_mat("mtp.idx_wq_b.weight", m5::E, m5::IDX_H * m5::IDX_D, mp + "attention.indexer.wq_b.weight");
        add_mat("mtp.idx_wk.weight", m5::E, m5::IDX_D, mp + "attention.indexer.wk.weight");
        add_vec("mtp.idx_k_norm.weight", m5::IDX_D, m5st::DT_BF16, mp + "attention.indexer.k_norm.weight");
        add_vec("mtp.idx_k_norm.bias", m5::IDX_D, m5st::DT_BF16, mp + "attention.indexer.k_norm.bias");
        add_mat("mtp.idx_weights.weight", m5::E, m5::IDX_H, mp + "attention.indexer.weights_proj.weight");
        add_mat("mtp.ffn_gate_inp.weight", m5::E, m5::NEXP, "mtp_layers.0.gate.weight");
        add_vec("mtp.ffn_exp_probs_b", m5::NEXP, m5st::DT_F32, "mtp_layers.0.router_biases");
        add_moe("mtp.", "", true);
    }
    return v;
}

}  // namespace m5hf
