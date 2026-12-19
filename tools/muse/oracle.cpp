// oracle.cpp — black-box llama.cpp oracle for Muse Glimmer parity checks.
//   oracle logits <model> <tokens.i32> <out.f32>
//   oracle greedy <model> <tokens.i32> <n_gen> <out.i32>
//   oracle greedy_logits <model> <tokens.i32> <n_gen> <out.i32> <logits_prefix>
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>

static std::vector<int> read_i32(const char* p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read %s\n", p); exit(1); }
    f.seekg(0, std::ios::end); size_t n = (size_t) f.tellg() / 4; f.seekg(0);
    std::vector<int> v(n); f.read((char*) v.data(), n * 4); return v;
}
static void write_f32(const char* p, const float* d, size_t n) {
    std::ofstream f(p, std::ios::binary); f.write((const char*) d, n * 4);
}
static void write_i32(const char* p, const std::vector<int>& v) {
    std::ofstream f(p, std::ios::binary); f.write((const char*) v.data(), v.size() * 4);
}
int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: oracle logits|greedy ...\n"); return 1; }
    const std::string mode = argv[1];
    const char* path = argv[2];
    std::vector<int> prompt = read_i32(argv[3]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model* model = llama_model_load_from_file(path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    int n_gen = 0;
    if (mode == "greedy" || mode == "greedy_logits") n_gen = atoi(argv[4]);
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (prompt.size() + n_gen + 64);
    cp.n_batch = std::max<uint32_t>((uint32_t) prompt.size(), 512);
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = true;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 1; }
    auto decode_tokens = [&](const std::vector<int>& toks, int pos0) -> int {
        llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            b.token[i] = toks[i];
            b.pos[i] = pos0 + (int) i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
        }
        b.n_tokens = (int) toks.size();
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc;
    };
    if (decode_tokens(prompt, 0)) { fprintf(stderr, "prefill decode failed\n"); return 1; }
    const float* L = llama_get_logits_ith(ctx, (int) prompt.size() - 1);
    if (!L) { fprintf(stderr, "no logits (idx %zu)\n", prompt.size() - 1); return 1; }
    if (mode == "logits") {
        write_f32(argv[4], L, n_vocab);
    } else if (mode == "greedy" || mode == "greedy_logits") {
        std::vector<int> out;
        std::string prefix = argc > 5 ? argv[5] : "";
        for (int g = 0; g < n_gen; ++g) {
            int bi = 0; float bv = L[0];
            for (int i = 1; i < n_vocab; ++i) if (L[i] > bv) { bv = L[i]; bi = i; }
            out.push_back(bi);
            if (!prefix.empty()) {
                char fn[1024]; snprintf(fn, sizeof fn, "%s%04d.f32", prefix.c_str(), g);
                write_f32(fn, L, n_vocab);
            }
            if (g + 1 == n_gen) break;
            std::vector<int> one = {bi};
            if (decode_tokens(one, (int) prompt.size() + g)) { fprintf(stderr, "decode fail\n"); return 1; }
            L = llama_get_logits_ith(ctx, 0);
            if (!L) { fprintf(stderr, "no logits step\n"); return 1; }
        }
        write_i32(argv[5], out);
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
