// lldump: dump per-visit reference tensors from llama.cpp for the orinfer correctness plan (DESIGN §8.1).
//
//   lldump <model.gguf> <outdir> <spec>
//
// spec is one of:
//   prompt:<textfile>:<n_tokens>[:<chunk>]   tokenize the file (BOS per vocab), keep the first n tokens,
//                                            feed them in calls of <chunk> tokens (default: all at once)
//   decode:<textfile>:<n_prompt>:<n_dec>     feed n_prompt tokens in one call, then n_dec greedy steps of one
//                                            token per call (S3); also writes the tokens to tokens_all.i32
//   tokens:<i32file>:<n_prompt>:<n_batch>    feed n_prompt tokens from the file in one call, then the next
//                                            n_batch tokens as one call (S4)
//
// Every call records logits for every token. Tensors whose name matches the list below are copied to
// <outdir>/<name>.c<call>.f32 (or .i32), with shapes in <outdir>/index.jsonl. Names carry the cache slot:
// slot -> visit is  s<6: s | s<18: s (pass 0) | s>=24: 18 + (s-24) (passes 1,2) | 18<=s<24: 42 + (s-18).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const char * WANT[] = {
    "attn_out-", "ffn_inp-", "ffn_out-", "l_out-", "ffn_moe_topk-", "ffn_moe_weights_scaled-",
    "Qcur-", "Kcur-", "Vcur-", "Rcur-",
    "result_norm", "result_output",
};

struct Dumper {
    std::string dir;
    int call = 0;
    FILE * index = nullptr;
    std::vector<char> buf;
};

static bool wanted(const char * name) {
    static const bool qkv = getenv("LLDUMP_QKV") != nullptr; // Q/K/V/R only on request (large)
    for (const char * w : WANT) {
        if (!qkv && w[1] == 'c' && w[2] == 'u') { continue; }
        size_t n = strlen(w);
        if (strncmp(name, w, n) == 0) {
            // exact names for result_*, prefix + digits for per-layer names
            if (w[n - 1] != '-') { return strcmp(name, w) == 0; }
            const char * p = name + n;
            if (!*p) { return false; }
            for (; *p; ++p) { if (*p < '0' || *p > '9') { return false; } }
            return true;
        }
    }
    return false;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (!wanted(t->name)) { return ask ? false : true; }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) { return ask ? false : true; }
    if (ask) { return true; }
    auto * d = (Dumper *) ud;
    const size_t es = ggml_element_size(t);
    // copy the whole backing range, then gather by strides
    size_t span = 0;
    for (int i = 0; i < 4; ++i) { span += (t->ne[i] - 1) * t->nb[i]; }
    span += es;
    d->buf.resize(span);
    ggml_backend_tensor_get(t, d->buf.data(), 0, span);
    std::vector<char> out((size_t) ggml_nelements(t) * es);
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        memcpy(&out[o], &d->buf[i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]], es);
        o += es;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.c%d.%s", d->dir.c_str(), t->name, d->call, t->type == GGML_TYPE_F32 ? "f32" : "i32");
    FILE * f = fopen(path, "wb");
    fwrite(out.data(), 1, out.size(), f);
    fclose(f);
    fprintf(d->index, "{\"name\":\"%s\",\"call\":%d,\"type\":\"%s\",\"ne\":[%lld,%lld,%lld,%lld]}\n", t->name, d->call,
            t->type == GGML_TYPE_F32 ? "f32" : "i32", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
            (long long) t->ne[3]);
    return true;
}

static std::vector<std::string> split(const std::string & s, char c) {
    std::vector<std::string> r; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, c)) { r.push_back(x); }
    return r;
}

static std::vector<llama_token> tokenize_file(const llama_vocab * vocab, const std::string & path) {
    std::ifstream f(path); std::stringstream ss; ss << f.rdbuf();
    std::string text = ss.str();
    std::vector<llama_token> toks(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, true); }
    toks.resize(n);
    return toks;
}

static void write_i32(const std::string & path, const std::vector<llama_token> & v) {
    FILE * f = fopen(path.c_str(), "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f);
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf outdir spec\n", argv[0]); return 1; }
    Dumper d; d.dir = argv[2];
    const auto spec = split(argv[3], ':');
    std::string cmd = "mkdir -p " + d.dir; if (system(cmd.c_str())) { return 1; }
    d.index = fopen((d.dir + "/index.jsonl").c_str(), "w");

    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    std::vector<int> calls; // sizes of the calls
    int n_dec = 0;
    if (spec[0] == "prompt") {
        toks = tokenize_file(vocab, spec[1]);
        const int n = std::min<int>(atoi(spec[2].c_str()), toks.size());
        toks.resize(n);
        const int chunk = spec.size() > 3 ? atoi(spec[3].c_str()) : n;
        for (int done = 0; done < n; done += chunk) { calls.push_back(std::min(chunk, n - done)); }
    } else if (spec[0] == "decode") {
        toks = tokenize_file(vocab, spec[1]);
        toks.resize(std::min<int>(atoi(spec[2].c_str()), toks.size()));
        calls.push_back(toks.size());
        n_dec = atoi(spec[3].c_str());
    } else if (spec[0] == "tokens") {
        std::ifstream f(spec[1], std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
        toks.resize(b.size() / 4); memcpy(toks.data(), b.data(), b.size());
        const int np = atoi(spec[2].c_str()), nb = atoi(spec[3].c_str());
        toks.resize(np + nb); calls = {np, nb};
    } else { fprintf(stderr, "bad spec\n"); return 1; }

    int max_call = 1; for (int c : calls) { max_call = std::max(max_call, c); }
    auto cp = llama_context_default_params();
    cp.n_ctx = toks.size() + n_dec + 256;
    cp.n_batch = cp.n_ubatch = std::max(max_call, 512);
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = false;
    cp.cb_eval = cb; cp.cb_eval_user_data = &d;
    llama_context * ctx = llama_init_from_model(model, cp);

    llama_batch b = llama_batch_init(std::max(max_call, 1), 0, 1);
    int pos = 0;
    auto run = [&](const llama_token * t, int n) {
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) { b.token[i] = t[i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
        llama_synchronize(ctx);
        pos += n; d.call++;
    };
    int off = 0;
    for (int c : calls) { run(toks.data() + off, c); off += c; }
    for (int s = 0; s < n_dec; ++s) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        llama_token best = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
        toks.push_back(best);
        run(&best, 1);
    }
    write_i32(d.dir + "/tokens.i32", toks);
    FILE * m = fopen((d.dir + "/calls.txt").c_str(), "w");
    for (int c : calls) { fprintf(m, "%d\n", c); } for (int s = 0; s < n_dec; ++s) { fprintf(m, "1\n"); }
    fclose(m); fclose(d.index);
    printf("dumped %zu tokens in %d calls to %s\n", toks.size(), d.call, d.dir.c_str());
    llama_batch_free(b); llama_free(ctx); llama_model_free(model);
    return 0;
}
