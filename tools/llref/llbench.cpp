// llbench: steady-state timing of llama.cpp on one sequence, for the orinfer time budget.
//
//   llbench <model.gguf> decode  <depth> <n_tok> <iters>   N tokens per llama_decode call, repeated
//   llbench <model.gguf> prefill <depth> <n_tok> <iters>   one N-token ubatch at the given depth, repeated
//
// Every llama_decode call is wrapped in an NVTX range ("decode N=.."), so nsys can attribute
// kernels and host time per call. Tokens are pseudo-random ids from the vocabulary.
#include "llama.h"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static uint32_t rng = 12345;
static llama_token rand_tok(int n_vocab) {
    rng = rng * 1664525u + 1013904223u;
    return (llama_token) ((rng >> 8) % (uint32_t) (n_vocab - 1000)) + 500;
}

// feed n tokens starting at pos, logits only for the last one, in ubatch-sized chunks if needed
static int feed(llama_context * ctx, llama_batch & b, int pos, int n, int n_vocab, int chunk) {
    for (int done = 0; done < n; done += chunk) {
        const int m = std::min(chunk, n - done);
        b.n_tokens = m;
        for (int i = 0; i < m; ++i) {
            b.token[i]     = rand_tok(n_vocab);
            b.pos[i]       = pos + done + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (done + i == n - 1);
        }
        if (int rc = llama_decode(ctx, b)) {
            fprintf(stderr, "llama_decode rc=%d\n", rc);
            return rc;
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s model.gguf decode|prefill depth n_tok iters\n", argv[0]);
        return 1;
    }
    const char * path  = argv[1];
    const std::string mode = argv[2];
    const int depth = atoi(argv[3]);
    const int n_tok = atoi(argv[4]);
    const int iters = atoi(argv[5]);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) { return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto cp = llama_context_default_params();
    const int fill_chunk = 512;
    cp.n_ctx    = depth + n_tok * (mode == "decode" ? iters + 2 : 1) + 512;
    cp.n_batch  = std::max(n_tok, fill_chunk);
    cp.n_ubatch = std::max(n_tok, fill_chunk);
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = false;
    // as llama-bench: windowed cache (the library default keeps a full-size SWA cache, which makes the
    // SWA layers attend over every cell; set LLBENCH_SWA_FULL=1 to measure that)
    cp.swa_full = getenv("LLBENCH_SWA_FULL") != nullptr;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { return 1; }

    llama_batch b = llama_batch_init(std::max(n_tok, fill_chunk), 0, 1);
    std::vector<double> t;

    if (mode == "decode") {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (depth > 0 && feed(ctx, b, 0, depth, n_vocab, fill_chunk)) { return 1; }
        llama_synchronize(ctx);
        int pos = depth;
        char name[64];
        snprintf(name, sizeof(name), "decode N=%d", n_tok);
        for (int it = 0; it < iters; ++it) {
            const double t0 = now_ms();
            nvtxRangePushA(name);
            if (feed(ctx, b, pos, n_tok, n_vocab, n_tok)) { return 1; }
            llama_synchronize(ctx);
            nvtxRangePop();
            t.push_back(now_ms() - t0);
            pos += n_tok;
        }
    } else {
        char name[64];
        snprintf(name, sizeof(name), "prefill N=%d d=%d", n_tok, depth);
        for (int it = 0; it < iters; ++it) {
            llama_memory_clear(llama_get_memory(ctx), true);
            nvtxRangePushA("fill depth");
            if (depth > 0 && feed(ctx, b, 0, depth, n_vocab, fill_chunk)) { return 1; }
            llama_synchronize(ctx);
            nvtxRangePop();
            const double t0 = now_ms();
            nvtxRangePushA(name);
            if (feed(ctx, b, depth, n_tok, n_vocab, n_tok)) { return 1; }
            llama_synchronize(ctx);
            nvtxRangePop();
            t.push_back(now_ms() - t0);
        }
    }

    // drop the first two calls (graph build/capture warmup) when there are enough
    std::vector<double> s(t.begin() + (t.size() > 4 ? 2 : 0), t.end());
    std::sort(s.begin(), s.end());
    const double med = s[s.size() / 2];
    printf("RESULT mode=%s depth=%d n_tok=%d iters=%d first=%.2fms median=%.3fms min=%.3fms per_tok=%.3fms tok_s=%.2f\n",
           mode.c_str(), depth, n_tok, iters, t[0], med, s.front(), med / n_tok, 1000.0 * n_tok / med);

    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
