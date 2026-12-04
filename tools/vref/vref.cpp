// vref: llama.cpp + libmtmd reference for the orinfer vision path (links the unmodified beb9d49 build).
//
//   vref <model.gguf> <mmproj.gguf> <outdir> --prompt-file F [--image IMG]... [--gen N] [--max-tokens N]
//        [--encode-only] [--reps R] [--n-embd N]
//
// The prompt file is the chat-formatted text with one "<__media__>" marker per image (mtmd replaces each
// marker with "<|content_image|>" + the image embeddings, exactly as llama-server does after its Inkling
// template fix-up). Outputs in <outdir>:
//   emb.f32         all image embedding rows, concatenated in prompt order [rows][2304]
//   images.txt      per image: rows, preprocessed nx ny, encode ms (each rep)
//   seq.i32         the whole prompt; text tokens as ids, image position j as -1-j (row j of emb.f32)
//   gen.i32         greedy continuation (--gen N tokens)
//   logits_gen.f32  logits of the last prompt position, then of each generated token but the last [N][V]
// --encode-only loads the text model vocab-only (no weights) and only times / dumps the encodes.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char* arg(int argc, char** argv, const char* k, const char* def = nullptr) {
    for (int i = 0; i < argc - 1; ++i) if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static bool flag(int argc, char** argv, const char* k) {
    for (int i = 0; i < argc; ++i) if (!strcmp(argv[i], k)) return true;
    return false;
}
static void wr(const std::string& p, const void* d, size_t n) { FILE* f = fopen(p.c_str(), "wb"); fwrite(d, 1, n, f); fclose(f); }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: vref model mmproj outdir --prompt-file F [--image I]...\n"); return 1; }
    const std::string out = argv[3];
    const bool enc_only = flag(argc, argv, "--encode-only");
    const int n_gen = atoi(arg(argc, argv, "--gen", "0"));
    const int reps = atoi(arg(argc, argv, "--reps", "1"));
    std::vector<std::string> images;
    for (int i = 0; i < argc - 1; ++i) if (!strcmp(argv[i], "--image")) images.push_back(argv[i + 1]);
    std::string prompt;
    if (const char* pf = arg(argc, argv, "--prompt-file")) {
        FILE* f = fopen(pf, "rb"); char b[1 << 16]; size_t n = fread(b, 1, sizeof b, f); fclose(f); prompt.assign(b, n);
    } else {
        for (size_t i = 0; i < images.size(); ++i) prompt += mtmd_default_marker();
    }

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = enc_only;
    mp.n_gpu_layers = enc_only ? 0 : 99;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    auto cp = mtmd_context_params_default();
    cp.use_gpu = true;
    cp.print_timings = true;
    cp.n_threads = 6;
    cp.warmup = true;
    if (const char* mt = arg(argc, argv, "--max-tokens")) cp.image_max_tokens = atoi(mt);
    mtmd_context* mctx = mtmd_init_from_file(argv[2], model, cp);
    if (!mctx) { fprintf(stderr, "mtmd init failed\n"); return 1; }

    std::vector<mtmd_bitmap*> bm;
    for (auto& p : images) {
        auto w = mtmd_helper_bitmap_init_from_file(mctx, p.c_str(), false, mtmd_helper_init_opt_default());
        if (!w.bitmap) { fprintf(stderr, "cannot load %s\n", p.c_str()); return 1; }
        bm.push_back(w.bitmap);
    }
    mtmd_input_text txt{prompt.c_str(), prompt.size(), true, true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const std::vector<const mtmd_bitmap*> cbm(bm.begin(), bm.end());
    if (int r = mtmd_tokenize(mctx, chunks, &txt, cbm.data(), cbm.size())) { fprintf(stderr, "mtmd_tokenize: %d\n", r); return 1; }

    // 0 when vocab-only: --n-embd (default 2304, Inkling; Qwen4 2048)
    const int n_embd = llama_model_n_embd_inp(model) > 0 ? llama_model_n_embd_inp(model) : atoi(arg(argc, argv, "--n-embd", "2304"));
    std::vector<int> seq;
    std::vector<float> emb;
    FILE* fi = fopen((out + "/images.txt").c_str(), "w");
    int rows = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n; const llama_token* t = mtmd_input_chunk_get_tokens_text(c, &n);
            seq.insert(seq.end(), t, t + n);
            continue;
        }
        const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(c);
        const int n = (int) mtmd_input_chunk_get_n_tokens(c);
        fprintf(fi, "rows %d  pos %d  grid %zu x %zu  encode_ms", n, (int) mtmd_input_chunk_get_n_pos(c),
                mtmd_image_tokens_get_nx(it), mtmd_image_tokens_get_ny(it));
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(mctx, c)) { fprintf(stderr, "encode failed\n"); return 1; }
            auto t1 = std::chrono::steady_clock::now();
            fprintf(fi, " %.1f", std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        fprintf(fi, "\n");
        const float* e = mtmd_get_output_embd(mctx);
        emb.insert(emb.end(), e, e + (size_t) n * n_embd);
        for (int j = 0; j < n; ++j) seq.push_back(-1 - (rows + j));
        rows += n;
    }
    fclose(fi);
    wr(out + "/emb.f32", emb.data(), emb.size() * 4);
    wr(out + "/seq.i32", seq.data(), seq.size() * 4);
    printf("prompt: %zu positions, %d image rows, %zu images\n", seq.size(), rows, images.size());
    if (enc_only) return 0;

    auto ccp = llama_context_default_params();
    ccp.n_ctx = std::max<int>(8192, (int) seq.size() + n_gen + 64);
    ccp.n_batch = 2048; ccp.n_ubatch = 512;
    ccp.swa_full = false;
    ccp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context* lctx = llama_init_from_model(model, ccp);
    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, 2048, true, &n_past)) { fprintf(stderr, "eval failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int V = llama_vocab_n_tokens(vocab);
    std::vector<int> gen;
    std::vector<float> lg;
    for (int g = 0; g < n_gen; ++g) {
        const float* l = llama_get_logits_ith(lctx, -1);
        lg.insert(lg.end(), l, l + V);
        int best = 0;
        for (int v = 1; v < V; ++v) if (l[v] > l[best]) best = v;
        gen.push_back(best);
        if (llama_vocab_is_eog(vocab, best)) break;
        llama_batch b = llama_batch_get_one(&gen.back(), 1);
        if (llama_decode(lctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    wr(out + "/gen.i32", gen.data(), gen.size() * 4);
    wr(out + "/logits_gen.f32", lg.data(), lg.size() * 4);
    std::string s;
    for (int t : gen) { char buf[256]; int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true); if (n > 0) s.append(buf, n); }
    printf("gen (%zu tokens, V=%d): %s\n", gen.size(), V, s.c_str());
    return 0;
}
