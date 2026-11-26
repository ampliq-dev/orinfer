// vision.cpp — see vision.h. Two encoders behind one API:
//   native (default): stb_image decode + llama.cpp's inkling2v preprocessing ported here (size policy,
//                     Pillow-compatible bicubic) + the CUDA tower in vision_enc.cu;
//   mtmd:             llama.cpp's libmtmd (beb9d49, unmodified) does decode, preprocessing and the tower.
#include "vision.h"
#include "vision_enc.h"
#include "../core/frontend.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"  // /data/llama.cpp/vendor/stb (the decoder libmtmd uses)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace vis {
namespace {
mtmd_context* g_ctx = nullptr;     // mtmd backend
venc::Encoder* g_enc = nullptr;    // native backend
int g_cap = 4096;                  // effective process-wide token cap
constexpr int ALIGN = 40;          // patch 20 x merge 2
constexpr int MODEL_MAX = 4096;    // mtmd: set_limit_image_tokens(1, 4096) for inkling2v

void quiet_log(ggml_log_level, const char*, void*) {}

int ceil_al(int x) { return (x + ALIGN - 1) / ALIGN * ALIGN; }

// llama.cpp's size policy for inkling2v (mtmd-image.cpp): no resize unless the padded size exceeds the cap;
// then img_tool::calc_size_preserved_ratio (floor to the grid after scaling by sqrt(area / max_pixels)).
void target_size(int w, int h, int cap_tokens, int& tw, int& th, bool& resize) {
    const long maxpix = (long) cap_tokens * ALIGN * ALIGN;
    resize = (long) ceil_al(w) * ceil_al(h) > maxpix;
    if (!resize) { tw = w; th = h; return; }
    int wb = std::max(ALIGN, (int) std::round(w / (float) ALIGN) * ALIGN);
    int hb = std::max(ALIGN, (int) std::round(h / (float) ALIGN) * ALIGN);
    if ((long) wb * hb > maxpix) {
        const float beta = std::sqrt((float) h * w / maxpix);
        hb = std::max(ALIGN, (int) std::floor(h / beta / ALIGN) * ALIGN);
        wb = std::max(ALIGN, (int) std::floor(w / beta / ALIGN) * ALIGN);
    }
    tw = wb; th = hb;
}

// Pillow-compatible bicubic resample of RGB8 (a = -0.5, 22-bit fixed point, horizontal then vertical pass):
// a transcription of img_tool::resize_pillow in llama.cpp tools/mtmd/mtmd-image.cpp (MIT), bicubic only.
std::vector<uint8_t> resize_bicubic(const uint8_t* src, int sw, int sh, int dw, int dh) {
    constexpr int PB = 22;
    auto filt = [](double x) {
        constexpr double a = -0.5;
        if (x < 0) x = -x;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    auto clip8 = [](int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); };
    auto weights = [&](int in, int out, std::vector<int>& bounds, std::vector<int32_t>& w) {
        double scale = (double) in / out, fs = scale < 1.0 ? 1.0 : scale;
        const double support = 2.0 * fs;
        const int ks = (int) std::ceil(support) * 2 + 1;
        std::vector<double> pre((size_t) out * ks);
        bounds.resize((size_t) out * 2);
        for (int xx = 0; xx < out; ++xx) {
            const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
            double ww = 0;
            int xmin = (int) (center - support + 0.5); if (xmin < 0) xmin = 0;
            int xmax = (int) (center + support + 0.5); if (xmax > in) xmax = in;
            xmax -= xmin;
            int x = 0;
            for (; x < xmax; ++x) { const double v = filt((x + xmin - center + 0.5) * ss); pre[(size_t) xx * ks + x] = v; ww += v; }
            for (x = 0; x < xmax; ++x) if (ww != 0.0) pre[(size_t) xx * ks + x] /= ww;
            for (; x < ks; ++x) pre[(size_t) xx * ks + x] = 0;
            bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
        }
        w.resize((size_t) out * ks);
        const double sc = std::ldexp(1.0, PB);
        for (size_t i = 0; i < w.size(); ++i) w[i] = (int32_t) (pre[i] * sc + (pre[i] < 0 ? -0.5 : 0.5));
        return ks;
    };
    std::vector<uint8_t> cur(src, src + (size_t) sw * sh * 3);
    int cw = sw;
    if (dw != sw) {
        std::vector<int> b; std::vector<int32_t> k;
        const int ks = weights(sw, dw, b, k);
        std::vector<uint8_t> o((size_t) dw * sh * 3);
        for (int y = 0; y < sh; ++y)
            for (int xx = 0; xx < dw; ++xx) {
                const uint8_t* p = cur.data() + ((size_t) y * sw + b[xx * 2]) * 3;
                int32_t s0 = 1 << (PB - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < b[xx * 2 + 1]; ++x, p += 3) { const int32_t kk = k[(size_t) xx * ks + x]; s0 += p[0] * kk; s1 += p[1] * kk; s2 += p[2] * kk; }
                uint8_t* d = o.data() + ((size_t) y * dw + xx) * 3;
                d[0] = clip8(s0 >> PB); d[1] = clip8(s1 >> PB); d[2] = clip8(s2 >> PB);
            }
        cur.swap(o); cw = dw;
    }
    if (dh != sh) {
        std::vector<int> b; std::vector<int32_t> k;
        const int ks = weights(sh, dh, b, k);
        const size_t re = (size_t) cw * 3;
        std::vector<uint8_t> o(re * dh);
        std::vector<int32_t> acc(re);
        for (int yy = 0; yy < dh; ++yy) {
            std::fill(acc.begin(), acc.end(), 1 << (PB - 1));
            for (int y = 0; y < b[yy * 2 + 1]; ++y) {
                const uint8_t* r = cur.data() + (size_t) (b[yy * 2] + y) * re;
                const int32_t kk = k[(size_t) yy * ks + y];
                for (size_t i = 0; i < re; ++i) acc[i] += r[i] * kk;
            }
            for (size_t i = 0; i < re; ++i) o[(size_t) yy * re + i] = clip8(acc[i] >> PB);
        }
        cur.swap(o);
    }
    return cur;
}

bool fail(std::string* err, const std::string& m) { if (err) *err = m; return false; }

// ---------------------------------------------------------------- native backend
bool encode_native(const uint8_t* data, size_t n, Image& out, std::string* err, int max_tokens) {
    out = Image();
    int w, h, nc;
    uint8_t* px = stbi_load_from_memory(data, (int) n, &w, &h, &nc, 3);
    if (!px) return fail(err, std::string("cannot decode image: ") + stbi_failure_reason());
    out.src_w = w; out.src_h = h;
    const int cap = max_tokens > 0 ? std::min(max_tokens, g_cap) : g_cap;
    int tw, th; bool rs;
    target_size(w, h, cap, tw, th, rs);
    std::vector<uint8_t> scaled;
    const uint8_t* img = px;
    if (rs) { scaled = resize_bicubic(px, w, h, tw, th); img = scaled.data(); }
    if (const char* dp = getenv("ORINFER_VISION_DUMP_RGB")) {  // debug: the pixels the tower sees (PPM)
        if (FILE* f = fopen(dp, "wb")) { fprintf(f, "P6\n%d %d\n255\n", tw, th); fwrite(img, 1, (size_t) tw * th * 3, f); fclose(f); }
    }
    out.grid_x = ceil_al(tw) / ALIGN; out.grid_y = ceil_al(th) / ALIGN;
    out.rows = out.grid_x * out.grid_y;
    out.emb.resize((size_t) out.rows * mm::EMB_DIM);
    const int rows = venc::encode(g_enc, img, tw, th, out.emb.data(), &out.encode_ms);
    stbi_image_free(px);
    if (rows != out.rows) return fail(err, "vision encoder failed");
    return true;
}

// ---------------------------------------------------------------- mtmd backend
bool encode_bitmap(mtmd_bitmap* bm, Image& out, std::string* err, int max_tokens) {
    out = Image();
    out.src_w = (int) mtmd_bitmap_get_nx(bm); out.src_h = (int) mtmd_bitmap_get_ny(bm);
    mtmd_bitmap* use = bm;
    mtmd_bitmap* scaled = nullptr;
    if (max_tokens > 0 && max_tokens < g_cap) {  // per-call cap: pre-scale exactly as mtmd would with that cap
        int tw, th; bool rs;
        target_size(out.src_w, out.src_h, max_tokens, tw, th, rs);
        if (rs) {
            auto px = resize_bicubic(mtmd_bitmap_get_data(bm), out.src_w, out.src_h, tw, th);
            scaled = mtmd_bitmap_init((uint32_t) tw, (uint32_t) th, px.data());
            use = scaled;
        }
    }
    const char* marker = mtmd_default_marker();
    mtmd_input_text txt{marker, strlen(marker), false, true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* arr[1] = {use};
    bool ok = false;
    if (int r = mtmd_tokenize(g_ctx, chunks, &txt, arr, 1)) {
        fail(err, "mtmd_tokenize failed (" + std::to_string(r) + ")");
    } else {
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            out.rows = (int) mtmd_input_chunk_get_n_tokens(c);
            {  // mtmd reports no 2-D grid for this model; recompute it with the same policy
                int tw, th; bool rs;
                target_size((int) mtmd_bitmap_get_nx(use), (int) mtmd_bitmap_get_ny(use), g_cap, tw, th, rs);
                out.grid_x = ceil_al(tw) / ALIGN; out.grid_y = ceil_al(th) / ALIGN;
                if (out.grid_x * out.grid_y != out.rows) out.grid_x = out.grid_y = 0;  // unknown
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(g_ctx, c)) { fail(err, "mtmd_encode_chunk failed"); break; }
            out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const float* e = mtmd_get_output_embd(g_ctx);
            out.emb.assign(e, e + (size_t) out.rows * mm::EMB_DIM);
            ok = true;
            break;
        }
        if (!ok && err && err->empty()) *err = "no image chunk";
    }
    mtmd_input_chunks_free(chunks);
    if (scaled) mtmd_bitmap_free(scaled);
    return ok;
}

bool encode_mtmd(const uint8_t* data, size_t n, Image& out, std::string* err, int max_tokens) {
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(g_ctx, data, n, false, mtmd_helper_init_opt_default());
    if (!w.bitmap) return fail(err, "cannot decode image");
    if (w.video_ctx || mtmd_bitmap_is_audio(w.bitmap)) { mtmd_bitmap_free(w.bitmap); return fail(err, "not an image"); }
    const bool ok = encode_bitmap(w.bitmap, out, err, max_tokens);
    mtmd_bitmap_free(w.bitmap);
    return ok;
}
}  // namespace

bool init(const char* mmproj_path, const Options& opt) {
    if (g_ctx || g_enc) return true;
    g_cap = opt.max_tokens > 0 ? std::min(opt.max_tokens, MODEL_MAX) : MODEL_MAX;
    if (opt.backend == Backend::NATIVE) {
        g_enc = venc::create(mmproj_path);
        if (!g_enc) { fprintf(stderr, "vision: cannot load %s\n", mmproj_path); return false; }
        return true;
    }
    if (!opt.verbose) mtmd_helper_log_set(quiet_log, nullptr);
    auto cp = mtmd_context_params_default();
    cp.use_gpu = true;
    cp.print_timings = opt.verbose;
    cp.n_threads = 4;
    cp.warmup = opt.warmup;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // the ViT attends over up to 16,385 rows
    if (opt.max_tokens > 0) cp.image_max_tokens = opt.max_tokens;
    // libmtmd needs a libllama text model: the llama tokenizer backend's vocab-only one, or (native tokenizer) its own
    const llama_model* lm = (const llama_model*) fe::model();
    if (!lm && !fe::model_path().empty()) {
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        lm = llama_model_load_from_file(fe::model_path().c_str(), mp);   // kept for the process lifetime
    }
    g_ctx = lm ? mtmd_init_from_file(mmproj_path, lm, cp) : nullptr;
    if (!g_ctx || !mtmd_support_vision(g_ctx)) { fprintf(stderr, "vision: cannot load %s\n", mmproj_path); return false; }
    return true;
}

void shutdown() {
    if (g_ctx) mtmd_free(g_ctx);
    if (g_enc) venc::destroy(g_enc);
    g_ctx = nullptr; g_enc = nullptr;
}
bool ready() { return g_ctx != nullptr || g_enc != nullptr; }

bool encode_bytes(const uint8_t* data, size_t n, Image& out, std::string* err, int max_tokens) {
    if (g_enc) return encode_native(data, n, out, err, max_tokens);
    if (g_ctx) return encode_mtmd(data, n, out, err, max_tokens);
    return fail(err, "vision not initialised");
}

bool encode_file(const std::string& path, Image& out, std::string* err, int max_tokens) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail(err, "cannot open " + path);
    const std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return encode_bytes(b.data(), b.size(), out, err, max_tokens);
}

int tokens_for_size(int w, int h, int max_tokens) {
    const int cap = max_tokens > 0 ? std::min(max_tokens, g_cap) : g_cap;
    int tw, th; bool rs;
    target_size(w, h, cap, tw, th, rs);
    return (ceil_al(tw) / ALIGN) * (ceil_al(th) / ALIGN);
}

bool probe_bytes(const uint8_t* data, size_t n, int& w, int& h, std::string* err) {
    int nc = 0;
    if (n == 0 || n > (size_t) INT32_MAX || !stbi_info_from_memory(data, (int) n, &w, &h, &nc))
        return fail(err, std::string("cannot decode image: ") + (n ? stbi_failure_reason() : "empty"));
    return true;
}

int token_cap() { return g_cap; }

void append_user_turn(mm::Seq& seq, const std::vector<Part>& parts, bool first, const std::string& system,
                      const std::string& effort, int prefix_tok) {
    if (prefix_tok >= 0) seq.add_token(prefix_tok);
    std::string s;
    bool special = first;  // BOS handling as the text path: add_special on the conversation's first piece
    auto flush = [&]() {
        if (!s.empty()) seq.add_tokens(fe::tokenize(s, special));
        special = false; s.clear();
    };
    if (first) {
        if (!system.empty()) s += "<|message_system|><|content_text|>" + system + "<|end_message|>";
        s += "<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>";
    }
    for (const Part& p : parts) {
        if (p.image) {
            s += "<|message_user|><|content_image|>";
            flush();
            seq.add_embeddings(p.image->emb.data(), p.image->rows);
            s += "<|end_message|>";
        } else {
            s += "<|message_user|><|content_text|>" + p.text + "<|end_message|>";
        }
    }
    s += "<|message_model|>";
    flush();
}

}  // namespace vis
