// vision.cpp — see vision.h. libmtmd (llama.cpp beb9d49, unmodified) does decode, preprocessing and the
// vision tower; this file adds the per-call cap, the chat format and the engine-facing types.
#include "vision.h"
#include "frontend.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vis {
namespace {
mtmd_context* g_ctx = nullptr;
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

// area-average (box) resample of an RGB8 image, for downscaling
std::vector<uint8_t> box_resize(const uint8_t* src, int sw, int sh, int dw, int dh) {
    std::vector<float> tmp((size_t) dw * sh * 3);
    const double fx = (double) sw / dw, fy = (double) sh / dh;
    for (int x = 0; x < dw; ++x) {  // horizontal pass
        const double a = x * fx, b = a + fx;
        for (int y = 0; y < sh; ++y) {
            double acc[3] = {0, 0, 0};
            for (int sx = (int) a; sx < std::min(sw, (int) std::ceil(b)); ++sx) {
                const double wgt = std::min<double>(b, sx + 1) - std::max<double>(a, sx);
                for (int c = 0; c < 3; ++c) acc[c] += wgt * src[((size_t) y * sw + sx) * 3 + c];
            }
            for (int c = 0; c < 3; ++c) tmp[((size_t) y * dw + x) * 3 + c] = (float) (acc[c] / fx);
        }
    }
    std::vector<uint8_t> out((size_t) dw * dh * 3);
    for (int y = 0; y < dh; ++y) {  // vertical pass
        const double a = y * fy, b = a + fy;
        for (int x = 0; x < dw; ++x) {
            double acc[3] = {0, 0, 0};
            for (int sy = (int) a; sy < std::min(sh, (int) std::ceil(b)); ++sy) {
                const double wgt = std::min<double>(b, sy + 1) - std::max<double>(a, sy);
                for (int c = 0; c < 3; ++c) acc[c] += wgt * tmp[((size_t) sy * dw + x) * 3 + c];
            }
            for (int c = 0; c < 3; ++c) out[((size_t) y * dw + x) * 3 + c] = (uint8_t) std::lround(std::clamp(acc[c] / fy, 0.0, 255.0));
        }
    }
    return out;
}

bool fail(std::string* err, const std::string& m) { if (err) *err = m; return false; }

bool encode_bitmap(mtmd_bitmap* bm, Image& out, std::string* err, int max_tokens) {
    out = Image();
    out.src_w = (int) mtmd_bitmap_get_nx(bm); out.src_h = (int) mtmd_bitmap_get_ny(bm);
    mtmd_bitmap* use = bm;
    mtmd_bitmap* scaled = nullptr;
    if (max_tokens > 0 && max_tokens < g_cap) {
        int tw, th; bool rs;
        target_size(out.src_w, out.src_h, max_tokens, tw, th, rs);
        if (rs) {
            auto px = box_resize(mtmd_bitmap_get_data(bm), out.src_w, out.src_h, tw, th);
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
        if (!ok && out.rows == 0 && err && err->empty()) *err = "no image chunk";
    }
    mtmd_input_chunks_free(chunks);
    if (scaled) mtmd_bitmap_free(scaled);
    return ok;
}

bool encode_wrapped(mtmd_helper_bitmap_wrapper w, Image& out, std::string* err, int max_tokens) {
    if (!w.bitmap) return fail(err, "cannot decode image");
    if (w.video_ctx || mtmd_bitmap_is_audio(w.bitmap)) { mtmd_bitmap_free(w.bitmap); return fail(err, "not an image"); }
    const bool ok = encode_bitmap(w.bitmap, out, err, max_tokens);
    mtmd_bitmap_free(w.bitmap);
    return ok;
}
}  // namespace

bool init(const char* mmproj_path, const Options& opt) {
    if (g_ctx) return true;
    if (!opt.verbose) mtmd_helper_log_set(quiet_log, nullptr);
    auto cp = mtmd_context_params_default();
    cp.use_gpu = true;
    cp.print_timings = opt.verbose;
    cp.n_threads = 4;
    cp.warmup = opt.warmup;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // the ViT attends over up to 16,385 rows
    if (opt.max_tokens > 0) cp.image_max_tokens = opt.max_tokens;
    g_cap = opt.max_tokens > 0 ? std::min(opt.max_tokens, MODEL_MAX) : MODEL_MAX;
    g_ctx = mtmd_init_from_file(mmproj_path, fe::model(), cp);
    if (!g_ctx || !mtmd_support_vision(g_ctx)) { fprintf(stderr, "vision: cannot load %s\n", mmproj_path); return false; }
    return true;
}

void shutdown() { if (g_ctx) mtmd_free(g_ctx); g_ctx = nullptr; }
bool ready() { return g_ctx != nullptr; }

bool encode_file(const std::string& path, Image& out, std::string* err, int max_tokens) {
    if (!g_ctx) return fail(err, "vision not initialised (no --mmproj)");
    return encode_wrapped(mtmd_helper_bitmap_init_from_file(g_ctx, path.c_str(), false, mtmd_helper_init_opt_default()), out, err,
                          max_tokens);
}

bool encode_bytes(const uint8_t* data, size_t n, Image& out, std::string* err, int max_tokens) {
    if (!g_ctx) return fail(err, "vision not initialised (no --mmproj)");
    return encode_wrapped(mtmd_helper_bitmap_init_from_buf(g_ctx, data, n, false, mtmd_helper_init_opt_default()), out, err, max_tokens);
}

int tokens_for_size(int w, int h, int max_tokens) {
    const int cap = max_tokens > 0 ? std::min(max_tokens, g_cap) : g_cap;
    int tw, th; bool rs;
    target_size(w, h, cap, tw, th, rs);
    return (ceil_al(tw) / ALIGN) * (ceil_al(th) / ALIGN);
}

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
