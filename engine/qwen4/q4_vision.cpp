// q4_vision.cpp — see q4_vision.h. Host side: stb_image decode, llama.cpp's size policy and Pillow bicubic for this
// projector (tools/mtmd/mtmd-image.cpp: mtmd_image_preprocessor_dyn_size, img_tool::calc_size_preserved_ratio,
// img_tool::resize_pillow; MIT), then the tower (q4_vision_enc.cu).
#include "q4_vision.h"
#include "q4_vision_enc.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"  // llama.cpp vendor/stb (the decoder of mtmd_helper_bitmap_init_from_buf)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace q4vis {
namespace {
q4v::Encoder* g_enc = nullptr;
int g_cap = MODEL_MAX;
constexpr int AL = q4v::ALIGN;   // 32

// img_tool::calc_size_preserved_ratio with align 32, min_pixels 8 * 1024, max_pixels cap * 1024, round half to even
// (float arithmetic, as llama.cpp)
void target_size(int width, int height, int cap, int& tw, int& th) {
    const int min_pixels = MODEL_MIN * AL * AL, max_pixels = cap * AL * AL;
    auto round_f = [](float x) { return (int) std::nearbyint(x / (float) AL) * AL; };
    auto ceil_f = [](float x) { return (int) std::ceil(x / (float) AL) * AL; };
    auto floor_f = [](float x) { return (int) std::floor(x / (float) AL) * AL; };
    int w_bar = std::max(AL, round_f((float) width)), h_bar = std::max(AL, round_f((float) height));
    if (h_bar * w_bar > max_pixels) {
        const float beta = std::sqrt((float) height * width / max_pixels);
        h_bar = std::max(AL, floor_f(height / beta));
        w_bar = std::max(AL, floor_f(width / beta));
    } else if (h_bar * w_bar < min_pixels) {
        const float beta = std::sqrt((float) min_pixels / ((float) height * width));
        h_bar = ceil_f(height * beta);
        w_bar = ceil_f(width * beta);
    }
    tw = w_bar; th = h_bar;
}

// Pillow-compatible bicubic resample of RGB8 (a = -0.5, 22-bit fixed point, horizontal then vertical pass), as
// img_tool::resize_pillow (bicubic); the same transcription as engine/inkling/vision.cpp.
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
int cap_of(int max_tokens) { return max_tokens > 0 ? std::min(max_tokens, g_cap) : g_cap; }
}  // namespace

bool init(const char* mmproj_path, int max_tokens) {
    if (g_enc) return true;
    g_cap = max_tokens > 0 ? std::min(std::max(max_tokens, MODEL_MIN), MODEL_MAX) : MODEL_MAX;
    g_enc = q4v::create(mmproj_path);
    if (!g_enc) { fprintf(stderr, "vision: cannot load %s\n", mmproj_path); return false; }
    return true;
}
bool ready() { return g_enc != nullptr; }
int token_cap() { return g_cap; }

void grid_for_size(int w, int h, int max_tokens, int& gx, int& gy) {
    int tw, th;
    target_size(w, h, cap_of(max_tokens), tw, th);
    gx = tw / AL; gy = th / AL;
}

bool encode_bytes(const uint8_t* data, size_t n, Image& out, std::string* err, int max_tokens) {
    out = Image();
    if (!g_enc) return fail(err, "vision not initialised");
    if (n == 0 || n > (size_t) INT32_MAX) return fail(err, "empty or oversized image data");
    const auto t0 = std::chrono::steady_clock::now();
    int w, h, nc;
    uint8_t* px = stbi_load_from_memory(data, (int) n, &w, &h, &nc, 3);
    if (!px) return fail(err, std::string("cannot decode image: ") + stbi_failure_reason());
    out.src_w = w; out.src_h = h;
    int tw, th;
    target_size(w, h, cap_of(max_tokens), tw, th);
    std::vector<uint8_t> scaled;
    const uint8_t* img = px;
    if (tw != w || th != h) { scaled = resize_bicubic(px, w, h, tw, th); img = scaled.data(); }
    if (const char* dp = getenv("Q4_VISION_DUMP_RGB")) {   // debug: the pixels the tower sees (PPM)
        if (FILE* f = fopen(dp, "wb")) { fprintf(f, "P6\n%d %d\n255\n", tw, th); fwrite(img, 1, (size_t) tw * th * 3, f); fclose(f); }
    }
    out.w = tw; out.h = th;
    out.grid_x = tw / AL; out.grid_y = th / AL;
    out.rows = out.grid_x * out.grid_y;
    out.emb.resize((size_t) out.rows * EMB_DIM);
    out.prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int rows = q4v::encode(g_enc, img, tw, th, out.emb.data(), &out.encode_ms);
    stbi_image_free(px);
    if (rows != out.rows) return fail(err, "vision encoder failed");
    return true;
}

bool encode_file(const std::string& path, Image& out, std::string* err, int max_tokens) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail(err, "cannot open " + path);
    const std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return encode_bytes(b.data(), b.size(), out, err, max_tokens);
}

bool probe_bytes(const uint8_t* data, size_t n, int& w, int& h, std::string* err) {
    int nc = 0;
    if (n == 0 || n > (size_t) INT32_MAX || !stbi_info_from_memory(data, (int) n, &w, &h, &nc))
        return fail(err, std::string("cannot decode image: ") + (n ? stbi_failure_reason() : "empty"));
    return true;
}

}  // namespace q4vis
