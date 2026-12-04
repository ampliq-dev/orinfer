// q4_vision.h — image input for Qwen4-35B-A3B: image bytes -> input embedding rows plus their M-RoPE layout.
// Decode with stb_image (the decoder llama.cpp's mtmd helper uses), llama.cpp's qwen3vl_merger preprocessing ported here
// (size policy of mtmd_image_preprocessor_dyn_size: aspect kept, 32-pixel grid, 8 .. 4096 tokens, Python rounding;
// Pillow-compatible bicubic resample), and the CUDA tower of q4_vision_enc.cu.
//
// In the prompt an image is <|vision_start|> [rows embedding positions] <|vision_end|> (mtmd's img_beg / img_end for
// this projector). Image position r (merged cell (x, y) = (r % grid_x, r / grid_x)) takes the M-RoPE position
// (t, h, w) = (p0, p0 + y, p0 + x), p0 = the rope position of the image's first row; the text after it continues at
// p0 + max(grid_x, grid_y) (mtmd MTMD_POS_TYPE_MROPE). For the PLE n-gram hash an image position is the token
// <|image_pad|> (qwen4exp.ple.image_token_id), as llama.cpp hashes embedding positions.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4vis {

constexpr int EMB_DIM = 2048;
constexpr int MODEL_MIN = 8, MODEL_MAX = 4096;   // llama.cpp: set_limit_image_tokens(8, 4096) for qwen3vl_merger

struct Image {
    int rows = 0;               // embedding positions (= image tokens) = grid_x * grid_y
    int grid_x = 0, grid_y = 0; // merged grid; each token covers 32 x 32 pixels of the resized image
    int src_w = 0, src_h = 0;   // decoded size
    int w = 0, h = 0;           // resized size (multiples of 32)
    double encode_ms = 0;       // tower time (GPU, synchronous)
    double prep_ms = 0;         // decode + resize (host)
    std::vector<float> emb;     // [rows][EMB_DIM]
    int n_pos() const { return grid_x > grid_y ? grid_x : grid_y; }
};

// max_tokens: process-wide cap (0 = 4096), as llama-server --image-max-tokens
bool init(const char* mmproj_path, int max_tokens = 0);
bool ready();
int token_cap();

// decode + preprocess + encode; max_tokens > 0 caps this image below the process cap. Thread-unsafe.
bool encode_bytes(const uint8_t* data, size_t n, Image& out, std::string* err = nullptr, int max_tokens = 0);
bool encode_file(const std::string& path, Image& out, std::string* err = nullptr, int max_tokens = 0);

// image size from the header only (no pixel decode) and the grid that size gets
bool probe_bytes(const uint8_t* data, size_t n, int& w, int& h, std::string* err = nullptr);
void grid_for_size(int w, int h, int max_tokens, int& gx, int& gy);

}  // namespace q4vis
