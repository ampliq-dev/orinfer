// vision.h — image input for Inkling-2-Mini: image bytes -> input embedding rows, and the chat format with
// image parts. Two encoders, both on the GPU in-process, both reading the mmproj GGUF:
//   NATIVE (default): vision_enc.cu (f16 tensor cores) + llama.cpp's inkling2v preprocessing ported to
//                     vision.cpp (stb_image decode, size policy, Pillow-compatible bicubic downscale);
//   MTMD:             llama.cpp's libmtmd (unmodified, /data/llama.cpp/build/bin): bit-identical to
//                     llama-server's embeddings, but ~3x slower on large images.
//
// Call fe::init(model) first (the tokenizer); the MTMD backend reuses its vocab-only llama_model.
#pragma once
#include "mm.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vis {

enum class Backend { NATIVE, MTMD };

struct Options {
    Backend backend = Backend::NATIVE;
    int max_tokens = 0;    // process-wide cap on image tokens (0 = the model's 4096). Same policy as llama-server
                           // --image-max-tokens: larger images are downscaled (aspect kept, 40 px grid, bicubic)
    bool warmup = false;   // MTMD: run mtmd's warm-up encode at init
    bool verbose = false;  // MTMD: mtmd log output
};

struct Image {
    int rows = 0;               // embedding positions this image takes in the prompt (= image tokens)
    int grid_x = 0, grid_y = 0; // token grid (rows = grid_x * grid_y); each token covers 40 x 40 pixels
    int src_w = 0, src_h = 0;   // decoded image size before any downscale
    double encode_ms = 0;       // vision tower time (GPU, synchronous)
    std::vector<float> emb;     // [rows][mm::EMB_DIM]
};

bool init(const char* mmproj_path, const Options& opt = Options());
void shutdown();
bool ready();

// Decode (PNG, JPEG, BMP, GIF, TGA, PSD, HDR, PNM via stb_image; alpha dropped) and encode. max_tokens > 0
// caps this image below the process cap, with the same downscale policy (= llama-server started with
// --image-max-tokens max_tokens). Thread-unsafe (one encode at a time). Returns false and sets *err on failure.
bool encode_file(const std::string& path, Image& out, std::string* err = nullptr, int max_tokens = 0);
bool encode_bytes(const uint8_t* data, size_t n, Image& out, std::string* err = nullptr, int max_tokens = 0);

// Image tokens an image of w x h pixels would take (no decode, no encode), with the same policy.
int tokens_for_size(int w, int h, int max_tokens = 0);

// Image size from the file header only (stb_image's info call: no pixel decode). Thread-safe.
bool probe_bytes(const uint8_t* data, size_t n, int& w, int& h, std::string* err = nullptr);

// The effective process-wide token cap (after init).
int token_cap();

// One part of a user message: text, or an image (image != nullptr).
struct Part {
    std::string text;
    const Image* image = nullptr;
};

// Append one user turn plus the model header to seq, in the Inkling-2 chat format exactly as llama-server
// renders it with --mmproj (template + its media fix-up): every part is its own message block,
//   text  -> <|message_user|><|content_text|>TEXT<|end_message|>
//   image -> <|message_user|><|content_image|>[rows embedding positions]<|end_message|>
// then <|message_model|>. first = start of the conversation (system prompt and the thinking-effort line).
// prefix_tok >= 0 is put in front (the end-of-generation token of the previous turn, in chat).
void append_user_turn(mm::Seq& seq, const std::vector<Part>& parts, bool first, const std::string& system,
                      const std::string& effort, int prefix_tok = -1);

}  // namespace vis
