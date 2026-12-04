// q4_vision_enc.h — native CUDA vision tower of Qwen4-35B-A3B, reading the mmproj GGUF (llama.cpp `clip`, projector
// qwen3vl_merger, BF16 matrices): patch 16 (two temporal kernels summed for a still image), learned positions 48 x 48
// resized bilinearly (align corners), ViT 27 x 1152 (16 heads of 72, 2D RoPE on the (y, x) patch position,
// tanh GELU MLP 4304), post LayerNorm, 2 x 2 merge (the four patches of a cell are consecutive rows), projector
// 4608 -> 4608 -> 2048 (tanh GELU). Same graph as llama.cpp tools/mtmd/models/qwen3vl.cpp (no deepstack layers in this
// file), with f16 tensor-core GEMMs over the BF16 weights converted to f16 and a flash attention for head size 72.
#pragma once
#include <cstdint>

namespace q4v {
constexpr int TXT = 2048;     // projector output = the language model's input width
constexpr int ALIGN = 32;     // patch 16 x merge 2
struct Encoder;
Encoder* create(const char* mmproj_path);  // nullptr on failure; weights stay on the GPU (~0.9 GB)
void destroy(Encoder* e);
// rgb: w x h x 3 bytes, w and h multiples of 32 (the preprocessed image). out: host [rows][2048] with rows =
// (w / 32) * (h / 32) in raster order of the merged grid. Returns rows or -1. *ms = GPU time (synchronous).
int encode(Encoder* e, const uint8_t* rgb, int w, int h, float* out, double* ms);
}  // namespace q4v
