// vision_enc.h — native CUDA vision tower of Inkling-2-Mini, reading the mmproj GGUF (llama.cpp `clip`,
// projector inkling2v, Q8_0 matrices): ViT 23 x 1024 (16 heads of 64, 2D RoPE, learned positions resized
// bilinearly, CLS row), 2 x 2 merge, projector 4096 -> 4096 -> 2304 (erf GELU). Same graph as llama.cpp's
// tools/mtmd/models/inkling2v.cpp, with f16 tensor-core GEMMs over the exactly decoded Q8_0 blocks (no q8_1
// activation rounding) and a flash attention for head size 64.
#pragma once
#include <cstdint>

namespace venc {
struct Encoder;
Encoder* create(const char* mmproj_path);  // nullptr on failure; weights stay on the GPU (~330 MB)
void destroy(Encoder* e);
// rgb: w x h x 3 bytes, the image at its final size (any downscale already done). Pads right/bottom to the
// 40-pixel grid with raw -1, normalises (x - 127.5) / 127.5 and patches on the GPU. out: host [rows][2304].
// Returns rows = (ceil(w/40)) * (ceil(h/40)), or -1. *ms = GPU time of the whole encode (synchronous).
int encode(Encoder* e, const uint8_t* rgb, int w, int h, float* out, double* ms);
}  // namespace venc
