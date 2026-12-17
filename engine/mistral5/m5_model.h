// m5_model.h — Mistral 5 Nano weight loader (official safetensors directory or packed M5PK file).
#pragma once
#include "m5_cfg.h"

namespace m5 {

// path: packed .m5pk file or directory holding the official consolidated-*.safetensors.
// mask bit il loads logical layer il (0..39); bit 40 loads the MTP block when the source has it.
constexpr uint64_t ALL_LAYERS = (1ull << (NL + 1)) - 1, TRUNK_LAYERS = (1ull << NL) - 1;
void load_model(const char* path, Model& m, uint64_t mask = ALL_LAYERS, int verbose = 1);

uint64_t deq_hash(const TensorRec& r);
void deq_row(const TensorRec& r, long row, float* host);

}  // namespace m5
