// m5_pack.h — packed engine weight file ("M5PK"): directory + 4096-aligned plane data.
// One entry per internal tensor: F32 vector, BF16 matrix, or MXFP4 matrix (codes plane 0, scales plane 1).
#pragma once
#include <cstdint>
#include "m5_cfg.h"

namespace m5 {

constexpr char M5PK_MAGIC[8] = {'M', '5', 'P', 'K', '\0', '\0', '\0', '\0'};
constexpr uint32_t M5PK_VERSION = 1;
constexpr uint32_t M5PK_FLAG_MTP = 1;

struct PackHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t total_bytes;
};
struct PackEntry {
    uint8_t fmt = 0;
    uint8_t flags = 0;
    uint16_t pad = 0;
    uint32_t K = 0;
    uint64_t rows = 0;
    uint64_t off0 = 0, bytes0 = 0;
    uint64_t off1 = 0, bytes1 = 0;
};

}  // namespace m5
