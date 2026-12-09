// q4_ple.h — host side of the PLE n-gram hash embedding (layer 1): the 160M-row IQ4_NL table of split 2 stays in the
// file (mmap, page cache / SSD); per token the host hashes the token's n-gram context, copies the 16 rows (72 bytes
// each) into a pinned buffer that the device reads directly (q4_kernels.cuh k_ple_emb).
//
// Hash (llama.cpp qwen4exp.cpp, llm_graph_input_qwen4exp_ple::set_input): ctx[0] = token, ctx[s] = the token s
// positions back (s = 1, 2); a missing predecessor (before position 0) or a predecessor equal to ple.eos_token_id
// cuts the window: it and everything older read as eos. For n = 2, 3: mixed = (ctx0 * m0) ^ ... ^ (ctx[n-1] * m[n-1])
// (uint64 wrap-around); head h = (n - 2) * 8 + g: row = mixed % vocab[h] + offset[h]. The rows are laid out head-major
// (value h * 128 + j of the 2048-vector).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "base/gguf.h"
#include "q4_cfg.h"

namespace qw {

struct Ple {
    static constexpr int ROWB = PLE_HD / 32 * 18;   // 72 bytes per IQ4_NL row of 128 values
    static constexpr int TOKB = PLE_NH * ROWB;      // 1152 bytes per token
    int fd = -1;
    const uint8_t* map = nullptr;
    size_t map_len = 0;
    uint64_t data_off = 0, nrows = 0;
    uint64_t mult[3] = {0, 0, 0};
    uint64_t off[PLE_NH] = {}, vs[PLE_NH] = {};
    int64_t eos = -1;
    double gather_s = 0;   // accumulated host time in gather()
    long gathered = 0;

    // split1: the model file (hash constants); split2: the file holding per_layer_token_embd.weight
    void open(const char* split1, const std::string& split2) {
        gguf::File g1(split1);
        auto need = [&](const char* k, size_t n) -> const std::vector<uint64_t>& {
            auto it = g1.arr.find(k);
            if (it == g1.arr.end() || it->second.size() != n) { fprintf(stderr, "ple: %s missing or not %zu long\n", k, n); exit(1); }
            return it->second;
        };
        const auto& m = need("qwen4exp.ple.layer_multipliers", 3);
        for (int i = 0; i < 3; ++i) mult[i] = m[i];
        const auto& o = need("qwen4exp.ple.head_offsets", PLE_NH);
        const auto& v = need("qwen4exp.ple.head_vocab_sizes", PLE_NH);
        for (int h = 0; h < PLE_NH; ++h) { off[h] = o[h]; vs[h] = v[h]; }
        if (!g1.num.count("qwen4exp.ple.eos_token_id")) { fprintf(stderr, "ple: no eos_token_id\n"); exit(1); }
        eos = (int64_t) g1.num["qwen4exp.ple.eos_token_id"];
        if ((long) g1.num["qwen4exp.ple.ngram_size"] != 3 || (long) g1.num["qwen4exp.ple.heads_per_ngram"] != 8 ||
            (long) g1.num["qwen4exp.ple.conv_kernel"] != PLE_K || (long) g1.num["qwen4exp.embedding_length_per_layer_input"] != PLE_HD) {
            fprintf(stderr, "ple: unexpected n-gram configuration\n"); exit(1);
        }
        gguf::File g2(split2.c_str());
        const auto& t = g2.get("per_layer_token_embd.weight");
        if (t.type != gguf::IQ4_NL || t.ne.size() != 2 || t.ne[0] != (uint64_t) PLE_HD) { fprintf(stderr, "ple: table is not IQ4_NL [128, rows]\n"); exit(1); }
        nrows = t.ne[1];
        for (int h = 0; h < PLE_NH; ++h)
            if (off[h] + vs[h] > nrows) { fprintf(stderr, "ple: head %d range beyond the table\n", h); exit(1); }
        data_off = t.offset;
        fd = ::open(split2.c_str(), O_RDONLY);
        if (fd < 0) { perror("ple open"); exit(1); }
        map_len = (size_t) (data_off + nrows * ROWB);
        map = (const uint8_t*) mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) { perror("ple mmap"); exit(1); }
        madvise((void*) map, map_len, MADV_RANDOM);
        printf("ple: table %.2f GB (%lu rows), mmap, page cache\n", nrows * ROWB / 1e9, (unsigned long) nrows);
    }

    // the 16 row indices of the token at index i of seq (seq[0..i] = tokens of the sequence so far)
    void rows_at(const int* seq, int i, uint32_t* idx) const {
        int64_t ctx[3];
        ctx[0] = seq[i];
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int64_t t = cut || i - s < 0 ? -1 : seq[i - s];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
            for (int g = 0; g < 8; ++g) {
                const int h = (n - 2) * 8 + g;
                idx[h] = (uint32_t) (mixed % vs[h] + off[h]);
            }
        }
    }

    // rows of tokens seq[i0 .. i0 + n) -> dst (n * TOKB bytes): read-ahead hints for all pages first, then copy
    void gather(const int* seq, int i0, int n, uint8_t* dst) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> idx((size_t) n * PLE_NH);
        for (int k = 0; k < n; ++k) rows_at(seq, i0 + k, &idx[(size_t) k * PLE_NH]);
        const long pg = 4096;
        for (uint32_t r : idx) {
            const uint64_t a = data_off + (uint64_t) r * ROWB;
            const uint64_t p0 = a & ~(uint64_t) (pg - 1), p1 = (a + ROWB - 1) & ~(uint64_t) (pg - 1);
            madvise((void*) (map + p0), (size_t) (p1 - p0 + pg), MADV_WILLNEED);
        }
        for (size_t k = 0; k < idx.size(); ++k) memcpy(dst + k * ROWB, map + data_off + (uint64_t) idx[k] * ROWB, ROWB);
        gather_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        gathered += n;
    }
    // rows of several sequences in one pass (a batched decode step's rows): job k is token at[k] of seqs[k], each
    // with its own history. One index buffer and one hint/copy loop for the whole step instead of one per row.
    void gather_multi(const int* const* seqs, const int* at, int njob, uint8_t* dst) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> idx((size_t) njob * PLE_NH);
        for (int k = 0; k < njob; ++k) rows_at(seqs[k], at[k], &idx[(size_t) k * PLE_NH]);
        const long pg = 4096;
        for (uint32_t r : idx) {
            const uint64_t a = data_off + (uint64_t) r * ROWB;
            const uint64_t p0 = a & ~(uint64_t) (pg - 1), p1 = (a + ROWB - 1) & ~(uint64_t) (pg - 1);
            madvise((void*) (map + p0), (size_t) (p1 - p0 + pg), MADV_WILLNEED);
        }
        for (size_t k = 0; k < idx.size(); ++k) memcpy(dst + k * ROWB, map + data_off + (uint64_t) idx[k] * ROWB, ROWB);
        gather_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        gathered += njob;
    }
    // drop this file's pages from the page cache (cold-cache measurements)
    void drop_cache() const { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
};

}  // namespace qw
