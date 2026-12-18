// m5_convert.cpp — host tool: official Mistral 5 Nano safetensors -> packed engine file (M5PK).
// Uses only the official checkpoint tensors (dense BF16, vectors widened to F32, routed experts stacked
// from U8 MXFP4 payload + U8 UE8M0 scales). Vision tensors and FP8 qscale metadata are skipped.
#include "m5_hf.h"
#include "m5_pack.h"
#include "m5_quant.h"

#include <chrono>
#include <cstring>
#include <sys/stat.h>
#include <sys/statvfs.h>

using namespace m5;

namespace {

struct EntryOut {
    std::string name;
    PackEntry e;
};

struct Writer {
    int fd = -1;
    std::vector<uint8_t> buf;
    uint64_t pos = 0;
    explicit Writer(int fd_, size_t cap = 32 << 20) : fd(fd_) { buf.reserve(cap); }
    void flush() {
        size_t off = 0;
        while (off < buf.size()) {
            ssize_t w = ::write(fd, buf.data() + off, buf.size() - off);
            if (w < 0) { perror("write"); exit(1); }
            off += (size_t) w;
        }
        buf.clear();
    }
    void put(const void* p, size_t n) {
        const uint8_t* s = (const uint8_t*) p;
        while (n) {
            const size_t room = buf.capacity() - buf.size();
            if (!room) flush();
            const size_t k = std::min(n, buf.capacity() - buf.size());
            buf.insert(buf.end(), s, s + k);
            s += k; n -= k; pos += k;
        }
    }
    void pad_to(uint64_t target) {
        if (target < pos) { fprintf(stderr, "write order error: pos %llu > target %llu\n", (unsigned long long) pos, (unsigned long long) target); exit(1); }
        if (target > pos) {
            static const uint8_t z[4096] = {0};
            while (pos < target) {
                const uint64_t n = std::min<uint64_t>(sizeof z, target - pos);
                put(z, (size_t) n);
            }
        }
    }
};

static inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }


// Write a dense patch M5PK (F_FP8 E4M3 or F_Q8_0 int8, both with per-32-block F16 scales).
static int write_dense_patch(m5st::Dir& st, const std::vector<m5hf::TensorSpec>& specs, const std::string& out,
                             int patch_fmt, bool keep_embed, bool keep_head, bool q6_head = false) {
    std::vector<m5hf::TensorSpec> sel;
    uint64_t out_bytes = 0;
    for (auto& s : specs) {
        if (s.fmt != F_BF16) continue;
        if (keep_embed && s.internal == "token_embd.weight") continue;
        if (keep_head && s.internal == "output.weight") continue;
        if (s.K % 32 != 0) { fprintf(stderr, "dense patch: %s K=%d not multiple of 32\n", s.internal.c_str(), s.K); return 1; }
        const auto* ti = st.find(s.src[0]);
        if (!ti || ti->dtype != m5st::DT_BF16) { fprintf(stderr, "dense patch: missing BF16 source %s\n", s.src[0].c_str()); return 1; }
        if (ti->rows != s.rows || ti->row_elems != s.K) { fprintf(stderr, "dense patch: bad shape %s\n", s.internal.c_str()); return 1; }
        const bool q6 = (patch_fmt == F_Q6_0);
        const bool keep_q8 = (s.internal == "token_embd.weight") || (s.internal == "output.weight" && !q6_head);
        const int efmt = q6 ? (keep_q8 ? F_Q8_0 : F_Q6_0) : patch_fmt;
        const uint64_t rbytes = (efmt == F_Q6_0) ? ((uint64_t) (s.K / 32) * 24) : (uint64_t) s.K;
        out_bytes += (uint64_t) s.rows * rbytes + (uint64_t) s.rows * (s.K / 32) * 2;
        sel.push_back(s);
    }
    fprintf(stderr, "%s patch: %zu tensors, output %.3f GiB\n", fmt_name(patch_fmt), sel.size(), (out_bytes + (sel.size() + 4) * 128) / 1073741824.0);
    // directory
    std::vector<EntryOut> ents(sel.size());
    uint64_t dir_bytes = sizeof(PackHeader);
    for (size_t i = 0; i < sel.size(); ++i) {
        ents[i].name = sel[i].internal;
        dir_bytes += 50 + ents[i].name.size();
    }
    uint64_t off = align_up(dir_bytes, 4096);
    uint64_t file_bytes = 0;
    for (size_t i = 0; i < sel.size(); ++i) {
        auto& s = sel[i];
        PackEntry& e = ents[i].e;
        const bool q6 = (patch_fmt == F_Q6_0);
        const bool keep_q8 = (s.internal == "token_embd.weight") || (s.internal == "output.weight" && !q6_head);
        const int efmt = q6 ? (keep_q8 ? F_Q8_0 : F_Q6_0) : patch_fmt;
        e.fmt = (uint8_t) efmt; e.K = (uint32_t) s.K; e.rows = (uint64_t) s.rows;
        e.bytes0 = (efmt == F_Q6_0) ? (uint64_t) s.rows * (s.K / 32) * 24 : (uint64_t) s.rows * s.K;
        e.bytes1 = (uint64_t) s.rows * (s.K / 32) * 2;
        off = align_up(off, 4096); e.off0 = off; off += e.bytes0;
        off = align_up(off, 4096); e.off1 = off; off += e.bytes1;
        file_bytes = off;
    }
    int fd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open out"); return 1; }
    Writer wr(fd, 32 << 20);
    PackHeader hdr{};
    memcpy(hdr.magic, M5PK_MAGIC, 8);
    hdr.version = M5PK_VERSION;
    hdr.flags = 0;
    hdr.n_tensors = (uint32_t) sel.size();
    hdr.total_bytes = file_bytes;
    wr.put(&hdr, sizeof hdr);
    for (auto& en : ents) {
        const uint16_t nl = (uint16_t) en.name.size();
        wr.put(&nl, 2); wr.put(&en.e.fmt, 1); wr.put(&en.e.flags, 1); wr.put(&en.e.pad, 2);
        wr.put(&en.e.K, 4); wr.put(&en.e.rows, 8);
        wr.put(&en.e.off0, 8); wr.put(&en.e.bytes0, 8); wr.put(&en.e.off1, 8); wr.put(&en.e.bytes1, 8);
        wr.put(en.name.data(), en.name.size());
    }
    wr.pad_to(align_up(dir_bytes, 4096));
    auto t0 = std::chrono::steady_clock::now();
    const int CHUNK = 64;
    std::vector<uint8_t> codebuf;
    std::vector<uint16_t> scales;
    for (size_t i = 0; i < sel.size(); ++i) {
        const auto& s = sel[i];
        const auto& e = ents[i].e;
        const auto* ti = st.find(s.src[0]);
        const uint16_t* src = (const uint16_t*) st.data(*ti);
        scales.resize((size_t) s.rows * (s.K / 32));
        const bool is_q6 = (e.fmt == F_Q6_0);
        const size_t row_codes = is_q6 ? (size_t) (s.K / 32) * 24 : (size_t) s.K;
        wr.pad_to(e.off0);
        for (long r0 = 0; r0 < s.rows; r0 += CHUNK) {
            const long nr = std::min<long>(CHUNK, s.rows - r0);
            codebuf.resize((size_t) nr * row_codes);
#pragma omp parallel for schedule(static)
            for (long rr = 0; rr < nr; ++rr) {
                const long row = r0 + rr;
                const uint16_t* w = src + (size_t) row * s.K;
                uint8_t* c = codebuf.data() + (size_t) rr * row_codes;
                uint16_t* sr = scales.data() + (size_t) row * (s.K / 32);
                for (int b = 0; b < s.K / 32; ++b) {
                    float wf[32];
                    float mx = 0.f;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = (uint32_t) w[(size_t) b * 32 + j] << 16;
                        memcpy(&wf[j], &u, 4);
                        mx = fmaxf(mx, fabsf(wf[j]));
                    }
                    if (e.fmt == F_FP8) {
                        const float sc0 = mx / 448.f;
                        sr[b] = m5q::f32_to_f16(sc0);
                        const float sc = m5q::f16_to_f32(sr[b]);
                        for (int j = 0; j < 32; ++j) c[(size_t) b * 32 + j] = m5q::fp8_encode(sc > 0.f ? wf[j] / sc : 0.f);
                    } else if (e.fmt == F_Q6_0) {
                        const float sc0 = mx / 31.f;
                        sr[b] = m5q::f32_to_f16(sc0);
                        const float sc = m5q::f16_to_f32(sr[b]);
                        int qv[32];
                        for (int j = 0; j < 32; ++j) {
                            long q = sc > 0.f ? lrintf(wf[j] / sc) : 0;
                            if (q > 31) q = 31;
                            if (q < -31) q = -31;
                            qv[j] = (int) q;
                        }
                        uint8_t* cp = c + (size_t) b * 24;
                        for (int g = 0; g < 8; ++g) {
                            uint32_t p = ((uint32_t) qv[4 * g] & 63u) |
                                         (((uint32_t) qv[4 * g + 1] & 63u) << 6) |
                                         (((uint32_t) qv[4 * g + 2] & 63u) << 12) |
                                         (((uint32_t) qv[4 * g + 3] & 63u) << 18);
                            cp[3 * g] = (uint8_t) p;
                            cp[3 * g + 1] = (uint8_t) (p >> 8);
                            cp[3 * g + 2] = (uint8_t) (p >> 16);
                        }
                    } else {
                        const float sc0 = mx / 127.f;
                        sr[b] = m5q::f32_to_f16(sc0);
                        const float sc = m5q::f16_to_f32(sr[b]);
                        for (int j = 0; j < 32; ++j) {
                            long q = sc > 0.f ? lrintf(wf[j] / sc) : 0;
                            if (q > 127) q = 127;
                            if (q < -127) q = -127;
                            c[(size_t) b * 32 + j] = (uint8_t) (int8_t) q;
                        }
                    }
                }
            }
            wr.put(codebuf.data(), codebuf.size());
        }
        wr.pad_to(e.off1);
        wr.put(scales.data(), scales.size() * 2);
    }
    wr.flush();
    if (::ftruncate(fd, (off_t) file_bytes) != 0) { perror("ftruncate"); return 1; }
    ::close(fd);
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "wrote %s patch %s: %.3f GiB in %.1f s\n", fmt_name(patch_fmt), out.c_str(), file_bytes / 1073741824.0,
            std::chrono::duration<double>(t1 - t0).count());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model_dir> <out.m5pk> [--no-mtp] [--list]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const std::string out = argv[2];
    bool with_mtp = true, list_only = false, fp8_patch = false, q8_patch = false, q6_patch = false, q6_head = false, keep_embed = false, keep_head = false;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-mtp")) with_mtp = false;
        else if (!strcmp(argv[i], "--list")) list_only = true;
        else if (!strcmp(argv[i], "--fp8-patch")) fp8_patch = true;
        else if (!strcmp(argv[i], "--q8-patch")) q8_patch = true;
        else if (!strcmp(argv[i], "--q6-patch")) q6_patch = true;
        else if (!strcmp(argv[i], "--q6-head")) q6_head = true;
        else if (!strcmp(argv[i], "--keep-embed")) keep_embed = true;
        else if (!strcmp(argv[i], "--keep-head")) keep_head = true;
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    auto t0 = std::chrono::steady_clock::now();
    m5st::Dir st;
    if (!st.open(dir)) { fprintf(stderr, "cannot open safetensors in %s\n", dir.c_str()); return 1; }
    fprintf(stderr, "scan: %zu tensors in %zu shards\n", st.tensors.size(), st.shards.size());
    auto specs = m5hf::nano_tensors(with_mtp);
    if (fp8_patch) return write_dense_patch(st, specs, out, F_FP8, keep_embed, keep_head);
    if (q8_patch) return write_dense_patch(st, specs, out, F_Q8_0, keep_embed, keep_head);
    if (q6_patch) return write_dense_patch(st, specs, out, F_Q6_0, keep_embed, keep_head, q6_head);
    // validate sources and account bytes
    uint64_t src_bytes = 0, out_bytes = 0;
    for (auto& s : specs) {
        if (s.fmt == F_MXFP4) {
            if ((long) s.src.size() != NEXP || (long) s.src_sc.size() != NEXP) { fprintf(stderr, "%s: bad expert spec\n", s.internal.c_str()); return 1; }
            for (int e = 0; e < NEXP; ++e) {
                const auto* ti = st.find(s.src[e]);
                const auto* ts = st.find(s.src_sc[e]);
                if (!ti || !ts) { fprintf(stderr, "missing expert tensor %s / %s\n", s.src[e].c_str(), s.src_sc[e].c_str()); return 1; }
                if (ti->dtype != m5st::DT_U8 || ts->dtype != m5st::DT_U8) { fprintf(stderr, "%s: expert dtype\n", s.src[e].c_str()); return 1; }
                if (ti->rows != s.src_rows_per || ti->row_elems != s.K / 2 || ts->rows != s.src_rows_per || ts->row_elems != s.K / 32) {
                    fprintf(stderr, "%s: expert shape rows %ld elems %ld / scale rows %ld elems %ld (want %ld %d / %ld %d)\n", s.src[e].c_str(),
                            ti->rows, ti->row_elems, ts->rows, ts->row_elems, s.src_rows_per, s.K / 2, s.src_rows_per, s.K / 32);
                    return 1;
                }
                src_bytes += ti->bytes + ts->bytes;
            }
            out_bytes += (uint64_t) s.rows * (s.K / 2) + (uint64_t) s.rows * (s.K / 32);
        } else if (s.fmt == F_BF16) {
            const auto* ti = st.find(s.src[0]);
            if (!ti || ti->dtype != m5st::DT_BF16) { fprintf(stderr, "%s: missing/not BF16 source %s\n", s.internal.c_str(), s.src[0].c_str()); return 1; }
            if (ti->rows != s.rows || ti->row_elems != s.K) { fprintf(stderr, "%s: shape %ld x %ld != %d x %ld (src %s)\n", s.internal.c_str(), ti->rows, ti->row_elems, s.K, s.rows, s.src[0].c_str()); return 1; }
            src_bytes += ti->bytes;
            out_bytes += (uint64_t) s.rows * s.K * 2;
        } else if (s.fmt == F_F32) {
            const auto* ti = st.find(s.src[0]);
            if (!ti || (ti->dtype != m5st::DT_BF16 && ti->dtype != m5st::DT_F32)) { fprintf(stderr, "%s: missing/bad vector source %s\n", s.internal.c_str(), s.src[0].c_str()); return 1; }
            if (ti->rows * ti->row_elems != s.K) { fprintf(stderr, "%s: vec elems %ld != %d (src %s)\n", s.internal.c_str(), ti->rows * ti->row_elems, s.K, s.src[0].c_str()); return 1; }
            src_bytes += ti->bytes;
            out_bytes += (uint64_t) s.K * 4;
        } else { fprintf(stderr, "bad spec fmt %s\n", s.internal.c_str()); return 1; }
    }
    fprintf(stderr, "specs: %zu tensors, source %.3f GiB, packed %.3f GiB\n", specs.size(), src_bytes / 1073741824.0, out_bytes / 1073741824.0);
    if (list_only) {
        for (auto& s : specs) printf("%-34s %s K=%d rows=%ld\n", s.internal.c_str(), fmt_name(s.fmt), s.K, s.rows);
        return 0;
    }

    // build directory
    std::vector<EntryOut> ents(specs.size());
    uint64_t dir_bytes = sizeof(PackHeader);
    for (size_t i = 0; i < specs.size(); ++i) {
        ents[i].name = specs[i].internal;
        dir_bytes += 50 + ents[i].name.size();
    }
    uint64_t off = align_up(dir_bytes, 4096);
    uint64_t file_bytes = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        PackEntry& e = ents[i].e;
        e.fmt = (uint8_t) s.fmt;
        e.K = (uint32_t) s.K;
        e.rows = (uint64_t) s.rows;
        if (s.fmt == F_MXFP4) {
            e.bytes0 = (uint64_t) s.rows * (s.K / 2);
            e.bytes1 = (uint64_t) s.rows * (s.K / 32);
            off = align_up(off, 4096); e.off0 = off; off += e.bytes0;
            off = align_up(off, 4096); e.off1 = off; off += e.bytes1;
        } else {
            e.bytes0 = (s.fmt == F_BF16) ? (uint64_t) s.rows * s.K * 2 : (uint64_t) s.K * 4;
            e.bytes1 = 0;
            off = align_up(off, 4096); e.off0 = off; off += e.bytes0;
        }
        file_bytes = off;
    }
    fprintf(stderr, "packed bytes %.3f GiB (data offsets from %llu)\n", file_bytes / 1073741824.0, (unsigned long long) align_up(dir_bytes, 4096));
    struct statvfs vfs;
    if (statvfs(out.c_str()[0] ? out.c_str() : ".", &vfs) == 0) {
        const uint64_t avail = (uint64_t) vfs.f_bavail * vfs.f_frsize;
        if (avail < file_bytes + (64 << 20)) fprintf(stderr, "warning: free space %llu < file %llu\n", (unsigned long long) avail, (unsigned long long) file_bytes);
    }
    int fd = ::open(out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("open out"); return 1; }
    Writer wr(fd, 32 << 20);
    PackHeader hdr{};
    memcpy(hdr.magic, M5PK_MAGIC, 8);
    hdr.version = M5PK_VERSION;
    hdr.flags = with_mtp ? M5PK_FLAG_MTP : 0;
    hdr.n_tensors = (uint32_t) specs.size();
    hdr.total_bytes = file_bytes;
    wr.put(&hdr, sizeof hdr);
    for (auto& en : ents) {
        const uint16_t nl = (uint16_t) en.name.size();
        wr.put(&nl, 2);
        wr.put(&en.e.fmt, 1);
        wr.put(&en.e.flags, 1);
        wr.put(&en.e.pad, 2);
        wr.put(&en.e.K, 4);
        wr.put(&en.e.rows, 8);
        wr.put(&en.e.off0, 8);
        wr.put(&en.e.bytes0, 8);
        wr.put(&en.e.off1, 8);
        wr.put(&en.e.bytes1, 8);
        wr.put(en.name.data(), en.name.size());
    }
    wr.pad_to(align_up(dir_bytes, 4096));
    uint64_t written_data = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        const auto& e = ents[i].e;
        wr.pad_to(e.off0);
        if (s.fmt == F_MXFP4) {
            for (int ex = 0; ex < NEXP; ++ex) {
                const auto* ti = st.find(s.src[ex]);
                const uint8_t* p = st.data(*ti);
                wr.put(p, (size_t) ti->bytes);
                written_data += ti->bytes;
            }
            wr.pad_to(e.off1);
            for (int ex = 0; ex < NEXP; ++ex) {
                const auto* ts = st.find(s.src_sc[ex]);
                const uint8_t* p = st.data(*ts);
                wr.put(p, (size_t) ts->bytes);
                written_data += ts->bytes;
            }
        } else if (s.fmt == F_BF16) {
            const auto* ti = st.find(s.src[0]);
            wr.put(st.data(*ti), (size_t) ti->bytes);
            written_data += ti->bytes;
        } else {
            const auto* ti = st.find(s.src[0]);
            const uint8_t* p = st.data(*ti);
            const long n = s.K;
            if (ti->dtype == m5st::DT_F32) {
                wr.put(p, (size_t) n * 4);
            } else {
                // BF16 -> F32 widening in chunks
                std::vector<float> tmp(1 << 20);
                long done = 0;
                while (done < n) {
                    const long k = std::min<long>(n - done, (long) tmp.size());
                    const uint16_t* src16 = (const uint16_t*) p + done;
                    for (long j = 0; j < k; ++j) {
                        uint32_t u = (uint32_t) src16[j] << 16;
                        memcpy(&tmp[(size_t) j], &u, 4);
                    }
                    wr.put(tmp.data(), (size_t) k * 4);
                    done += k;
                }
            }
            written_data += (uint64_t) n * 4;
        }
    }
    wr.flush();
    if (::ftruncate(fd, (off_t) file_bytes) != 0) { perror("ftruncate"); return 1; }
    ::close(fd);
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "wrote %s: %.3f GiB data in %.1f s (%.2f GB/s)\n", out.c_str(), file_bytes / 1073741824.0,
            std::chrono::duration<double>(t1 - t0).count(), (double) (file_bytes + written_data * 0) / 1e9 / std::chrono::duration<double>(t1 - t0).count());
    return 0;
}
