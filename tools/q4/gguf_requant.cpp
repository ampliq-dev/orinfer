// gguf_requant.cpp — copy a GGUF file and re-encode selected Q8_0 tensors to Q5_K / Q6_K.
//
// The GGUF header (metadata + tensor infos, names/dims/order unchanged) is copied verbatim except for the
// type and offset fields of the tensors that are re-encoded; every other tensor's bytes are copied as-is.
// Quantization is llama.cpp's own reference code (ggml/src/ggml-quants.c), so a re-encoded tensor is
// bit-identical to what `llama-quantize` would write for the same dequantized values.
//
// usage:
//   gguf_requant <src.gguf> <dst.gguf> [--to Q5_K:REGEX]... [--to Q6_K:REGEX]... [--list] [--dry-run]
//
// --to rules are tried in order, first match wins; only tensors stored as Q8_0 are re-encoded.
// --list prints the selected mapping and the resulting per-tensor byte totals, writes nothing.
//
// build (on the box):
//   gcc -O2 -I/data/llama.cpp/ggml/src -I/data/llama.cpp/ggml/include -c /data/llama.cpp/ggml/src/ggml-quants.c -o /tmp/ggml-quants.o
//   g++ -O2 -I/data/llama.cpp/ggml/src -I/data/llama.cpp/ggml/include tools/q4/gguf_requant.cpp /tmp/ggml-quants.o \
//       -o build/q4/gguf_requant -L/data/llama.cpp/build/bin -lggml-base -Wl,-rpath,/data/llama.cpp/build/bin -lm
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <vector>

extern "C" {
#include "ggml-quants.h"
}

static void die(const char* m, const std::string& s = "") {
    fprintf(stderr, "gguf_requant: %s%s%s\n", m, s.empty() ? "" : ": ", s.c_str());
    exit(1);
}

struct Reader {
    int fd;
    uint64_t pos = 0;
    std::vector<uint8_t> buf;
    size_t at = 0;
    explicit Reader(int f) : fd(f) {}
    void ensure(size_t n) {
        if (at + n <= buf.size()) return;
        if (at) { buf.erase(buf.begin(), buf.begin() + at); at = 0; }
        buf.resize(n);
        size_t got = 0;
        while (got < n) {
            ssize_t r = pread(fd, buf.data() + got, n - got, (off_t) pos);
            if (r <= 0) die("short read at", std::to_string(pos));
            got += (size_t) r; pos += (uint64_t) r;
        }
    }
    void raw(void* d, size_t n) { ensure(n); memcpy(d, buf.data() + at, n); at += n; }
    template <class T> T num() { T v; raw(&v, sizeof v); return v; }
    std::string str() { uint64_t n = num<uint64_t>(); std::string s(n, 0); if (n) raw(&s[0], n); return s; }
    void skip(uint64_t n) { ensure((size_t) n); at += n; }
    uint64_t abs() const { return pos - buf.size() + at; }
};

struct Tensor {
    std::string name;
    uint32_t nd = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t off = 0;
    uint64_t info_type_off = 0, info_off_off = 0;   // absolute file offsets of the type / offset fields
    uint64_t nelem = 1, bytes = 0;
};

static uint64_t type_size(uint32_t t) {
    switch (t) {
        case 0: return 4;     // F32
        case 1: return 2;     // F16
        case 2: return 18;    // Q4_0
        case 3: return 20;    // Q4_1
        case 6: return 22;    // Q5_0
        case 7: return 24;    // Q5_1
        case 8: return 34;    // Q8_0
        case 9: return 36;    // Q8_1
        case 10: return 84;   // Q2_K
        case 11: return 110;  // Q3_K
        case 12: return 144;  // Q4_K
        case 13: return 176;  // Q5_K
        case 14: return 210;  // Q6_K
        case 15: return 292;  // Q8_K
        case 16: return 66;   // IQ2_XXS
        case 17: return 74;   // IQ2_XS
        case 18: return 98;   // IQ3_XXS
        case 19: return 50;   // IQ1_S
        case 20: return 18;   // IQ4_NL
        case 21: return 110;  // IQ3_S
        case 22: return 82;   // IQ2_S
        case 23: return 136;  // IQ4_XS
        case 30: return 2;    // BF16
        case 34: return 1;    // F8_E4M3
        default: die("unsupported GGUF type in source", std::to_string(t));
    }
    return 0;
}
static uint32_t type_bs(uint32_t t) {
    switch (t) {
        case 0: case 1: case 30: case 34: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15: case 16: case 17: case 18: case 19:
        case 21: case 22: case 23: return 256;
        default: die("unsupported GGUF type", std::to_string(t));
    }
    return 0;
}
static uint64_t tbytes(uint32_t t, uint64_t nelem) { return nelem / type_bs(t) * type_size(t); }

struct Rule { uint32_t dst; std::regex re; std::string pat; };

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: gguf_requant <src.gguf> <dst.gguf> [--to Q5_K:REGEX]... [--list] [--dry-run]\n");
        return 1;
    }
    const char* src = argv[1];
    std::string dst = argc > 2 && argv[2][0] != '-' ? argv[2] : "";
    std::vector<Rule> rules;
    bool list = false, dry = false;
    int first = 2;
    if (!dst.empty()) first = 3;
    for (int i = first; i < argc; ++i) {
        if (!strcmp(argv[i], "--to") && i + 1 < argc) {
            std::string v = argv[++i];
            auto c = v.find(':');
            if (c == std::string::npos) die("--to wants TYPE:REGEX", v);
            std::string ty = v.substr(0, c), pat = v.substr(c + 1);
            uint32_t t = ty == "Q5_K" ? 13 : ty == "Q6_K" ? 14 : ty == "Q8_0" ? 8 : 0;
            if (!t) die("--to type must be Q5_K / Q6_K / Q8_0", ty);
            rules.push_back({t, std::regex(pat), pat});
        } else if (!strcmp(argv[i], "--list")) list = true;
        else if (!strcmp(argv[i], "--dry-run")) dry = true;
        else if (!strcmp(argv[i], "--dst") && i + 1 < argc) dst = argv[++i];
        else die("bad argument", argv[i]);
    }
    if (dst.empty()) dst = std::string(src) + ".new";

    int fd = open(src, O_RDONLY);
    if (fd < 0) die("open", src);
    struct stat st;
    fstat(fd, &st);
    Reader r(fd);
    uint32_t magic = r.num<uint32_t>();
    if (magic != 0x46554747u) die("not a GGUF file");
    uint32_t version = r.num<uint32_t>();
    if (version != 3) die("only GGUF v3 supported", std::to_string(version));
    uint64_t ntensors = r.num<uint64_t>();
    uint64_t nkv = r.num<uint64_t>();
    uint32_t alignment = 32;
    auto read_val = [&](uint32_t t, bool arr) -> void {
        if (arr) {
            uint32_t et = r.num<uint32_t>();
            uint64_t n = r.num<uint64_t>();
            static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, -1, -1, 8, 8, 8};
            for (uint64_t i = 0; i < n; ++i) {
                if (et == 8) { uint64_t l = r.num<uint64_t>(); r.skip(l); }
                else if (et < 13 && sz[et] > 0) r.skip(sz[et]);
                else die("bad array element type", std::to_string(et));
            }
            return;
        }
        switch (t) {
            case 0: case 1: case 7: r.skip(1); break;
            case 2: case 3: r.skip(2); break;
            case 4: case 5: case 6: r.skip(4); break;
            case 8: { uint64_t l = r.num<uint64_t>(); r.skip(l); } break;
            case 10: case 11: case 12: r.skip(8); break;
            default: die("bad metadata value type", std::to_string(t));
        }
    };
    for (uint64_t k = 0; k < nkv; ++k) {
        std::string key = r.str();
        uint32_t vt = r.num<uint32_t>();
        if (key == "general.alignment" && vt == 4) { alignment = r.num<uint32_t>(); }
        else read_val(vt, vt == 9);
    }
    std::vector<Tensor> ts(ntensors);
    for (uint64_t i = 0; i < ntensors; ++i) {
        Tensor& t = ts[i];
        t.name = r.str();
        t.nd = r.num<uint32_t>();
        if (t.nd < 1 || t.nd > 4) die("bad dims", t.name);
        for (uint32_t d = 0; d < t.nd; ++d) t.ne[d] = r.num<uint64_t>();
        t.info_type_off = r.abs();
        t.type = r.num<uint32_t>();
        t.info_off_off = r.abs();
        t.off = r.num<uint64_t>();
        t.nelem = 1;
        for (uint32_t d = 0; d < t.nd; ++d) t.nelem *= t.ne[d];
        if (t.nelem % type_bs(t.type)) die("tensor not a multiple of its block size", t.name);
        t.bytes = tbytes(t.type, t.nelem);
    }
    uint64_t header_end = r.abs();
    uint64_t data_start = (header_end + alignment - 1) / alignment * alignment;
    if (data_start > (uint64_t) st.st_size) die("header beyond file size");

    // assign rules and new offsets, in source offset order
    std::vector<size_t> order(ntensors);
    for (size_t i = 0; i < ntensors; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ts[a].off < ts[b].off; });
    std::vector<uint32_t> newtype(ntensors);
    std::vector<uint64_t> newoff(ntensors);
    std::map<std::string, std::pair<long, long>> cls;   // class -> (old, new) bytes
    long nconv = 0;
    uint64_t cur = 0;
    for (size_t idx : order) {
        Tensor& t = ts[idx];
        uint32_t nt = t.type;
        for (auto& ru : rules)
            if (t.type == 8 && std::regex_match(t.name, ru.re)) { nt = ru.dst; break; }
        if (nt != t.type) ++nconv;
        newtype[idx] = nt;
        newoff[idx] = cur;
        const uint64_t nb = tbytes(nt, t.nelem);
        std::string c = "other";
        if (t.name.find("_exps") != std::string::npos) c = "experts";
        else if (t.name.find("hc_") != std::string::npos) c = "hyper-connections";
        else if (t.name == "output.weight") c = "head";
        else if (t.name.find("attn_") != std::string::npos || t.name.find("ssm_") != std::string::npos) c = "mixer projections";
        else if (t.name.find("shexp") != std::string::npos) c = "shared expert";
        cls[c].first += (long) t.bytes;
        cls[c].second += (long) nb;
        cur += nb;
        cur = (cur + alignment - 1) / alignment * alignment;
    }
    const uint64_t total_old = cur;
    if ((uint64_t) st.st_size < data_start + total_old)
        die("planned data does not fit the source file (type sizes wrong?)",
            std::to_string((unsigned long long) (data_start + total_old)) + " > " + std::to_string((unsigned long long) st.st_size));
    printf("%s: %llu tensors, %u alignment, data at %llu, %ld re-encoded\n", src,
           (unsigned long long) ntensors, alignment, (unsigned long long) data_start, nconv);
    for (auto& kv : cls)
        printf("  %-22s %10.1f MB -> %10.1f MB\n", kv.first.c_str(), kv.second.first / 1e6, kv.second.second / 1e6);
    printf("  %-22s %10.1f MB -> %10.1f MB\n", "total", (double) (st.st_size - (off_t) data_start) / 1e6,
           (double) total_old / 1e6);
    if (list || dry) return 0;

    // header buffer: original bytes with the type / offset fields patched
    std::vector<uint8_t> hdr((size_t) data_start, 0);
    {
        size_t got = 0;
        while (got < (size_t) header_end) {
            ssize_t n = pread(fd, hdr.data() + got, (size_t) header_end - got, (off_t) got);
            if (n <= 0) die("short header read");
            got += (size_t) n;
        }
    }
    for (size_t i = 0; i < ntensors; ++i) {
        memcpy(hdr.data() + ts[i].info_type_off, &newtype[i], 4);
        memcpy(hdr.data() + ts[i].info_off_off, &newoff[i], 8);
    }
    int od = open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (od < 0) die("create", dst);
    auto wr = [&](const void* p, size_t n, uint64_t at) {
        const uint8_t* b = (const uint8_t*) p;
        size_t done = 0;
        while (done < n) {
            ssize_t w = pwrite(od, b + done, n - done, (off_t) (at + done));
            if (w <= 0) die("write", dst);
            done += (size_t) w;
        }
    };
    wr(hdr.data(), hdr.size(), 0);
    // tensor data
    const size_t CHUNK_ROWS_MAX = 64 << 20;
    std::vector<uint8_t> in, out;
    for (size_t idx : order) {
        Tensor& t = ts[idx];
        const uint32_t nt = newtype[idx];
        const uint64_t K = t.ne[0], rows = t.nelem / K;
        if (nt == t.type || t.type != 8) {
            // raw copy in 32 MB pieces
            const size_t B = 32 << 20;
            in.resize(B);
            for (uint64_t o = 0; o < t.bytes; o += B) {
                size_t n = (size_t) std::min<uint64_t>(B, t.bytes - o);
                size_t got = 0;
                while (got < n) {
                    ssize_t rr = pread(fd, in.data() + got, n - got, (off_t) (data_start + t.off + o + got));
                    if (rr <= 0) die("short tensor read", t.name);
                    got += (size_t) rr;
                }
                wr(in.data(), n, data_start + newoff[idx] + o);
            }
        } else {
            if (K % 256) die("re-encode needs K % 256 == 0", t.name);
            size_t rpc = std::max<size_t>(1, CHUNK_ROWS_MAX / (K * 4));
            if (rpc > rows) rpc = rows;
            const uint64_t src_rowb = K / 32 * 34, dst_bpr = nt == 13 ? K / 256 * 176 : K / 256 * 210;
            in.resize((size_t) (rpc * src_rowb));
            out.resize((size_t) (rpc * dst_bpr));
            std::vector<float> f((size_t) (rpc * K));
            for (uint64_t r0 = 0; r0 < rows; r0 += rpc) {
                const size_t nr = (size_t) std::min<uint64_t>(rpc, rows - r0);
                const size_t nb_in = nr * (size_t) src_rowb;
                size_t got = 0;
                while (got < nb_in) {
                    ssize_t rr = pread(fd, in.data() + got, nb_in - got, (off_t) (data_start + t.off + r0 * src_rowb + got));
                    if (rr <= 0) die("short tensor read", t.name);
                    got += (size_t) rr;
                }
                for (size_t r = 0; r < nr; ++r)
                    dequantize_row_q8_0((const block_q8_0*) (in.data() + r * src_rowb), f.data() + r * K, (int64_t) K);
                if (nt == 13) {
                    for (size_t r = 0; r < nr; ++r)
                        quantize_row_q5_K_ref(f.data() + r * K, (block_q5_K*) (out.data() + r * dst_bpr), (int64_t) K);
                } else {
                    for (size_t r = 0; r < nr; ++r)
                        quantize_row_q6_K_ref(f.data() + r * K, (block_q6_K*) (out.data() + r * dst_bpr), (int64_t) K);
                }
                wr(out.data(), nr * (size_t) dst_bpr, data_start + newoff[idx] + r0 * dst_bpr);
            }
        }
    }
    // trailing padding / file length
    if (ftruncate(od, (off_t) (data_start + total_old)) != 0) die("ftruncate");
    if (close(od) != 0) die("close");
    printf("wrote %s: %.3f GB (was %.3f GB), %.1f%% smaller\n", dst.c_str(), (data_start + total_old) / 1e9,
           (double) st.st_size / 1e9, 100.0 * (1.0 - (double) (data_start + total_old) / (double) st.st_size));
    return 0;
}
