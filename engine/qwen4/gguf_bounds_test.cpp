// gguf_bounds_test.cpp — CPU-only test of the GGUF reader's bounds checks (engine/qwen4/base/gguf.h).
// Builds small GGUF files in memory (one valid, the rest malformed), writes each to a temp file and loads it.
// A malformed file must raise std::runtime_error("gguf: ...") — not crash, not read out of bounds, not allocate by an
// untrusted length, not load a tensor that lies past the end of the file. Every case runs in a forked child, so a
// crash fails that case instead of the whole run.
//   g++ -O2 -std=c++17 -Iengine/qwen4 engine/qwen4/gguf_bounds_test.cpp -o build/gguf_bounds_test && build/gguf_bounds_test [tmpdir]
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "base/gguf.h"

using Bytes = std::vector<uint8_t>;
static std::string g_dir = ".";

struct W {
    Bytes v;
    W& raw(const void* p, size_t n) { v.insert(v.end(), (const uint8_t*) p, (const uint8_t*) p + n); return *this; }
    W& u32(uint32_t x) { return raw(&x, 4); }
    W& u64(uint64_t x) { return raw(&x, 8); }
    W& str(const std::string& s) { u64(s.size()); return raw(s.data(), s.size()); }
    W& zeros(size_t n) { v.insert(v.end(), n, 0); return *this; }
    W& head(uint64_t nt, uint64_t nkv) { return u32(0x46554747u).u32(3).u64(nt).u64(nkv); }
    W& kv_u32(const std::string& k, uint32_t x) { return str(k).u32(4).u32(x); }
    W& tensor(const std::string& n, std::vector<uint64_t> ne, uint32_t type, uint64_t off) {
        str(n).u32((uint32_t) ne.size());
        for (auto d : ne) u64(d);
        return u32(type).u64(off);
    }
    W& pad32() { return zeros((32 - v.size() % 32) % 32); }
};

// 1 tensor (F32 [4], 16 bytes at data offset 0); kvs: alignment u32, a string, a u32 array
static Bytes valid_file() {
    W w; w.head(1, 3);
    w.kv_u32("general.alignment", 32);
    w.str("name").u32(8).str("tiny");
    w.str("arr").u32(9).u32(4).u64(3).u32(1).u32(2).u32(3);
    w.tensor("w", {4}, 0, 0).pad32();
    for (int i = 0; i < 16; ++i) w.v.push_back((uint8_t) i);
    return w.v;
}

static bool write_file(const std::string& path, const Bytes& b) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fwrite(b.data(), 1, b.size(), f); fclose(f);
    return true;
}

static int load(const Bytes& b, std::string* msg) {   // 0 = loaded, 1 = gguf runtime_error, 2 = anything else
    const std::string path = g_dir + "/gguf_bounds_" + std::to_string(getpid()) + ".gguf";
    if (!write_file(path, b)) { *msg = "cannot write temp file"; return 2; }
    int rc = 0;
    try { gguf::File g(path.c_str()); }
    catch (const std::runtime_error& e) { *msg = e.what(); rc = msg->rfind("gguf: ", 0) == 0 || *msg == "not a GGUF file" ? 1 : 2; }
    catch (const std::exception& e) { *msg = std::string("non-runtime_error: ") + e.what(); rc = 2; }
    unlink(path.c_str());
    return rc;
}

static bool must_fail(const Bytes& b, const char* what) {
    std::string m; int rc = load(b, &m);
    if (rc == 1) { printf("    rejected: %s\n", m.c_str()); return true; }
    printf("    %s: %s\n", what, rc == 0 ? "LOADED a malformed file" : m.c_str());
    return false;
}

static bool t_valid() {
    const Bytes b = valid_file();
    const std::string path = g_dir + "/gguf_bounds_valid_" + std::to_string(getpid()) + ".gguf";
    if (!write_file(path, b)) return false;
    bool ok = false;
    try {
        gguf::File g(path.c_str());
        const auto& t = g.get("w");
        ok = g.tensors.size() == 1 && t.ne.size() == 1 && t.ne[0] == 4 && t.type == gguf::F32 && t.bytes == 16 &&
             t.offset % 32 == 0 && t.offset + t.bytes == b.size() && g.str.at("name") == "tiny" &&
             g.arr.at("arr") == std::vector<uint64_t>({1, 2, 3}) && g.num.at("general.alignment") == 32;
    } catch (const std::exception& e) { printf("    threw: %s\n", e.what()); }
    unlink(path.c_str());
    return ok;
}

static bool t_truncated() {   // every strict prefix of the valid file, header and data alike
    const Bytes b = valid_file();
    for (size_t n = 0; n < b.size(); ++n) {
        std::string m;
        if (load(Bytes(b.begin(), b.begin() + n), &m) != 1) { printf("    prefix of %zu bytes: %s\n", n, m.empty() ? "LOADED" : m.c_str()); return false; }
    }
    return true;
}

static const uint64_t BIG = 0xFFFFFFFFFFFFFFFFull;

static std::vector<std::pair<std::string, std::function<bool()>>> cases() {
    std::vector<std::pair<std::string, std::function<bool()>>> c;
    c.push_back({"valid small file loads", t_valid});
    c.push_back({"truncated at every length", t_truncated});
    c.push_back({"huge tensor count (2^64-1)", [] { return must_fail(W().head(BIG, 0).v, "huge nt"); }});
    c.push_back({"huge tensor count (2^62)", [] { return must_fail(W().head(1ull << 62, 0).zeros(64).v, "nt 2^62"); }});
    c.push_back({"huge kv count", [] { return must_fail(W().head(0, 1ull << 62).zeros(64).v, "huge nkv"); }});
    c.push_back({"bad key string length (2^64-1)", [] { return must_fail(W().head(0, 1).u64(BIG).zeros(16).v, "key len"); }});
    c.push_back({"bad key string length (2^63)", [] { return must_fail(W().head(0, 1).u64(1ull << 63).zeros(16).v, "key len"); }});
    c.push_back({"string value longer than the file", [] { return must_fail(W().head(0, 1).str("k").u32(8).u64(1000).zeros(10).v, "str val"); }});
    c.push_back({"bad tensor name length", [] { return must_fail(W().head(1, 0).u64(BIG).zeros(40).v, "name len"); }});
    c.push_back({"huge u32 array count (2^40)", [] { return must_fail(W().head(0, 1).str("a").u32(9).u32(4).u64(1ull << 40).zeros(16).v, "arr n"); }});
    c.push_back({"huge array count (2^64-1)", [] { return must_fail(W().head(0, 1).str("a").u32(9).u32(4).u64(BIG).zeros(16).v, "arr n"); }});
    c.push_back({"huge string array count", [] { return must_fail(W().head(0, 1).str("a").u32(9).u32(8).u64(1ull << 40).zeros(16).v, "str arr n"); }});
    c.push_back({"array element type unknown (99)", [] { return must_fail(W().head(0, 1).str("a").u32(9).u32(99).u64(1).zeros(64).v, "et 99"); }});
    c.push_back({"array element type nested (9)", [] { return must_fail(W().head(0, 1).str("a").u32(9).u32(9).u64(1).zeros(64).v, "et 9"); }});
    c.push_back({"kv value type unknown", [] { return must_fail(W().head(0, 1).str("a").u32(77).zeros(16).v, "kv ty"); }});
    c.push_back({"huge dimension count", [] { return must_fail(W().head(1, 0).str("w").u32(0xFFFFFFFFu).zeros(32).v, "nd"); }});
    c.push_back({"tensor element count overflows", [] { return must_fail(W().head(1, 0).tensor("w", {1ull << 40, 1ull << 40}, 0, 0).pad32().zeros(16).v, "n overflow"); }});

    c.push_back({"tensor bytes overflow (2^62 F32)", [] { return must_fail(W().head(1, 0).tensor("w", {1ull << 40, 1ull << 22}, 0, 0).pad32().zeros(16).v, "bytes overflow"); }});    c.push_back({"tensor offset past EOF", [] { return must_fail(W().head(1, 0).tensor("w", {4}, 0, 4096).pad32().zeros(16).v, "off"); }});
    c.push_back({"tensor offset wraps (2^64-4)", [] { return must_fail(W().head(1, 0).tensor("w", {4}, 0, BIG - 3).pad32().zeros(16).v, "wrap"); }});
    c.push_back({"tensor bytes run past EOF", [] { return must_fail(W().head(1, 0).tensor("w", {1000}, 0, 0).pad32().zeros(16).v, "bytes"); }});
    c.push_back({"zero alignment", [] { return must_fail(W().head(0, 1).kv_u32("general.alignment", 0).v, "align 0"); }});
    c.push_back({"huge alignment", [] { return must_fail(W().head(0, 1).kv_u32("general.alignment", 0x80000000u).v, "align huge"); }});
    return c;
}

int main(int argc, char** argv) {
    if (argc > 1) g_dir = argv[1];
    auto cs = cases();
    int bad = 0;
    for (size_t i = 0; i < cs.size(); ++i) {
        fflush(stdout);
        pid_t p = fork();
        if (p == 0) _exit(cs[i].second() ? 0 : 1);
        int st = 0; waitpid(p, &st, 0);
        const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        printf("%s  %s", ok ? "PASS" : "FAIL", cs[i].first.c_str());
        if (WIFSIGNALED(st)) printf("  (killed by signal %d)", WTERMSIG(st));
        printf("\n");
        bad += !ok;
    }
    printf("gguf_bounds_test: %zu cases, %d failed\n", cs.size(), bad);
    return bad != 0;
}
