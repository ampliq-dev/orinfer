// arch.h — the GGUF's `general.architecture` string, read from the header only (stops at that key; no tensor
// directory, no vocabulary). The main program picks the model module from it, the frontend the tokenizer library.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace core {

// "" if the file cannot be read, is not GGUF v3, or has no general.architecture string
inline std::string gguf_arch(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return "";
    std::string out;
    auto rd = [&](void* p, size_t n) { return fread(p, 1, n, f) == n; };
    auto rd_str = [&](std::string& s) {
        uint64_t n;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        s.assign(n, '\0');
        return n == 0 || rd(&s[0], n);
    };
    auto skip = [&](uint64_t n) { return fseek(f, (long) n, SEEK_CUR) == 0; };
    auto scalar_size = [](uint32_t ty) -> int {
        switch (ty) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; }
        return -1;
    };
    uint32_t magic = 0, ver = 0; uint64_t nt = 0, nkv = 0;
    if (rd(&magic, 4) && magic == 0x46554747u && rd(&ver, 4) && ver == 3 && rd(&nt, 8) && rd(&nkv, 8)) {
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string key; uint32_t ty;
            if (!rd_str(key) || !rd(&ty, 4)) break;
            if (ty == 8) {
                std::string v;
                if (!rd_str(v)) break;
                if (key == "general.architecture") { out = v; break; }
                continue;
            }
            if (ty == 9) {   // array: skip it
                uint32_t et; uint64_t n;
                if (!rd(&et, 4) || !rd(&n, 8)) break;
                bool ok = true;
                if (et == 8) { for (uint64_t j = 0; j < n && ok; ++j) { uint64_t l; ok = rd(&l, 8) && skip(l); } }
                else { const int sz = scalar_size(et); ok = sz > 0 && skip((uint64_t) sz * n); }
                if (!ok) break;
                continue;
            }
            const int sz = scalar_size(ty);
            if (sz < 0 || !skip((uint64_t) sz)) break;
        }
    }
    fclose(f);
    return out;
}

}  // namespace core
