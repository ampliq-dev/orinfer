// gguf.h — minimal GGUF v3 header reader (tensor directory + scalar metadata). Host only.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gguf {

enum Type : uint32_t { F32 = 0, F16 = 1, Q5_0 = 6, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30, NVFP4 = 40, F8_E4M3 = 43 };

struct Tensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
    uint64_t offset;  // absolute file offset of the data
    uint64_t bytes;
};

// a * b with an overflow check: a crafted dimension list must not wrap a byte size down to a small value
inline uint64_t mul_bytes(uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) throw std::runtime_error("gguf: tensor byte size overflows");
    return a * b;
}
inline uint64_t type_bytes(uint32_t t, uint64_t n) {
    switch (t) {
        case F32: return mul_bytes(n, 4);
        case F16: return mul_bytes(n, 2);
        case Q5_0: return mul_bytes(n / 32, 22);
        case Q8_0: return mul_bytes(n / 32, 34);
        case Q4_K: return mul_bytes(n / 256, 144);
        case Q5_K: return mul_bytes(n / 256, 176);
        case Q6_K: return mul_bytes(n / 256, 210);
        case IQ2_XXS: return mul_bytes(n / 256, 66);
        case IQ2_XS: return mul_bytes(n / 256, 74);
        case IQ3_XXS: return mul_bytes(n / 256, 98);
        case IQ1_S: return mul_bytes(n / 256, 50);
        case IQ3_S: return mul_bytes(n / 256, 110);
        case IQ2_S: return mul_bytes(n / 256, 82);
        case IQ1_M: return mul_bytes(n / 256, 56);
        case IQ4_NL: return mul_bytes(n / 32, 18);
        case IQ4_XS: return mul_bytes(n / 256, 136);
        case BF16: return mul_bytes(n, 2);
        case NVFP4: return mul_bytes(n / 64, 36);
        case F8_E4M3: return n;   // OCP E4M3FN code bytes, no scale inside the type
    }
    throw std::runtime_error("unsupported ggml type " + std::to_string(t));
}

struct File {
    std::map<std::string, Tensor> tensors;
    std::map<std::string, double> num;   // numeric scalars
    std::map<std::string, std::string> str;
    std::map<std::string, std::vector<uint64_t>> arr;   // integer arrays (u8..u64 / i8..i64 widened; bool as 0/1)
    uint64_t data_start = 0;

    explicit File(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) throw std::runtime_error(std::string("cannot open ") + path);
        std::unique_ptr<FILE, int (*)(FILE*)> fp(f, fclose);   // closed on every throw below
        if (fseek(f, 0, SEEK_END) != 0) throw std::runtime_error("gguf: cannot size file");
        const long end = ftell(f);
        if (end < 0) throw std::runtime_error("gguf: cannot size file");
        rewind(f);
        const uint64_t fsize = (uint64_t) end;
        uint64_t left = fsize;   // unread bytes: every count, length and offset read from the file is checked against this
        auto rd = [&](void* p, size_t n) {
            if (n > left) throw std::runtime_error("gguf: read beyond end of file");
            if (fread(p, 1, n, f) != n) throw std::runtime_error("gguf: short read");
            left -= n;
        };
        auto u32 = [&] { uint32_t v; rd(&v, 4); return v; };
        auto u64 = [&] { uint64_t v; rd(&v, 8); return v; };
        auto s = [&] {
            uint64_t n = u64();
            if (n > left) throw std::runtime_error("gguf: string length beyond end of file");
            std::string r(n, '\0'); rd(&r[0], n); return r;
        };
        if (u32() != 0x46554747u) throw std::runtime_error("not a GGUF file");
        if (u32() != 3) throw std::runtime_error("GGUF version != 3");
        const uint64_t nt = u64(), nkv = u64();
        // a tensor entry is at least 24 bytes (name length, n_dims, type, offset), a kv entry at least 12 (key length, type)
        if (nt > left / 24 || nkv > left / 12) throw std::runtime_error("gguf: tensor or kv count beyond end of file");
        auto scalar_size = [](uint32_t ty) -> int {
            switch (ty) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; }
            return -1;
        };
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = s();
            const uint32_t ty = u32();
            if (ty == 8) { str[key] = s(); continue; }
            if (ty == 9) {
                const uint32_t et = u32(); const uint64_t n = u64();
                const int esz = et == 8 ? 8 : scalar_size(et);   // a string element is at least its 8-byte length
                if (esz < 0) throw std::runtime_error("gguf: bad array element type");
                if (n > left / esz) throw std::runtime_error("gguf: array count beyond end of file");
                std::vector<uint64_t> iv;
                for (uint64_t j = 0; j < n; ++j) {
                    if (et == 8) { s(); continue; }
                    int sz = scalar_size(et); uint8_t b[8] = {0}; rd(b, sz);
                    uint64_t v = 0;
                    switch (et) {
                        case 0: case 7: v = b[0]; break; case 1: v = (uint64_t) (int64_t) (int8_t) b[0]; break;
                        case 2: v = *(uint16_t*) b; break; case 3: v = (uint64_t) (int64_t) *(int16_t*) b; break;
                        case 4: v = *(uint32_t*) b; break; case 5: v = (uint64_t) (int64_t) *(int32_t*) b; break;
                        case 10: case 11: v = *(uint64_t*) b; break;
                        default: v = 0; break;   // float arrays are not kept
                    }
                    iv.push_back(v);
                }
                if (et != 8 && et != 6 && et != 12) arr[key] = iv;
                continue;
            }
            const int sz = scalar_size(ty);
            if (sz < 0) throw std::runtime_error("gguf: bad kv type");
            uint8_t b[8]; rd(b, sz);
            double v = 0;
            switch (ty) {
                case 0: v = b[0]; break; case 1: v = (int8_t) b[0]; break; case 7: v = b[0]; break;
                case 2: v = *(uint16_t*) b; break; case 3: v = *(int16_t*) b; break;
                case 4: v = *(uint32_t*) b; break; case 5: v = *(int32_t*) b; break; case 6: v = *(float*) b; break;
                case 10: v = (double) *(uint64_t*) b; break; case 11: v = (double) *(int64_t*) b; break; case 12: v = *(double*) b; break;
            }
            num[key] = v;
        }
        std::vector<Tensor> list;
        for (uint64_t i = 0; i < nt; ++i) {
            Tensor t; t.name = s();
            const uint32_t nd = u32();
            if (nd > left / 8) throw std::runtime_error("gguf: dimension count beyond end of file");
            uint64_t n = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                t.ne.push_back(u64());
                if (t.ne.back() && n > UINT64_MAX / t.ne.back()) throw std::runtime_error("gguf: tensor element count overflows");
                n *= t.ne.back();
            }
            t.type = u32(); t.offset = u64(); t.bytes = type_bytes(t.type, n);
            list.push_back(t);
        }
        const double al = num.count("general.alignment") ? num["general.alignment"] : 32;
        if (!(al >= 1 && al <= 1048576)) throw std::runtime_error("gguf: bad general.alignment");   // also rejects NaN
        const uint64_t align = (uint64_t) al;
        const uint64_t pos = (uint64_t) ftell(f);
        data_start = (pos + align - 1) / align * align;
        for (auto& t : list) {
            if (data_start > fsize || t.offset > fsize - data_start || t.bytes > fsize - data_start - t.offset)
                throw std::runtime_error("gguf: tensor " + t.name + " lies beyond end of file");
            t.offset += data_start; tensors[t.name] = t;
        }
    }

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    bool has(const std::string& name) const { return tensors.count(name) != 0; }
};

}  // namespace gguf
