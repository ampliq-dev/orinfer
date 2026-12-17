// m5_st.h — host-only reader for the original Hugging Face safetensors shards (headers + mmap).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace m5st {

enum DType : int { DT_BF16 = 0, DT_F32 = 1, DT_U8 = 2, DT_F16 = 3, DT_OTHER = 9 };

struct TensorInfo {
    std::string name;   // full source name
    int shard = 0;
    int dtype = DT_OTHER;
    long rows = 1;      // shape[0] if ndim >= 2 else 1
    long row_elems = 0; // product of shape[1..] (or shape[0] for a 1D vector)
    uint64_t off = 0;   // absolute file offset of first byte
    uint64_t bytes = 0;
};

struct Shard {
    std::string path;
    int fd = -1;
    uint8_t* map = nullptr;
    size_t size = 0;
    uint64_t data_start = 0;
};

struct Dir {
    std::vector<Shard> shards;
    std::unordered_map<std::string, TensorInfo> tensors;

    ~Dir() { close(); }
    void close() {
        for (auto& s : shards) {
            if (s.map && s.map != MAP_FAILED) munmap(s.map, s.size);
            if (s.fd >= 0) ::close(s.fd);
        }
        shards.clear();
    }
    static int dtype_of(const std::string& s) {
        if (s == "BF16") return DT_BF16;
        if (s == "F32") return DT_F32;
        if (s == "U8") return DT_U8;
        if (s == "F16") return DT_F16;
        return DT_OTHER;
    }
    // minimal JSON helpers for the flat safetensors header
    static void skip_ws(const char*& p, const char* e) { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    static bool parse_string(const char*& p, const char* e, std::string& out) {
        skip_ws(p, e);
        if (p >= e || *p != '"') return false;
        ++p;
        out.clear();
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) { ++p; }
            out.push_back(*p++);
        }
        if (p >= e) return false;
        ++p;
        return true;
    }
    static bool parse_uint(const char*& p, const char* e, uint64_t& v) {
        skip_ws(p, e);
        if (p >= e || *p < '0' || *p > '9') return false;
        v = 0;
        while (p < e && *p >= '0' && *p <= '9') v = v * 10 + (uint64_t) (*p++ - '0');
        return true;
    }
    static bool parse_int_array(const char*& p, const char* e, std::vector<uint64_t>& out) {
        skip_ws(p, e);
        if (p >= e || *p != '[') return false;
        ++p; out.clear();
        skip_ws(p, e);
        if (p < e && *p == ']') { ++p; return true; }
        while (p < e) {
            uint64_t v; if (!parse_uint(p, e, v)) return false;
            out.push_back(v);
            skip_ws(p, e);
            if (p < e && *p == ',') { ++p; continue; }
            if (p < e && *p == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    // parse one shard header; returns false on malformed/unknown
    bool open_shard(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) != 0) { ::close(fd); return false; }
        const size_t fsz = (size_t) st.st_size;
        uint64_t hlen = 0;
        if (pread(fd, &hlen, 8, 0) != 8) { ::close(fd); return false; }
        if (hlen > fsz - 8 || hlen > (uint64_t) 256 << 20) { ::close(fd); return false; }
        std::vector<char> hdr((size_t) hlen + 1);
        if (pread(fd, hdr.data(), (size_t) hlen, 8) != (ssize_t) hlen) { ::close(fd); return false; }
        hdr[(size_t) hlen] = 0;
        uint8_t* map = (uint8_t*) mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) { ::close(fd); return false; }
        const int shard_id = (int) shards.size();
        const uint64_t data_start = 8 + hlen;
        const char* p = hdr.data(); const char* e = hdr.data() + hlen;
        skip_ws(p, e);
        if (p >= e || *p != '{') { munmap(map, fsz); ::close(fd); return false; }
        ++p;
        while (p < e) {
            skip_ws(p, e);
            if (p < e && *p == '}') break;
            std::string key;
            if (!parse_string(p, e, key)) { munmap(map, fsz); ::close(fd); return false; }
            skip_ws(p, e);
            if (p >= e || *p != ':') { munmap(map, fsz); ::close(fd); return false; }
            ++p;
            skip_ws(p, e);
            if (p >= e || *p != '{') { munmap(map, fsz); ::close(fd); return false; }
            ++p;
            if (key == "__metadata__") {
                // skip the nested string map
                int depth = 1;
                while (p < e && depth > 0) {
                    if (*p == '"') { std::string tmp; parse_string(p, e, tmp); continue; }
                    if (*p == '{') ++depth; else if (*p == '}') --depth;
                    ++p;
                }
            } else {
                std::string dtype_s;
                std::vector<uint64_t> shape, offs;
                bool have_dt = false, have_sh = false, have_off = false;
                while (p < e) {
                    skip_ws(p, e);
                    if (p < e && *p == '}') { ++p; break; }
                    std::string f;
                    if (!parse_string(p, e, f)) { munmap(map, fsz); ::close(fd); return false; }
                    skip_ws(p, e);
                    if (p >= e || *p != ':') { munmap(map, fsz); ::close(fd); return false; }
                    ++p;
                    if (f == "dtype") { have_dt = parse_string(p, e, dtype_s); }
                    else if (f == "shape") { have_sh = parse_int_array(p, e, shape); }
                    else if (f == "data_offsets") { have_off = parse_int_array(p, e, offs); }
                    else {
                        // skip unknown scalar/array/string value
                        skip_ws(p, e);
                        if (p < e && *p == '"') { std::string tmp; parse_string(p, e, tmp); }
                        else { while (p < e && *p != ',' && *p != '}') ++p; }
                    }
                    skip_ws(p, e);
                    if (p < e && *p == ',') { ++p; continue; }
                }
                if (!have_dt || !have_sh || !have_off || offs.size() != 2) { munmap(map, fsz); ::close(fd); return false; }
                TensorInfo t; t.name = key; t.shard = shard_id; t.dtype = dtype_of(dtype_s);
                if (shape.size() <= 1) { t.rows = 1; t.row_elems = shape.empty() ? 0 : (long) shape[0]; }
                else { t.rows = (long) shape[0]; t.row_elems = 1; for (size_t i = 1; i < shape.size(); ++i) t.row_elems *= (long) shape[i]; }
                t.off = data_start + offs[0];
                t.bytes = offs[1] - offs[0];
                if (t.off + t.bytes > fsz) { munmap(map, fsz); ::close(fd); return false; }
                tensors.emplace(key, t);
            }
            skip_ws(p, e);
            if (p < e && *p == ',') { ++p; }
        }
        Shard s; s.path = path; s.fd = fd; s.map = map; s.size = fsz; s.data_start = data_start;
        shards.push_back(s);
        return true;
    }
    bool open(const std::string& dir) {
        DIR* d = opendir(dir.c_str());
        if (!d) return false;
        std::vector<std::string> files;
        while (dirent* de = readdir(d)) {
            std::string n = de->d_name;
            if (n.size() > 12 && n.rfind(".safetensors") == n.size() - 12) files.push_back(dir + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (auto& f : files) if (!open_shard(f)) return false;
        return true;
    }
    const TensorInfo* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const TensorInfo& t) const {
        return shards[t.shard].map + t.off;
    }
};

}  // namespace m5st
