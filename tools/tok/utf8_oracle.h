// utf8_oracle.h — verbatim copy of the Utf8 struct of engine/serve.cuh (main 5c1d93d), the engine's rule for
// streaming whole UTF-8 characters; the test harness feeds it llama.cpp's pieces as the reference for StreamDecoder.
#pragma once
#include <algorithm>
#include <string>

namespace oracle {
struct Utf8 {
    std::string pend;
    static constexpr const char* REPL = "\xEF\xBF\xBD";
    std::string push(const std::string& bytes) {
        pend += bytes;
        std::string out;
        size_t i = 0;
        while (i < pend.size()) {
            const unsigned char c = pend[i];
            const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (len == 0) { out += REPL; ++i; continue; }
            bool ok = true;
            const size_t have = std::min(pend.size() - i, (size_t) len);
            for (size_t j = 1; j < have; ++j) if ((pend[i + j] & 0xC0) != 0x80) ok = false;
            if (!ok) { out += REPL; ++i; continue; }
            if (have < (size_t) len) break;  // incomplete: wait for the next token
            out.append(pend, i, len);
            i += len;
        }
        pend.erase(0, i);
        return out;
    }
    std::string flush() { std::string o = pend.empty() ? "" : REPL; pend.clear(); return o; }
};
}  // namespace oracle
