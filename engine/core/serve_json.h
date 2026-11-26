// serve_json.h — minimal JSON value / parser / writer for the serve-mode line protocol.
// Only what the protocol needs: objects, arrays, strings (with \u escapes), numbers, bools, null.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sj {

struct Value {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Value> a;
    std::map<std::string, Value> o;

    bool has(const std::string& k) const { return type == OBJ && o.count(k); }
    const Value& get(const std::string& k) const {
        static const Value nul;
        if (type != OBJ) return nul;
        auto it = o.find(k);
        return it == o.end() ? nul : it->second;
    }
    double num(const std::string& k, double def) const { const Value& v = get(k); return v.type == NUM ? v.n : def; }
    bool boolean(const std::string& k, bool def) const { const Value& v = get(k); return v.type == BOOL ? v.b : def; }
    std::string str(const std::string& k, const std::string& def = "") const { const Value& v = get(k); return v.type == STR ? v.s : def; }
};

struct Parser {
    const char* p;
    const char* e;
    std::string err;

    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }

    static void put_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += (char) cp;
        else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
        else { out += (char) (0xF0 | (cp >> 18)); out += (char) (0x80 | ((cp >> 12) & 0x3F)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    bool hex4(uint32_t& v) {
        if (e - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string& out) {
        ++p;  // opening quote
        while (p < e) {
            const char* q = p;  // bulk-append the run up to the next quote or escape (base64 images are megabytes)
            while (q < e && *q != '"' && *q != '\\') ++q;
            out.append(p, q);
            p = q;
            if (p >= e) break;
            char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p >= e) break;
            char x = *p++;
            switch (x) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t lo;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else { put_utf8(out, 0xFFFD); cp = lo; }
                    } else if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;
                    put_utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool value(Value& v, int depth = 0) {
        if (depth > 64) return fail("too deep");
        ws();
        if (p >= e) return fail("unexpected end");
        char c = *p;
        if (c == '{') {
            v.type = Value::OBJ; ++p; ws();
            if (p < e && *p == '}') { ++p; return true; }
            while (true) {
                ws();
                if (p >= e || *p != '"') return fail("expected key");
                std::string k;
                if (!string(k)) return false;
                ws();
                if (p >= e || *p != ':') return fail("expected ':'");
                ++p;
                if (!value(v.o[k], depth + 1)) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.type = Value::ARR; ++p; ws();
            if (p < e && *p == ']') { ++p; return true; }
            while (true) {
                v.a.emplace_back();
                if (!value(v.a.back(), depth + 1)) return false;
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Value::STR; return string(v.s); }
        if (e - p >= 4 && !std::string(p, 4).compare("true")) { v.type = Value::BOOL; v.b = true; p += 4; return true; }
        if (e - p >= 5 && !std::string(p, 5).compare("false")) { v.type = Value::BOOL; v.b = false; p += 5; return true; }
        if (e - p >= 4 && !std::string(p, 4).compare("null")) { v.type = Value::NUL; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* end = nullptr;
            std::string tmp(p, std::min<size_t>(e - p, 64));
            v.n = strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) return fail("bad number");
            v.type = Value::NUM;
            p += end - tmp.c_str();
            return true;
        }
        return fail("unexpected character");
    }
};

inline bool parse(const std::string& text, Value& out, std::string& err) {
    Parser ps{text.data(), text.data() + text.size(), {}};
    if (!ps.value(out)) { err = ps.err; return false; }
    ps.ws();
    if (ps.p != ps.e) { err = "trailing characters"; return false; }
    return true;
}

// JSON string literal; the input must be valid UTF-8 (the engine only emits validated text)
inline std::string quote(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    o += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    o += '"';
    return o;
}

// small builder for one flat-ish JSON object line
struct Obj {
    std::string s = "{";
    bool first = true;
    Obj& key(const char* k) { if (!first) s += ','; first = false; s += '"'; s += k; s += "\":"; return *this; }
    Obj& str(const char* k, const std::string& v) { key(k); s += quote(v); return *this; }
    Obj& num(const char* k, double v) { key(k); char b[64]; snprintf(b, sizeof b, "%.6g", v); s += b; return *this; }
    Obj& integer(const char* k, long long v) { key(k); s += std::to_string(v); return *this; }
    Obj& boolean(const char* k, bool v) { key(k); s += v ? "true" : "false"; return *this; }
    Obj& raw(const char* k, const std::string& json) { key(k); s += json; return *this; }
    std::string done() { return s + "}"; }
};

inline std::string int_array(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += ','; s += std::to_string(v[i]); }
    return s + "]";
}

}  // namespace sj
