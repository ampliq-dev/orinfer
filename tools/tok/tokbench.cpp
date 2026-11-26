// tokbench.cpp — load time, memory, throughput and a concurrency check of the native tokenizer (no llama.cpp).
//
//   tokbench <gguf> <records.bin> [threads=8] [min_record_bytes=100000]
//
// Memory is the process RSS (VmRSS) before and after Tokenizer::load. Throughput: tokenize(add_special,
// parse_special) of every record of at least min_record_bytes, best of 3. "100k-token prompt": the first bytes of
// the largest record that give about 100,000 tokens. Concurrency: `threads` threads tokenize / detokenize / stream all
// records at once, in different orders, and every result must equal the single-threaded one.
#include "../../engine/tok/tok.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

static long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string k;
    long v = 0;
    while (f >> k) { if (k == "VmRSS:") { f >> v; return v; } std::getline(f, k); }
    return 0;
}

static std::vector<std::string> read_records(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<std::string> out;
    uint32_t n;
    while (f.read((char*) &n, 4)) { std::string s(n, '\0'); if (n) f.read(&s[0], n); out.push_back(std::move(s)); }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tokbench <gguf> <records.bin> [threads] [min_record_bytes]\n"); return 2; }
    const int threads = argc > 3 ? atoi(argv[3]) : 8;
    const size_t minb = argc > 4 ? (size_t) atol(argv[4]) : 100000;
    const std::vector<std::string> recs = read_records(argv[2]);
    const long rss0 = rss_kb();
    std::string err;
    otok::LoadStats st;
    auto tk = otok::Tokenizer::load(argv[1], &err, &st);
    if (!tk) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    const long rss1 = rss_kb();
    double best = st.seconds;
    for (int i = 0; i < 3; ++i) { otok::LoadStats s2; auto t2 = otok::Tokenizer::load(argv[1], &err, &s2); best = std::min(best, s2.seconds); }
    printf("load: first %.3f s, best of 4 %.3f s; header bytes read %zu; RSS +%.1f MB (heap estimate %.1f MB)\n", st.seconds, best,
           st.file_bytes_read, (rss1 - rss0) / 1024.0, st.heap_bytes / 1048576.0);

    // throughput
    size_t big = 0;
    for (size_t i = 0; i < recs.size(); ++i) if (recs[i].size() > recs[big].size()) big = i;
    double tot_b = 0, tot_t = 0;
    size_t tot_n = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        if (recs[i].size() < minb) continue;
        double t = 1e30;
        size_t n = 0;
        for (int r = 0; r < 3; ++r) { auto t0 = Clock::now(); n = tk->tokenize(recs[i], true, true).size(); t = std::min(t, secs(t0)); }
        printf("  record %4zu: %8zu bytes -> %7zu tokens in %.4f s = %6.2f MB/s, %8.0f tokens/s\n", i, recs[i].size(), n, t, recs[i].size() / t / 1e6, n / t);
        tot_b += recs[i].size(); tot_t += t; tot_n += n;
    }
    if (tot_t > 0) printf("throughput (records >= %zu bytes): %.2f MB/s, %.0f tokens/s\n", minb, tot_b / tot_t / 1e6, tot_n / tot_t);
    {
        // ~100k tokens prefix of the largest record
        const std::string& s = recs[big];
        size_t lo = 0, hi = s.size();
        while (hi - lo > 1000) { const size_t mid = (lo + hi) / 2; if (tk->tokenize(s.substr(0, mid), true, true).size() < 100000) lo = mid; else hi = mid; }
        const std::string p = s.substr(0, hi);
        double t = 1e30;
        size_t n = 0;
        for (int r = 0; r < 3; ++r) { auto t0 = Clock::now(); n = tk->tokenize(p, true, true).size(); t = std::min(t, secs(t0)); }
        double td = 1e30;
        const auto ids = tk->tokenize(p, true, true);
        for (int r = 0; r < 3; ++r) { auto t0 = Clock::now(); volatile size_t z = tk->detokenize(ids).size(); (void) z; td = std::min(td, secs(t0)); }
        printf("100k-token prompt: %zu bytes -> %zu tokens: tokenize %.1f ms, detokenize %.1f ms\n", p.size(), n, t * 1e3, td * 1e3);
    }

    // concurrency
    std::vector<std::vector<int32_t>> ref(recs.size());
    std::vector<std::string> ref_txt(recs.size()), ref_stream(recs.size());
    for (size_t i = 0; i < recs.size(); ++i) {
        ref[i] = tk->tokenize(recs[i], i % 2, i % 3 != 0);
        ref_txt[i] = tk->detokenize(ref[i]);
        otok::StreamDecoder d(*tk);
        for (int32_t t : ref[i]) ref_stream[i] += d.push(t);
        ref_stream[i] += d.flush();
    }
    std::atomic<size_t> bad{0}, done{0};
    auto t0 = Clock::now();
    std::vector<std::thread> th;
    for (int k = 0; k < threads; ++k) {
        th.emplace_back([&, k] {
            for (size_t j = 0; j < recs.size(); ++j) {
                const size_t i = (j * 7919 + k * 104729) % recs.size();
                const auto ids = tk->tokenize(recs[i], i % 2, i % 3 != 0);
                if (ids != ref[i]) ++bad;
                if (tk->detokenize(ids) != ref_txt[i]) ++bad;
                otok::StreamDecoder d(*tk);
                std::string s;
                for (int32_t t : ids) s += d.push(t);
                s += d.flush();
                if (s != ref_stream[i]) ++bad;
                ++done;
            }
        });
    }
    for (auto& t : th) t.join();
    printf("concurrency: %d threads x %zu records (tokenize + detokenize + stream) in %.1f s: %zu differences from the single-threaded results\n",
           threads, recs.size(), secs(t0), bad.load());
    printf("RSS at exit %.1f MB\n", rss_kb() / 1024.0);
    return bad ? 1 : 0;
}
