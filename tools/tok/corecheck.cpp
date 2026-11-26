// corecheck.cpp — the two core::Tokenizer backends side by side through the engine's interface (engine/core/
// tokenizer.h of branch `core`): core/tok_llama.cpp (libllama) and engine/tok/tok_native.cpp. Every call of the
// interface on every corpus record and every id.
//
//   corecheck <gguf> <records.bin>
// Built by tools/tok/build.sh against CORE (default /data/orinfer-core) and LL (/data/llama.cpp).
#include "tokenizer.h"

#include <pthread.h>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace otok { std::unique_ptr<core::Tokenizer> make_core_tokenizer(const char* path); }

namespace {
struct A { int argc; char** argv; int rc = 0; };

void* run(void* p) {
    A& a = *(A*) p;
    auto L = core::load_tokenizer(a.argv[1]);
    auto N = otok::make_core_tokenizer(a.argv[1]);
    if (!L || !N) { a.rc = 2; return nullptr; }
    size_t bad = 0, calls = 0;
    auto chk = [&](bool ok, const char* what, long k) { ++calls; if (!ok && ++bad <= 10) fprintf(stderr, "differs: %s %ld\n", what, k); };
    chk(L->n_vocab() == N->n_vocab(), "n_vocab", 0);
    chk(L->bos() == N->bos(), "bos", 0);
    chk(L->eos() == N->eos(), "eos", 0);
    chk(L->eot() == N->eot(), "eot", 0);
    for (int id = 0; id < L->n_vocab(); ++id) {
        chk(L->piece(id, true) == N->piece(id, true), "piece(true)", id);
        chk(L->piece(id, false) == N->piece(id, false), "piece(false)", id);
        chk(L->is_eog(id) == N->is_eog(id), "is_eog", id);
        if (id % 50 == 0 || L->piece(id, true) != L->piece(id, false)) {  // find(): all control tokens, a sample of the rest
            const std::string t = L->piece(id, true);
            chk(L->find(t) == N->find(t), "find", id);
        }
    }
    std::ifstream f(a.argv[2], std::ios::binary);
    uint32_t n;
    long rec = 0;
    while (f.read((char*) &n, 4)) {
        std::string s(n, '\0');
        if (n) f.read(&s[0], n);
        for (int m = 0; m < 4; ++m) {
            const auto x = L->encode(s, m & 1, m & 2), y = N->encode(s, m & 1, m & 2);
            chk(x == y, "encode", rec);
            if (m == 3) {
                chk(L->decode(x, true) == N->decode(x, true), "decode(true)", rec);
                chk(L->decode(x, false) == N->decode(x, false), "decode(false)", rec);
            }
        }
        if (s.size() < 64) chk(L->find(s) == N->find(s), "find(record)", rec);
        ++rec;
    }
    printf("corecheck %s: backends %s / %s, %ld records, %zu comparisons, %zu differences\n", a.argv[1], L->backend(), N->backend(), rec, calls, bad);
    a.rc = bad ? 1 : 0;
    return nullptr;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: corecheck <gguf> <records.bin>\n"); return 2; }
    A a{argc, argv};
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t) 4 << 30);
    pthread_t th;
    pthread_create(&th, &at, run, &a);
    pthread_join(th, nullptr);
    return a.rc;
}
