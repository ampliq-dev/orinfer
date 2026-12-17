// mkrank: token-frequency ranking for --dh-rank (ranked draft head, e.g. the 40,960-row Q8_0 draft vocab).
// usage: mkrank MODEL OUT.i32 CORPUS_FILE...
// Counts tokens of our own corpus/prompts with the model tokenizer, writes VOCAB int32 token ids, most frequent
// first (ties by id); q4 spec --dh-rank OUT.i32 --dh-n 40960 keeps the first N rows of the output head.
#include "engine/qwen4/q4_front.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL OUT FILE...\n", argv[0]); return 1; }
    if (!qwfe::init(argv[1])) { fprintf(stderr, "tokenizer init failed\n"); return 1; }
    const int V = qwfe::n_vocab();
    std::vector<long long> cnt(V, 0);
    long long tot = 0;
    for (int i = 3; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        if (!f) { fprintf(stderr, "skip %s\n", argv[i]); continue; }
        std::stringstream ss; ss << f.rdbuf();
        auto ids = qwfe::tokenize(ss.str(), true);
        for (int id : ids) if (id >= 0 && id < V) { ++cnt[id]; ++tot; }
    }
    std::vector<int> ord(V);
    for (int i = 0; i < V; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b; });
    FILE* o = fopen(argv[2], "wb");
    if (!o) { perror("fopen"); return 1; }
    fwrite(ord.data(), 4, ord.size(), o);
    fclose(o);
    int nz = 0; for (auto c : cnt) nz += c > 0;
    printf("rank: %d ids, corpus tokens %lld, nonzero %d; top8:", V, tot, nz);
    for (int i = 0; i < 8; ++i) printf(" %d(%lld)", ord[i], cnt[ord[i]]);
    printf("\n");
    return 0;
}
