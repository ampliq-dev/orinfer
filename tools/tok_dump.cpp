// tok_dump — the build's tokenizer backend (engine/core/tokenizer.h) on its own: per prompt the token ids (space
// separated; special-token text is parsed, BOS not added unless --bos), for comparing backends or with llama-tokenize.
//   build/tok_dump MODEL.gguf --file prompts.txt     one prompt per line ("\n" in a line = newline)
//   build/tok_dump MODEL.gguf TEXT ...              each argument is one prompt
//   --bos: add BOS as the vocabulary asks;  --pieces: also print the pieces;  --decode: also decode(ids) back
#include "tokenizer.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tok_dump MODEL.gguf [--bos] [--pieces] [--decode] (--file F | TEXT ...)\n"); return 1; }
    auto tk = core::load_tokenizer(argv[1]);
    if (!tk) return 1;
    bool bos = false, pieces = false, dec = false;
    std::vector<std::string> prompts;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--bos")) { bos = true; continue; }
        if (!strcmp(argv[i], "--decode")) { dec = true; continue; }
        if (!strcmp(argv[i], "--pieces")) { pieces = true; continue; }
        if (!strcmp(argv[i], "--file") && i + 1 < argc) {
            std::ifstream f(argv[++i]);
            for (std::string l; std::getline(f, l);) {
                std::string s;
                for (size_t j = 0; j < l.size(); ++j) {
                    if (l[j] == '\\' && j + 1 < l.size() && (l[j + 1] == 'n' || l[j + 1] == 't' || l[j + 1] == '\\')) {
                        s += l[j + 1] == 'n' ? '\n' : l[j + 1] == 't' ? '\t' : '\\'; ++j;   // as llama-tokenize's escapes
                    } else s += l[j];
                }
                prompts.push_back(s);
            }
            continue;
        }
        prompts.push_back(argv[i]);
    }
    fprintf(stderr, "tok_dump: backend %s, vocabulary %d, bos %d eos %d eot %d, %zu prompts\n", tk->backend(), tk->n_vocab(),
            tk->bos(), tk->eos(), tk->eot(), prompts.size());
    for (const auto& p : prompts) {
        const auto t = tk->encode(p, true, bos);
        for (size_t i = 0; i < t.size(); ++i) printf(i ? " %d" : "%d", t[i]);
        printf("\n");
        if (pieces) { for (int x : t) printf("[%s]", tk->piece(x).c_str()); printf("\n"); }
        if (dec) printf("%s\n", tk->decode(t).c_str());
    }
    return 0;
}
