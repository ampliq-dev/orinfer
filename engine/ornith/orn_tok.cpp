// orn_tok.cpp — host-only tool: token ids of a text or of a chat prompt (no weights loaded, no GPU).
//   orn_tok MODEL.gguf (--text T | --file F) [--chat [--think] [--system S]] [--n N] [--out F.i32]
#include "orn_front.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: orn_tok MODEL.gguf (--text T | --file F) [--chat [--think] [--system S]] [--n N] [--out F]\n"); return 1; }
    std::string text, out, sys; bool chat = false, think = false; long n = -1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--text" && i + 1 < argc) text = argv[++i];
        else if (a == "--file" && i + 1 < argc) {
            FILE* f = fopen(argv[++i], "rb"); if (!f) { perror("file"); return 1; }
            fseek(f, 0, SEEK_END); text.resize(ftell(f)); fseek(f, 0, SEEK_SET);
            if (fread(&text[0], 1, text.size(), f) != text.size()) return 1;
            fclose(f);
        } else if (a == "--chat") chat = true;
        else if (a == "--think") think = true;
        else if (a == "--system" && i + 1 < argc) sys = argv[++i];
        else if (a == "--n" && i + 1 < argc) n = atol(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
    }
    if (!ornfe::init(argv[1])) return 1;
    if (chat) text = ornfe::chat_prompt(text, sys, think);
    auto ids = ornfe::tokenize(text, true);
    if (n >= 0 && (size_t) n < ids.size()) ids.resize(n);
    for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
    printf("\n");
    fprintf(stderr, "%zu tokens\n", ids.size());
    if (!out.empty()) { FILE* o = fopen(out.c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), o); fclose(o); }
    return 0;
}
