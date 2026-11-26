// tokdemo.cpp — command-line front end of the native tokenizer (no llama.cpp).
//
//   tokdemo <gguf> info                                   flags, roles, EOG ids, special / added tokens
//   tokdemo <gguf> encode [--plain] [--no-add] <text>     ids (default: add_special and parse_special on, like serve)
//   tokdemo <gguf> encode-file [--plain] [--no-add] <f>   same for a file's bytes
//   tokdemo <gguf> decode <id> ...                        detokenize (special rendered) and per-id pieces
//   tokdemo <gguf> dump <records.bin> <out.ids> <add 0|1> <parse 0|1>
//                                                         ids of every record: [uint32 n][n x int32] per record
#include "../../engine/tok/tok.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string esc(std::string_view s) {
    std::string o;
    char b[8];
    for (unsigned char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else if (c == '\\') o += "\\\\";
        else if (c < 0x20 || c == 0x7f) { snprintf(b, sizeof b, "\\x%02x", c); o += b; }
        else o += (char) c;
    }
    return o;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tokdemo <gguf> info | encode [--plain] [--no-add] <text> | encode-file ... <file> | decode <ids> | dump <records> <out> <add> <parse>\n"); return 2; }
    std::string err;
    otok::LoadStats st;
    otok::LoadOptions opt;
    if (const char* e = getenv("OTOK_PUBLISHER_SPLIT")) opt.publisher_split = atoi(e) != 0;  // for hf_compare / case_probe
    auto tk = otok::Tokenizer::load(argv[1], &err, &st, opt);
    if (!tk) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    const std::string cmd = argv[2];
    if (cmd == "info") {
        printf("pre %s, model %s, n_vocab %d, add_bos %d, add_eos %d, clean_spaces %d\n", tk->pre_name().c_str(), tk->model_name().c_str(),
               tk->n_vocab(), tk->add_bos(), tk->add_eos(), tk->clean_spaces());
        printf("load %.3f s, %zu header bytes read, ~%.1f MB heap\n", st.seconds, st.file_bytes_read, st.heap_bytes / 1048576.0);
        const char* names[] = {"BOS", "EOS", "EOT", "EOM", "UNK", "SEP", "PAD", "MASK", "NL", "FIM_PRE", "FIM_SUF", "FIM_MID", "FIM_PAD", "FIM_REP", "FIM_SEP"};
        for (int r = 0; r < 15; ++r) {
            const otok::token t = tk->special((otok::Role) r);
            if (t != otok::NO_TOKEN) printf("  %-8s %7d  %s\n", names[r], t, esc(tk->text(t)).c_str());
        }
        printf("EOG:");
        for (otok::token t : tk->eog_ids()) printf(" %d", t);
        printf("\nspecial / added tokens:\n");
        for (int id = 0; id < tk->n_vocab(); ++id) {
            const uint32_t a = tk->attr(id);
            if ((a & (otok::ATTR_CONTROL | otok::ATTR_USER_DEFINED | otok::ATTR_UNKNOWN)) && !(a & otok::ATTR_UNUSED))
                printf("  %7d %s%s\n", id, (a & otok::ATTR_USER_DEFINED) ? "added  " : "control", (" " + esc(tk->text(id))).c_str());
        }
        return 0;
    }
    if (cmd == "encode" || cmd == "encode-file") {
        bool add = true, parse = true;
        std::string text;
        for (int i = 3; i < argc; ++i) {
            if (!strcmp(argv[i], "--plain")) parse = false;
            else if (!strcmp(argv[i], "--no-add")) add = false;
            else if (cmd == "encode") text = argv[i];
            else { std::ifstream f(argv[i], std::ios::binary); std::stringstream ss; ss << f.rdbuf(); text = ss.str(); }
        }
        const auto ids = tk->tokenize(text, add, parse);
        for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? " " : "", ids[i]);
        printf("\n");
        return 0;
    }
    if (cmd == "decode") {
        std::vector<otok::token> ids;
        for (int i = 3; i < argc; ++i) ids.push_back(atoi(argv[i]));
        printf("%s\n", tk->detokenize(ids).c_str());
        for (otok::token t : ids) printf("  %7d '%s'\n", t, esc(tk->piece(t)).c_str());
        return 0;
    }
    if (cmd == "dump" && argc >= 7) {
        std::ifstream f(argv[3], std::ios::binary);
        std::ofstream o(argv[4], std::ios::binary);
        const bool add = atoi(argv[5]), parse = atoi(argv[6]);
        size_t nrec = 0, ntok = 0;
        while (true) {
            uint32_t n;
            if (!f.read((char*) &n, 4)) break;
            std::string s(n, '\0');
            if (n) f.read(&s[0], n);
            const auto ids = tk->tokenize(s, add, parse);
            const uint32_t k = (uint32_t) ids.size();
            o.write((const char*) &k, 4);
            o.write((const char*) ids.data(), 4 * (size_t) k);
            ++nrec; ntok += k;
        }
        fprintf(stderr, "%zu records, %zu tokens\n", nrec, ntok);
        return 0;
    }
    fprintf(stderr, "bad command\n");
    return 2;
}
