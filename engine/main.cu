// main.cu — the model-selection seam: `orinfer MODEL.gguf MODE ...` reads general.architecture from the GGUF header and
// hands the whole command line to that model module's CLI. Every mode takes the model file as its first argument.
// A new model module adds one line below (and its objects in the Makefile).
#include "core/arch.h"

#include <cstdio>
#include <string>

namespace ink { int cli_main(int argc, char** argv); }   // inkling/ink_engine.cu

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: orinfer model.gguf run|bench ...\n"); return 1; }
    const std::string arch = core::gguf_arch(argv[1]);
    if (arch == "inkling2_loop") return ink::cli_main(argc, argv);
    if (arch.empty()) fprintf(stderr, "orinfer: %s: cannot read general.architecture (not a GGUF v3 file?)\n", argv[1]);
    else fprintf(stderr, "orinfer: unsupported architecture \"%s\" (%s)\n", arch.c_str(), argv[1]);
    return 1;
}
