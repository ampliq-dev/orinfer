// lltmpl.cpp — reference renderer: llama.cpp's own chat-template application + tokenization.
// Used only to verify serve/template.py (tests/check_template.py). Loads the GGUF vocab only.
//
//   lltmpl <model.gguf> <request.json> [template.jinja]
//   lltmpl <model.gguf> --tokenize <text file>
//
// request.json: {"messages": [...OpenAI shape...], "tools": [...], "reasoning_effort": ..., "add_generation_prompt": true}
// Prints line 1: the rendered prompt as a JSON string, line 2: token ids (add_special=true, parse_special=true,
// exactly what llama-server does with the rendered prompt).
#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"

#include <cstdio>
#include <fstream>
#include <sstream>

static std::string slurp(const char* p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void quiet(ggml_log_level, const char*, void*) {}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: lltmpl model.gguf request.json [template.jinja] | lltmpl model.gguf --tokenize text.txt\n"); return 1; }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (std::string(argv[2]) == "--tokenize" && argc > 3) {  // ids of a text file, same flags as below
        auto ids = common_tokenize(vocab, slurp(argv[3]), true, true);
        for (size_t i = 0; i < ids.size(); ++i) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
        return 0;
    }
    const std::string override_src = argc > 3 ? slurp(argv[3]) : std::string();
    auto tmpls = common_chat_templates_init(model, override_src);

    common_json req = common_json::parse(slurp(argv[2]));
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(req.at("messages"));
    if (req.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(req.at("tools"));
    in.use_jinja = true;
    in.add_generation_prompt = req.contains("add_generation_prompt") ? req.at("add_generation_prompt").get<bool>() : true;
    if (req.contains("reasoning_effort")) in.chat_template_kwargs["reasoning_effort"] = req.at("reasoning_effort").dump();
    in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    auto params = common_chat_templates_apply(tmpls.get(), in);
    const std::string prompt = params.prompt.str();
    printf("%s\n", common_json::make(prompt).dump().c_str());
    auto ids = common_tokenize(vocab, prompt, true, true);
    for (size_t i = 0; i < ids.size(); ++i) printf(i ? " %d" : "%d", ids[i]);
    printf("\n");
    return 0;
}
