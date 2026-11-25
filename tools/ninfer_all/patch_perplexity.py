#!/usr/bin/env python3
"""Patch ninfer-all's perplexity app (in /data/ninfer-all-orin) so it can score given token ids
(NINFER_PPL_TOKENS=<i32 file>) and dump per-target log-probabilities (NINFER_PPL_DUMP=<f32 file>)."""
import sys

p = sys.argv[1]
s = open(p).read()
first = "NINFER_PPL_TOKENS" not in s
a = "        std::vector<ninfer::TokenId> tokens = engine.tokenize_text(source.text);\n"
s = s if not first else s.replace(a, a + """        // [orinfer] NINFER_PPL_TOKENS=<i32 file>: score these token ids instead of the text's
        if (const char* tok_path = std::getenv("NINFER_PPL_TOKENS")) {
            std::ifstream tf(tok_path, std::ios::binary);
            std::vector<char> raw((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            tokens.assign(raw.size() / 4, 0);
            std::memcpy(tokens.data(), raw.data(), tokens.size() * 4);
        }
""")
b = "            ScoreAggregate window_score;\n            window_score.add(logprobs);\n"
s = s if not first else s.replace(b, """            // [orinfer] NINFER_PPL_DUMP=<f32 file>: append the window's target log-probabilities
            if (const char* dump = std::getenv("NINFER_PPL_DUMP")) {
                std::ofstream df(dump, std::ios::binary | std::ios::app);
                df.write(reinterpret_cast<const char*>(logprobs.data()), std::streamsize(logprobs.size() * 4));
            }
""" + b)
if first:
    s = "#include <cstdlib>\n#include <cstring>\n#include <fstream>\n#include <iterator>\n" + s
open(p, "w").write(s)
print("patched", s.count("[orinfer]"))

# second patch: NINFER_PPL_GREEDY=<n_prompt>:<n_new> runs a greedy generation from the first n_prompt
# tokens of the first stream after scoring and prints the generated ids with their logprobs.
s = open(p).read()
if "NINFER_PPL_GREEDY" not in s:
    anchor = "    json domain_reports = json::array();\n"
    s = s.replace(anchor, """    // [orinfer] greedy decode probe
    if (const char* g = std::getenv("NINFER_PPL_GREEDY")) {
        const std::string spec(g);
        const auto colon = spec.find(':');
        const std::size_t np = std::stoul(spec.substr(0, colon)), nn = std::stoul(spec.substr(colon + 1));
        std::vector<ninfer::TokenId> prompt(streams[0].tokens.begin(), streams[0].tokens.begin() + np);
        ninfer::RequestOptions ro;
        ro.execution.sampling.temperature = 0.0F;
        ro.execution.requested_output_tokens = std::uint32_t(nn);
        ro.execution.logprobs = true;
        ro.execution.speculative_drafting = false;
        ro.stop.include_model_defaults = false;
        auto res = engine.generate(engine.prepare_tokens(std::move(prompt), false, false, false), std::move(ro));
        std::printf("GREEDY");
        for (std::size_t i = 0; i < res.generated_token_ids.size(); ++i) {
            std::printf(" %d:%.5f", int(res.generated_token_ids[i]),
                        i < res.content_logprobs.size() ? res.content_logprobs[i].logprob : 0.0f);
        }
        std::printf("\\n");
        std::fflush(stdout);
    }
""" + anchor)
    s = "#include <cstdio>\n" + s
    open(p, "w").write(s)
    print("patched greedy")
