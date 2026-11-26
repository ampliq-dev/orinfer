# Source layout: a shared core plus one module per model

Since branch `core` (design `DESIGN-gigachat4.md` §7, leg G0) the engine sources are split into a model-independent
core and one directory per model. The split was mechanical: every Inkling kernel compiles to the same machine code as
before (proof in `STATUS.md`, section "Restructure"), and the binary behaves the same.

```
engine/
  main.cu            the seam: reads general.architecture from the GGUF header, calls that model's CLI
  core/              model-independent; included by the model modules
    gguf.h           GGUF v3 header reader (tensor directory, scalar metadata)
    arch.h           core::gguf_arch(path): general.architecture only (stops at that key)
    fmt.h            CK(), weight formats Fmt / F_*, WQ, plane_bytes, wq_rows, fmt_name   (namespace core)
    mv.cuh           decode matvec formats and tiles (FQ8, FQ4K, FQ50, FNV4, FQ5K, FQ6K, FIQ4XS, FIQ4NL, FBF16; Tile)
    lookup.h         lookup drafting from the context (host only)
    serve_json.h     JSON for the serve-mode line protocol
    model_api.h      core::IModel: what a model module implements for the shared CLI and server
    tokenizer.h      core::Tokenizer (the tokenizer interface), core::load_tokenizer, core::Utf8Stream
    tok_llama.cpp    the libllama backend of that interface (Makefile TOKENIZER=llama)
  tok/               the native tokenizer (default backend, tok_native.cpp; README.md)
    frontend.{h,cpp} fe::init / tokenize / piece / is_eog: the process's tokenizer behind the engine's short calls
  inkling/           Inkling-2-Mini (everything model-specific; arithmetic unchanged)
  gigachat4/         (to come) the GigaChat4 module
```

## Old path → new path

Every file of `engine/` moved; none was split except the four noted. Include lines were rewritten to the new paths;
comments that name a renamed file follow the new name.

| Old path (`main`, `develop`, `deep`) | New path | Notes |
|---|---|---|
| `engine/gguf.h` | `engine/core/gguf.h` | unchanged |
| `engine/mv.cuh` | `engine/core/mv.cuh` | unchanged |
| `engine/lookup.h` | `engine/core/lookup.h` | unchanged |
| `engine/serve_json.h` | `engine/core/serve_json.h` | unchanged |
| `engine/model.h` | `engine/inkling/ink_model.h` + `engine/core/fmt.h` | **split**: `CK`, `Fmt`/`F_*`, `fmt_name`, `WQ`, `plane_bytes`, `wq_rows` went to `core/fmt.h` (namespace `core`); `ink_model.h` includes it and says `using namespace core;` inside `namespace ink`, so `ink::WQ`, `ink::F_Q4_K`, `ink::plane_bytes` still compile |
| `engine/model.cu` | `engine/inkling/ink_model.cu` | `fmt_name` moved to `core/fmt.h` (inline) |
| `engine/kernels.cuh` | `engine/inkling/ink_kernels.cuh` | |
| `engine/prefill.cuh` | `engine/inkling/ink_prefill.cuh` | |
| `engine/orinfer.cu` | `engine/inkling/ink_engine.cu` | `int main` became `int ink::cli_main` (same body); the new `engine/main.cu` calls it |
| `engine/spec_rows.cuh` | `engine/inkling/ink_verify.cuh` | |
| `engine/spec_rows_wide.cuh` | `engine/inkling/ink_verify_wide.cuh` | |
| `engine/drafter.cuh`, `dflash2.cuh`, `spec.cuh`, `spec_dflash2.cuh`, `spec_sample.cuh`, `spec_log.cuh` | `engine/inkling/` (same names) | |
| `engine/spec_costs.h`, `spec_costs_df2.h`, `spec_calib.h`, `spec_calib_df2.h`, `spec_lookup_calib.h` | `engine/inkling/` (same names) | |
| `engine/serve.cuh` | `engine/inkling/serve.cuh` | Inkling-bound for now (Engine, Spec, Inkling's checkpoint layout) |
| `engine/vision.h`, `vision_enc.h`, `vision_enc.cu`, `mm.h` | `engine/inkling/` (same names) | `mm.h` holds `EMB_DIM` = Inkling's E |
| `engine/vision.cpp` | `engine/inkling/vision.cpp` | include path only (its libmtmd backend takes the vocab-only model from `fe::model()`) |
| `engine/frontend.h` | `engine/core/frontend.h` | `fe::chat_turn` moved to `inkling/ink_chat.h` (`ink::chat_turn`); `fe::model()` returns `const void*`; new `fe::tok()` |
| `engine/frontend.cpp` | `engine/core/frontend.cpp` + `engine/core/tok_llama.cpp` + `engine/inkling/ink_chat.h` | **split**: the libllama calls became the `llama` backend of `core::Tokenizer`, the chat format went to Inkling; `frontend.cpp` keeps the `fe::` calls and `fe::Sampler` |
| — | `engine/main.cu`, `engine/core/{arch.h,model_api.h,tokenizer.h,tok_llama.cpp}`, `engine/inkling/ink_chat.h` | new |
| `build/orinfer.o`, `build/model.o`, `build/frontend.o`, ... | `build/inkling/ink_engine.o`, `build/inkling/ink_model.o`, `build/inkling/vision.o`, `build/core/frontend.o`, `build/core/tok_llama.o`, `build/main.o` | `make` (same flags); `make build/tok_dump` the tokenizer check tool |

Outside `engine/`: `bench/attnbench.cu` includes `inkling/ink_kernels.cuh`, `inkling/ink_verify.cuh` (`-Iengine`);
`bench/mvbench.cu` builds with `-Iengine/core`; `tools/spec_sim.py` reads `engine/inkling/spec_costs.h`. New tools:
`tools/sass_cmp.py` (per-kernel SASS comparison of two builds), `tools/tok_dump.cpp` (`make build/tok_dump`: the
build's tokenizer backend alone, ids per prompt, for comparing with `llama-tokenize` or another backend).

## What the core offers a model module

Today (G0) the core is the set of model-independent pieces that already existed plus the model seam
(`core/model_api.h`, next section; Inkling's adapter to it is the next step). `IVerify` / `IDraft` (sharing the
speculative loop) and templated glue / epilogues follow when the second module needs them (design §7.5).

- **Weights**: `core/gguf.h` (`gguf::File`: tensors with absolute offsets, numeric and string metadata),
  `core/fmt.h` (`core::WQ` = format + up to 4 device planes, `plane_bytes(fmt, R, K, b)`, `wq_rows`, `fmt_name`,
  `CK()`). The O_DIRECT loader and the relayout kernel are still in `inkling/ink_model.cu` (design: core
  `loader.{h,cu}` later); a module can copy the pattern or wait for the move.
- **Decode matvecs**: `core/mv.cuh`: one format struct per GGUF block type with a dp4a `dot` against q8_1
  activations (`mv::Act<K>`: int8 qs[K], then half2 (d, d·sum) per 32), a `deq32` dequantizer for the f16 GEMMs,
  `Tile<F, K, RPW>` (warp owns RPW rows, 16-byte lane loads, all loads before math). Formats: Q8_0, Q4_K, Q5_0,
  NVFP4, Q5_K, Q6_K, IQ4_XS, IQ4_NL, BF16. Every quantized block stays bit-identical to the file.
- **Tokenizer**: `core/tokenizer.h` (below). `fe::init(gguf)` loads the build's backend once per process;
  `fe::tokenize` / `fe::piece` / `fe::is_eog` / `fe::tok()` are the engine's calls. The chat format is the model's
  (Inkling: `inkling/ink_chat.h`; the server renders its own from templates).
- **Model selection**: `core/arch.h` (`core::gguf_arch`); `engine/main.cu` maps the architecture to the module's
  `cli_main(argc, argv)`.
- **Speculation helpers that are model-free**: `core/lookup.h` (`lk::Lookup`: proposals from the token history),
  `core/serve_json.h` (`sj::` parser / writer for the engine protocol).
- Not yet in the core (still Inkling files, to be generalised when a second module needs them, design §7.2):
  glue reductions (`ink_kernels.cuh`), the GEMM core and its epilogues (`ink_prefill.cuh`), `k_head` / `k_argmax` /
  expert kernels with Inkling's constants, the GPU sampler (`spec_sample.cuh`, `VOCAB`), the speculative loop and
  gate (`spec.cuh`), the resident server (`serve.cuh`), the CLI (`ink_engine.cu`).

## The model seam (`engine/core/model_api.h`): what a model module implements

The shared front ends (the CLI and the resident server process `orinfer MODEL serve`, which the Python server drives
over JSON lines, serve/README.md "Engine protocol") talk to a model only through `core::IModel`. The interface is
coarse: one virtual call per prompt chunk, per generation, per checkpoint; inside a token nothing is virtual, so each
module keeps its CUDA graphs, fixed shapes and its own speculative loop. Single sequence, single thread (only
`cancel()` comes from another thread). Status: the header is fixed and compiles; Inkling still runs through its own
`serve.cuh` / CLI and gets an `IModel` adapter next, after which request handling, the checkpoint store and the image
cache of `serve.cuh` move to the core. The semantics below are today's Inkling server's, so the Python server and
the protocol do not change.

| Call | Contract |
|---|---|
| factory `std::unique_ptr<IModel> (*)(const OpenOptions&)` | registered in `engine/main.cu` with the architecture string; `OpenOptions`: GGUF path, `ctx`, number of prompt checkpoints, drafter (`""` = module default, `"none"` = no speculation), module-specific arguments passed through |
| `info()` | `n_vocab`, `logit_stride` (floats per device logits row), `max_ctx`, `emb_dim` (0 = no image rows), `prefill_chunk` (largest chunk per `prefill` call), `align` (generation stops at multiples of it so a decode checkpoint can be taken there; speculative rounds never cross it), `positional_rewind` (false for Inkling and GigaChat4: an earlier state exists only in a checkpoint) |
| `tokenizer()` | the module's `core::Tokenizer` (below); text → ids, pieces, special ids |
| `is_stop(tok)` | model-specific end of generation (default: `is_eog`); the caller stops with `EMIT_STOP_UNFED` |
| `reset()` / `pos()` | empty sequence at 0 (all caches and drafter state) / positions held |
| `prefill(toks, n, emb, want_logits, fed)` | append n positions at `pos()`; `toks[i] < 0` = embedding row `-1-toks[i]` of `emb` (images); `want_logits` at the end of a prompt; `fed(pos, toks, n)` reports committed positions |
| `logits()` | device logits at `pos()` after prefill / restore-with-logits / generation |
| `first_token(params, &capped)` | sample (argmax at T = 0) the first token from the current logits on the GPU |
| `generate(tok, n_max, params, emit, fed, history, stats)` | the token loop from pending token `tok` (emitted first, then fed): plain steps or speculative rounds; `emit(tok)` returns `EMIT_CONT` / `EMIT_STOP` (fed) / `EMIT_STOP_UNFED` (not fed: EOG, cancel, stop string); every committed position goes to `fed`; `history` = the caller's token list for lookup drafting; on return `pos()` equals what `fed` reported |
| `GenParams` | `speculate`, `temp`, `top_k`, `top_p`, `min_p`, presence / frequency penalties, `logit_bias`, `seed` (same seed + state = same tokens and gate decisions), `plain_first` |
| `GenStats` | rounds, plain steps, drafted / accepted, lookup shares, ms per phase, `extra_json` |
| `new_state(kind)` / `save_state(s)` / `state_usable(s)` / `restore_state(s)` | checkpoints: the module owns the bytes (`StateBlob`), the caller owns the token bookkeeping (`kv`, prefix comparison, LRU). `PROMPT` checkpoints at the end of every prefill include the logits; `DECODE` checkpoints at `align` multiples may be smaller. `state_usable` = the positional parts still match (Inkling: a `DECODE` one only while its SWA window is in the ring; GigaChat4: always, since its latent / indexer caches are positional). `restore_state` sets `pos()` and says whether `logits()` is valid |
| `truncate(P)` | only when `positional_rewind` |
| `encode_image`, `image_rows_for_size` | optional (`emb_dim > 0`); the caller caches embeddings by content hash |
| `cancel()`, `status_json()` | optional |

What stays in the core server (moved out of `serve.cuh` with the adapter): the JSON-lines protocol, the request queue
and cancel, prompt assembly from `{"ids"}`, `{"text"}`, `{"image"}` segments (text through `tokenizer()`), `kv`, prefix
matching against the live state and the checkpoints, checkpoint LRU, stop sequences, `tokenize` / `detokenize` /
`status` ops, the image cache. What a module adds for the server: only `IModel`. For GigaChat4 that means: GDN + conv
state + logits + MTP chaining input as the `PROMPT` blob (~53 MB), the same without logits as `DECODE`, `align` =
the decode-checkpoint spacing, `positional_rewind = false`, `emb_dim = 0`.

## The tokenizer interface (`engine/core/tokenizer.h`)

One abstract class, one implementation per backend, chosen at build time: `make` = `TOKENIZER=native` (`engine/tok/`,
merged from branch `tokenizer` 10cc32e; reads everything from the GGUF, no llama.cpp), `make TOKENIZER=llama`
(`core/tok_llama.cpp`, libllama of /data/llama.cpp; tests and reference). Both give the same ids, pieces and text
(below). The binary still links libmtmd + libllama for one optional path only: Inkling's reference vision encoder
(`--vision-encoder mtmd`), which takes the llama backend's vocab-only model or, with the native backend, loads its
own; the native vision tower (default) does not use them.

```cpp
namespace core {
enum class TokRole { BOS, EOS, EOT, EOM, UNK, SEP, PAD, MASK, NL, FIM_PRE, FIM_SUF, FIM_MID, FIM_PAD, FIM_REP, FIM_SEP };
struct Tokenizer {
    virtual std::vector<int> encode(const std::string& text, bool parse_special, bool add_special) const = 0;
    virtual std::string piece(int id, bool render_special = true) const = 0;     // bytes, may be partial UTF-8
    virtual std::string decode(const std::vector<int>& ids, bool render_special = true) const = 0;
    virtual int n_vocab() const = 0;
    virtual bool is_eog(int id) const = 0;
    virtual std::vector<int> eog_ids() const = 0;                // sorted
    virtual int special(TokRole role) const = 0;                 // -1 = none;  bos() / eos() / eot() shorthands
    virtual bool add_bos_flag() const = 0;                       // the vocabulary asks for BOS
    virtual int find(const std::string& text) const = 0;        // see below
    virtual bool thread_safe() const = 0;                        // native: true; llama: false (caller serialises)
    virtual const char* backend() const = 0;                     // "native", "llama"
    virtual const void* native_handle() const;                   // llama backend: the vocab-only llama_model*
};
std::unique_ptr<Tokenizer> load_tokenizer(const char* gguf_path);   // nullptr + message on failure
class Utf8Stream { std::string push(const std::string& bytes); std::string flush(); void reset(); };
}
```

- `encode(text, parse_special, add_special)` = `llama_tokenize`: `parse_special` turns control / unknown token text
  (`<|end_message|>`) into its id (user-defined added tokens match either way); `add_special` prepends BOS only if
  `add_bos_flag()` and appends EOS only if the vocabulary's add_eos flag is set (Inkling: no effect; GigaChat4: one
  BOS, id 1). The engine always calls it with `parse_special = true` (`fe::tokenize(text, add_special)`).
- `piece(id, render_special)` = `llama_token_to_piece(lstrip 0)`; `decode` = `llama_detokenize(remove_special =
  false, unparse_special = render_special)`. Raw bytes.
- Ids outside `[0, n_vocab())`: `piece` returns "", `decode` skips them, `is_eog` is false (both backends; libllama
  itself would abort, the llama backend never passes such ids on).
- `find(text)`: the single token the text stands for, as decoded text: `text` tokenizes (specials parsed, nothing
  added) to exactly one id whose rendered piece equals `text` (`" the"`, not the GGUF entry `"Ġthe"`), else -1.
  (`otok::Tokenizer::find` in `engine/tok/tok.h` is the raw vocabulary-entry lookup, if a module needs that.)
- `eog_ids()` / `special(role)` / `add_bos_flag()`: llama.cpp's end-of-generation set, role ids and BOS flag
  (Inkling: EOG 199999, 200006, no BOS; GigaChat4: EOG 2, BOS 1, `add_bos` true). The llama backend cannot report EOM
  and UNK (not in libllama's API: -1).
- Threads: all methods are const; concurrent calls only when `thread_safe()` (native). serve.cuh keeps its lock.
- `Utf8Stream` = the engine's streaming rule, byte for byte serve.cuh's `Utf8` (and engine/tok's `StreamDecoder`):
  complete characters out, a byte that cannot start a sequence or a lead byte broken by a non-continuation byte
  becomes U+FFFD, an incomplete tail is held, `flush()` gives U+FFFD for held bytes. Header-only.
- Long inputs: libllama's inkling2 word splitter recurses per character (a single word of ~26,100 characters
  overflowed the default 8 MB stack); the llama backend tokenizes inputs above 16 KB on a thread with a 512-bytes-
  per-input-byte stack (checked: 30,000 letters and 40,000 spaces tokenize, same ids as native). The native backend
  has no such limit.
- Checked on core [M]: native = llama backend on the 20 test prompts (ids, pieces, decode; UD and AD files), llama
  backend = `llama-tokenize` (20 / 20), plus the end-to-end greedy comparison in STATUS. The tokenizer's own
  exhaustive results (every id, a 14.7 MB corpus, fuzzing, three models): `engine/tok/README.md`.
- Owner decisions left as they are: `LoadOptions::publisher_split` off for Inkling, no NFC normalization for Ornith.
- A further backend adds its sources and a `TOKENIZER=<name>` Makefile branch setting `TOK_O` / `TOK_LIB`, defining
  `core::load_tokenizer`. Exactly one backend is linked.

## Porting a standalone module that includes headers by their old paths

For the GigaChat4 branches (`g4-decode`, `g4-gdn`, `g4-mla`: `engine/gigachat4/` with `#include "../model.h"`) and
any other code written against the pre-split tree:

1. Rebase or merge onto `core`. The module's own files under `engine/gigachat4/` do not collide with anything moved
   (`core` adds nothing there).
2. Replace includes by the table above: `"../model.h"` → `"../core/fmt.h"` when only `WQ`, `F_*`, `plane_bytes`,
   `CK()` are used (the `iface.h` case); `"../mv.cuh"` → `"../core/mv.cuh"`; `"../gguf.h"` → `"../core/gguf.h"`;
   any Inkling header → `"../inkling/<new name>"` (but a module should not need Inkling headers; copy or move the
   helper into `core/` instead, with a SASS check for Inkling, see step 7).
3. Names: the format names live in `namespace core`. Code that writes `ink::WQ` / `ink::F_Q4_K` keeps compiling only
   while it also includes `inkling/ink_model.h`; in a module, write `core::WQ`, `core::F_Q4_K`, `core::plane_bytes`
   (or `using namespace core;` inside the module's namespace). `CK()` is a macro in `core/fmt.h`.
4. Do not include `core/frontend.h` / `core/tokenizer.h` from device code; the tokenizer is host-only. The module's
   chat format belongs to the module (as `inkling/ink_chat.h`) or to the server's template.
5. Build: add the module's translation units to the Makefile as `$(B)/<model>/%.o` with the same `NVFLAGS`, add
   them to the `orinfer` link line, and add one line to `engine/main.cu`
   (`if (arch == "<general.architecture>") return <ns>::cli_main(argc, argv);`). Each module is its own translation
   unit with its own constants in its own namespace; nothing inside a token is virtual.
6. Tokenizer: through `core::Tokenizer` only. The default native backend loads GigaChat4's vocabulary (the `llama`
   backend links `/data/llama.cpp`, which does not know `gigachat4`).
7. If a step changes a file Inkling compiles (anything in `core/`, or a helper moved out of `inkling/`), prove
   Inkling unchanged: `tools/sass_cmp.py` on the old and new objects (0 different kernels), `tools/check.sh` on
   both weights files, `vtest`, `tools/bench_all.sh`.
