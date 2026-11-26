# engine/tok — native tokenizer

A tokenizer of the engine's own: it reads the vocabulary, merges, token types, special tokens, flags and
pre-tokenizer name from the GGUF file and tokenizes / detokenizes exactly like the llama.cpp tree that is the
reference for that pre-tokenizer. C++17, standard library only, no llama.cpp at run time (llama.cpp is a test oracle
in `tools/tok/`). It also implements the engine's tokenizer seam `core::Tokenizer` (branch `core`,
`engine/core/tokenizer.h`) as the `native` backend: `tok_native.cpp`.

Status: see "Results" at the end (filled in from the logs under `/data/orinfer-tok-out/results/`).

## Files

| File | Content |
|---|---|
| `tok.h` | public interface (`otok::Tokenizer`, `otok::StreamDecoder`, roles, attributes) |
| `tok.cpp` | GGUF metadata reader (header + key/value section only), vocabulary setup with llama.cpp's load-time rules, special-token partition, byte-level BPE, pieces, detokenize, stream decoder |
| `pretok.{h,cpp}` | pre-tokenizers (word splitters), one per supported `tokenizer.ggml.pre` family |
| `unicode.{h,cpp}` | code point properties and UTF-8 helpers with llama.cpp's semantics |
| `unicode_tables.inc` | generated property table (`tools/tok/gen_unicode.cpp`, from llama.cpp PR tree 0541e50e2f; category, whitespace and lowercase data are identical to beb9d49's for all 0x110000 code points — checked — and beb9d49 never reads the case bits) |
| `tok_native.cpp` | `core::Tokenizer` backend over `otok::Tokenizer` (needs `engine/core/tokenizer.h` of branch `core`) |

## Supported vocabularies

Only BPE (`tokenizer.ggml.model = "gpt2"`). Pre-tokenizers, keyed by `tokenizer.ggml.pre`; any other name is an error
at load (never a guess):

| `tokenizer.ggml.pre` | Model | Reference | Splitter |
|---|---|---|---|
| `inkling2` | Inkling-2-Mini | llama.cpp `beb9d49` (`/data/llama.cpp`) | `O200K_COLLAPSED`: the GPT4O expression as llama.cpp runs it, through `std::regex` on its "collapsed" text (one byte per code point, letter case lost above ASCII) — reproduced in closed form, checked against `std::regex` itself by `tools/tok/test_pretok.cpp` |
| `gpt-4o`, `llama4`, `kanana2`, `talkie` | (same expression) | beb9d49 | `O200K_COLLAPSED` (not tested on a model) |
| `gigachat4` | GigaChat4-37B-A4B | llama.cpp PR tree `0541e50e2f` (`/data/llama.cpp-gigachat4`) | `O200K_CASED`: port of the PR's `unicode_regex_split_custom_llama3(o200k = true)` |
| `qwen35` | Ornith-1.5-35B-A3B (`qwen3_5_moe`) | beb9d49 | `QWEN35`: port of `unicode_regex_split_custom_qwen35` (hook in place; see Results for its status) |

Per-name settings are those of `llama_vocab::impl::load()`: `inkling2` = no BOS id, `clean_spaces = false`,
`ignore_merges = true`; `gigachat4` = `clean_spaces = false`; `qwen35` = `clean_spaces = false`. The file's own keys
then override (`add_bos_token`, `add_eos_token`, `add_space_prefix`, `clean_spaces`, the `*_token_id` keys; ids out of
range keep the default as in llama.cpp; keys of the wrong GGUF type are an error, as in llama.cpp).
`tokenizer.ggml.metaspace.prepend_scheme` other than `never` is rejected (not implemented).

## Interface (`tok.h`)

```cpp
auto tk = otok::Tokenizer::load("/data/models/....gguf", &err, &stats);   // nullptr + err on failure
std::vector<int32_t> ids = tk->tokenize(text, add_special, parse_special);
std::string_view p = tk->piece(id);                  // special rendered (what the engine streams), cached
std::string q = tk->piece(id, /*special=*/false);
std::string s = tk->detokenize(ids, /*remove_special=*/false, /*unparse_special=*/true);
otok::StreamDecoder dec(*tk);  std::string out = dec.push(id);  ...  out += dec.flush();
tk->special(otok::Role::EOS); tk->find("<think>"); tk->is_eog(id); tk->eog_ids(); tk->n_vocab(); tk->add_bos();
```

Semantics, as the reference defines them:

- **`load(path)`** reads only the GGUF header and key/value section (12.6 MB of the Inkling file, 6.3 MB of
  GigaChat4's); the tensor directory and data are never read or mapped.
- **`tokenize(text, add_special, parse_special)`** = `llama_tokenize(vocab, text, len, …, add_special, parse_special)`.
  - `add_special`: prepend BOS if the vocabulary's `add_bos` flag is set, append EOS if `add_eos` is set; nothing
    else. Inkling: `add_bos = false`, so no effect. GigaChat4: `add_bos = true`, one id 1 at the start of the whole
    input (not per special-token fragment). If `add_bos` is set but there is no BOS id llama.cpp aborts; this
    library adds nothing.
  - `parse_special`: control and unknown tokens written in the text become their single id; when false they are
    tokenized as text. Non-special added ("user-defined") tokens — GigaChat4's `｜GCML｜` (128013) — are matched in
    both modes. Matching order is llama.cpp's: special tokens by decreasing text length (ties in the order
    `std::sort` gives, the same call as llama.cpp's), each one taking its occurrences left to right in the text not
    yet consumed. lstrip / rstrip attributes are honoured (llama.cpp sets them only for a few model names; none of
    ours).
  - Input is arbitrary bytes, embedded NULs included. Bytes that do not form valid UTF-8 become U+FFFD before
    pre-tokenization (one per byte, llama.cpp's decoder rules: overlongs and > U+10FFFF rejected, encoded surrogates
    accepted as code points), so invalid input yields the tokens of U+FFFD, exactly like llama.cpp.
- **`piece(id, special)`** = `llama_token_to_piece(vocab, id, …, lstrip = 0, special)`: normal tokens are byte-decoded
  (GPT-2 byte map; a code point outside the map renders as llama.cpp's `[UNK_BYTE_0x…]` text); control, unknown and
  user-defined tokens render as their text — control / unknown only with `special = true`; unused (GigaChat4's
  `[PAD…]`) and undefined tokens render as "". Ids outside `[0, n_vocab)` render as "" (libllama throws
  `std::out_of_range` and aborts the process).
- **`detokenize(ids, remove_special, unparse_special)`** = `llama_detokenize`: concatenated pieces; `remove_special`
  drops a leading BOS / trailing EOS when `add_bos` / `add_eos`; `add_space_prefix` strips one leading space;
  `clean_spaces` (false for all three models) applies llama.cpp's three clean-up passes. The result is raw bytes.
- **`StreamDecoder`**: the engine's rule for streaming text, byte for byte the `Utf8` struct of `engine/serve.cuh`
  (main 5c1d93d, unchanged in `core`'s `inkling/serve.cuh`): `push(id)` appends `piece(id)` (special rendered) and
  returns every complete character; a byte that cannot start or continue a sequence becomes U+FFFD; an incomplete
  sequence is held until the next push; `flush()` returns U+FFFD if bytes are still held. (This rule accepts
  overlong and surrogate sequences as complete characters and passes them through, as the engine does today.)
- **`special(Role)`**: BOS, EOS, EOT, EOM, UNK, SEP, PAD, MASK, NL, FIM_*; `NO_TOKEN` (-1) when none. Roles the file
  leaves unset are detected from token text exactly as llama.cpp does (including its iteration-order tie-break).
  `is_eog` / `eog_ids` = llama.cpp's end-of-generation set (Inkling: 199999, 200006; GigaChat4: 2).
- **`n_vocab()`** = number of tokens in `tokenizer.ggml.tokens` (Inkling 200,058 — the logits are padded to 201,024;
  GigaChat4 128,256).
- **`find(text)`**: exact raw token text → id (any type), `NO_TOKEN` if absent. **`attr(id)`**: llama.cpp's token
  attributes after its load-time fix-ups (same bit values as `llama_token_attr`).
- **Threads**: every `Tokenizer` method is `const` and keeps no mutable state; concurrent calls from any number of
  threads are safe without a lock (checked by `tools/tok/tokbench`). A `StreamDecoder` belongs to one stream.

## `core::Tokenizer` backend (`tok_native.cpp`)

Implements `engine/core/tokenizer.h` (branch `core` at a11f4e3) call for call like `core/tok_llama.cpp`:
`encode(text, parse_special, add_bos)` = `tokenize(text, add_bos, parse_special)` (`add_bos` is llama's
`add_special`); `piece`, `decode` (= `detokenize(ids, false, render_special)`), `n_vocab`, `is_eog`, `bos/eos/eot`;
`find` with tok_llama's definition (the text tokenizes, specials parsed, to exactly one token whose rendered piece is
the text); `backend()` = "native", `native_handle()` = nullptr (Inkling's libmtmd reference encoder needs the llama
backend's model). `tools/tok/corecheck` runs both backends through the interface side by side.

Makefile branch for the `core` tree (sets `TOK_O` / `TOK_LIB` as its `TOKENIZER=llama` branch does):

```make
else ifeq ($(TOKENIZER),native)
TOK_O = $(B)/tok/tok.o $(B)/tok/pretok.o $(B)/tok/unicode.o $(B)/tok/tok_native.o
TOK_LIB =
$(B)/tok/%.o: engine/tok/%.cpp engine/tok/tok.h engine/tok/pretok.h engine/tok/unicode.h engine/core/tokenizer.h
	@mkdir -p $(B)/tok
	g++ -O2 -std=c++17 -Iengine/core -Iengine/tok -c $< -o $@
```

### Interface notes for the `core` worker

1. `core::Utf8Stream` is not the engine's streaming rule: `serve.cuh`'s `Utf8` replaces a malformed byte with U+FFFD
   and `flush()` emits U+FFFD for held bytes, while `Utf8Stream` passes invalid bytes through unchanged, returns held
   bytes raw at `flush()`, and treats 0xF8–0xFF as 4-byte lead bytes (holds them). If it replaces `Utf8`, streamed
   and `detokenize` text changes for invalid sequences (raw invalid UTF-8 would reach the JSON). Suggest giving
   `Utf8Stream` exactly the `Utf8` rule (`otok::StreamDecoder::push_bytes` is that rule, header-free).
2. `encode(..., add_bos)` is llama's `add_special` (BOS only if the vocabulary asks, plus EOS if `add_eos`): suggest
   the name `add_special`.
3. Missing for the second model: the vocabulary's `add_bos` flag (the GigaChat4 server wants `add_bos` in the
   `ready` event), the EOG id list (`ready.eog`), and other roles (PAD, NL, …). Suggest `bool add_bos_flag()`,
   `std::vector<int> eog_ids()`, `int special(Role)`.
4. `find`: the doc says "exact text", tok_llama implements "tokenizes to one token whose piece equals the text"
   (decoded text, `" the"`, not the GGUF text `"Ġthe"`, and -1 for a vocabulary entry BPE never produces whole). The
   native backend follows tok_llama for parity; the doc should say which is meant (`otok::Tokenizer::find` is the
   exact-text lookup).
5. Ids `>= n_vocab()`: `piece`/`decode` of the llama backend abort the process (`std::out_of_range`, measured with
   id 200500 on Inkling); Inkling's logits are 201,024 wide and `serve.cuh`'s `detokenize` filters ids by
   `VOCAB = 201024`, so ids 200,058–201,023 reach libllama. The contract should require `id < n_vocab()` or define
   the result ("" in the native backend).
6. Thread safety is unspecified; the native backend needs no lock (serve's `g_tok_mu` can stay or go).

## Exactness: how it is checked (`tools/tok/`)

| Tool | What |
|---|---|
| `build.sh` | builds everything into `/data/orinfer-tok-out/build` (reference tools link the existing llama.cpp builds, unmodified) |
| `tokcheck_ll`, `tokcheck_g4` | native vs libllama in one process (vocab-only load, a 4 GB-stack thread): `vocab` (every id: pieces both ways, attributes, EOG, roles, flags, single-id detokenize), `corpus` (every record: tokenize in all four `add_special` × `parse_special` modes, detokenize of the resulting ids in all four flag combinations, the engine's stream rule fed llama.cpp's pieces vs `StreamDecoder`), `specials` (every special / added token alone, between 20 contexts on each side, doubled, partially typed, every ordered pair), `fuzz <seed> <seconds>` (random text from code points of 45 ranges, decoded vocabulary pieces, special-token fragments, raw bytes, whitespace, digits, contractions, corpus snippets; plus random id sequences), `bench` |
| `test_pretok` | the closed-form `O200K_COLLAPSED` splitter vs `std::regex` with llama.cpp's collapsed expression |
| `corecheck` | `core/tok_llama.cpp` vs `tok_native.cpp` through `core::Tokenizer` |
| `make_corpus.py` | the corpus (below) |
| `hf_compare.py` | llama.cpp (via the native dump) vs the publisher's `tokenizer.json` (HF `tokenizers` 0.23.3) and, for Inkling, tiktoken 0.14.0 with the original `tiktoken/tokenizer.model` |
| `chat_check.py` | drop-in: chat prompts of both servers / the CLI, native ids vs the stable front ends' |
| `tokbench` | load time, memory, throughput, concurrency |
| `run_check.sh` | vocab + corpus + specials (+ fuzz) for one model, logged; run under `gpu-run mem` |

Reproduce (on the Jetson, from the worktree):

```bash
tools/tok/build.sh
python3 -I tools/tok/make_corpus.py /data/orinfer-tok-out/corpus/corpus.bin --seed 1 --extra <more text files>
GPU_RUN_GB=1 /data/locks/gpu-run mem tools/tok/run_check.sh ink  /data/models/Inkling-2-Mini-AD-Q4_K.gguf ll 1800 1
GPU_RUN_GB=1 /data/locks/gpu-run mem tools/tok/run_check.sh giga /data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf g4 1800 2
/data/venv/bin/python -B -I tools/tok/chat_check.py
```

### Corpus (`make_corpus.py`, seed 1)

Hand-written Russian, English and 30-language text (`tools/tok/corpus/`) plus a long Russian technical document,
each also NFC/NFD/NFKC/NFKD-normalized, upper- and lower-cased and with CRLF; documents on the machine (orinfer and
llama.cpp docs) and llama.cpp's own tokenizer test inputs (`models/*.inp`); ~4 MB of source code (C++, CUDA,
Python, TypeScript, Svelte, Swift, Kotlin, Java, shell, Metal, GLSL, CMake, GBNF, Jinja); every emoji sequence of
Unicode's `emoji-test.txt` (ZWJ, skin tones, flags, keycaps, tags) alone, spaced and inside Latin/Cyrillic words;
40,000 bidirectional test strings (Arabic, Hebrew); NormalizationTest's source/NFC/NFD/NFKC/NFKD columns; every
code point of planes 0–3 and samples of the rest in blocks of 256 with 12 kinds of separators, and every surrogate as
its raw 3-byte encoding; every whitespace code point in runs of 1–100 and runs of 13 whitespace kinds up to 5,000,
random whitespace mixes, runs of 20,000–25,000; number formats in many scripts and digit runs up to 10,000; mixed
scripts and case inside one word, combining marks (Zalgo, marks at the start, after spaces), contractions with ſ;
invalid and truncated UTF-8 (27 classic cases in context, 600 random byte strings, 600 truncated strings), every
C0/C1 control character, NULs; long tokens (16 characters × lengths up to 25,000, URL, base64, hex, minified JS);
empty input and single characters; four 1 MB inputs (prose, code, mixed, Russian). Special tokens come from
`tokcheck specials` and the fuzzer, chat prompts from `chat_check.py`.

## Not covered / known limits

- **Pre-tokens longer than ~26,000 code points crash llama.cpp** for `inkling2` (measured: the `std::regex` path
  recurses per character and overflows the default 8 MB stack at 26,093 characters of one class, e.g. a run of
  spaces, letters or `!`). The native tokenizer has no such limit; the test tools give the reference a 4 GB stack so
  that it answers, and the corpus keeps such runs at ≤ 25,000. With a normal stack the stable engine would crash on
  such input (inferred from the measurement, not run in the engine).
- Vocabulary types other than BPE, other pre-tokenizers, `metaspace.prepend_scheme` ≠ never: rejected at load.
- `std::sort` tie order among equal-length special tokens: the library calls `std::sort` exactly as llama.cpp does,
  so with the same standard library the order is the same; it matters only for equal-length special tokens whose
  texts can overlap (none in the three vocabularies).

## Results

(filled in below as the runs complete)
