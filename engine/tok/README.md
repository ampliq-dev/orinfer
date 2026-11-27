# engine/tok — native tokenizer

A tokenizer of the engine's own: it reads the vocabulary, merges, token types, special tokens, flags and
pre-tokenizer name from the GGUF file and tokenizes / detokenizes exactly like the llama.cpp tree that is the
reference for that pre-tokenizer. C++17, standard library only, no llama.cpp at run time (llama.cpp is a test oracle
in `tools/tok/`). It also implements the engine's tokenizer seam `core::Tokenizer` (branch `core`,
`engine/core/tokenizer.h`) as the `native` backend: `tok_native.cpp`.

Status (2026-11-27): Inkling-2-Mini, GigaChat4 and Ornith-1.5 all identical to their reference on the whole corpus,
the generated special-token cases and the fuzzer — see "Results" at the end (logs: `/data/orinfer-tok-out/results/`).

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
| `qwen35` | Ornith-1.5-35B-A3B (`qwen35moe`) | beb9d49 | `QWEN35`: port of `unicode_regex_split_custom_qwen35` |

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

### Switching the engine over

1. On `core`: copy `engine/tok/` (this branch), add the `TOKENIZER=native` Makefile branch above, `make
   TOKENIZER=native`; check with `tools/tok/corecheck` (both backends through `core::Tokenizer`) and the core's own
   `build/tok_dump` contract; then the end-to-end greedy comparison the core checklist asks for.
2. Nothing else changes for Inkling: same ids, pieces, EOG set; `serve.cuh` keeps its `Utf8` rule
   (`otok::StreamDecoder` is the same rule) and may drop `g_tok_mu`. Exception: the libmtmd reference vision encoder
   (`--vision-encoder mtmd`) needs a libllama model (`native_handle()` is nullptr in the native backend), so that
   path must keep linking libllama or load its own vocab-only model; the native vision tower is unaffected.
3. GigaChat4 and Ornith load with the same backend (no PR tree needed). The GigaChat4 server wants `add_bos` in the
   `ready` event: expose the vocabulary flag through the interface (note 3 above) or `otok::Tokenizer::add_bos()`.
4. Owner's decision, not made here: whether Inkling should follow the publisher's case-aware split
   (`LoadOptions::publisher_split`, differs from today's ids on ~0.5 % of all-caps mixed words) and whether Ornith
   should NFC-normalize like its `tokenizer.json` (not implemented).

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
| `run_check.sh`, `run_fuzz.sh`, `run_hf.sh` | vocab + corpus + specials (+ fuzz) for one model / one fuzz run / the HF comparison, logged; run under `gpu-run mem` |
| `case_probe.py` | Inkling: llama.cpp vs HF / tiktoken on words that change letter case |
| `gguf_vocab_variant.py` | tensor-less copy of a GGUF's metadata with keys replaced (another pre-tokenizer over a real vocabulary) |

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

All numbers measured on the Jetson, 2026-11-27, corpus seed 1 (6,821 records, 14,672,244 bytes). "Tokens" = ids
produced with `add_special` and `parse_special` on. Every tokenize comparison covers the four
`add_special` × `parse_special` modes; detokenize covers `remove_special` × `unparse_special`; streaming compares each
`push` and the final `flush` of `StreamDecoder` with serve.cuh's `Utf8` fed llama.cpp's pieces.

### Exactness against the reference

| | Inkling-2-Mini (`inkling2`, ref beb9d49) | GigaChat4 (`gigachat4`, ref PR 0541e50e2f) | Ornith-1.5 (`qwen35`, ref beb9d49) |
|---|---|---|---|
| vocab: every id (pieces ×2, attributes, EOG, single-id detokenize), roles, flags | 200,058 ids, 0 mismatches | 128,256 ids, 0 | 248,320 ids, 0 |
| corpus: tokens | 6,275,021 | 6,457,382 | 6,521,150 |
| corpus: tokenize / detokenize (54,568 cases) / stream (steps) mismatches | 0 / 0 / 0 (12.55 M steps) | 0 / 0 / 0 (12.91 M) | 0 / 0 / 0 (13.04 M) |
| specials: generated inputs (special/added texts) | 32,180 (60) | 8,288 (18) | 16,136 (33) |
| specials: tokenize / detokenize / stream mismatches | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| fuzzer (seed, budget): rounds, mismatches | seed 1001, 1,800 s: 123,132 texts (109 MB, 42.9 M tokens) + 123,132 random id sequences; 0 mismatches (tokenize, 985,056 detokenize cases, 45.4 M stream steps) | seed 2002, 1,800 s: 440,170 texts (406 MB, 169 M tokens) + 440,170 id sequences; 0 (3.52 M detokenize cases, 178 M stream steps) | seed 5005, 1,832 s: 443,068 texts (403 MB, 170 M tokens) + 443,068 id sequences; 0 (3.54 M detokenize cases, 179 M stream steps) |
| chat prompts (`chat_check.py`) | 36 / 36 identical (10 server conversations vs llama.cpp's template + tokenizer, 24 CLI `chat_turn` texts, `text.txt` ×2) | 33 / 33 (25 server-worker conversations vs `lltmpl-giga`, 8 recorded prompts also = llama-server's `prompt_tokens`) | 10 / 10 (llama.cpp-rendered conversations) |
| `core::Tokenizer` side by side with `tok_llama.cpp` (`corecheck`: whole corpus, every id, `find` on all control tokens) | 648,163 comparisons, 0 differences | — (tok_llama links beb9d49, which cannot load gigachat4) | — |

Extra coverage: the `qwen35` splitter also runs over Inkling's vocabulary (a tensor-less copy of the Inkling GGUF
with `tokenizer.ggml.pre = qwen35`, `gguf_vocab_variant.py`): vocab, corpus (6,573,361 tokens), specials: 0
mismatches, fuzzer seed 3003 for 600 s (169,070 texts, 150 MB): 0; and the `gpt-4o` name (same splitter as
`inkling2`, without `ignore_merges`) over Inkling's vocabulary: vocab, corpus, specials, fuzzer seed 4004 600 s
(41,300 texts): 0. `test_pretok`: the closed-form `O200K_COLLAPSED` splitter equals `std::regex` on 220,000 random strings.
`orinfer-ref/text.ids` (16,397 ids) is not the tokenization of `text.txt` as a file: it was made with llama.cpp's
escape processing (`\x64` read as `d`); with that processing applied the native ids are identical, and on the raw
file they equal llama.cpp's (16,404 ids).

### llama.cpp vs the publisher's tokenizer

`hf_compare.py`: the 5,630 corpus records that are valid UTF-8 (1,191 are not and cannot be given to HF/tiktoken),
llama.cpp's ids against Hugging Face `tokenizers` 0.23.3 with the publisher's `tokenizer.json` (and tiktoken 0.14.0
with the original `tiktoken/tokenizer.model` for Inkling), both with and without special-token parsing.

- **Inkling-2-Mini — letter case above ASCII.** llama.cpp beb9d49 runs the o200k expression on its collapsed text,
  where every non-ASCII letter is both upper- and lowercase, so a word boundary between case runs can move. On the
  corpus: 8 records differ (all the same phrase, `ÇA VA` → llama.cpp ` Ç` `A`, publisher ` ` `ÇA`); HF and tiktoken
  agree with each other everywhere. Targeted probe (`case_probe.py`, 20,000 words): 0 differences for
  lower→upper (`приветМир`), upper→lower, capitalized and ASCII+non-ASCII words; 20 of 4,000 (0.5 %) all-uppercase
  words mixing ASCII and non-ASCII capitals (`ÁR` → `Á` `R`). Byte-level BPE hides most moved boundaries.
  `LoadOptions::publisher_split = true` (cased o200k splitter, the GigaChat4 PR's implementation of the same
  expression) gives **0 differences from HF and tiktoken on the whole corpus and the probe**; it is off by default
  because it differs from what the engine and llama.cpp produce today.
- **GigaChat4 — Unicode version.** 2 records differ: code points assigned in Unicode 16 (U+11BC0–U+11BF9 Sunuwar,
  U+13F00–U+13FFF in Egyptian Hieroglyphs Extended-A) are unassigned in llama.cpp's tables (generated from Unicode 15)
  but letters for HF's regex engine, so `'s` after them is a contraction for HF only. No difference elsewhere,
  including all Russian, CJK, emoji, bidi and normalization strings.
  Decoding: `tokenizer_config.json` sets `clean_up_tokenization_spaces: true` (transformers' `decode` would remove
  the space in ` .`, ` ,`, ` 's`, …) while the GGUF and llama.cpp have `clean_spaces = false` — llama.cpp returns the
  exact text (inferred from the configs; transformers is not installed here).
- **Ornith-1.5 — NFC normalizer.** The publisher's `tokenizer.json` NFC-normalizes the input; llama.cpp never
  normalizes for BPE vocabularies (the GGUF has no normalizer key and `normalizer.nfc` is read only for UGM). 340
  records differ (decomposed accents, NFD/NFKD forms, CJK compatibility characters such as `〉` U+2329); with the
  normalizer removed from `tokenizer.json`, 2 remain — the same Unicode-16 code points as GigaChat4. Not
  implemented as an option here (it needs Unicode composition tables matching HF's).
- Detokenization: HF `decode` of llama.cpp's plain-mode ids gives back the input text exactly for every compared
  record, for all three models (decoding has no normalization step).

### Speed and memory

| | Inkling | GigaChat4 | Ornith |
|---|---|---|---|
| load, native (llama.cpp vocab-only) | 0.29 s (0.55 s) | 0.09 s (0.28 s) | 0.43–0.48 s (0.58 s; inferred: much of it rebuilds llama.cpp's hash-map order to break a tie between `<|im_end|>` and `<|endoftext|>` for the EOT role exactly as llama.cpp does) |
| header bytes read | 12.6 MB | 6.3 MB | 11.5 MB |
| RSS added by the load, native (llama.cpp) | +28 MB (+93 MB, on top of 176 MB of libllama/ggml/CUDA libraries) | +12 MB (+47 MB) | +37 MB (+88 MB) |
| throughput, 1 MB inputs, native | 10.5 MB/s, 3.5 M tokens/s | 9.4 MB/s, 3.4 M tokens/s | 9.7 MB/s, 3.5 M tokens/s |
| same inputs, llama.cpp | 0.9–1.5 MB/s (native 7.5–11× faster) | 0.7–1.7 MB/s (5–14×) | 0.9–2.8 MB/s (3.5–12.5×) |
| fixed cost per call, llama.cpp | ~1.1 ms (17-byte input; the std::regex is built per call) | ~0.013 ms | ~0.008 ms |
| 100k-token prompt (≈ 335 KB of prose) | tokenize 33.5 ms, detokenize 1.7 ms | 37.0 ms, 1.5 ms | 37.0 ms, 1.6 ms |
| concurrency: 8 threads, tokenize + detokenize + stream, 292 records each | 0 differences | 0 differences | 0 differences |

A 100k-token prompt costs ~35 ms of CPU before prefill (llama.cpp: ~0.3 s); short chat segments cost microseconds.
Timings were taken under `gpu-run mem` while other jobs ran (fuzzers on other cores); best of 3.
