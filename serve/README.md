# orinfer serve: API server, web chat and service for the orinfer engine

The orinfer engine runs as one resident process that loads Inkling-2-Mini once. A small Python server
(standard library plus jinja2) sits in front of it and exposes:

- the OpenAI API: chat completions (with image input) and completions;
- the Anthropic Messages API (with image input);
- a web chat at `/` (with image attach) and a status page at `/status`.

It runs either weights file. The choice is `"weights"` in `serve/orinfer.json`, either `"ud"` (default) or
`"ad"`. The engine binary is `/data/orinfer-main/build/orinfer` (branch `main`).

Generation runs through **speculative decoding** with the publisher's DSpark drafter by default (`"speculation":
"auto"`): the drafter proposes up to three tokens, the model checks them in one call, and a gate drafts only when
that is expected to pay. Greedy output is token-identical to plain decoding; sampled output has the same
distribution. See "Speculative decoding" below.

Requests run one at a time, in arrival order. The server follows the serving model of the Strata project
(engine behind a line protocol, mock engine, systemd unit, on/off/status scripts). All the code is new.

> **Network exposure.** The shipped config and the built-in default listen on **port 8080, loopback only (`127.0.0.1`)**. To serve the
> LAN, set `"host": "0.0.0.0"`; anyone on the LAN can then use it at `http://192.168.0.84:8080/`.
> **No API key is set by default.** To require one, set
> `"api_key": "some-secret"` in `serve/orinfer.json` and restart. Clients then send
> `Authorization: Bearer some-secret` or `x-api-key: some-secret`. `/health` and the web pages stay open;
> enter the key in the web chat's settings.

## Start, stop, status (on the Jetson)

```bash
orinfer-on        # start the systemd service and wait until the model is loaded (~10-15 s)
orinfer-status    # service state, health, queue, last request's speeds, memory
orinfer-off       # stop; the engine exits and its ~18 GB are freed
```

The scripts live in `/home/user/tools/`; call them by full path if that directory is not on `PATH`.
The unit is `/etc/systemd/system/orinfer.service`. It runs as user `orin` and restarts on failure.
It is installed but **not enabled at boot**. The model needs ~18 GB, and other jobs share this GPU.
The service does not take part in the box's lock protocol, since the user starts it deliberately.
Run `orinfer-off` before benchmarking on this box.
Autostart at boot is one command:

```bash
sudo systemctl enable --now orinfer     # undo: sudo systemctl disable --now orinfer
```

You can also run it in the foreground without systemd:

```bash
/data/venv/bin/python /data/orinfer-main/serve/server.py --config /data/orinfer-main/serve/orinfer.json
#   options: --port N  --host ADDR  --api-key KEY  --weights ud|ad
```

To reinstall the unit and scripts after changing them, run `serve/install.sh`. It leaves the service stopped and
not enabled. Logs go to `journalctl -u orinfer`, `logs/server.log` and `logs/engine.log`.

## Try it from another machine on the LAN

(Needs `"host": "0.0.0.0"` in the config; see the note at the top.)

- Web chat: <http://192.168.0.84:8080/>
- Status page: <http://192.168.0.84:8080/status>

```bash
H=http://192.168.0.84:8080

curl $H/health                     # {"status": "ok", "loaded": true, "engine": "ready"} (503 while loading)
curl $H/v1/models

# chat completion: reasoning comes back in "reasoning_content", the answer in "content"
curl $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "reasoning_effort": "low", "max_tokens": 1000}'

# streaming (SSE), with a final usage chunk
curl -N $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about the Jetson."}],
  "stream": true, "stream_options": {"include_usage": true}, "temperature": 0.8, "seed": 7}'

# text completion (raw prompt, no chat template)
curl $H/v1/completions -H 'Content-Type: application/json' -d '{"prompt": "The three primary colors are", "max_tokens": 32}'

# Anthropic Messages (add "stream": true for SSE events); reasoning comes back as a "thinking" block
curl $H/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d '{
  "model": "inkling-2-mini", "max_tokens": 1000, "system": "Be brief.",
  "messages": [{"role": "user", "content": "Say hello in Spanish."}]}'
curl $H/v1/messages/count_tokens -H 'Content-Type: application/json' -d '{"messages": [{"role": "user", "content": "hi"}]}'

# tools (OpenAI shape; Anthropic "tools" with input_schema works too)
curl $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Weather in Paris? Use the tool."}],
  "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}'

# status / metrics
curl $H/status.json                # engine state, queue, current request, recent requests' speeds, memory
curl $H/metrics                    # the same as Prometheus gauges
curl $H/props; curl $H/slots       # llama.cpp-style info
curl $H/tokenize -d '{"content": "hello"}'; curl $H/detokenize -d '{"tokens": [24912]}'
```

When an API key is set, add `-H 'Authorization: Bearer KEY'` to every call except `/health`.

### OpenAI-compatible clients

Use base URL `http://192.168.0.84:8080/v1` and model `inkling-2-mini`; the server ignores the model name.
The API key can be anything unless the config sets one.

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.0.84:8080/v1", api_key="none")
r = client.chat.completions.create(model="inkling-2-mini", messages=[{"role": "user", "content": "Hi"}],
                                   extra_body={"reasoning_effort": "low"})
print(r.choices[0].message.content, r.choices[0].message.model_extra.get("reasoning_content"))
```

The same works through environment variables: `OPENAI_BASE_URL=http://192.168.0.84:8080/v1 OPENAI_API_KEY=none`.
Anthropic SDKs use `base_url="http://192.168.0.84:8080"`; the SDK appends `/v1/messages` itself.

## What the API does

- **Chat format.** Prompts are rendered with the model's real Jinja chat template
  (`/data/models/inkling2-mini-orig/chat_template.jinja`). `serve/tests/check_template.py` checks the result
  against llama.cpp's own template code: 10 of 10 conversations give identical token ids. The conversations cover
  the system prompt, multi-turn chat, kept reasoning, unicode, multi-part content, developer role, and tools with
  calls and results.
  The GGUF's embedded copy of the template lacks the `add_generation_prompt` block, so the original file is used.
- **Reasoning.** The model always reasons first. OpenAI responses carry it in `message.reasoning_content` and
  `delta.reasoning_content`; Anthropic responses carry it in `thinking` blocks.
  - `reasoning_effort` maps to the template's "Thinking effort level". Accepted values: `none`, `minimal`, `low`,
    `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99]. The template default is 0.9.
  - It is also accepted inside `chat_template_kwargs`, and on `/v1/messages` as an extension field.
  - Anthropic `thinking: {"type": "disabled"}` maps to effort `none` and hides the thinking block. The model
    still writes a short reasoning.
  - `max_tokens` counts reasoning and answer together.
  - History messages may carry `reasoning_content` (Anthropic: `thinking` blocks). The template then renders it.
- **Sampling.** On the GPU (`engine/spec_sample.cuh`), for plain and speculative steps alike. Supported:
  `temperature` (0 = greedy), `top_p`, `top_k` (at most 1024), `min_p`, `seed`, `presence_penalty`, `frequency_penalty`,
  `logit_bias`, and `max_tokens` / `max_completion_tokens`. The per-option table is in "Speculative decoding" below.
  - Defaults come from the config: temperature 1.0 (the model's `generation_config.json`), top_p 0.95, top_k 40,
    max_tokens 4096.
  - Only `n=1` is supported.
- **Stop sequences** (`stop`, `stop_sequences`) apply to the answer text, not the reasoning. Text is held back
  while it could be the start of a stop sequence, so a stream never emits anything past one.
  On `/v1/completions` they apply to the whole output. `usage.completion_tokens` counts the tokens up to and including
  the one that completed the stop sequence; tokens the engine produced after it (before the cancel reached it, or the
  rest of a speculative round) are not counted.
- **Tools.** OpenAI `tools` / `tool_calls`, `role: "tool"` results, Anthropic `tool_use` / `tool_result`.
  - The template declares the tools. The model emits
    `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`, and the server
    parses that into calls. `finish_reason` is then `tool_calls` (Anthropic: `stop_reason: "tool_use"`).
  - A tool block whose JSON does not parse is returned as plain content, not dropped.
  - There is no grammar-constrained decoding. `tool_choice` `"required"` or a named function is accepted, but
    the server cannot force the call; `"none"` removes the tools.
  - Streaming sends each call as one complete delta, not argument fragments.
- **Context overflow.** If the prompt does not fit the context (`--ctx`, 32768 by default), the server returns
  **400** with `code: "context_length_exceeded"`; it never truncates. `max_tokens` is capped at the space left.
- **Images.** OpenAI accepts `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` parts, the URL
  as a plain string, and `input_image` parts. Anthropic accepts `{"type": "image", "source": {"type": "base64",
  "media_type": ..., "data": ...}}` blocks, also inside `tool_result`. Images are allowed in user and tool messages;
  anywhere else the template refuses them (400).
  - Formats: whatever stb_image decodes (PNG, JPEG, BMP, GIF first frame, TGA, PSD, HDR, PNM); no WebP. Alpha is dropped.
  - Cost: one token per 40 × 40 pixels. An image above 4,096 tokens (`image_max_tokens`) is downscaled, keeping its
    aspect ratio, with the same policy as llama-server. OpenAI `"detail": "low"` caps the image at 256 tokens
    (`low_detail_tokens`).
  - Remote `http(s)` image URLs get **400 `remote_image_url_disabled`**, with a message that says to send a `data:`
    URL. `"allow_remote_images": true` makes the server fetch them (15 s timeout, size limit applies).
  - Other errors are 400 with a message:
    - invalid base64 (`invalid_image`);
    - bytes that are not an image (`cannot decode image`);
    - more than `max_image_mb` (20 MB, `image_too_large`);
    - more than `image_max_mpix` megapixels (50; checked from the header, before decoding);
    - a prompt over the context (`context_length_exceeded`; the message counts the image tokens).
  - The request body limit is `max_body_mb` (64 MB, 413 above). Every turn re-sends the images of earlier turns.
  - **Embedding cache.** The engine keeps image embeddings in host memory: LRU, `image_cache_mb` (512 MB), keyed by
    the image's SHA-256 plus the encoding settings (token cap, encoder). An image that is cached is not encoded again.
  - **Prefix reuse across image turns.** Each image position has a key derived from the image hash, so a reused
    prefix that covers an image needs neither embeddings nor an encode: turn 2 of a chat about an image prefills
    only the new text.
  - Usage and timings:
    - `usage.prompt_tokens` includes image tokens; `usage.prompt_tokens_details.image_tokens` gives them separately;
    - `timings` adds `images`, `image_tokens`, `images_encoded`, `images_cached`, `images_in_reused_prefix` and
      `encode_ms`;
    - `prompt_ms` includes the encode time (wall: decode + resize + tower); `prompt_per_second` excludes it.
- **Queue and cancel.** One generation at a time, FIFO, at most `max_queue` waiting (above that: 429).
  - A client that disconnects, streaming or not, cancels its generation within about 0.3 s.
  - A client that leaves while queued is removed from the queue.
  - Streaming responses send SSE comments (or Anthropic `ping` events) while queued.
- **Usage.** `usage` with `prompt_tokens_details.cached_tokens` (prefix reuse), `prompt_tokens_details.image_tokens` and
  `completion_tokens_details.reasoning_tokens`, plus a llama.cpp-style `timings` object: `prompt_n`,
  `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_per_second`, `cache_n`, `cache_source`, `ttft_ms`.
- **Errors** use OpenAI shape (`{"error": {"message", "type", "code", "param"}}`) or Anthropic shape
  (`{"type": "error", "error": {...}}`) by endpoint.
  - Malformed JSON, wrong types, unknown roles and bad parameters get 400.
  - An unknown path gets 404, a missing key 401, an oversized body (> `max_body_mb`, 64 MB) 413.
  - While the model loads, requests get 503.
- **Engine crash.** The server answers 500 for the request in flight and restarts the engine after 5 s.
  `/health` reports `loaded: false` until the engine is ready again.

## Speculative decoding

Every generation goes through the engine's speculative path (`engine/spec.cuh`, merged from branch `spec`):

- **`auto`** (default): before a decode step the publisher's DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, 3 small
  layers on top of the model's own features) proposes up to 3 tokens. A gate estimates from the drafter's
  confidences and a fixed per-file cost table whether verifying them pays, and either runs one verify call over the
  pending token plus 1-3 drafts, or a plain decode step. Verify rows use the decode arithmetic, so their logits are
  bit-identical to plain decode steps: **greedy output is token-identical to `off`**, and sampled output is drawn by
  lossless accept / residual sampling from exactly the distribution plain sampling uses.
- **`off`**: plain decode steps through the same engine object (same GPU sampler).

Set the default with `"speculation"` in `serve/orinfer.json`; a request overrides it with the extension field
`"speculation": "auto" | "off"` (OpenAI and Anthropic endpoints; the web chat has it in its settings).

Two things differ from the server before speculation, for both modes:
- **Sampling moved to the GPU.** Temperature > 0 now uses the GPU sampler in both modes (the old host sampler copied
  200k logits per token). A seeded request gives the same text on every run and every server start, but not the
  same text as the old server, and `auto` and `off` consume random numbers differently, so with temperature > 0 they
  give different (equally distributed) texts. At temperature 0 they are identical.
- **Tokens arrive in bursts of 1-4** when a verify round commits several tokens. The engine still sends one `tok`
  event per token, in order; UTF-8 assembly, the reasoning / content split, tool-call parsing and stop sequences work
  per token as before.

### Request options and speculation

Every sampling and generation option the server accepts, and what it does now:

| Option (endpoint) | With `auto` | Notes |
|---|---|---|
| `temperature` | works | 0 = greedy (identical to `off`); > 0: lossless speculative sampling |
| `top_k` | works | 1-1024; 0 = off; a value >= the vocabulary (200,058) means off. **1025-200,057 is refused (400)**: the GPU sampler keeps at most 1,024 candidates. (Was accepted before.) |
| `top_p` | works | with `top_k` 0 the nucleus is taken from the 1,024 most likely tokens; when that cut a nucleus that would have been larger, the step is counted in `timings.speculation.capped_steps` |
| `min_p` | falls back (temperature > 0) | GPU, applied after top-k and top-p, as before. With temperature > 0 the request runs plain steps (`timings.speculation.fallback` = `min_p`): the end-to-end distribution test flagged one position with 3-draft rounds (p 0.005 at 2,000 seeds) while every other setting passes, and that is not explained yet. Greedy requests speculate |
| `seed` | works | reproducible per mode (see above) |
| `presence_penalty`, `frequency_penalty` | works | on the GPU; each verify row counts the drafts in front of it |
| `logit_bias` | works | **new**: before this change the field was silently ignored. Token id -> bias in [-100, 100], at most 1,024 entries |
| `max_tokens`, `max_completion_tokens` | works | exact, also when the limit falls inside a verify round |
| `stop` (OpenAI), `stop_sequences` (Anthropic) | works | matched in the server; the response ends at the stop and `usage` counts the tokens up to the one that completed it (tokens the engine produced after it, e.g. the rest of a round, are dropped and not counted) |
| end of turn | works | the end-of-generation token is not fed back, as before, also when it falls inside a round |
| `stream`, `stream_options` | works | bursts, see above |
| `tools`, `tool_choice` | works | parsed from the generated text, as before (no constrained decoding) |
| `reasoning_effort`, `thinking`, `chat_template_kwargs` | works | template only |
| `n` | – | only 1 (unchanged) |
| `logprobs`, `top_logprobs` | unsupported | 400 (unchanged for `logprobs`; `top_logprobs` is now refused instead of ignored) |
| `response_format` other than text, `echo`, `suffix` | unsupported | 400 (unchanged) |
| `speculation` (extension) | – | `"auto"` / `"off"` |
| `cache_prompt` (extension, llama.cpp's name) | works | **new**: `false` = cold prefill, no prefix reuse |
| `ignore_eos` (extension) | works | **new**: was ignored by the server, now passed to the engine |
| other servers' sampler fields (`repeat_penalty`, `repetition_penalty`, `typical_p`, `tfs_z`, `mirostat`, `dry_multiplier`, `xtc_probability`, `n_probs`, `top_n_sigma`, `dynatemp_range`, `grammar`, `json_schema`, `guided_*`, `min_tokens`, `best_of`, `use_beam_search`, `length_penalty`) | unsupported | **400 when set to anything but their neutral value** (they were silently ignored) |
| `logits_out` (engine protocol, debug) | falls back | the request runs plain steps; `timings.speculation.fallback` says `logits_out` |

Only `min_p` with temperature > 0 and the debug dump fall back to plain decoding, and the response says so. Fields that do not affect sampling (`user`,
`metadata`, `parallel_tool_calls`, `service_tier`, ...) are ignored as before.

### How it fits with the rest of the server

- **Prefix reuse and checkpoints.** The drafter keeps a context cache with one row per position, positional like the
  model's full-attention KV: a row is valid while the tokens before it are unchanged. The engine keeps the invariant
  "drafter rows [0, n) belong to the live token sequence" ("`drafter_ctx`" in `/status`): a cold start, a checkpoint
  restore or a reset rewinds it; every prefill chunk is injected into the drafter as it is written; the end of every
  request injects the generated tail. So any valid prompt or decode checkpoint finds its drafter rows in place, and
  nothing is rebuilt or copied on restore. Prompt checkpoints also keep the drafter's 9 KB Markov state for a restore
  that is followed by no prefill (a regenerated turn). Cost: one injection per prefill chunk (measured below) and
  9 KB per prompt checkpoint. Checked: a regenerated turn and a turn restored from a prompt checkpoint make exactly the
  same gate decisions as a cold run of the same prompt.
- **Decode checkpoints** are taken after a round commits. Rounds are capped so that none crosses a multiple of
  `--snap-every`, so the checkpoints land on the same positions as with plain decoding (like-for-like reuse).
- **Rejected verify rows** write K/V beyond the committed position; their sliding-window ring rows are marked as holding
  no position, so checkpoint validity checks never trust them.
- **Images.** Image rows go through the same chunk path; their features feed the drafter like text. Image prompts
  and conversations after an image speculate normally (auto = off, token for token).
- **Cancel** is checked before every token is emitted, so a cancel inside a round stops at the next token; the state
  stays consistent (every emitted token is fed, the next turn reuses it).
- **Long contexts.** The drafter's context cache holds the whole server context (32,768 positions); the feature ring
  (2,048 positions) never limits it because features are injected as they are produced. The drafter's middle layer attends to the whole context, so a draft gets dearer with depth:
  4.4 ms at depth 0, 6.8 ms at 8k and 12.6 ms at 32k, against 26.4 / 29.2 / 33.9 ms for a plain step (UD). Two
  changes keep speculation from slowing deep requests down:
  1. the gate's cost table now has columns for 16k and 32k (`scal --depths`; it used to stop at 8k and hold those
     costs constant beyond);
  2. beyond 8k the gate's pause threshold rises linearly from 0.85 to 1.0 (break-even with plain) at 32k.
  With the flat threshold, a 30k-token prompt with prose at T=1 ran at 0.986 x plain (worst seed 0.963), and at
  T=1.6 at 0.982. With the deep threshold, the same cases run at 1.009 and 1.007 (worst seed 0.995). Depth table
  under "Speed".
- **Memory.** The speculative engine adds 1.38 GiB of device memory (measured around its construction, ctx 32,768):
  - drafter weights ~0.49 GB;
  - a 4-bit copy of the model's output head for drafting, 0.26 GB;
  - the drafter's context cache, 0.40 GB (3 layers x K/V x 32,768 positions x 1,024 halves);
  - the feature ring, 75 MB;
  - verify / sampler scratch and the graphs, the rest.
  The image-embedding cache (`image_cache_mb`, 512 MiB, host) and the checkpoints (4 prompt checkpoints of 166 MiB,
  9 decode checkpoints; allocated at startup, so included in the totals below) are unchanged. Measured for the whole engine process (`serve/tests/mem_check.py`, UD,
  ctx 32,768). Resident memory at ready is 20.0 GiB against 18.6 GiB before (+1.38 GiB). After a 4,032-token image
  it is 20.7 against 19.4 GiB. The box's MemAvailable drops by 14.8 GiB against 13.0 GiB. On Tegra the GPU and the
  CPU share the 61 GiB, so this is the whole cost.
- **Startup.** The engine times the machine against the gate's fixed cost table (`calibrate()`, ~1.5 s). The
  result is reported (`/status` → `speculation.calibration_deviation`; above 5 % `calibration_warning: true` and a log
  line), and nothing else changes: the gate always uses the fixed table, so a GPU that is busy at startup (another
  process) can make the gate's choices less than optimal for that run of the server but never changes any output,
  and seeded requests stay reproducible across restarts. A weights file without a table uses the default table
  unscaled for the same reason. `--spec-calibrate 0` skips the check.

### What is reported

- Per request, `timings.speculation`: `mode`, `fallback`, `rounds` (verify calls), `round_tokens`, `tokens_per_round`,
  `plain_steps`, `drafted`, `accepted`, `accept_rate`, `wasted_drafts` (drafted, then the gate chose a plain step),
  `drafts_per_round` (rounds by number of drafts verified), `capped_steps`, `draft_ms`, `verify_ms`, `plain_ms`. The
  engine's `done` event carries the same object as `spec`.
- The server log line of every request ends with `spec=auto rounds=.. tok/round=.. acc=..% plain=..`.
- `/status.json` → `speculation`: the default, the drafter, the cost table in use, the startup deviation, the drafter
  context position, and totals since the engine started (`rounds`, `plain_steps`, `accept_rate`, `tokens_per_round`,
  `decode_tps_auto`); each entry of `recent` has a short `speculation` summary. `/metrics` has
  `orinfer_spec_accept_rate`, `orinfer_spec_tokens_per_round` and the last request's values. The status page shows a
  speculation card and a column per request.

### Speed

Measured with an exclusive GPU (MAXN + jetson_clocks) through the HTTP server (`serve/tests/bench_spec_server.py`,
streaming requests on localhost). Decode speed is the server's `predicted_per_second` (fed tokens / decode time).
"off" is plain decoding through the same engine object, i.e. what the server did before, now with the GPU sampler.

**Eval prompts** (the spec branch's code / essay / facts prompts, 256 tokens, cold prompts, sent as the exact token
sequence `orinfer M seval` uses). tok/s off -> auto; T = 1 is temperature 1 with top-k 0 / top-p 1, "defaults" is
the server's temperature 1 / top-k 40 / top-p 0.95, both the mean of seeds 1-3 [min .. max]:

| file | sampling | code | essay | facts |
|---|---|---|---|---|
| UD | greedy | 37.4 -> **50.0** (+34 %) | 37.4 -> **42.5** (+14 %) | 37.4 -> **44.5** (+19 %) |
| UD | T = 1 | 37.0 -> 46.1 [43.5 .. 48.0] | 37.0 -> 39.1 [37.0 .. 40.9] | 37.0 -> 43.0 [41.0 .. 46.2] |
| UD | defaults | 37.1 -> 48.3 [46.3 .. 50.7] | 37.2 -> 39.9 [39.4 .. 40.5] | 37.2 -> 43.3 [42.6 .. 44.3] |
| AD | greedy | 36.2 -> **49.8** (+38 %) | 36.2 -> **40.7** (+12 %) | 36.2 -> **42.7** (+18 %) |
| AD | T = 1 | 35.9 -> 48.6 [47.2 .. 51.3] | 35.8 -> 39.4 [38.3 .. 40.9] | 35.9 -> 41.0 [39.7 .. 41.8] |
| AD | defaults | 36.0 -> 44.9 [43.8 .. 46.5] | 36.0 -> 39.0 [38.7 .. 39.4] | 36.0 -> 41.7 [40.3 .. 43.9] |

These equal the spec branch's CLI numbers within 1-2 % (UD greedy 50.68 / 43.00 / 44.86, AD 49.83 / 40.98 / 42.76).
At T > 0 the texts differ from that table's (different random consumption), so only the ranges compare. The lowest
single run is UD essay T = 1 seed 1, 36.95 against 37.02 for off (-0.2 %); every other run is faster than off. Through the chat template, the same
three questions with `reasoning_effort` 0.0 render as "Thinking effort level: 0", a different prompt and different
text: UD greedy 37.4 -> 42.4 / 40.1 / 41.2.

**Depth** (UD; prompt = a long document, then either "summarize it" (drafts copy from the context) or "ignore it,
write a poem" (unrelated prose); 256 tokens; auto restores the off run's prompt checkpoint, so both decode from the
same state). auto / off:

| depth | summary greedy | summary T = 1 | poem greedy | poem T = 1 | poem T = 1.6 |
|---|---|---|---|---|---|
| 2k | 1.16 | – | – | – | – |
| 4k | 1.10 | – | – | – | – |
| 8k | 1.23 | 1.12 | 1.05 | 1.09 | 1.02 |
| 16k | 1.09 | 1.13 | 1.02 | 1.03 | – |
| 30k | 1.05 | 1.00 (0.9994) | 1.02 | 1.01 | 1.01 |

T = 1 and T = 1.6 cells are means over 3 seeds. The worst single run at 30k is 0.995 x off. Plain decode itself
runs 35.6 / 35.1 / 34.2 / 32.4 / 29.9 tok/s at these depths. AD, greedy: summary 1.21 / 1.05 / 1.06 and poem
1.08 / 1.06 / 1.04 at 2k / 4k / 8k.

**Time to first token** (short chat requests, ~26-token prompts, cold, client side, median of 6): UD off 271 ms, auto
268 ms (server side 240 / 238); main before this leg: 275 ms (engine 233-247). The first decoded token is always a
plain step: a chat reply starts with a control marker, and a verify round would deliver the first visible token about
20 ms later (measured 291 vs 271 ms before this rule). AD: off 260 ms, auto 259 ms (main: 265 ms).

**Prefill** through the server (cold, UD): 864 tok/s for a 1,970-token prompt, 845 for 8,123, 817 for 16,325.
**This costs about 2.5 %** against the server before this leg (889 / 864 tok/s for the same prompts, measured
alternately in one session). The cost comes from the drafter: every prefill chunk is also injected into the drafter's
context cache, and the chunk graphs copy the feature taps. That is about 30 µs per prompt token, or 60 ms for a
2,000-token prompt. The injection runs in both modes, because the next request may speculate. The engine's own prefill and decode benchmarks are unchanged (`tools/bench_all.sh`, see `STATUS.md`): the chunk graphs only get the feature taps when the speculative engine is constructed, and the decode
graph is unchanged.

## Prefix reuse (what is and is not reused)

The engine keeps the token sequence its state belongs to. The model's per-sequence state has three parts:

- full-attention KV (8 slots, position p at row p);
- sliding-window KV (40 slots, a 3072-row ring, window 1024);
- short-conv history (4 positions per slot).

A new prompt starts from the best of three sources:

1. **The live state.** Used when the prompt extends exactly the tokens already processed (prompt plus everything
   generated). Only the new tokens are prefilled.
2. **Prompt checkpoints.** Taken at the end of every prefill (4 kept, LRU, ~166 MiB each). Each holds the
   conv history (5 MiB), the sliding-window KV of the last 1024 positions (161 MiB) and the logits.
   - A chat's next turn usually starts with the previous turn's prompt: the client drops the reasoning, or the
     template reformats the answer. The engine restores the checkpoint and prefills only the new tail (previous
     answer, new user message).
   - The checkpoint stays valid while the full-attention rows before it are unchanged.
   - The sliding-window snapshot makes it work even after a long reasoning has wrapped the ring.
   - Regenerating or editing the last message also reuses the previous turn's checkpoint.
3. **Decode checkpoints.** The conv history only, every 256 generated positions. They are usable while their
   window is still in the ring, i.e. within 2048 positions.

Not reused: anything after the first token that differs. If you change the system prompt or the reasoning effort,
the turn starts cold. The first token of the history after the restore point is re-prefilled even when it
matches, unless it lies exactly on a checkpoint.

Correctness, measured with `serve/tests/engine_reuse_check.py --long`: each path ran the same prompt reused and
cold; the table compares first-token logits and 16 greedy tokens.

| Path | Reused | KLD (cold ‖ reused) | Top-1 | Greedy 16 |
|---|---|---|---|---|
| baseline cold vs cold | – | 0 | same | 16/16 |
| prompt checkpoint, window in ring | 38/70 | 0 (bit-identical) | same | 16/16 |
| prompt checkpoint, window from snapshot | 38/70 | 0 (bit-identical) | same | 16/16 |
| live extension (64 decoded tokens) | 134/146 | 1.6e-11 | same | 16/16 |
| decode checkpoint (474 decoded tokens) | 512/646 | 3.4e-3 | same | 16/16 |

The checkpoint paths are bit-identical to a cold run, because prefill is chunk-invariant.

When reused positions were produced by the decode path, their KV carries the decode path's q8_1 activation
noise; a cold prefill uses f16. That is the same numerics the CLI `chat` mode already had. Its size matches
the engine's decode-vs-reference noise (decode path vs llama.cpp: KLD 1.7e-3).

Time to first token on a growing chat, measured with `serve/tests/bench_ttft.py` under the exclusive lock.
Each user turn adds ~700 words of document text. Answers go back without reasoning, and the reasoning effort
is low. TTFT is measured in the client, from request to first token.

| Turn | Prompt tokens | Reused | Prefilled | TTFT reused | TTFT cold | Speed-up |
|---|---|---|---|---|---|---|
| 1 | 2595 | 0 | 2595 | 3022 ms | 3008 ms | 1.0x |
| 2 | 3716 | 2595 (prompt checkpoint) | 1121 | 1384 ms | 4095 ms | 3.0x |
| 3 | 4961 | 3716 (prompt checkpoint) | 1245 | 1509 ms | 5577 ms | 3.7x |
| 4 | 6188 | 4961 (prompt checkpoint) | 1227 | 1513 ms | 7046 ms | 4.7x |
| 5 | 7506 | 6188 (prompt checkpoint) | 1318 | 1616 ms | 8400 ms | 5.2x |
| 6 | 8754 | 7507 (live) | 1247 | 1560 ms | 9949 ms | 6.4x |

Reused TTFT tracks the new tokens of the turn: the previous answer plus the new message, ~1.2 s per 1000
tokens. Cold TTFT tracks the whole conversation. For short turns, the floor is the engine's ~0.2 s fixed cost
per prefill chunk (about 1,000 eagerly launched kernels): a 20-token turn still takes ~0.23 s. When the client
sends the reasoning back, the live state usually matches; in the end-to-end test only 8-9 tokens per turn were
prefilled.

## Config (`serve/orinfer.json`)

| Field | Meaning |
|---|---|
| `engine` | engine binary (`/data/orinfer-main/build/orinfer`) |
| `weights` | `"ud"` (default: `Inkling-2-Mini-UD-IQ4_XS.gguf`, the publisher's NVFP4 experts, faster decode) or `"ad"` (`Inkling-2-Mini-AD-Q4_K.gguf`); a key of `models` |
| `models` | weights name -> GGUF path |
| `model` | GGUF path, used only when `weights` is null |
| `engine_args` | extra engine arguments: `--ctx N` context (default 32768), `--ckpts N` prompt checkpoints (4), `--snap-every N` decode checkpoint interval (256, 0 = off), `--spec-calibrate 0` (skip the startup timing check) |
| `speculation` | `"auto"` (default: speculative decoding, the gate decides per round) or `"off"` (plain decode steps); the default for requests without a `speculation` field. `server.py --speculation off` overrides it |
| `drafter` | the DSpark drafter GGUF (`/data/models/dspark-Inkling-2-Mini-Q8_0.gguf`); required, also for `"off"` (the GPU sampler lives in the same engine object) |
| `mmproj` | vision projector; null = `mmproj-Inkling-2-Mini-Q8_0.gguf` next to the model, `"none"` = images off |
| `vision_encoder` | `native` (CUDA tower in the engine, default) or `mtmd` (llama.cpp's libmtmd, bit-identical to llama-server, slower) |
| `image_max_tokens` | per-image token cap (0 = the model's 4096); larger images are downscaled |
| `image_cache_mb` | engine image-embedding cache (512) |
| `image_max_mpix` | refuse images above this many megapixels (50) |
| `max_image_mb` | per image after base64 decoding (20) |
| `allow_remote_images` | fetch `http(s)` image URLs (false: 400) |
| `low_detail_tokens` | token cap for OpenAI `"detail": "low"` (256) |
| `max_body_mb` | request body limit (64) |
| `engine_cmd` | full argv override (the tests use it to run `mock_engine.py`) |
| `chat_template` | Jinja template file |
| `model_name` | id reported by `/v1/models` and in responses |
| `host`, `port` | listen address; shipped config `127.0.0.1:8080` (built-in default when the config omits it: `127.0.0.1:8080`; set `"host": "0.0.0.0"` to serve the LAN) |
| `api_key` | `null` = no auth; otherwise required as Bearer token or `x-api-key` |
| `log`, `engine_log` | server log and engine stderr |
| `max_queue` | waiting requests before 429 |
| `ready_timeout_s` | engine load timeout before a restart |
| `restart_on_crash` | restart the engine if it exits |
| `defaults` | `max_tokens`, `temperature`, `top_p`, `top_k`, `reasoning_effort` used when a request omits them |

## Files

| Path | What |
|---|---|
| `engine/serve.cuh`, `engine/serve_json.h` | engine `serve` mode (included by `engine/orinfer.cu`), JSON helper |
| `serve/server.py` | HTTP server, endpoints, queue, metrics |
| `serve/engine.py` | engine process client |
| `serve/chat.py` | template rendering, request normalization, output parser (reasoning / content / tool calls / stop sequences) |
| `serve/mock_engine.py` | scripted engine with the same protocol (no GPU) |
| `serve/web/` | web chat (`index.html`: image attach by picker / paste / drag-and-drop, thumbnails, images kept in IndexedDB), status page, icon: no external resources |
| `serve/orinfer.json`, `serve/orinfer.service`, `serve/bin/`, `serve/install.sh` | config, unit, scripts, installer |
| `serve/tests/test_server.py` | 36 API tests against the mock engine (6 for images, 4 for speculation: the field, option checks, exact usage with stop sequences while tokens arrive in bursts, streaming in bursts) |
| `serve/tests/spec_engine_check.py` | speculation in the engine, protocol level: auto vs off on every reuse path, mid-round endings, cancel, images, penalties / bias, seeded runs; the state left behind compared bit for bit |
| `serve/tests/spec_server_check.py` | speculation through the HTTP server: auto vs off identity for the request kinds above, regenerate / checkpoint drafter state, seeded runs, cancel, streaming |
| `serve/tests/bench_spec_server.py` | server-path speed with speculation off / auto: eval prompts, TTFT, depth (with an exclusive GPU) |
| `serve/tests/cancel_latency.py` | engine-level cancel latency (cancel op to done event) |
| `serve/tests/engine_vision_check.py` | images on the real engine: layout and greedy parity with the vision CLI, image prefix reuse vs cold, cached vs fresh embeddings, image across a chunk boundary |
| `serve/tests/e2e_real.py` | end-to-end checks against the real engine |
| `serve/tests/e2e_lan.py`, `serve/tests/webui_test.py` | live LAN checks incl. images and error paths; the web chat driven in headless Firefox (geckodriver) |
| `serve/tests/bench_server.py` | server-path decode speed and TTFT (text, images), with an exclusive GPU |
| `serve/tests/engine_reuse_check.py` | prefix-reuse correctness vs cold runs |
| `serve/tests/bench_ttft.py` | time to first token, reused vs cold |
| `serve/tests/check_template.py`, `serve/tools/lltmpl.cpp` | template check against llama.cpp |

Tests:

```bash
python3 serve/tests/test_server.py                                         # mock engine, anywhere (~20 s)
/data/venv/bin/python serve/tests/check_template.py                     # needs build/lltmpl, see the header
/data/venv/bin/python serve/tests/e2e_real.py
/data/venv/bin/python serve/tests/engine_reuse_check.py --long [--file ud|ad]
/data/venv/bin/python serve/tests/engine_vision_check.py [--file ud|ad]   # after tools/vision/verify_all.sh
/data/venv/bin/python serve/tests/bench_ttft.py
```

## Engine protocol (`orinfer <model> serve`)

Start it as `orinfer MODEL.gguf serve [--ctx 32768] [--ckpts 4] [--snap-every 256] [--mmproj F|none] [--vision-encoder native|mtmd]
[--image-max-tokens N] [--image-cache-mb N] [--image-max-mpix N] [--drafter F] [--spec auto|off] [--spec-calibrate 0|1]`.
It reads one JSON object per line on stdin and writes one per line on stdout. All logging goes to stderr: fd 1
is re-pointed at stderr at startup, so stray prints cannot corrupt the protocol.

Requests:

| op | fields | answer |
|---|---|---|
| `generate` | `id`, `input`: ordered segments `[{"ids":[..]}, {"text":".."}, {"image":{"data":BASE64,"sha256":HEX,"max_tokens":N}}]`, `max_tokens`, `temperature` (0 = greedy), `top_k` (0 or >= vocab = off, at most 1024), `top_p`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias` (`[[id, bias], ...]`), `speculation` (`auto` / `off`, default `--spec`), `stop_ids`, `ignore_eos`, `cache` (default true; false = cold prefill), `checkpoint` (default true), `logits_out` + `logits_n` (debug: dump f32 logits of the first n sampled positions; runs plain steps) | `prefill`, then `tok`*, then `done` (or `error`) |
| `cancel` | `id` (empty = the current one) | the generation ends with `done` reason `cancel`. Checked between tokens and between 2048-token prefill chunks; a queued id is dropped |
| `tokenize` | `rid`, `input` or `text` | `{"ev":"tokens","rid","ids","image_tokens"}`, answered at once even during a generation; image positions come back as negative keys (layout from the image header, no encode) |
| `detokenize` | `rid`, `ids` | `{"ev":"text","rid","text"}` |
| `status` | `rid` | `{"ev":"status","busy","current","gen_tokens","pos","ctx","queued","served","gpu_free_mib","gpu_total_mib","vision","image_cache","speculation"}` |
| `reset` | `images` (optional, true = also clear the image-embedding cache) | drops the live state and all checkpoints |
| `quit` | – | `bye`, exit (EOF on stdin does the same) |

Events:

- `ready`: once loaded. Fields: `ctx`, `vocab`, `load_s`, `eog`, `pid`, `prefill_chunk`, `vision`, `image_max_tokens`,
  `image_cache_mib`, `image_max_mpix`, `speculation` (as in `status`), `spec_mib` (device memory of the speculative
  engine), `load_mib` (free-memory drop while loading; system-wide on Tegra, so only indicative).
- `prefill`: fields `id`, `prompt_tokens`, `reused`, `source` (`cold` | `live` | `prompt_ckpt` | `decode_ckpt`),
  `swa_restored`, `prefill_s` (includes image encoding), `vision` (`images`, `image_tokens`, `images_encoded`,
  `images_cached`, `images_in_reused_prefix`, `encode_s`).
- `tok`: one per sampled token, in order; with speculation several arrive back to back. Fields `id`, `t` (token id),
  `s` (text completed by this token, always whole UTF-8 characters), `sp` (control token), `final` (the EOG token, not
  fed back).
- `done`: fields `id`, `reason` (`stop` = EOG or a `stop_ids` token, `length`, `context`, `cancel`),
  `prompt_tokens`, `reused`, `source`, `prefilled`, `gen_tokens`, `prefill_s`, `decode_s`, `prefill_tps`,
  `decode_tps` (fed tokens / decode time), `pos`, `seed`, `vision`, `spec` (the speculation report, see "What is
  reported"). `prefill_tps` excludes image encoding.
- `error`: fields `id` or `rid`, `code` (`bad_request`, `context_overflow`, `bad_json`), `msg`.

Text segments are tokenized like llama-server tokenizes a rendered chat prompt: special tokens are parsed
(`add_special` is on; this vocab adds no BOS). Stop strings are handled in the server, so a stop can span tokens.

**Image segments.** An image becomes `rows` consecutive positions; their input embeddings come from the vision
tower and are used raw, without the token-embedding norm. The server renders the chat template with each image
part as `<|content_image|><|unused_200054|><|end_message|>`, then splits the prompt at the placeholder.
`chat.prompt_segments` does this, and it matches llama-server's `--mmproj` layout. For prefix reuse, row `r` of an
image is recorded as the key `-1 - (iid * 8192 + r)`, where `iid` is assigned once per (SHA-256, token cap,
encoder). Two prompts that agree up to and through an image therefore share that prefix. The engine computes the
layout from the image header only. It encodes only when some rows of the image lie after the reuse point and the
embeddings are not in the cache. The encode happens before the engine state is touched, so a bad image leaves
the state intact.
