# orinfer serve: API server, web chat and service for the orinfer engine

The orinfer engine runs as one resident process that loads Inkling-2-Mini once. A small Python server
(standard library plus jinja2) sits in front of it and exposes:

- the OpenAI API: chat completions (with image input) and completions;
- the Anthropic Messages API (with image input);
- a web chat at `/` (with image attach) and a status page at `/status`.

It runs either weights file. The choice is `"weights"` in `serve/orinfer.json`, either `"ud"` (default) or
`"ad"`. The engine binary is `/data/orinfer-main/build/orinfer` (branch `main`).

Requests run one at a time, in arrival order. The server follows the serving model of the Strata project
(engine behind a line protocol, mock engine, systemd unit, on/off/status scripts). All the code is new.

> **Network exposure.** The server listens on **port 8080 on all interfaces (`0.0.0.0`)**. Anyone on the LAN
> can use it at `http://192.168.0.84:8080/`. **No API key is set by default.** To require one, set
> `"api_key": "some-secret"` in `serve/orinfer.json` and restart. Clients then send
> `Authorization: Bearer some-secret` or `x-api-key: some-secret`. `/health` and the web pages stay open;
> enter the key in the web chat's settings. To keep the server local, set `"host": "127.0.0.1"`.

## Start, stop, status (on the Jetson)

```bash
orinfer-on        # start the systemd service and wait until the model is loaded (~10-15 s)
orinfer-status    # service state, health, queue, last request's speeds, memory
orinfer-off       # stop; the engine exits and its ~18 GB are freed
```

The scripts live in `/home/user/tools/`; call them by full path if that directory is not on `PATH`.
The unit is `/etc/systemd/system/orinfer.service`. It runs as user `orin` and restarts on failure.
It is installed but **not enabled at boot**. The model needs ~18 GB, and other jobs share this GPU.
The service does not take part in the box's `gpu-run` lock protocol, since the user starts it deliberately.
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
- **Sampling.** Supported: `temperature` (0 = greedy), `top_p`, `top_k`, `min_p`, `seed`, `presence_penalty`,
  `frequency_penalty`, and `max_tokens` / `max_completion_tokens`.
  - Defaults come from the config: temperature 1.0 (the model's `generation_config.json`), top_p 0.95, top_k 40,
    max_tokens 4096.
  - Only `n=1` is supported.
- **Stop sequences** (`stop`, `stop_sequences`) apply to the answer text, not the reasoning. Text is held back
  while it could be the start of a stop sequence, so a stream never emits anything past one.
  On `/v1/completions` they apply to the whole output.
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
| `engine_args` | extra engine arguments: `--ctx N` context (default 32768), `--ckpts N` prompt checkpoints (4), `--snap-every N` decode checkpoint interval (256, 0 = off) |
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
| `host`, `port` | listen address; default `0.0.0.0:8080` |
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
| `serve/tests/test_server.py` | 32 API tests against the mock engine (6 for images) |
| `serve/tests/engine_vision_check.py` | images on the real engine: layout and greedy parity with the vision CLI, image prefix reuse vs cold, cached vs fresh embeddings, image across a chunk boundary |
| `serve/tests/e2e_real.py` | end-to-end checks against the real engine |
| `serve/tests/e2e_lan.py`, `serve/tests/webui_test.py` | live LAN checks incl. images and error paths; the web chat driven in headless Firefox (geckodriver) |
| `serve/tests/bench_server.py` | server-path decode speed and TTFT (text, images), under `gpu-run bench` |
| `serve/tests/engine_reuse_check.py` | prefix-reuse correctness vs cold runs |
| `serve/tests/bench_ttft.py` | time to first token, reused vs cold |
| `serve/tests/check_template.py`, `serve/tools/lltmpl.cpp` | template check against llama.cpp |

Tests:

```bash
python3 serve/tests/test_server.py                                         # mock engine, anywhere (~20 s)
/data/venv/bin/python serve/tests/check_template.py                     # needs build/lltmpl, see the header
/data/locks/gpu-run model /data/venv/bin/python serve/tests/e2e_real.py
/data/locks/gpu-run model /data/venv/bin/python serve/tests/engine_reuse_check.py --long [--file ud|ad]
/data/locks/gpu-run model /data/venv/bin/python serve/tests/engine_vision_check.py [--file ud|ad]   # after tools/vision/verify_all.sh
/data/locks/gpu-run bench /data/venv/bin/python serve/tests/bench_ttft.py
```

## Engine protocol (`orinfer <model> serve`)

Start it as `orinfer MODEL.gguf serve [--ctx 32768] [--ckpts 4] [--snap-every 256] [--mmproj F|none] [--vision-encoder native|mtmd]
[--image-max-tokens N] [--image-cache-mb N] [--image-max-mpix N]`.
It reads one JSON object per line on stdin and writes one per line on stdout. All logging goes to stderr: fd 1
is re-pointed at stderr at startup, so stray prints cannot corrupt the protocol.

Requests:

| op | fields | answer |
|---|---|---|
| `generate` | `id`, `input`: ordered segments `[{"ids":[..]}, {"text":".."}, {"image":{"data":BASE64,"sha256":HEX,"max_tokens":N}}]`, `max_tokens`, `temperature` (0 = greedy on the GPU), `top_k`, `top_p`, `min_p`, `seed`, `presence_penalty`, `frequency_penalty`, `stop_ids`, `ignore_eos`, `cache` (default true; false = cold prefill), `checkpoint` (default true), `logits_out` + `logits_n` (debug: dump f32 logits of the first n sampled positions) | `prefill`, then `tok`*, then `done` (or `error`) |
| `cancel` | `id` (empty = the current one) | the generation ends with `done` reason `cancel`. Checked between tokens and between 2048-token prefill chunks; a queued id is dropped |
| `tokenize` | `rid`, `input` or `text` | `{"ev":"tokens","rid","ids","image_tokens"}`, answered at once even during a generation; image positions come back as negative keys (layout from the image header, no encode) |
| `detokenize` | `rid`, `ids` | `{"ev":"text","rid","text"}` |
| `status` | `rid` | `{"ev":"status","busy","current","gen_tokens","pos","ctx","queued","served","gpu_free_mib","gpu_total_mib","vision","image_cache"}` |
| `reset` | `images` (optional, true = also clear the image-embedding cache) | drops the live state and all checkpoints |
| `quit` | – | `bye`, exit (EOF on stdin does the same) |

Events:

- `ready`: once loaded. Fields: `ctx`, `vocab`, `load_s`, `eog`, `pid`, `prefill_chunk`, `vision`, `image_max_tokens`,
  `image_cache_mib`, `image_max_mpix`.
- `prefill`: fields `id`, `prompt_tokens`, `reused`, `source` (`cold` | `live` | `prompt_ckpt` | `decode_ckpt`),
  `swa_restored`, `prefill_s` (includes image encoding), `vision` (`images`, `image_tokens`, `images_encoded`,
  `images_cached`, `images_in_reused_prefix`, `encode_s`).
- `tok`: one per sampled token. Fields `id`, `t` (token id), `s` (text completed by this token, always whole
  UTF-8 characters), `sp` (control token), `final` (the EOG token, not fed back).
- `done`: fields `id`, `reason` (`stop` = EOG or a `stop_ids` token, `length`, `context`, `cancel`),
  `prompt_tokens`, `reused`, `source`, `prefilled`, `gen_tokens`, `prefill_s`, `decode_s`, `prefill_tps`,
  `decode_tps`, `pos`, `seed`, `vision`. `prefill_tps` excludes image encoding.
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
