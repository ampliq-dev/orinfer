# Inkling-2-Mini vs llama.cpp at context depth

Measured on the AGX Orin 64 GB, JetPack 7.2, `jetson_clocks`, exclusive GPU. Model:
`Inkling-2-Mini-UD-IQ4_XS.gguf` (14.6 GiB, the publisher's NVFP4 experts), 256 generated tokens, temperature 0.

Depth is the number of tokens already in the context before the measured work starts.

## How the numbers were taken

Ours (`build/orinfer`):

```bash
# plain decode: tg128 after filling the context with `depth` tokens (bench, greedy, graph path)
build/orinfer MODEL bench --tg 128 --depth D --reps 1
# prefill: a 256-token chunk processed while the context already holds D tokens
build/orinfer MODEL bench --pp 256 --chunk 256 --depth D --reps 1
# plain and speculative decode on the same real prompts (256 tokens, temperature 0)
python3 serve/server.py --config serve/orinfer.json        # --spec auto
python3 serve/server.py --config serve/orinfer.json        # --spec off
curl -X POST :8080/v1/chat/completions --data-binary @prompt_D.json
```

llama.cpp (build `beb9d49`):

```bash
llama-bench -m MODEL -ngl 99 -fa on -p 256 -n 128 -d D -r 1
llama-cli   -m MODEL -ngl 99 -fa on -f prompt_D.txt -n 256 --temp 0                 # plain
llama-cli   -m MODEL -ngl 99 -fa on -f prompt_D.txt -n 256 --temp 0 --spec-type draft-dspark
```

## Decode, tok/s

Ours plain/spec were taken on the same three text prompts through the HTTP server (spec on and off), so they are
directly comparable. llama.cpp plain is `llama-bench` tg128 at depth; llama.cpp speculative is `llama-cli` with the
publisher's DSpark drafter.

| Depth | ours plain | ours +spec | accept (tok/round) | llama plain | llama +spec | ours / llama |
|---:|---:|---:|---:|---:|---:|---:|
| 1 024 | 35.9 | **43.0** | 0.781 (2.26) | 17.7 | 17.5 | 2.03× |
| 8 192 | 34.2 | **42.1** | 0.782 (2.42) | 16.7 | 16.5 | 2.05× |
| 65 536 | 25.0 | **31.9** | 0.810 (2.38) | 11.7 | 11.5 | 2.14× |

DSpark gives +20% at 1k, +23% at 8k and +28% at 65k; llama.cpp's speculative path is a wash at every depth
(17.7 → 17.5, 16.7 → 16.5, 11.7 → 11.5) — the drafter is there, the verification cost is not amortised on this box.

The bench path (`bench --tg 128 --depth D`) gives the same plain decode: 36.1 / 34.4 / 25.0 tok/s.

## Prefill, tok/s

`pp256 @ depth` — a 256-token chunk processed while the context already holds D tokens (the same shape as the
GigaChat4/Ornith tables in the main README).

| Depth | ours | llama.cpp | ours / llama |
|---:|---:|---:|---:|
| 1 024 | **666** | 171 | 3.9× |
| 8 192 | **657** | 120 | 5.5× |
| 65 536 | **470** | 39 | 12.1× |

From an empty context the server prefills a full prompt at 895 / 951 / 755 tok/s for 1k / 8k / 64k-token prompts —
the chunk path is warm-up limited at 1k and depth-limited at 65k.

## Notes

- 256k was not measured: llama.cpp's prefill at that depth runs at a few tens of tokens per second, and one
  decode measurement would take ~40 minutes. Our side is available on request.
- The gap grows with depth on both axes: decode stays ~2× (llama.cpp keeps its 11-12 tok/s as its prefill
  collapses), prefill grows from 3.9× to 12× because llama.cpp's chunk processing degrades steeply with context
  (the same effect the GigaChat4 table shows).
- Speculative decoding is lossless: greedy output with `--spec auto` is bit-identical to `--spec off`.
