# orinfer benchmarks

This page keeps the first-release comparison and the earlier depth tables. Current Qwen4 numbers are in [README.md](../README.md#performance).

## First-release comparison with llama.cpp

The table below compares orinfer with llama.cpp on the same machine and the same GGUF files. The test generates 256 tokens at temperature 0:

| Model | Decode, tok/s (ours / llama.cpp) | Prefill, tok/s (ours / llama.cpp) |
|---|---|---|
| Inkling-2-Mini, UD-IQ4_XS | 43.0 / 17.5 +spec (35.9 / 17.7 plain) | 666 / 171 |
| GigaChat4-37B-A4B, Q4_K_M | 66.2 / 41.2 at 1k → 50.0 / 33.2 at 256k | 1 194 / 663 at 1k → 339 / 153 at 256k |
| Ornith-1.5-35B-A3B, Q4_K_M | 76.3 / 58.6 at 1k → 19.3 / 19.2 at 256k | 1 435 / 821 at 1k → 501 / 473 at 256k |
| Qwen4-35B-A3B, UD-Q4_K_XL | 59.8 / 43.1 +spec (46.8–47.0 / 31.4 plain) at 1k → 51.2 / 32.0 +spec (39.7 / 21.3 plain) at 256k | 1 155 / 663 at 1k → 677 / 589 at 256k |

The benchmark tables are below. All tests ran on this machine with `jetson_clocks` and an exclusive GPU.

## Benchmarks

The decode tests generate 256 tokens at temperature 0. `+spec` means speculative decoding. `llama` means llama.cpp with the same files and `-ngl 99 -fa on`.

| Model | Depth | ours | ours +spec | llama | llama +spec | ours / llama |
|---|---|---|---|---|---|---|
| Ornith Q4_K_M | 1 024 | 70.5 | **76.3** | 45.2 | 58.6 | 1.56× |
| | 8 192 | 65.3 | **66.3** | 43.5 | 49.6 | 1.50× |
| | 65 536 | **41.9** | 41.9 | 33.8 | 63.0¹ | 1.24× |
| | 256 000 | **19.3** | 19.3 | 19.2 | 40.1¹ | 1.005× |
| Ornith FP8 | 1 024 | 38.5 | **52.0** | 25.5 | 33.4 | 1.51× |
| | 8 192 | 37.1 | **47.7** | 24.9 | 41.3 | 1.49× |
| | 65 536 | 27.6 | **28.3** | 21.3 | 27.2 | 1.30× |
| | 256 000 | 15.4 | **16.2** | 14.4 | 28.4¹ | 1.07× |
| GigaChat4 Q4_K_M | 1 024 | 61.7 | **66.2** | 31.2 | 41.2 | 1.98× |
| | 8 192 | 60.5 | **62.4** | 30.6 | 54.3 | 1.98× |
| | 65 536 | **57.5** | 57.5² | 28.3 | 30.4 | 2.03× |
| | 256 000 | **50.0** | 50.0 | 22.7 | 33.2 | 2.20× |
| GigaChat4 FP8 | 1 024 | 38.5 | **45.1** | 22.6 | 31.0 | 1.70× |
| | 8 192 | 38.0 | **53.3** | 22.3 | 35.4 | 1.70× |
| | 65 536 | 36.9 | **40.1** | 21.1 | 22.4 | 1.75× |
| | 256 000 | **33.7** | 33.7² | 17.9 | 26.5 | 1.88× |
| Inkling UD-IQ4_XS | 1 024 | 35.9 | **43.0** | 17.7 | 17.5 | 2.03× |
| | 8 192 | 34.2 | **42.1** | 16.7 | 16.5 | 2.05× |
| | 65 536 | 25.0 | **31.9** | 11.7 | 11.5 | 2.14× |
| Qwen4 UD-Q4_K_XL | 1 024 | 46.8 | **59.8**³ | 31.4 | 43.1 | 1.49× |
| | 8 192 | 45.7 | **57.8**³ | 30.9 | 45.4 | 1.48× |
| | 65 536 | 44.0 | **55.0**⁴ | 27.7 | 36.9 | 1.59× |
| | 256 000 | 39.7 | **51.2**⁴ | 21.3 | 32.0⁴ | 1.86× |

Prefill (prompt evaluation), tok/s:

| Model | 1 024 | 8 192 | 65 536 | 256 000 |
|---|---|---|---|---|
| Ornith Q4 | **1 435** / 821 (1.75×) | **1 375** / 868 (1.58×) | **995** / 736 (1.35×) | **501** / 473 (1.06×) |
| Ornith FP8 | **1 465** / 811 (1.81×) | **1 404** / 867 (1.62×) | **1 009** / 741 (1.36×) | **505** / 475 (1.06×) |
| GigaChat4 Q4 | **1 194** / 663 (1.80×) | **944** / 590 (1.60×) | **657** / 353 (1.86×) | **339** / 153 (2.22×) |
| GigaChat4 FP8 | **1 223** / 649 (1.88×) | **966** / 584 (1.65×) | **666** / 356 (1.87×) | **342** / 157 (2.18×) |
| Inkling UD-IQ4_XS | **666** / 171 (3.9×) | **657** / 120 (5.5×) | **470** / 39 (12.1×) | — |
| Qwen4 UD-Q4_K_XL | **1 155** / 663 (1.74×) | **1 153** / 709 (1.63×) | **918** / 660 (1.39×) | **677** / 589 (1.15×)⁴ |

¹ The Ornith llama.cpp +spec figure at 65k/256k was measured on degenerate, repeating output. There the drafter predicts the next token almost perfectly. The acceptance of orinfer on that text is 87.5%, so the number inflates to 63 while the text loops. On prose, the 65k acceptance is 21–67%, and each drafted row costs 0.52–0.59 of a plain step. Thus speculation is a loss, and the gate keeps the request plain (41.9 = plain decode).

² For GigaChat4 Q4 at 65k and FP8 at 256k, speculation is a loss. The gate therefore keeps the request plain.

³ The Qwen4 1k / 8k values come from the HTTP server (bundle 2fc8470, one run per cell). The Qwen4 llama.cpp +spec uses MTP with n-max 1 (its best setting at 1k). The llama.cpp MTP text for Qwen4 is not identical to its own plain text (18/32 leading tokens at 65k). The orinfer MTP text is identical.

⁴ The Qwen4 65k / 256k values come from the HTTP server (bundle 2fc8470; `--ctx` 66 560 / 257 024, one run per cell). The engine process has peak memory 33.0 / 38.7 GB. The llama-server VmHWM is 45.6–46.2 GB including mapped file pages. The QSA block selection grows with depth and runs on all SMs in decode. The gate counts its measured cost per row, so `auto` drafts at depth (63% acceptance at 65k). The 256k prompt repeats its source text after ~161k tokens. Thus every drafter accepts almost everything there (orinfer 89% at b601917, llama.cpp 100%), and the +spec figures at 256k are optimistic for prose. Both engines recall a planted fact at positions 19k and 76k of 65k / 255k prompts.

The current Qwen4 defaults and final text-prompt matrix are in [README.md](../README.md#performance).

See [docs/inkling-bench.md](inkling-bench.md) for details on Inkling at depth.

Caveats: the GigaChat4 FP8 runs use the native FP8 weights from the publisher. The llama.cpp runs use its Q8_0 conversion, so the weights are not the same. On Ornith, the llama.cpp text diverges from the orinfer text at token 3–8.

## Reproduce the numbers

The tests used an otherwise idle machine with `jetson_clocks` and an exclusive GPU. If your machine runs other jobs, serialize the model loads yourself. A `flock` around the command is sufficient. Otherwise, memory pressure and the timings will differ.

