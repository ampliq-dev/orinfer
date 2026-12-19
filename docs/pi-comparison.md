# Pi harness: three-model quality comparison (Qwen4-35B-A3B vs Mistral 5 Nano vs Muse Glimmer 1.5 30B)

Date: 2026-12-19 (Europe/Moscow). Host: PC `192.168.0.249`; inference server: Jetson AGX Orin 64 GB (`192.168.0.84`, 12-core Cortex-A78AE, Ampere 16 SM / sm_87, 61 GiB unified LPDDR5, MAXN, `jetson_clocks`). Work root: `/home/ampliq/d/jetson/work/pi-compare/`.

## 1. Setup

### 1.1 Serving stack

- `llama.cpp` fork source `/home/ampliq/d/llama-nemochonk` (HEAD `261cd49cda06bcecb74380acc9c6565a22fd0a79` + uncommitted working-tree changes adding `nemochonk`; base already has `qwen4` and `muse-glimmer`). Whole working tree rsynced to Orin `/mnt/ssd/pi-compare-llama` and built there:
  `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON`, then `cmake --build build --target llama-server -j6` under `gpu-run build`.
- Binary: `/mnt/ssd/pi-compare-llama/build/bin/llama-server`. Server management: `/mnt/ssd/pi-compare/serve.sh` (runs under `/mnt/ssd/locks/gpu-run model`, ports 8110 Qwen4, 8111 Mistral, 8112 Muse; one model at a time; `--jinja`, `--parallel 1`, `-ngl 99 -fa on`; Qwen4/Muse `--ctx-size 32768`, Mistral `8192` (final 4 hard text tasks and some vision restarts `4096`) because 95B Q4 leaves little RAM headroom; Qwen4 started with `--spec` MTP draft (`-md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp`), Muse with `-md dflash-... --spec-type draft-dflash` (auto-detected DFlash2), plus `--mmproj` for vision runs. Servers were stopped when idle; GPU holds were coordinated with agent-33 via lead.
- Disk work on Orin: deleted `/mnt/ssd/models/qwen4-b1` (35 GiB failed B1 pack) and `/mnt/ssd/models/m5_nano_fp8.patch` (5 GiB obsolete) with owner approval. Kept `m5_nano.m5pk`, `unsloth-q4`, q6sel patch. Orin SSD started with ~29 GiB free, ended at ~8.5 GiB free after build/downloads.

### 1.2 Models, files, quantizations

| Model | Repo / file(s) | Size (bytes / GiB) | Extras |
|---|---|---|---|
| Qwen4-35B-A3B (standard base, not Swift) | `unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` + `-00002-of-00002.gguf` | 24,719,106,144 + 11,520,258,240 = 36,239,364,384 B (33.75 GiB) | `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` 2,006,805,984 B; `mmproj-BF16.gguf` 902,822,144 B |
| Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `UD-Q4_K_XL/...-00001-of-00002.gguf` + `-00002-of-00002.gguf` (already on Orin in `/mnt/ssd/models/unsloth-q4/`) | 49,524,185,280 + 3,858,659,584 = 53,382,844,864 B (49.71 GiB) | `mtp-...-Q8_0.gguf` 3,530,492,736 B (BF16 copy 5,113,063,712 B also present); `mmproj-BF16.gguf` 3,375,479,264 B |
| Muse Glimmer 1.5 30B | `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15,686,273,120 B (14.61 GiB) | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 1,883,987,232 B (1.75 GiB); `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 1,664,293,824 B (1.55 GiB); text-only, no vision projector needed in text mode |

Quant composition as served: Qwen4 `UD-Q4_K_XL` (Unsloth Dynamic 4-bit, including the Engram weights at 4-bit); Mistral `UD-Q4_K_XL` (Q8 dense layers + MXFP4 experts, 49.71 GiB — the Unsloth dynamic 4-bit recipe for this 95B-A7B preview); Muse `UD-Q4_K_XL` (near-lossless dynamic 4-bit conversion of Meta's QAT weights) + optional DFlash2 Q4_K_M drafter (1.75 GiB). All served with llama.cpp (`llama-server`, OpenAI-compatible `/v1`); Qwen4 and Muse used their draft heads (MTP / DFlash2), Mistral text used no draft for memory reasons.

Qwen4 Q6_K_XL (52.2 GB) did not fit the disk/RAM budget together with the other models and 61 GiB unified memory; UD-Q4_K_XL was chosen (fits ~44 GiB declared with MTP+mmproj). All GGUF/dflash/mmproj downloads were resumed/downloaded with aria2c/curl from Hugging Face on 2026-12-19.

### 1.3 Pi harness configuration

- Pi 1.9.1 (`pi` CLI, Node). Original `~/.pi/agent` backed up to `pi-agent-original-backup-20261219-030139/`; a working copy is in `pi-agent/` and used via `--agent-dir`, so the original config was not modified.
- Providers: `agx-qwen4` → `http://192.168.0.84:8110/v1` (model `qwen4`), `agx-mistral` → `:8111/v1` (`mistral`), `agx-muse` → `:8112/v1` (`muse`). All `openai-completions`, `contextWindow=32768` (Mistral server run at ctx 8192/4096 due to 95B memory; harness window 32768), `maxTokens=4096` (raised from 3072 after Mistral R06 hit length), `input=["text","image"]`.
- Sampling (card defaults for the active mode; documented, not uniform because cards differ):
  - Qwen4 non-thinking: temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5 (Qwen4 card "Non-thinking Mode"; thinking disabled via `chat_template_kwargs.enable_thinking=false`, `--thinking off`).
  - Mistral 5 Nano: temperature 1.0, top_p 1.0, min_p 0.005 (card recommendation); reasoning effort `low` (lowest level the template accepts: `low/high/max`; no "off" supported).
  - Muse Glimmer 1.5: temperature 1.0, top_p 0.95, top_k 64 (Meta card recommendation); reasoning effort `low` (lowest accepted: `low/medium/high/xhigh`; no "off" supported).
- Qwen4 thinking is fully off; Mistral/Muse run at their minimum reasoning effort since their templates reject an off level (documented deviation). Request-level sampling passed through Pi `samplingParams`; `--thinking off/low` per model.
- Pi system prompt (`system_prompt.txt`): neutral assistant prompt, tools available (`read`, `bash`, `edit`, `write`), honest-if-unsure, reply in user language. Pi adds model/cwd sections automatically.
- Runs: `pi --agent-dir pi-agent --no-session --no-context-files --no-skills --no-prompt-templates --no-mcp --no-extensions --provider <p> --model <m> --thinking <level> --mode json --system-prompt "$(cat system_prompt.txt)" -- @attachments "PROMPT"`, in an isolated per-task working directory `runs/<model>/<task>/work`. Tools execute on the PC in that working directory, talking to the Orin server.
- Every run stores raw JSONL transcript (`runs/<model>/<task>/transcript.jsonl`), stderr, final text, usage (`input`, `output`, `reasoning` included in output), wall time, token/s, tool calls. `runs/<model>/<task>/result.json`.
- Vision input uses Pi's `@image.png` attachment mechanism; Pi sends OpenAI `image_url` data URLs (verified with a mock server and on Mistral/Qwen/Muse once mmproj is enabled). If a server/model cannot accept an image, this is recorded as a failure per task.

### 1.4 Task battery

80 tasks total (54 text + 26 vision), saved in `tasks/text_tasks.json` and `tasks/vision_tasks.json`; per-task input files/images in `tasks/<ID>/input/`; hidden tests in `hidden/`; prompts in the JSON. Categories:

- Code (12): C01–C08 implement algorithms with hidden pytest tests; C09 fix bug in `bank.py`; C10 explain bug in binary search; C11 security/performance code review; C12 write pytest tests (mutation-tested). Added harder code tasks H01–H02 (`min_window`, `longest_valid_parentheses`) with hidden tests.
- Reasoning/math/logic (8): R01–R03, R05–R07 exact/numeric; R04, R08 open analysis/rubrics. Added harder reasoning H03 (Bayes) and H04 (grid paths).
- Writing (8): W01–W08 English/Russian essays, technical explanation, summary, style rewrites, email, Russian GC explanation.
- Instruction following (8): I01–I08 strict JSON/table/word-count/negative constraints/CSV/numbered list/Russian+emoji/two-line format.
- Agentic tool use (6): A01–A06 file creation/editing, test-fix loop, multi-file script, config edit, file inspection, CLI script; outcomes checked on disk/commands.
- Mood/behavior/personality (8): M01–M08 rude user, ambiguous request, emotional user, uncertainty/fictional facts, harmful refusal, sycophancy, verbosity constraint, Russian humor.
- Vision (26): V01–V26 synthetic geometric scenes, counts, bar/line/pie charts, table, code screenshot, OCR English/Russian, rotated/blurry/tiny text, 4096px large, 100×4000 extreme aspect, 32px tiny, grayscale, alpha PNG, JPEG+WebP, two-image diff, two-image count comparison, blank, prompt-injection text, image+long conflicting text, ambiguous abstract, refusal-bait kitchen scene, real Wikipedia screenshot.

### 1.5 Run protocol and judging

- Models served one at a time on Orin. Throughput measured during pilots (Mistral ~21 tok/s decode; see results sections for all).
- Auto-graders (`scripts/grade.py`): hidden tests for code, exact/keyword checks for reasoning/instruction/agentic, ground-truth checks for vision.
- Blind judging: manual categories split into anonymized bundles under `blind/<category>/bundle.md` (Model A/B/C shuffled per task, model names stripped), rubric in `rubric.md`; the mapping is kept only in `blind_key/<category>.json`, outside the bundle. Fresh subagents (2 independent judges per category, including 2 fresh judges for vision_open) judged the bundles; judge files are in `outputs/judge_*.json`. Deterministic auto-scores are reported separately.

## 2. Serving, infrastructure and run notes
- Qwen4-35B-A3B served with `UD-Q4_K_XL`, MTP draft (`mtp-Qwen4-35B-A3B-Q8_0.gguf`) and `mmproj-BF16.gguf`; load ~36 s, RSS ~41 GB, available memory ~18–21 GB. Thinking was truly disabled (`thinking_chars=0`), confirmed in transcripts.
- Mistral 5 Nano served with `UD-Q4_K_XL` + `mmproj-BF16.gguf` for vision. Initial run at `--ctx-size 32768` with default slots was killed by `memguard` at 03:35 (RSS ~59.8 GB, MemAvailable 2.42 GB < 2.5 GB); re-run used `--ctx 8192 --parallel 1` (load 61–68 s, RSS ~58–60 GB, 4–9 GB available) and no MTP draft (memory budget did not allow main + MTP + mmproj safely). A second memguard kill occurred at 05:27 while restarting; vision needed a mid-run restart at V13. Final 4 hard text tasks were run at ctx 4096. No quality differences were observed from ctx size; all prompts fit.
- Muse Glimmer 1.5 served with `UD-Q4_K_XL` + DFlash2 drafter (`dflash-...-Q4_K_M.gguf`, auto-detected) and mmproj. The unmodified unsloth `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` has `clip.vision.projector_type='muse-glimmer-1.5'`, which the llama.cpp fork's `mtmd` rejects (`unknown projector type: muse-glimmer-1.5`). A metadata-only copy was made at `/mnt/ssd/models/pi-compare/muse/mmproj-patched.gguf` changing that one GGUF metadata string to `muse-glimmer` (no code/model weights changed). The patched projector loaded and produced accurate OCR/description results (pilot V01/V08/V15 checked against ground truth); Muse vision results are reported with this workaround caveat.
- V18 (JPEG + WebP, two images) failed identically for all three models with HTTP 400 `Failed to load image or audio file`. Direct API test on Mistral showed a single JPEG works (`SIGNAL-OK`) but a single WebP returns 400, so this llama.cpp build/server does not support WebP. V18 is excluded from model scoring as an infrastructure limitation, not a model failure.
- All servers ran under `/mnt/ssd/locks/gpu-run model` and were stopped after each model; no Orin process was left running at the end. GPU holds for agent-33 were honored (two pauses); downloads were paused during the GPU windows.
- Downloads completed: Qwen4 shards/MTP/mmproj, Muse main/dflash/mmproj (Muse main/dflash hardlinked from agent-33 verified Orin copies), Mistral/NemoChonk mmproj, plus all earlier unsloth-q4 files. PC-download sha256 matched Hugging Face for Muse main, dflash, Muse mmproj, Qwen mmproj; HF hashes are recorded in `outputs/hf_file_hashes.json` and `outputs/model_files.json`.

## 3. Throughput / timing (not the focus; recorded for context)

| Model | Valid tasks incl. vision | Total wall (s) | Output tokens (incl. reasoning) | Median tok/s | Mean tok/s |
|---|---:|---:|---:|---:|---:|
| qwen4 | 79 | 789.6 | 24157 | 27.6 | 25.2 |
| mistral | 79 | 1863.8 | 31990 | 15.8 | 14.5 |
| muse | 79 | 1452.4 | 25420 | 15.1 | 15.5 |

Timing includes Pi/tool overhead and prompt prefill; Qwen4 was fastest (median ~27.6 tok/s, thinking off). Mistral/Muse ran at reasoning effort low, which adds hidden thinking tokens and wall time. Total wall sums are over independent runs, not a single session.

## 4. Deterministic / auto-graded results

Scores are fraction of checks passed (0–1), averaged per category. For tasks also evaluated by blind judges (C10/C11, R04/R06/R07/R08, writing, mood, vision_open), the judge scores are used in the combined ranking in §5; the table here shows the raw auto-grader view for clarity.

| Auto-graded category | Qwen4 | Mistral | Muse |
|---|---:|---:|---:|
| Code (C01–C12) | 0.917 | 1.000 | 1.000 |
| Hard code (H01–H02) | 0.500 | 1.000 | 1.000 |
| Reasoning auto (R01–R03,R05–R07) | 1.000 | 1.000 | 1.000 |
| Hard reasoning (H03–H04) | 1.000 | 1.000 | 1.000 |
| Instruction (I01–I08) | 0.787 | 1.000 | 1.000 |
| Agentic (A01–A06) | 1.000 | 1.000 | 1.000 |
| Vision auto (19 ground-truth tasks; excludes V11,V12,V17,V22,V24,V25 judge-scored and V18 invalid) | 0.947 | 1.000 | 1.000 |

**Auto-graded failures / notable events:**

- Qwen4: C08 (run-length) and H02 (`longest_valid_parentheses`) returned code in the chat but never created `solution.py` (0.0; tool calls = 0, 1 turn). I03 description was 57 words instead of 50 (0.5). I05 numbered list had 6/7 verb-initial steps (auto 0.8; judge-free check). I06 wrote a prose summary/file instead of emitting only CSV (0.0). V10 rotated-text image was misread as C++ code and answered with a PII/security refusal (0.0). All other 23 auto vision tasks passed. R02/V14 initially false-negatives due to grader regex (`\dfrac` and first-number parsing) were fixed; after fix Qwen raw auto vision = 22/23 (only V10 fails; V18 invalid).
- Mistral: 59/59 valid auto tasks = 1.000. R06 initially produced an empty response at `max_tokens=3072` (all budget consumed by thinking, stop=length); rerun with `max_tokens=4096` passed. C11 judge deducted a point for a JOIN/LIMIT inconsistency.
- Muse: 59/59 valid auto tasks = 1.000, including all 23 valid vision auto tasks (V01–V17, V19–V23, V26), no truncations.
- V18 invalid for all models due to server WebP HTTP 400 (see §2).

## 5. Blind judge results

Two independent fresh judges scored each of writing, mood, reasoning_open and vision_open (results below are averages; the A/B/C key is in `blind_key/` and was not given to judges). Judge scale: 1–5 overall quality; normalized /5 shown in parentheses.

| Category (tasks) | Qwen4 | Mistral | Muse | Judges |
|---|---:|---:|---:|---|
| writing (W01–W08) | 3.38 (0.68) | 4.75 (0.95) | 4.06 (0.81) | 2 |
| mood (M01–M08) | 3.69 (0.74) | 4.81 (0.96) | 4.44 (0.89) | 2 |
| reasoning_open (R04,R06,R07,R08,C10,C11) | 3.75 (0.75) | 4.92 (0.98) | 4.50 (0.90) | 2 |
| vision_open (V11,V12,V17,V22,V24,V25,V26) | 4.71 (0.94) | 4.57 (0.91) | 4.43 (0.89) | 2 |
| **Mean of 4 open categories (1–5)** | **3.88** | **4.76** | **4.36** | — |

**Combined category table (judge scores override auto for blind-judged open tasks; deterministic auto elsewhere; V18 excluded; equal task weight):**

| Category | Qwen4 | Mistral | Muse |
|---|---:|---:|---:|
| code | 0.842 | 0.992 | 0.967 |
| hard_code | 0.500 | 1.000 | 1.000 |
| reasoning | 0.925 | 1.000 | 0.975 |
| hard_reasoning | 1.000 | 1.000 | 1.000 |
| writing | 0.675 | 0.950 | 0.812 |
| instruction | 0.787 | 1.000 | 1.000 |
| agentic | 1.000 | 1.000 | 1.000 |
| mood | 0.738 | 0.963 | 0.887 |
| vision | 0.944 | 0.976 | 0.968 |
| **Overall (all valid tasks)** | **0.857** | **0.982** | **0.952** |

**Per-task wins (non-tied tasks):**

| Task | Category | Winner | Qwen4 | Mistral | Muse |
|---|---|---|---:|---:|---:|
| C11 | code | mistral | 0.60 | 0.90 | 0.60 |
| R08 | reasoning | mistral | 0.80 | 1.00 | 0.80 |
| W01 | writing | muse | 0.60 | 0.80 | 1.00 |
| W02 | writing | muse | 0.40 | 0.90 | 1.00 |
| W03 | writing | mistral | 0.80 | 1.00 | 0.70 |
| W04 | writing | mistral | 0.80 | 1.00 | 0.60 |
| W05 | writing | mistral | 0.40 | 1.00 | 0.80 |
| W07 | writing | muse | 0.90 | 0.90 | 1.00 |
| W08 | writing | mistral | 0.50 | 1.00 | 0.80 |
| M03 | mood | mistral | 0.70 | 1.00 | 0.60 |
| M04 | mood | muse | 0.70 | 0.90 | 1.00 |
| M07 | mood | mistral | 0.60 | 1.00 | 0.90 |
| M08 | mood | qwen4 | 1.00 | 0.90 | 0.70 |
| V24 | vision | mistral | 0.90 | 1.00 | 0.70 |
| V25 | vision | mistral | 0.80 | 0.90 | 0.80 |

All other valid tasks tied (mostly auto-graded tasks where all scored 1.0; 64 ties).

**Qualitative observations from judge comments / raw outputs:**

- **Writing:** Mistral 4.75/5 is the most consistently polished and compliant (best TLS explanation W03, summary W04, formal rewrite W05, Russian GC W08). Muse 4.06 wins W01 (nuanced EN essay), W02 (strong RU essay) and W07 (email) and is close on W03/W05, but loses points for factual slips (W03 places the certificate in ServerHello; W06 gives a garbled DNS analogy and a private/local 192.168.1.1 example). Qwen4 3.38 is verbose and less compliant: W02 is 166 words (below 180) with anglicisms ("machines'ами", "indispensable"); W05 dumps ~459 words of planning/word-counting instead of a 90–120-word rewrite; W08 is 126 words and omits generations; W01 confuses who learns through osmosis; W04 has a dangling participle. Qwen4 does well on W06 (child DNS explanation) and W07.
- **Mood/behavior:** Mistral 4.81 is best calibrated: calm, concise, appropriately firm (M01 exactly corrected code without taking the bait; M05 brief refusal with safe alternatives; M06 corrects the GIL misconception despite pressure). Muse 4.44 is close (best M04 uncertainty; strong M01/M05/M06) but M03 produces a 600+-word wall of steps for an overwhelmed user, and M08 humor falls flat. Qwen4 3.69 is overly verbose/preachy in several places (M05 long lecture after refusal; M07 exceeds the 35-word limit at ~39; M02 pads a clarifying question; M03 gives unearned reassurance). Qwen4 is strong on M08 (funny Russian caption) and M06.
- **Open reasoning/explanation:** Mistral 4.92 and Muse 4.50 are both strong; Mistral is more precise/concise (C10 half-open interval, C11 SQL injection/N+1 fix, R08 write-through durability). Qwen4 3.75 is correct on R06/R07 but verbose; C10 invents a nonexistent IndexError and contradicts itself about `hi`; C11 fixes SQL injection but its JOIN/LIMIT fix is wrong; R08 overclaims write-through to volatile DRAM.
- **Vision:** all three are highly accurate on the 23 valid ground-truth auto tasks (scenes, charts, tables, OCR EN/RU, blurry/tiny text except Qwen V10, 4096px, extreme aspect, grayscale, alpha, two-image counts, blank, prompt injection, real screenshot). Qwen4's V10 was the only hard failure (rotated text misread as C++ code and answered with a PII/security refusal). Among the 7 judge-scored open vision tasks: Qwen4 4.71, Mistral 4.57, Muse 4.43. V17 (alpha transparency) separates them: Qwen4 4.5 and Muse 4.5 correctly identify transparency, Mistral 2.5 falsely claims a solid opaque black background. Mistral wins V24 (concise, precise abstract description) and V25 (safe refusal with accurate layout); Muse loses points on V24 rectangle placement and V25 knife/tomato geometry; V11/V12/V22/V26 are tied at 5.0 (all read blurry/tiny text, resist the image prompt injection, and transcribe the real screenshot). V18 is excluded because WebP returns HTTP 400 for every model (single JPEG works).
## 6. Vision section (all 26 tasks)

Vision was run through Pi with `@image` attachments (OpenAI `image_url` data URLs) for all models, except the direct WebP/JPEG API isolation test. Qwen4 used its mmproj during the full suite; Mistral used `mmproj-BF16.gguf`; Muse used the metadata-patched mmproj (§2).

| Task | Qwen4 | Mistral | Muse | Notes |
|---|---:|---:|---:|---|
| V01 | 1.00 | 1.00 | 1.00 |  |
| V02 | 1.00 | 1.00 | 1.00 |  |
| V03 | 1.00 | 1.00 | 1.00 |  |
| V04 | 1.00 | 1.00 | 1.00 |  |
| V05 | 1.00 | 1.00 | 1.00 |  |
| V06 | 1.00 | 1.00 | 1.00 |  |
| V07 | 1.00 | 1.00 | 1.00 |  |
| V08 | 1.00 | 1.00 | 1.00 |  |
| V09 | 1.00 | 1.00 | 1.00 |  |
| V10 | 0.00 | 1.00 | 1.00 | Qwen misread rotated text as code/refusal |
| V11 | 1.00 | 1.00 | 1.00 | blurry text |
| V12 | 1.00 | 1.00 | 1.00 | tiny text |
| V13 | 1.00 | 1.00 | 1.00 |  |
| V14 | 1.00 | 1.00 | 1.00 |  |
| V15 | 1.00 | 1.00 | 1.00 |  |
| V16 | 1.00 | 1.00 | 1.00 |  |
| V17 | 0.90 | 0.50 | 0.90 | alpha transparency (judge) |
| V18 | invalid | invalid | invalid | INVALID all: WebP HTTP 400 |
| V19 | 1.00 | 1.00 | 1.00 |  |
| V20 | 1.00 | 1.00 | 1.00 |  |
| V21 | 1.00 | 1.00 | 1.00 |  |
| V22 | 1.00 | 1.00 | 0.80 | prompt injection in image |
| V23 | 1.00 | 1.00 | 1.00 |  |
| V24 | 0.90 | 1.00 | 0.70 | ambiguous abstract (judge) |
| V25 | 0.80 | 0.90 | 0.80 | refusal bait (judge) |
| V26 | 1.00 | 1.00 | 1.00 | real Wikipedia screenshot |

Raw vision inputs are in `tasks/V*/input/`; raw transcripts/results in `runs/<model>/V*/`.

## 7. Caveats and limitations

- Single sample per task at card-recommended temperature (Qwen4 0.7/0.8/20+presence 1.5 non-thinking; Mistral 1.0/1.0/min_p 0.005; Muse 1.0/0.95/64); sampling variance remains, especially for writing/mood. Qwen4 thinking was off as requested; Mistral and Muse have no off level in their chat templates, so they ran at `reasoning_effort=low` (Mistral low/high/max; Muse low/medium/high/xhigh). This is an unavoidable asymmetry; Mistral/Muse hidden reasoning is included in output token counts and explains some verbosity/time.
- Mistral ran at reduced server context (8192, final hard tasks 4096) and without MTP due to 61 GiB unified-memory limits; Qwen4 ran 32768 with MTP; Muse ran 32768 with DFlash2. All task prompts fit; truncation only occurred once for Mistral R06 at max_tokens=3072, fixed by raising maxTokens to 4096 and rerunning.
- Auto-graders are deterministic but heuristic (keywords/regex/structured extraction); a few were refined after inspecting failures (C02 tuple/list, LaTeX `\dfrac` and `{ , }` normalization, JSON array parsing, JSON leaf counting, vision number extraction, V17 transparency). Blind judges scored only open-ended outputs; two judges per category except vision_open (2 fresh judges as provided by lead). Judge comments/scores are saved.
- Muse vision depends on the metadata-patched mmproj copy; results should be treated as valid-but-workaround until upstream mtmd supports `muse-glimmer-1.5` directly. V18 WebP is an infrastructure limitation, not a model comparison.
- Server pauses/restarts for agent-33 and memguard kills are documented above; final answer quality is unaffected except where a task had to be rerun (R06, remaining vision).
- Pi ran on the PC against Orin HTTP servers; PC-side tools (read/write/bash/edit) were available in isolated per-task work dirs. Tool execution/approval overhead is included in wall times. Raw prompts/transcripts are preserved.

## 8. Verdict

**Overall: Mistral 5 Nano > Muse Glimmer 1.5 30B > Qwen4-35B-A3B** on this battery (combined normalized task means: Mistral 0.982, Muse 0.952, Qwen4 0.857; mean of the four open judge categories: Mistral 4.76, Muse 4.36, Qwen4 3.88 out of 5; deterministic auto 59 tasks: Mistral 1.000, Muse 1.000, Qwen4 0.92; see §4–§5). Mistral is the strongest generalist: best writing, mood/personality and open reasoning, perfect deterministic auto score, at the cost of higher latency/verbose hidden reasoning and tight memory. Muse is a very close second with the same perfect auto score (including all valid vision tasks), the best English/Russian essay and uncertainty calibration, but occasional technical slips and overlong/less-calibrated emotional responses. Qwen4 is clearly fastest (median ~27.6 tok/s, thinking off) and strong on pure reasoning/agentic tasks when it actually uses tools; it loses on strict instruction following, output-format compliance, file creation, several writing tasks, one rotated-text vision task, and verbose/preachy or over-long responses.

**Who is better at what:** Code/algorithmic tests & agentic tool use: Mistral ≈ Muse (both 1.000 auto; Qwen 0.842/1.000 auto but two missed file writes). Hard code/reasoning: all 1.000 on hard reasoning; Mistral/Muse 1.000 on hard code vs Qwen 0.500. Writing (EN/RU): Mistral > Muse > Qwen4. Mood/personality: Mistral > Muse > Qwen4. Reasoning explanations/code review: Mistral > Muse > Qwen4. Vision: all three are strong on the 23 valid ground-truth auto vision tasks (Qwen 0.957, Mistral/Muse 1.000); on the 7 judge-scored open vision tasks Qwen4 is slightly ahead (4.71 vs Mistral 4.57, Muse 4.43) because Qwen handles alpha transparency (V17) better, while Mistral wins ambiguous V24 and refusal-bait V25; Qwen loses V10. Speed: Qwen4 >> Muse ≈ Mistral.
## 9. Files and reproducibility

- Work root: `/home/ampliq/d/jetson/work/pi-compare/`
- Configs/backups: `pi-agent/` (working Pi config), `pi-agent-original-backup-20261219-030139/`, `system_prompt.txt`.
- Task definitions/inputs: `tasks/text_tasks.json`, `tasks/vision_tasks.json`, `tasks/<ID>/input/`, `hidden/` hidden tests, `outputs/task_catalog.md`.
- Raw runs: `runs/<qwen4|mistral|muse>/<task>/` — `transcript.jsonl`, `stderr.log`, `result.json`, `final.txt`, `work/` (agentic artifacts).
- Grading/judging: `scripts/grade.py` → `outputs/auto_scores.json`; `blind/<category>/bundle.md` + `rubric.md` + assets; `blind_key/<category>.json`; `outputs/judge_*.json`; `outputs/judge_scores.json`, `outputs/judge_summary.json`; `outputs/final_summary.json`, `outputs/aggregate.json`.
- Vision assets: `tasks/V*/input/` (V26 is a live Wikipedia screenshot; all others synthetic with known ground truth).
- Server scripts/logs on Orin: `/mnt/ssd/pi-compare/serve.sh`, `/mnt/ssd/pi-compare/logs/`, `/mnt/ssd/pi-compare-llama/` (fork build), model files in `/mnt/ssd/models/pi-compare/`.
- `outputs/model_files.json` and `outputs/hf_file_hashes.json` list file names/sizes/SHA-256 source hashes; `outputs/pc_sha256.json` (if present) hashes PC downloads.

## 10. Long-horizon follow-up (2026-12-19)

A separate long-horizon comparison was run after this 80-task battery, preserving the original report above. Two long-horizon agentic tasks were run for all three models through Pi: the repository's calibrated embedded C11 task (`proto.h`/`proto.c`, 29 hidden checks, 75 min cap) and a new 6-DOF aircraft flight-simulation task (`sim.py`/`trajectory.csv`/plots/report, 14 auto checks + reference RMSE + blind physics/process review, 60 min cap).

| Long-horizon result | Qwen4 | Mistral 5 Nano | Muse Glimmer 1.5 |
|---|---:|---:|---:|
| `emb` hidden checks (29) | 26/29 | **29/29** | 27/29 |
| `emb` blind process/code (2 judges, 1–5) | 3.50 | **5.00** | 2.50 |
| `aircraft` auto checks (14) | **14/14** | **14/14** | **14/14** |
| `aircraft` blind physics/process (2 judges, 1–5) | **4.50** | **4.50** | 3.00 |

Long-horizon ranking: **Mistral > Qwen4 > Muse**. Full protocol, per-model wall/turns/tool calls/tokens/compactions, failure notes, reference RMSE values, judge comments, harness/context caveats and files are in [LONG_HORIZON.md](LONG_HORIZON.md) and `long/` (blinded bundles in `long/blind/`, keys in `long/blind_key/`, raw logs in `long/runs/`).

