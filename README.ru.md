# orinfer — русская версия

orinfer — движок вывода на C++/CUDA для шести моделей на одной Jetson AGX Orin 64 ГБ. Система: JetPack 7.2, L4T R39.2, CUDA 13.2, sm_87. Модели: Inkling-2-Mini (26.4B), GigaChat4-37B-A4B, Ornith-1.5-35B-A3B, Qwen4-35B-A3B, Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, 95.2B всего / 6.7B активно) и Muse Glimmer 1.5 30B (плотная, текст). Первые четыре модели и Muse Glimmer 1.5 используют GGUF. Mistral 5 Nano использует свой формат M5PK: его собирает `m5_convert` из официальных safetensors Hugging Face. В движке собственные CUDA-ядра, CUDA-графы на весь токен, lossless-спекулятивное декодирование и HTTP-сервер с API OpenAI и Anthropic. PyTorch и TensorRT не используются.

Полная английская версия — [README.md](README.md).

## Производительность

Qwen4-35B-A3B — текущая основная модель. Тест на текстовых промптах: 1 027 / 8 169 / 1 626 токенов для 1k / 8k / code. Прогон — 256 токенов, системная строка `Reasoning effort is set to off.`. Скорость = токены ответа / секунды декода, с EOG. Greedy: temperature 0. T=1: temperature 1, top_p 0.95, top_k 20, seed 11.

| Qwen4, текстовые промпты (т/с) | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| Q6_K_XL CLI | 88.99 | 81.80 | 75.06 | 81.13 | 73.11 | 63.95 |
| Q6_K_XL server | 89.02 | 81.25 | 74.24 | 84.08 | 73.10 | 69.22 |
| Swift Q4_K_XL (файнтюн) CLI | 95.14 | 76.73 | 78.04 | 95.79 | 84.31 | 89.61 |

Swift Q4_K_XL на token-файлах, greedy: 102.5 (1k), 66.3 (8k), 69.6 (16k), 70.2 (32k), 60.9 (64k), 68.4 (128k), 73.9 (256k). T=1: 74.3 / 67.9 / 63.4 / 61.9 / 61.9 / 57.8 / 71.4. Prefill (Swift, token-файлы): 1 311 / 1 415 / 1 299 т/с на 1k / 2k / 8k; 934 / 817 / 663 на 64k / 128k / 256k. Окно 1k greedy (Q6_K_XL) — 43.15 мс. Гейты: `q4 vtest` 81/81, `q4 spec --check` IDENTICAL 256/256.

Тот же файл Q6_K_XL, те же промпты; Torch — чёрный ящик, один прогрев и один замер.

| Q6_K_XL, текстовые промпты (т/с) | 1k greedy | 8k greedy | code greedy | 1k T=1 | 8k T=1 | code T=1 |
|---|---:|---:|---:|---:|---:|---:|
| orinfer CLI | **88.99** | **81.80** | **75.06** | **81.13** | **73.11** | **63.95** |
| Torch CLI | 88.93 | 78.27 | 73.42 | 77.38 | 64.02 | 60.01 |
| orinfer server | **89.02** | **81.25** | **74.24** | **84.08** | **73.10** | **69.22** |
| Torch server | 88.46 | 78.78 | 73.20 | 79.38 | 65.01 | 63.08 |

## Производительность NemoChonk

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) — 95.2 млрд параметров всего и 6.7 млрд активных. Модель текстовая; зрение вне рамок. Веса берутся из официальных safetensors Hugging Face. Свой конвертер `m5_convert` пишет формат M5PK. Патч-компаньон `m5_nano_q6sel.patch` хранит плотные тензоры в Q6_0 или Q8_0 по каждому тензору. Маршрутизируемые эксперты остаются точными MXFP4.

| Mistral 5 Nano (MAXN, jetson_clocks) | Prefill 1k | Prefill 8k | Декод greedy | Декод T=1 | KLD к оригиналу |
|---|---:|---:|---:|---:|---:|
| Оригинал BF16 + MXFP4 (полная модель) | 549 т/с | 531 т/с | 12.8 т/с | — | 0 |
| Q6_0 + выборочный Q8 (`--patch m5_nano_q6sel.patch`) | 549 т/с | 531 т/с | 30.3 т/с | 25.8–28.5 т/с | 0.0039 в среднем |

- Арена: полная модель 55.68 GiB, Q6sel 50.50 GiB. Загрузка: 32.6 с.
- Q6sel добавляет 0.258 ГБ/токен активных весов. Q8_0 включён для GDN out и всех плотных тензоров MoE (172 тензора) и для эмбеддингов. Остальное — Q6_0 (270 Q6_0 + 173 Q8_0).
- Гейты KLD: документ из 10 токенов 0.0035, из 2 токенов 0.0082 (<= 0.01), среднее по 12 строкам 0.0039.
- Фиксированная глубина MTP 1 даёт +3–8% на промптах с высокой приёмкой. Адаптивный режим — `--mode auto`. Greedy-выход спеки бит-в-бит равен обычному. T=1 использует точное rejection-сэмплирование и проходит `--smpcheck` (TV 0.0060 при top-k 32, 100 тыс. испытаний).
- Сборка: `make -f engine/mistral5/Makefile -j12`. Бинарник: `build/nc/nc`.

### Скорость декода NemoChonk по глубине

Стандартная конфигурация с патчем Q6sel. MTP выключен, токенов на раунд 1.00. Промпт префилится один раз. Затем замеряются следующие 16 токенов. T=1.0: temperature 1.0, top_p 0.95, top_k 20, seed 11. Промпты — уникальные тексты из псевдослов без повторов. Токенизатор tekken модели (через чёрный ящик `llama-nemochonk`) делает файлы токенов. `--ctx` задан чуть выше глубины (для 1k — `--ctx 4096`, чтобы путь индексатора работал). Для длинных prefill используется `M5_PF_SCORED`, чтобы сохранить больший чанк (2048 на 128k, 1024 на 192k); декод от этого не меняется.

| Глубина | T=0 greedy, т/с | T=1.0, т/с |
|---:|---:|---:|
| 1k (1024) | 32.24 | 30.45 |
| 4k (4096) | 30.76 | 29.13 |
| 8k (8192) | 30.04 | 28.29 |
| 32k (32768) | 26.64 | 25.30 |
| 128k (131072, предмаксимальная) | 17.59 | 17.10 |

Предмаксимальная точка — 128k, следующий стандартный шаг ниже предела 256k. Максимальный контекст — 256k (`--ctx 262144`). KV и ключи индексатора стоят 23 040 Б/токен (22.5 КиБ). На 256k KV — 6.04 ГБ. Потолок памяти — около 310k токенов. 512k не помещается. На 256k свободно 3.245 GiB после состояния, VmHWM 59.03 ГБ. Длинный prefill на 256k пересекает порог memguard 2.5 ГБ, поэтому длинный prefill проверен на 192k (`--ctx 196608`): уникальный промпт 32k префилится на 452.40 т/с; декод на глубине 32k — 26.63 т/с greedy и 25.27 т/с при T=1.

| Длинный prefill на максимуме (Q6sel, MTP выкл.) | Prefill т/с | T=0 greedy, т/с | T=1.0, т/с | KV |
|---|---:|---:|---:|---:|
| Глубина 128k (`--ctx 131584`) | 315.75 | 17.59 | 17.10 | 3.02 GB |
| Контекст 192k, промпт 32k (`--ctx 196608`) | 452.40 | 26.63 | 25.27 | 4.53 ГБ |

### GGUF от unsloth (UD-Q4_K_XL + MTP)

Свой GGUF-лоадер читает файлы unsloth напрямую: `UD-Q4_K_XL` (два шарда, 49.71 GiB) и отдельный MTP (`--mtp`, Q8_0 или BF16). В файле Q4_K_XL нет тензоров Q4_K: плотные веса — Q8_0, маршрутизируемые эксперты — MXFP4, матрицы роутера и индексатора — F32. Лоадер отображает имена GGUF на тензоры движка, распаковывает блоки Q8_0 и MXFP4 в плоскости движка и использует готовые пути GEMV, prefill и tensor-core для Q8_0/MXFP4/BF16. Арена: 51.29 GiB (MTP Q8_0) или 51.36 GiB (MTP BF16). Загрузка: 79.7 с.

- Prefill 1k/8k: 568.07/551.37 т/с (Q6sel 552.26/536.04).
- Декод на глубине 1k: 28.24 greedy / 26.92 T=1. На 8k: 26.50/25.18. На 32k при контексте 128k: 23.84/22.72.
- KLD к оригиналу: документ 10 — 0.00570 в среднем (максимум 0.0204, top64 0.00422), документ 2 — 0.02175 в среднем; среднее по 12 строкам 0.00837. Argmax 10/10 и 2/2.
- MTP greedy (prompt10): все фиксированные глубины 1-3 и auto дают 32/32 бит-в-бит с обычным. Auto 23.07 против 21.46 т/с, 1.29 токена/раунд. Prompt2: обычный 26.41, d1 29.12 (1.55), d2 30.87 (2.13), auto 29.12.
- MTP T=1: prompt2 обычный 25.59, auto 25.61 (откат в обычный), фиксированный d1 27.32. `--smpcheck --top-k 32` TV 0.00466. BF16 MTP даёт те же greedy-токены.
- Максимальный контекст: 128k (`--ctx 131072`) с MTP. KV — 3.02 ГБ; свободно 4.84 GiB после состояния; VmHWM 56.9 ГБ. Уникальный промпт 32k на 128k префилится на 463.76 т/с. 160k и 192k срабатывают на порог memguard 2.5 ГБ; потолок длинного prefill — около 155–160k. 256k не помещается.

## Muse Glimmer 1.5 30B

Muse Glimmer 1.5 30B — плотный трансформер на 29.6B параметров, 52 слоя (только текст; зрительный энкодер ViT-G/14 вне рамок). orinfer читает GGUF `UD-Q4_K_XL` от unsloth (14.61 GiB) и GGUF драфтера DFlash2 (1.75 GiB) напрямую. Веса Q4_K; лоадер переносит область данных GGUF в GPU-арену без перекладки. 39 локальных слоёв (SWA 2048, NORM RoPE theta 500000) и 13 глобальных (NoPE), gated attention, QK RMSNorm, SwiGLU 19968. Prefill — fragment-direct Q4_K GEMM на f16 тензорных ядрах (BN=128) и f16 flash attention; декод — один CUDA-граф на ширину батча с той же арифметикой строк, что и verify. KV — 13 КиБ/токен на глобальных слоях (1.625 GiB на 128k, 13.0 GiB на 1M) плюс фиксированное локальное кольцо 78.0 MiB. DFlash2 — блочный драфтер на 16 токенов: 5 слоёв, conv kernel 2 / group 16, selector rank 256 / top 16, тапы со входов слоёв 2, 14, 26, 38 и 50. Сборка: `make -f engine/muse/Makefile -j12`. Бинарник: `build/muse/muse`.

| Muse Glimmer 1.5 30B (MAXN, jetson_clocks, эксклюзивный GPU) | Значение |
|---|---:|
| Загрузка: обычно / с DFlash2 | 7.0-8.5 с / 7.5-9.0 с |
| Арена: обычно / с DFlash2 | 14.597 GiB / 16.339 GiB |
| Занято GPU: ctx 131072 обычно / ctx 8192 спека / ctx 1M спека | 18.9 / 21.4 / 34.4 GiB |
| Prefill 1k / 8k (обычный) | 281.1 / 292.5 т/с |
| Prefill 1k / 8k с инъекцией DFlash2 | 276.9 / 289.2 т/с |
| Обычный декод greedy / T=1 (глубина 1k) | 4.62 / 4.61 т/с |
| Декод DFlash2 greedy / T=1 (глубина 1k, промпт-код) | 11.88 / 10.75 т/с |
| Декод DFlash2 greedy (промпт p1 с высокой приёмкой) | 48.02 т/с, 12.80 ток/раунд, accept 0.797 |
| Максимальный контекст | 1,048,576 (помещается; near-max декод замерен на 1,048,000) |

- Корректность: паритет токенизатора 404 096 кусков + корпус 46 752 токена, 0 расхождений; greedy-токены против оракула `llama-nemochonk` IDENTICAL на коротких промптах и на 1027/4096 токенах; p1 greedy на Orin IDENTICAL 32/32; KLD логтов 4e-5..1e-3, max|dlogit| 0.18-0.75; `smpcheck` TV 0.00102 (200 тыс. испытаний, T=1, top_p 0.95, top_k 20, seed 11).
- Greedy спека == обычному декоду: IDENTICAL 64/64 на каждой глубине (1k/4k/8k/32k/128k) и на коротком промпте. Спека lossless: T=1 использует точное rejection-сэмплирование с целевым распределением top-k/top-p.
- Обычный декод ниже полосового предела ~12 т/с на Orin, потому что fragment-direct ядро Q4_K при BN=16 упирается в ALU деквантования. Verify R=16 амортизирует ту же плитку на 16 строк, поэтому скорость спеки растёт с числом принятых токенов за раунд (48 т/с на промпте с высокой приёмкой; 30.8 т/с на 128k при приёмке 59.4%).

### Скорость декода Muse Glimmer 1.5 по глубине

Промпт префилится один раз в одном процессе; снимок состояния затем восстанавливает KV, кольцо признаков и контекст драфтера после prefill для каждого режима (обычный/спека × greedy/T=1), по 64 токена. Промпты — фрагменты исходников репозитория. T=1: temperature 1, top_p 0.95, top_k 20, seed 11. DFlash2 использует 15 черновиков.

| Глубина | Prefill т/с | Обычный greedy | Обычный T=1 | Спека greedy | ток/раунд | accept | Спека T=1 | ток/раунд | accept | Greedy спека==обычный |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1k (1027) | 276.9 | 4.62 | 4.61 | 11.88 | 3.20 | 0.160 | 10.75 | 2.86 | 0.138 | IDENTICAL 64/64 |
| 4k (4096) | 292.4 | 4.60 | 4.58 | 13.00 | 3.56 | 0.187 | 13.74 | 3.71 | 0.203 | IDENTICAL 64/64 |
| 8k (8169) | 289.2 | 4.59 | 4.58 | 11.12 | 3.05 | 0.146 | 8.94 | 2.42 | 0.105 | IDENTICAL 64/64 |
| 32k (32768) | 277.8 | 4.53 | 4.52 | 19.05 | 5.33 | 0.323 | 12.04 | 3.32 | 0.177 | IDENTICAL 64/64 |
| 128k (131072) | 240.2 | 4.35 | 4.34 | 30.80 | 9.14 | 0.594 | 15.37 | 4.57 | 0.244 | IDENTICAL 64/64 |
| near-max 1M* | - | 3.25 | 3.24 | 6.83 | 3.20 | 0.186 | 4.81 | 2.29 | 0.118 | только тайминг |

\* ctx 1,048,576, `--start-pos 1048000`, 16 токенов, KV за пределами промпта нулевой: только тайминг, не реальный контекст. В колонке Prefill — prefill из `mbench` с инъекцией DFlash2; обычный prefill — в таблице выше. Near-max декод запускался отдельными процессами CLI.


## Модели

| Модель | Веса в `$MODELS` | Память | Сборка | Бинарник |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE) | `Inkling-2-Mini-UD-IQ4_XS.gguf`, `...AD-Q4_K.gguf` | 21 ГБ | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B | `gigachat4/...Q4_K_M.gguf`, `gigachat4-fp8-gguf/...FP8-native.gguf` | 28 / 44 ГБ | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B | `ornith-1.5-35b-a3b/...Q4_K_M.gguf`, `...fp8-gguf/...FP8-native.gguf` | 24 / 41 ГБ | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; опция Swift Q4_K_XL | 28 ГБ | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |
| Mistral 5 Nano / NemoChonk (95.2B MoE, 6.7B активно) | Официальные safetensors HF `NemoChonk-Nano-95B-A7B-Preview` -> свой `m5_convert` собирает `m5_nano.m5pk`; `m5_nano_q6sel.patch`; GGUF unsloth `UD-Q4_K_XL` напрямую + MTP (`--mtp`) | Полная 55.68 GiB / Q6sel 50.50 GiB | `make -f engine/mistral5/Makefile -j12` | `build/nc/nc` |
| Muse Glimmer 1.5 30B (плотная, текст) | `muse/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `muse/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 18.9 GiB на 128k обычно; 34.4 GiB на 1M с драфтером | `make -f engine/muse/Makefile -j12` | `build/muse/muse` |

Пакеты Mistral 5 Nano используют M5PK с Q6_0 и Q8_0 по каждому тензору. Лоадер читает официальные safetensors или упакованный M5PK. Vision-башня вне рамок; Mistral 5 Nano — только текст. Muse Glimmer 1.5 30B в orinfer — только текст (его `mmproj` не реализован); драфтер DFlash2 грузится из своего GGUF через `--dflash`.

Qwen4 — текущая основная работа: UD-Q6_K_XL + Dec-7 MTP (`--mtp-from`). Swift Q4_K_XL — файнтюн и поддерживаемая опция. Второй сплит Qwen4 хранит только таблицу токенов по слоям (PLE); её можно задать через `--ple FILE`.

## Быстрый старт

```bash
export DATA=/data
export MODELS=$DATA/models
export Q6=Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
export MTP=mtp-Qwen4-35B-A3B-Q8_0.gguf
make -j12
./build/q4/q4 gen --model $Q6 --mtp-from $MTP -p "Explain attention."
./build/orinfer $MODELS/Inkling-2-Mini-UD-IQ4_XS.gguf gen -p "Write a haiku about the sea."
./build/g4/g4_full gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4 serve --model $Q6 --mtp-from $MTP --spec adaptive --ctx 32768
make -f engine/mistral5/Makefile -j12
./build/nc/nc --model $MODELS/m5_nano.m5pk --patch $MODELS/m5_nano_q6sel.patch --ctx 262144 --tokens prompt.ids --gen 32 --mode auto --mtp-prompt
./build/nc/nc --model $MODELS/unsloth-q4/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --mtp $MODELS/unsloth-q4/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --ctx 131072 --tokens prompt.ids --gen 32 --mode auto
bash tools/q4/make_bundle.sh
python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
bash /mnt/ssd/pi-agx/start-qwen4.sh
```

Корень данных — `/data`. Бандл отдаёт Qwen4 с картинками на порту 8105. Скрипт Pi запускает HTTP-сервер Qwen4 на порту 8107; `/mnt/ssd/pi-agx/stop-qwen4.sh` останавливает его. API и конфиг сервера — в `serve/README.md` и `tools/q4/serve/`.

## Спека и контекст

- Все пять движков проверяют черновики целыми строками: greedy — бит-в-бит, sampled — то же распределение.
- NemoChonk MTP: фиксированная глубина 1 даёт +3–8% на промптах с высокой приёмкой. `--mode auto` выбирает глубину. Greedy-спека бит-в-бит равна обычной. T>0 использует точное rejection-сэмплирование. Адаптивный T>0 выбирает точный обычный сэмплинг, потому что проверка черновиков медленнее. `--smpcheck` проходит с TV 0.0060 при top-k 32.
- MTP unsloth UD-Q4_K_XL загружается через `--mtp` (Q8_0 или BF16). Greedy d1-3 и auto дают 32/32 бит-в-бит; `--smpcheck --top-k 32` проходит с TV 0.00466.
- MTP: онлайн-EMA и пороги (greedy cap 6/0.74, T>0 cap 6/0.60), 2-битный экран (Q6_K и Q8_0), ранжированная голова 40 960, суффикс/n-gram, DFlash2 (`--drafter dflash2`, только greedy), сэмплирование черновиков с температурой цели.
- F16 KV до 262 144; `--kv fp8` и 1M (KV 1.65 GiB на 131k); prefix cache (`--prefix-memory-gib`); indexer-off до 2048; `--prefill-int8`, `--vi8`, `--kv fp8` — opt-in с KLD (+0.046 / +0.027 / +0.00011).
- Контекст NemoChonk ограничен памятью. KV и ключи индексатора стоят 23 040 Б/токен (22.5 КиБ): 8 слоёв внимания + 1 слой MTP, в каждом K 256 float, V 256 float и ключ индексатора 128 float (2 560 Б). Фиксированное состояние: GDN 31.7 МБ, 3 строки снимков MTP 95 МБ, буферы prefill 1.48 GiB (1.65 GiB с `--mtp-prompt`). Арена Q6sel — 50.50 GiB из 61.4 GiB. Передайте `--ctx N`. Для Q6sel максимальный контекст — 262144 (256k); KV на 256k — 6.04 ГБ. На 256k свободно 3.245 GiB после состояния, VmHWM 59.03 ГБ. Потолок памяти — около 310k токенов; 512k не помещается. Арена unsloth UD-Q4_K_XL — 51.29 GiB с MTP Q8_0; проверенный максимум — 128k (`--ctx 131072`). 160k и 192k срабатывают на порог memguard; 256k не помещается.
- Ограничения: одна плата AGX Orin 64 GB (sm_87), dev preview, не контейнер, одна модель на процесс, QSA prefill квадратичен на глубине.
- Контекст Q6sel Mistral 5 Nano ограничен памятью. Максимум — 256k (`--ctx 262144`); 512k не помещается. Длинный prefill на 256k пересекает порог memguard 2.5 ГБ; длинный prefill 32k проверен на 192k (`--ctx 196608`). Длинные prefill замедляются при большом `--ctx`, потому что буфер оценок уменьшает чанк.
- Контекст unsloth UD-Q4_K_XL ограничен 128k (`--ctx 131072`). 160k и 192k пересекают порог memguard 2.5 ГБ; потолок длинного prefill — около 155–160k.

## Документация

- [README.md](README.md) — полная английская версия.
- [docs/benchmarks.md](docs/benchmarks.md) — старые таблицы, first-release сравнение, сноски и воспроизведение.
- [docs/agentic-tests.md](docs/agentic-tests.md) — тесты по 75 минут; [docs/demos.md](docs/demos.md) — скриншоты.
- [STATUS.md](STATUS.md), [DESIGN.md](DESIGN.md), [PROFILE.md](PROFILE.md), `engine/*/STATUS*.md` — состояние, дизайн, профилирование. [engine/mistral5/STATUS.md](engine/mistral5/STATUS.md) — Mistral 5 Nano.
