# orinfer — русская версия

orinfer — движок вывода на C++/CUDA для пяти MoE-моделей на одной Jetson AGX Orin 64 ГБ. Система: JetPack 7.2, L4T R39.2, CUDA 13.2, sm_87. Модели: Inkling-2-Mini (26.4B), GigaChat4-37B-A4B, Ornith-1.5-35B-A3B, Qwen4-35B-A3B и Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, 95.2B всего / 6.7B активно). Первые четыре модели используют GGUF. Mistral 5 Nano использует свой формат M5PK: его собирает `m5_convert` из официальных safetensors Hugging Face. В движке собственные CUDA-ядра, CUDA-графы на весь токен, lossless-спекулятивное декодирование и HTTP-сервер с API OpenAI и Anthropic. PyTorch и TensorRT не используются.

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

## Модели

| Модель | Веса в `$MODELS` | Память | Сборка | Бинарник |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE) | `Inkling-2-Mini-UD-IQ4_XS.gguf`, `...AD-Q4_K.gguf` | 21 ГБ | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B | `gigachat4/...Q4_K_M.gguf`, `gigachat4-fp8-gguf/...FP8-native.gguf` | 28 / 44 ГБ | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B | `ornith-1.5-35b-a3b/...Q4_K_M.gguf`, `...fp8-gguf/...FP8-native.gguf` | 24 / 41 ГБ | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; опция Swift Q4_K_XL | 28 ГБ | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |
| Mistral 5 Nano / NemoChonk (95.2B MoE, 6.7B активно) | Официальные safetensors HF `NemoChonk-Nano-95B-A7B-Preview` -> свой `m5_convert` собирает `m5_nano.m5pk`; `m5_nano_q6sel.patch` | Полная 55.68 GiB / Q6sel 50.50 GiB | `make -f engine/mistral5/Makefile -j12` | `build/nc/nc` |

Пакеты Mistral 5 Nano используют M5PK с Q6_0 и Q8_0 по каждому тензору. Лоадер читает официальные safetensors или упакованный M5PK. Vision-башня вне рамок; Mistral 5 Nano — только текст.

Qwen4 — текущая основная работа: UD-Q6_K_XL + Dec-7 MTP (`--mtp-from`). Swift Q4_K_XL — файнтюн и поддерживаемая опция. Второй сплит Qwen4 хранит только таблицу токенов по слоям (PLE); её можно задать через `--ple FILE`.

## Быстрый старт

```bash
export DATA=/data
export MODELS=$DATA/models
export Q6=$DATA/torch-prefix/share/torch/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
export MTP=$DATA/torch-prefix/share/torch/models/mtp-Qwen4-35B-A3B-Q8_0.gguf
make -j12
./build/q4/q4 gen --model $Q6 --mtp-from $MTP -p "Explain attention."
./build/orinfer $MODELS/Inkling-2-Mini-UD-IQ4_XS.gguf gen -p "Write a haiku about the sea."
./build/g4/g4_full gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4 serve --model $Q6 --mtp-from $MTP --spec adaptive --ctx 32768
make -f engine/mistral5/Makefile -j12
./build/nc/nc --model $MODELS/m5_nano.m5pk --patch $MODELS/m5_nano_q6sel.patch --ctx 262144 --tokens prompt.ids --gen 32 --mode auto --mtp-prompt
bash tools/q4/make_bundle.sh
python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
bash /mnt/ssd/pi-agx/start-qwen4.sh
```

Корень данных — `/data`. Бандл отдаёт Qwen4 с картинками на порту 8105. Скрипт Pi запускает HTTP-сервер Qwen4 на порту 8107; `/mnt/ssd/pi-agx/stop-qwen4.sh` останавливает его. API и конфиг сервера — в `serve/README.md` и `tools/q4/serve/`.

## Спека и контекст

- Все пять движков проверяют черновики целыми строками: greedy — бит-в-бит, sampled — то же распределение.
- NemoChonk MTP: фиксированная глубина 1 даёт +3–8% на промптах с высокой приёмкой. `--mode auto` выбирает глубину. Greedy-спека бит-в-бит равна обычной. T>0 использует точное rejection-сэмплирование. Адаптивный T>0 выбирает точный обычный сэмплинг, потому что проверка черновиков медленнее. `--smpcheck` проходит с TV 0.0060 при top-k 32.
- MTP: онлайн-EMA и пороги (greedy cap 6/0.74, T>0 cap 6/0.60), 2-битный экран (Q6_K и Q8_0), ранжированная голова 40 960, суффикс/n-gram, DFlash2 (`--drafter dflash2`, только greedy), сэмплирование черновиков с температурой цели.
- F16 KV до 262 144; `--kv fp8` и 1M (KV 1.65 GiB на 131k); prefix cache (`--prefix-memory-gib`); indexer-off до 2048; `--prefill-int8`, `--vi8`, `--kv fp8` — opt-in с KLD (+0.046 / +0.027 / +0.00011).
- Контекст NemoChonk ограничен памятью. KV и ключи индексатора стоят 23 040 Б/токен (22.5 КиБ): 8 слоёв внимания + 1 слой MTP, в каждом K 256 float, V 256 float и ключ индексатора 128 float (2 560 Б). Фиксированное состояние: GDN 31.7 МБ, 3 строки снимков MTP 95 МБ, буферы prefill 1.48 GiB (1.65 GiB с `--mtp-prompt`). Арена Q6sel — 50.50 GiB из 61.4 GiB. Передайте `--ctx N`. Максимальный контекст: 262144 (256k); KV на 256k — 6.04 ГБ. На 256k свободно 3.245 GiB после состояния, VmHWM 59.03 ГБ. Потолок памяти — около 310k токенов; 512k не помещается.
- Ограничения: одна плата AGX Orin 64 GB (sm_87), dev preview, не контейнер, одна модель на процесс, QSA prefill квадратичен на глубине.
- Контекст Mistral 5 Nano ограничен памятью. Максимум — 256k (`--ctx 262144`); 512k не помещается. Длинный prefill на 256k пересекает порог memguard 2.5 ГБ; длинный prefill 32k проверен на 192k (`--ctx 196608`). Длинные prefill замедляются при большом `--ctx`, потому что буфер оценок уменьшает чанк.

## Документация

- [README.md](README.md) — полная английская версия.
- [docs/benchmarks.md](docs/benchmarks.md) — старые таблицы, first-release сравнение, сноски и воспроизведение.
- [docs/agentic-tests.md](docs/agentic-tests.md) — тесты по 75 минут; [docs/demos.md](docs/demos.md) — скриншоты.
- [STATUS.md](STATUS.md), [DESIGN.md](DESIGN.md), [PROFILE.md](PROFILE.md), `engine/*/STATUS*.md` — состояние, дизайн, профилирование. [engine/mistral5/STATUS.md](engine/mistral5/STATUS.md) — Mistral 5 Nano.
