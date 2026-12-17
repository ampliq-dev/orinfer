# orinfer — русская версия

orinfer — движок вывода на C++/CUDA для четырёх MoE-моделей на одной Jetson AGX Orin 64 ГБ. Система: JetPack 7.2, L4T R39.2, CUDA 13.2, sm_87. Модели: Inkling-2-Mini (26.4B), GigaChat4-37B-A4B, Ornith-1.5-35B-A3B и Qwen4-35B-A3B. Движок использует GGUF, собственные CUDA-ядра и CUDA-графы на весь токен, без PyTorch и TensorRT. Есть lossless-спекулятивное декодирование и HTTP-сервер с API OpenAI и Anthropic.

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

## Модели

| Модель | Веса в `$MODELS` | Память | Сборка | Бинарник |
|---|---|---|---|---|
| Inkling-2-Mini (26.4B MoE) | `Inkling-2-Mini-UD-IQ4_XS.gguf`, `...AD-Q4_K.gguf` | 21 ГБ | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B | `gigachat4/...Q4_K_M.gguf`, `gigachat4-fp8-gguf/...FP8-native.gguf` | 28 / 44 ГБ | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B | `ornith-1.5-35b-a3b/...Q4_K_M.gguf`, `...fp8-gguf/...FP8-native.gguf` | 24 / 41 ГБ | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B | `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`; опция Swift Q4_K_XL | 28 ГБ | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |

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
bash tools/q4/make_bundle.sh
python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json
bash /mnt/ssd/pi-agx/start-qwen4.sh
```

Корень данных — `/data`. Бандл отдаёт Qwen4 с картинками на порту 8105. Скрипт Pi запускает HTTP-сервер Qwen4 на порту 8107; `/mnt/ssd/pi-agx/stop-qwen4.sh` останавливает его. API и конфиг сервера — в `serve/README.md` и `tools/q4/serve/`.

## Спека и контекст

- Все четыре движка проверяют черновики целыми строками: greedy — бит-в-бит, sampled — то же распределение.
- MTP: онлайн-EMA и пороги (greedy cap 6/0.74, T>0 cap 6/0.60), 2-битный экран (Q6_K и Q8_0), ранжированная голова 40 960, суффикс/n-gram, DFlash2 (`--drafter dflash2`, только greedy), сэмплирование черновиков с температурой цели.
- F16 KV до 262 144; `--kv fp8` и 1M (KV 1.93 GiB на 131k); prefix cache (`--prefix-memory-gib`); indexer-off до 2048; `--prefill-int8`, `--vi8`, `--kv fp8` — opt-in с KLD (+0.046 / +0.027 / +0.00011).
- Ограничения: одна плата AGX Orin 64 GB (sm_87), dev preview, не контейнер, одна модель на процесс, QSA prefill квадратичен на глубине.

## Документация

- [README.md](README.md) — полная английская версия.
- [docs/benchmarks.md](docs/benchmarks.md) — старые таблицы, first-release сравнение, сноски и воспроизведение.
- [docs/agentic-tests.md](docs/agentic-tests.md) — тесты по 75 минут; [docs/demos.md](docs/demos.md) — скриншоты.
- [STATUS.md](STATUS.md), [DESIGN.md](DESIGN.md), [PROFILE.md](PROFILE.md), `engine/*/STATUS*.md` — состояние, дизайн, профилирование.
