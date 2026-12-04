# orinfer — русская версия

Полная документация — в [README.md](README.md) (английский).

orinfer — движок вывода на C++/CUDA с нуля для четырёх MoE-моделей на одной **Jetson AGX Orin 64 ГБ**
(JetPack 7.2 / L4T R39.2, CUDA 13.2, sm_87): **Inkling-2-Mini (26.4B)**, **GigaChat4-37B-A4B**,
**Ornith-1.5-35B-A3B** и **Qwen4-35B-A3B**. Без PyTorch и TensorRT: GGUF-веса, свои CUDA-ядра, CUDA-граф на весь токен,
тензоркорный префилл и lossless-спекулятивное декодирование. Есть HTTP-сервер с OpenAI/Anthropic API и веб-чат.

Против llama.cpp на этой же машине и тех же файлах: декод в 1.5–2.2 раза быстрее, префилл в 1.6–1.9 раза
(таблицы по глубинам — в README.md). Qwen4-35B-A3B (UD-Q4_K_XL): декод 45.3–45.6 против 31.4 т/с, с MTP 58.6 против
43.1, префилл 1 155 против 663 т/с на 1k; на 65k декод 42.9 против 27.7 (с MTP 53.5 против 36.9), на 256k 38.7 против
21.3 (с MTP 49.7 против 32.0), префилл на 256k 677 против 589 т/с; картинки поддерживаются.

## Быстрый старт

```bash
export DATA=/data            # корень данных; модели — в $DATA/models
export MODELS=$DATA/models

make -j12                                             # все четыре модуля
make -f engine/inkling/Makefile    -j12               # Inkling  -> build/orinfer
make -f engine/gigachat4/Makefile  -j12 all full      # GigaChat -> build/g4/g4_full
make -f engine/ornith/Makefile     -j12 all           # Ornith   -> build/orn/orn
make -f engine/qwen4/Makefile      -j12               # Qwen4    -> build/q4/q4

./build/g4/g4_full gen --model $MODELS/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf --raw -p "def fact(n):" -n 128
./build/orn/orn     gen --model $MODELS/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf -p "Explain attention."
./build/q4/q4       gen --model $MODELS/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -p "Explain attention."
```

У `orinfer` первый аргумент — путь к GGUF-модели; у `g4`/`orn`/`q4` первым идёт режим (`gen`), а модель задаётся `--model`. Память: GigaChat4 Q4 ~28 ГБ, FP8 ~44 ГБ;
Ornith Q4 ~24 ГБ, FP8 ~41 ГБ; Inkling ~21 ГБ; Qwen4 ~28 ГБ.

## Модели и сборка

| Модель | Модуль | Веса (в `$MODELS`) | Сборка | Бинарник |
|---|---|---|---|---|
| Inkling-2-Mini | `engine/core/` + `engine/inkling/` | `Inkling-2-Mini-UD-IQ4_XS.gguf` (по умолчанию), `...AD-Q4_K.gguf` | `make -f engine/inkling/Makefile -j12` | `build/orinfer` |
| GigaChat4-37B-A4B | `engine/gigachat4/` | `gigachat4/...Q4_K_M.gguf`, `gigachat4-fp8-gguf/...FP8-native.gguf` | `make -f engine/gigachat4/Makefile -j12 all full` | `build/g4/g4_full` |
| Ornith-1.5-35B-A3B | `engine/ornith/` | `ornith-1.5-35b-a3b/...Q4_K_M.gguf`, `ornith-1.5-35b-a3b-fp8-gguf/...FP8-native.gguf` | `make -f engine/ornith/Makefile -j12 all` | `build/orn/orn` |
| Qwen4-35B-A3B | `engine/qwen4/` | `qwen4-35b-a3b/...UD-Q4_K_XL-00001-of-00002.gguf` (+ второй файл) | `make -f engine/qwen4/Makefile -j12` | `build/q4/q4` |

## Спека

Все четыре движка проверяют черновики целыми строками, поэтому текст **не может измениться** относительно обычного
декода (жадно — бит-в-бит; с температурой — то же распределение). Драфтеры: у Inkling — DSpark (и DFlash2/lookup
на ветке `develop`), у GigaChat4, Ornith и Qwen4 — собственная MTP-голова. У GigaChat кэш MTP заливается по промпту
через chunk-путь, а гейт амортизирует этот разовый платёж на весь запрос, поэтому на длинном промпте при
короткой генерации спекуляция выключается.

Qwen4 запускается бандлом на порту 8105 (с картинками): `bash tools/q4/make_bundle.sh`, затем
`python3 BUNDLE/serve/run_server.py --config BUNDLE/q4serve.json`.

## Данные и общие правила

Все пути в командах и конфигах предполагают корень данных **`/data`**. Если модели лежат в другом месте —
симлинк: `sudo ln -s /path/to/models-root /data`.

Замеры сняты на простое, с `jetson_clocks` и эксклюзивным GPU. Если на машине идут другие задачи —
сериализуй загрузки моделей сам (достаточно `flock` вокруг команды).

## Скриншоты тестов

Четыре локальные модели через DeepSeek Harness (headless, полный доступ к машине, по одному прогону; лошадь Qwen4 —
со второго прогона, см. `docs/bench/browser-os/README.md`). Каждая
написала одностраничную «Browser OS» (таскбар, часы, меню Start, заметки с localStorage, калькулятор, Paint,
перетаскиваемые окна) и низкополигональную сцену галопирующей лошади на three.js.

**Browser OS** — в Paint нарисованы «LocalLama» и сердечко:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/browser-os/inkling-2-mini.png" width="420"> | <img src="docs/bench/browser-os/gigachat4.png" width="420"> | <img src="docs/bench/browser-os/ornith.png" width="420"> | <img src="docs/bench/browser-os/qwen4.png" width="420"> |

**Лошадь** — three.js, низкополигональная, бесшовный цикл, тени, орбитальная камера:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="docs/bench/horse/inkling-2-mini.png" width="420"> | <img src="docs/bench/horse/gigachat4.png" width="420"> | <img src="docs/bench/horse/ornith.png" width="420"> | <img src="docs/bench/horse/qwen4.png" width="420"> |

## Документация

- `README.md` — полная английская версия (модели, сборка, сервер, таблицы замеров, оговорки).
- `STATUS.md`, `engine/*/STATUS*.md` — состояние по модулям и замеры.
- `DESIGN.md`, `PROFILE.md` — устройство движка и профилирование.
