# Muse Glimmer 1.5 30B: гибрид Orin + RTX 3080 (экспериментально)

Статус: **рабочий proof of concept в `main`**. Обычный одноGPU-путь не
изменён. ДвухGPU-режим поддерживает target-модель Muse (плотная, Q4_K_XL,
текст), **plain greedy**, без DFlash2-драфтера, сэмплирования и сервера.

## Почему именно Muse

Muse — плотный трансформер 29.6B. Каждый токен читает все 52 слоя,
14.597 GiB весов; на Orin это ~8.4 ток/с. RTX 3080 через OCuLink имеет
существенно более высокие память/вычисления на слой, а 9.65 GiB VRAM
вмещают большую часть модели. У MoE (Qwen4-35B-A3B, Mistral 5 Nano) на токен
активна лишь малая доля весов, поэтому статический перенос слоёв даёт меньше.
Подробное сравнение кандидатов и roofline — в экспериментальном репозитории
`orinfer-egpu/docs/MODEL-SELECTION.md`.

## Раскладка

Проверенная граница: **`--egpu-split 20`**.

| Worker | Устройство | Что держит и считает |
|---|---|---|
| prefix | Orin iGPU, `nvgpu` | token embedding + слои **0–19**; 5.777 GiB компактной арены; KV-состояние этих слоёв |
| suffix | RTX 3080, openrm | слои **20–51** + output head/norm; 8.820 GiB арены; KV-кэш и RoPE-кольца своих слоёв |

После загрузки и захвата CUDA-графа на 3080 свободно **0.237 GiB из
9.646 GiB** — следующий слой (+0.254 GiB) уже не помещается. На Orin
свободно ~52.6 GiB. На 3080 считаются и обновляются KV-кэши его слоёв;
однако буферы состояния пока выделяются под полную модель (NL=52), то есть
их объём по диапазону ещё не оптимизировался.

На один decode-шаг Orin передаёт RTX float32 вектор скрытого состояния
`x[E]`, E=6656 (26 КиБ). Для prefill передаётся `[T,E]` чанками до 512
токенов (13.6 МБ на чанк). Больше на границе ничего не пересылается:
веса, KV и state остаются на своих GPU.

## Что изменено в движке

- `engine/muse/muse_engine.h/.cu`: `Engine` получил `[first_layer,last_layer)`,
  `external_x`, `skip_head`; `enqueue_forward` и `capture_decode` стали
  range-aware. Обычные значения по умолчанию — весь диапазон `[0,52)` и
  прежний путь.
- Селективный загрузчик читает в VRAM только тензоры выбранных слоёв и
  (для suffix) output head/norm. Префикс загружает embedding + свои слои.
  Обычный режим по-прежнему загружает весь data-region.
- `engine/muse/muse_egpu.cu`: два AF_UNIX worker-протокола (шаг, chunked
  prefill, reset, optional full logits). Состояние KV коммитится в том
  worker-процессе, который его посчитал.
- `engine/muse/muse.cu`: новые служебные режимы `tokenize` и `egpu-worker`.
  Последний принимает `--egpu-role prefix|suffix --egpu-socket PATH
  --egpu-split K --ctx N --model M`.
- `engine/muse/Makefile`: при стандартном `ARCH=sm_87` собирается fatbin
  `sm_87 + sm_86`; явный другой `ARCH=...` сохраняет старое поведение.
- `tools/egpu_muse.py`: запускает prefix локально, suffix через `dgpu-run`
  (openrm + приватные UVM-узлы), гоняет greedy-генерацию и пишет JSON/logs.

## Сборка и запуск

```bash
make -f engine/muse/Makefile -j6

python3 tools/egpu_muse.py \
  --binary build/muse/muse \
  --prompt 'The capital of France is' \
  --ctx 4096 --split 20 --gen 32 \
  --log-dir /mnt/ssd/egpu-exp/logs/muse-demo
```

Драйвер openrm на 3080 должен быть уже включён, `/usr/local/sbin/dgpu-run`
установлен (см. bring-up в `orinfer-egpu`). Обычный одноGPU `muse gen ...`
не требует ничего из этого. В логах worker-процессов должны быть строки
`MUSE EGPU prefix ready device=Orin ... layers=[0,20)` и
`MUSE EGPU suffix ready device=NVIDIA GeForce RTX 3080 ... layers=[20,52)`.

`--prompt` токенизируется режимом `muse tokenize`; для точных сравнений
можно подать `--tokens file.i32`. Поддержан только plain target без DFlash2;
`--gen` всегда выдаёт ровно N greedy-токенов, EOG не останавливает.

## Измерения 26.12.2026

MAXN + `jetson_clocks`, Muse Q4_K_XL, `ctx=4096`, exclusive GPU, один и тот же
бинарник `build/muse/muse`. Baseline — штатный одноGPU Orin; hybrid —
`--split 20`.

| Что | Orin-only | Orin + RTX 3080 | Изменение |
|---|---:|---:|---:|
| Decode, 32 токена после prompt-6 | 3794.9 мс = 122.42 мс/шаг = **8.43 т/с CLI** | 2462.9 мс = 79.448 мс/шаг = **12.99 т/с CLI** | **+54.1 % т/с, −35.1 % задержки шага** |
| Decode, 16 токенов после prompt-1k | 1854.6 мс = 123.64 мс/шаг = **8.63 т/с CLI** | 1208.5 мс = 80.563 мс/шаг = **13.24 т/с CLI** | **+53.4 % т/с** |
| Prefill prompt-6 | 224.9 мс = 26.67 т/с | 127.1 мс = 47.21 т/с | **+77 % т/с** |
| Prefill prompt-1024 | 3424.3 мс = 299.04 т/с | 2171.0 мс = 471.66 т/с | **+57.7 % т/с** |

В hybrid split20 среднее время шага: prefix (Orin+IPC) **45.70 мс**,
suffix (RTX 3080+IPC) **33.75 мс**. Это 79.45 мс суммарно против
122.42 мс на одноGPU Orin. Для сравнения split28 (24 слоя на 3080, 7.806 GiB
prefix / 6.791 GiB suffix) дал 90.56 мс/шаг; split20 использует оставшуюся
VRAM 3080 лучше.

### Корректность

- prompt-6, 32 greedy-токена: **32/32 совпали** с одноGPU-прогоном того же
  бинарника.
- prompt-1024, 16 greedy-токенов: **16/16 совпали**.
- После правок обычный режим `muse gen --no-spec` на полной модели дал те же
  32 токена и то же время (в пределах 0.03 %), что исходный бинарник.
- Worker-логи подтверждают реальные устройства: prefix Orin cc8.7
  pci0000:00:00, suffix NVIDIA GeForce RTX 3080 cc8.6 pci0005:01:00.

## Очень важное ограничение

Встроенный в orinfer **DFlash2-драфтер на Orin** уже ускоряет этот же
короткий Muse-промпт: на 32 greedy-токена получено **59.77 т/с**
(3 раунда, 10.67 токена/раунд, accept 0.659). Это по-прежнему быстрее
нашего hybrid **plain** 12.99 т/с. Следовательно:

- по сравнению с **обычным** Muse eGPU даёт большой выигрыш: +54 % decode,
  +58–77 % prefill;
- чтобы сделать гибрид абсолютно лучшим режимом Muse, нужно перенести/сочетать
  DFlash2 verify и feature taps с двумя GPU — эта работа не сделана;
- текущий hybrid проверен для plain greedy target и `ctx<=4096`.

Сырые логи и roofline-сравнение с Qwen4: соседний экспериментальный
репозиторий `orinfer-egpu/docs/MODEL-SELECTION.md`.
