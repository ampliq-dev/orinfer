#!/usr/bin/env python3
"""Decode speed at deep contexts, speculation off vs auto, through the server (real engine, own port).

    /data/locks/gpu-run bench /data/venv/bin/python serve/tests/bench_deep.py --weights ud --tokens 8192,32768 \
        --tasks needle,prose --samples greedy,t1 [--ctx 140000] [--engine build/orinfer] [--out FILE]

The prompt is a synthetic warehouse log (`ctx/gen_doc.py`: lines of ~33 tokens, five secret-code needles) of about
--tokens tokens, followed by a task:
  needle  name the five codes (the model quotes from the context: drafts are accepted)
  prose   ignore the log and write an original story (free prose: drafts mostly rejected)
Per (depth, task) the prompt is prefilled once (the first request); every later request restores the server's prompt
checkpoint, so off and auto decode from the same state. Samples: greedy (one request per mode) and t1 (temperature 1,
top-k 0, top-p 1, seeds 1-3). Decode speed is the server's predicted_per_second. Prints one line per cell and writes
JSON (--out).
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
sys.path.insert(0, SERVE)
sys.path.insert(0, HERE)
import server  # noqa: E402
import bench_spec_server as bss  # noqa: E402

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18093"))   # ORINFER_TEST_PORT: another port when the default is taken


def warehouse(n):  # the generator of ctx/gen_doc.py (seed 7), without the question
    rnd = random.Random(7)
    cities = ["Казань", "Пермь", "Омск", "Тула", "Сочи", "Тверь", "Уфа", "Чита", "Курск", "Псков", "Томск", "Орёл"]
    names = ["Иванов", "Петрова", "Сидоров", "Кузнецова", "Смирнов", "Попова", "Волков", "Зайцева", "Морозов", "Лебедева"]
    goods = ["подшипники", "кабель", "фанера", "краска", "гвозди", "стекло", "цемент", "провод", "трубы", "плитка"]
    out = [f"Запись {i:06d}: склад {rnd.choice(cities)}, ответственный {rnd.choice(names)}, товар {rnd.choice(goods)}, "
           f"количество {rnd.randint(10, 9999)}, код партии {rnd.randint(100000, 999999)}." for i in range(1, n + 1)]
    for frac, nm, code in ((0.02, "Альфа", "7391-KX"), (0.25, "Дельта", "9034-PW"), (0.5, "Бета", "2846-QM"), (0.75, "Эпсилон", "6127-HB"),
                           (0.97, "Гамма", "5510-ZT")):
        out.insert(int(n * frac), f"ВАЖНО: секретный код проекта «{nm}» — {code}.")
    return "Журнал склада:\n" + "\n".join(out)


ASKS = {"needle": "Вопрос: назови секретные коды проектов «Альфа», «Дельта», «Бета», «Эпсилон» и «Гамма» из журнала выше. "
                  "Для каждого процитируй строку журнала целиком, затем дай ответ одной строкой.",
        "prose": "Ignore the log above. Write an original, whimsical story about a lighthouse keeper and a seagull, in English."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ud")
    ap.add_argument("--tokens", default="8192,32768")
    ap.add_argument("--tasks", default="needle,prose")
    ap.add_argument("--samples", default="greedy,t1")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--ctx", type=int, default=0, help="engine --ctx (default: largest depth + 2048)")
    ap.add_argument("--ckpts", type=int, default=2, help="engine --ckpts (prompt checkpoints; 2 = one per task)")
    ap.add_argument("--engine", help="engine binary (default: the config's)")
    ap.add_argument("--effort", type=float, default=0.2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    depths = [int(x) for x in a.tokens.split(",")]
    ctx = a.ctx or (max(depths) + 2048)
    scr = os.path.join(os.path.dirname(SERVE), ".scratch")
    os.makedirs(scr, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": a.weights, "engine": a.engine})
    args = list(cfg["engine_args"])
    args[args.index("--ctx") + 1] = str(ctx)
    args[args.index("--ckpts") + 1] = str(a.ckpts)
    cfg["engine_args"] = args
    cfg["log"] = os.path.join(scr, "bench_deep.log")
    cfg["engine_log"] = os.path.join(scr, "bench_deep_engine.log")
    bss.PORT = PORT
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    app.start()
    out = {"weights": cfg["weights"], "ctx": ctx, "engine": cfg["engine"], "cells": {}}
    try:
        if not app.engine.wait_ready(600):
            raise SystemExit("engine did not start")
        out["spec_mib"] = app.engine.ready_info.get("spec_mib")
        bss.stream({"messages": [{"role": "user", "content": "Warm-up: say OK."}], "max_tokens": 32, "temperature": 0, "reasoning_effort": "low"})
        for d in depths:
            lines = max(10, int(d / 33.4))
            for _ in range(4):  # adjust the line count to the measured token count
                text = warehouse(lines)
                n = len(app.engine.tokenize([{"text": text}]))
                if abs(n - d) < 200:
                    break
                lines = max(10, int(lines * (d - 120) / n))
            for task in a.tasks.split(","):
                msgs = [{"role": "user", "content": text + "\n\n" + ASKS[task]}]
                for smp in a.samples.split(","):
                    kws = [dict(temperature=0)] if smp == "greedy" else [dict(temperature=1.0, top_k=0, top_p=1.0, seed=int(s)) for s in a.seeds.split(",")]
                    offs, autos = [], []
                    for kw in kws:
                        offs.append(bss.stream(dict(kw, messages=msgs, max_tokens=a.max_tokens, reasoning_effort=a.effort, speculation="off")))
                        autos.append(bss.stream(dict(kw, messages=msgs, max_tokens=a.max_tokens, reasoning_effort=a.effort, speculation="auto")))
                    to = statistics.mean(r["timings"]["predicted_per_second"] for r in offs)
                    ta = statistics.mean(r["timings"]["predicted_per_second"] for r in autos)
                    worst = min(ra["timings"]["predicted_per_second"] / ro["timings"]["predicted_per_second"] for ro, ra in zip(offs, autos))
                    key = "%d %s %s" % (d, task, smp)
                    out["cells"][key] = {"prompt_tokens": offs[0]["usage"]["prompt_tokens"], "off": [bss.row(r) for r in offs], "auto": [bss.row(r) for r in autos],
                                         "off_tok_s": round(to, 2), "auto_tok_s": round(ta, 2), "speedup": round(ta / to, 4), "worst_pair": round(worst, 4)}
                    print(key, "prompt %d: off %.2f auto %.2f speedup %.4f (worst pair %.4f) prefill %.1f tok/s (%s)" % (
                        offs[0]["usage"]["prompt_tokens"], to, ta, ta / to, worst, offs[0]["timings"]["prompt_per_second"], offs[0]["timings"]["cache_source"]),
                        json.dumps([bss.row(r) for r in autos]), flush=True)
    finally:
        app.shutdown()
        srv.shutdown()
        srv.server_close()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
