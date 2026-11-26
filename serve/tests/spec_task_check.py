#!/usr/bin/env python3
"""The task prompts of tools/spec_tasks (edit, quote, json, summary) through the real HTTP server: "speculation"
"auto" (drafter + lookup drafting) vs "off" at temperature 0 must return identical text, usage and finish. Also an
image followed by a document the model is asked to quote (lookup drafting next to image rows) and a second turn that
repeats the first answer's text (lookup over the conversation). Reports the lookup share of the rounds.

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/spec_task_check.py [--weights ud|ad] [--engine BIN]

Starts its own server + engine on 127.0.0.1:18083 (logs under .scratch/). Writes .scratch/spec_task_<weights>.json.
"""
import argparse, base64, json, os, sys, threading, time
import http.client

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
ROOT = os.path.dirname(SERVE)
sys.path.insert(0, SERVE)
import server  # noqa: E402

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18083"))   # ORINFER_TEST_PORT: another port when the default is taken
SCR = os.path.join(ROOT, ".scratch")
IMG = "/data/orinfer-vision-ref/img/chart.png"
REPORT = []


def req(method, path, body=None, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def chat(messages, mode, max_tokens=512):
    body = {"messages": messages, "temperature": 0, "reasoning_effort": "low", "max_tokens": max_tokens, "speculation": mode,
            "cache_prompt": False}
    st, b = req("POST", "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError("%s %s" % (st, b))
    return b


def msg(b):
    m = b["choices"][0]["message"]
    return (m.get("reasoning_content") or "", m.get("content") or "", b["choices"][0]["finish_reason"], b["usage"]["completion_tokens"],
            b["usage"]["prompt_tokens"])


def spec(b):
    s = b["timings"].get("speculation") or {}
    return "rounds %d (lookup %d) tok/round %.2f acc %.2f plain %d, %.1f tok/s" % (
        s.get("rounds", 0), s.get("lookup_rounds", 0), s.get("tokens_per_round", 0), s.get("accept_rate", 0), s.get("plain_steps", 0),
        b["timings"].get("predicted_per_second", 0))


def show(name, ok, detail):
    print("%-4s %-34s %s" % ("OK" if ok else "FAIL", name, detail), flush=True)
    REPORT.append({"case": name, "ok": bool(ok), "detail": detail})


def same(name, a, b):
    ma, mb = msg(a), msg(b)
    show(name, ma == mb, "%s; finish %s, completion %d, prompt %d | off %.1f tok/s | auto: %s" % (
        "identical" if ma == mb else "DIFFER", ma[2], ma[3], ma[4], a["timings"].get("predicted_per_second", 0), spec(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ud")
    ap.add_argument("--engine", help="engine binary (default: the config's)")
    args = ap.parse_args()
    os.makedirs(SCR, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": args.weights,
                                                                    "engine": args.engine})
    cfg["log"] = os.path.join(SCR, "spec_task.log")
    cfg["engine_log"] = os.path.join(SCR, "spec_task_engine.log")
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t0 = time.time()
    app.start()
    try:
        while time.time() - t0 < 300:
            st, h = req("GET", "/health")
            if st == 200 and h.get("loaded"):
                break
            time.sleep(1)
        tasks = os.path.join(ROOT, "tools", "spec_tasks")
        for t in ("edit", "quote", "json", "summary"):
            u = [{"role": "user", "content": open(os.path.join(tasks, t + ".txt")).read().rstrip("\n")}]
            same("task " + t, chat(u, "off"), chat(u, "auto"))
        # an image, then a document to quote: lookup drafts start right after the image rows
        img = base64.b64encode(open(IMG, "rb").read()).decode()
        doc = open(os.path.join(tasks, "heldout_quote.txt")).read().rstrip("\n")
        u = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                                          {"type": "text", "text": "First say in one sentence what the image shows. Then: " + doc}]}]
        same("image + quote", chat(u, "off"), chat(u, "auto"))
        # second turn that asks to repeat the first answer
        u = [{"role": "user", "content": "Write a short paragraph about the history of tea."}]
        a1 = chat(u, "off", 300)
        u2 = u + [{"role": "assistant", "content": a1["choices"][0]["message"]["content"]},
                  {"role": "user", "content": "Repeat your paragraph word for word, then add one more sentence."}]
        same("turn 2 repeats turn 1", chat(u2, "off"), chat(u2, "auto"))
    finally:
        app.shutdown()
        srv.shutdown()
    ok = all(r["ok"] for r in REPORT)
    json.dump(REPORT, open(os.path.join(SCR, "spec_task_%s.json" % args.weights), "w"), indent=1)
    print("%d / %d passed" % (sum(r["ok"] for r in REPORT), len(REPORT)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
