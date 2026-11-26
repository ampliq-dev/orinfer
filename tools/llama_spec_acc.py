#!/usr/bin/env python3
"""Drafter acceptance in llama.cpp (unmodified, /data/llama.cpp): one llama-server per drafter, the same prompts,
greedy, fixed draft length. Reports per prompt the mean accepted length per verify step (incl. the bonus token) and
the acceptance rate per draft position, from the server's own per-request log lines.

  gpu-run model tools/llama_spec_acc.py --draft DFLASH2|DSPARK [--nmax 7,3] [--prompts code,essay,facts,@edit,...]
                                         [--n 256] [--temp 0] [--model ud|ad] [--port 8092] [--out FILE.json]
Prompts as in `orinfer M seval` (chat turn, thinking effort 0.0); @name = tools/spec_tasks/name.txt.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LL = "/data/llama.cpp/build/bin/llama-server"
MODELS = {"ud": "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "ad": "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"}
DRAFTS = {"DSPARK": ("/data/models/dspark-Inkling-2-Mini-Q8_0.gguf", "draft-dspark"),
          "DFLASH2": ("/data/models/dflash2-Inkling-2-Mini-Q8_0.gguf", "draft-dflash2")}
EVAL = {"essay": "Write a short essay about the history of the printing press and its effect on science.",
        "code": "Write a Python function that merges overlapping intervals, with a docstring and three unit tests.",
        "facts": "List ten facts about the planet Mars, one per line."}


def prompt_text(pid, effort="0.0"):
    user = open(os.path.join(REPO, "tools/spec_tasks", pid[1:] + ".txt")).read().rstrip("\n") if pid.startswith("@") else EVAL[pid]
    return ("<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>"
            "<|message_user|><|content_text|>" + user + "<|end_message|><|message_model|>")


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True, choices=sorted(DRAFTS))
    ap.add_argument("--nmax", default="7,3")
    ap.add_argument("--prompts", default="code,essay,facts")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--model", default="ud")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dpath, stype = DRAFTS[a.draft]
    log = f"/data/orinfer-develop-ref/llsrv_{a.draft}_{a.port}.log"
    cmd = [LL, "-m", MODELS[a.model], "-md", dpath, "--spec-type", stype, "-ngl", "99", "-ngld", "99", "-fa", "on",
           "-c", "8192", "--port", str(a.port), "--host", "127.0.0.1", "-np", "1", "-lv", "99"]
    if a.temp > 0:
        cmd += ["--spec-draft-sampling", "probabilistic"]
    lf = open(log, "w")
    srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    results = []
    try:
        for _ in range(600):
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200: break
            except Exception:
                if srv.poll() is not None: sys.exit("server exited, see " + log)
        for nmax in [int(x) for x in a.nmax.split(",")]:
            for pid in a.prompts.split(","):
                for seed in range(1, a.seeds + 1):
                    pos0 = os.path.getsize(log)
                    body = {"prompt": prompt_text(pid), "n_predict": a.n, "temperature": a.temp, "top_k": 0, "top_p": 1.0,
                            "min_p": 0.0, "seed": seed, "cache_prompt": False, "speculative.n_max": nmax, "speculative.n_min": 0}
                    t0 = time.time()
                    r = post(a.port, "/completion", body)
                    time.sleep(0.3)
                    with open(log) as f:
                        f.seek(pos0); txt = f.read()
                    m = re.search(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)", txt)
                    pp = re.search(r"acc per pos = \(([^)]*)\)", txt)
                    tm = r.get("timings", {})
                    rec = {"draft": a.draft, "model": a.model, "nmax": nmax, "prompt": pid, "seed": seed, "temp": a.temp,
                           "n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
                           "acc_rate": float(m.group(1)) if m else None, "accepted": int(m.group(2)) if m else None,
                           "drafted": int(m.group(3)) if m else None, "mean_len": float(m.group(4)) if m else None,
                           "per_pos": [float(x) for x in pp.group(1).split(",")] if pp and pp.group(1).strip() else None,
                           "text_head": r.get("content", "")[:80]}
                    results.append(rec)
                    print(json.dumps(rec), flush=True)
    finally:
        srv.terminate()
        try: srv.wait(30)
        except Exception: srv.kill()
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
