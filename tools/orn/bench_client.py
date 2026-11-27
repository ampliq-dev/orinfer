#!/usr/bin/env python3
"""Task-set benchmark through the HTTP server: every prompt file x temperature x speculation (off / auto), decode tok/s
from the server's timings (predicted_per_second) and the speculation report. Greedy: the texts of off and auto must be
identical. Sampled: auto runs twice with the same seed (same text expected).
Usage: bench_client.py PORT OUT.json PROMPT_FILE... [--temps 0,0.5,1.0] [--max-tokens 256]"""
import json, sys, time, urllib.request

def post(port, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def main():
    args = sys.argv[1:]
    temps, maxt = [0.0, 0.5, 1.0], 256
    if "--temps" in args:
        i = args.index("--temps"); temps = [float(x) for x in args[i + 1].split(",")]; del args[i:i + 2]
    if "--max-tokens" in args:
        i = args.index("--max-tokens"); maxt = int(args[i + 1]); del args[i:i + 2]
    port, out, files = int(args[0]), args[1], args[2:]
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5); break
        except Exception:
            time.sleep(2)
    rows, bad = [], 0
    for fn in files:
        text = open(fn).read()
        name = fn.rsplit("/", 1)[-1].replace(".txt", "")
        for T in temps:
            res = {}
            runs = [("off", 0), ("auto", 0)] + ([("auto", 1)] if T > 0 else [])
            for mode, rep in runs:
                body = {"messages": [{"role": "user", "content": text}], "max_tokens": maxt, "temperature": T, "seed": 11,
                        "speculation": mode, "ignore_eos": True, "cache_prompt": False}
                if T > 0: body["top_p"] = 0.95
                r = post(port, body)
                tm = r.get("timings", {})
                msg = r["choices"][0]["message"]
                res[(mode, rep)] = (msg.get("content") or "") + "|" + (msg.get("reasoning_content") or "")
                sp = tm.get("speculation") or {}
                row = {"task": name, "temp": T, "speculation": mode, "rep": rep, "tokens": tm.get("predicted_n"),
                       "tok_s": tm.get("predicted_per_second"), "tokens_per_round": sp.get("tokens_per_round"),
                       "accept_rate": sp.get("accept_rate"), "plain_steps": sp.get("plain_steps")}
                rows.append(row)
                print(json.dumps(row), flush=True)
            if T <= 0 and res[("off", 0)] != res[("auto", 0)]:
                bad += 1; print(f"GREEDY TEXT DIFFERS: {name}", flush=True)
            if T > 0 and res[("auto", 0)] != res[("auto", 1)]:
                bad += 1; print(f"SAME-SEED TEXT DIFFERS: {name} T={T}", flush=True)
    json.dump({"rows": rows, "mismatches": bad}, open(out, "w"), indent=1)
    print(f"RESULT: {bad} mismatches", flush=True)

if __name__ == "__main__":
    main()
