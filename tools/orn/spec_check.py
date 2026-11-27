#!/usr/bin/env python3
"""Speculative decoding checks through the engine's JSON-lines protocol (no HTTP): for every prompt of
tools/orn/spec_prompts.txt and temperature, a plain run (speculation off) and two speculative runs with the same seed.
Greedy: plain text == speculative text. Sampled: the two speculative runs give the same text. Decode tok/s per mode
from the done event, speculation statistics from its "spec" field.
Usage: spec_check.py MODEL OUT.json [--temps 0,0.5,1] [--n 256] [--engine build/orn/orn] [engine args after --]"""
import json, subprocess, sys, time

def prompts(path):
    out, name, think, buf = [], None, False, []
    for line in open(path, encoding="utf-8"):
        if line.startswith("=== "):
            if name: out.append((name, think, "".join(buf).strip()))
            h = line[4:].strip(); think = h.endswith(" think"); name = h.split()[0]; buf = []
        else:
            buf.append(line)
    if name: out.append((name, think, "".join(buf).strip()))
    return out

def chat(user, think):
    s = "<|im_start|>user\n" + user + "<|im_end|>\n"
    return s + ("<|im_start|>assistant\n<think>\n" if think else "<|im_start|>assistant\n<think>\n\n</think>\n\n")

def main():
    a = sys.argv[1:]
    extra = []
    if "--" in a: i = a.index("--"); extra = a[i + 1:]; a = a[:i]
    opt = {"--temps": "0,0.5,1", "--n": "256", "--engine": "build/orn/orn"}
    for k in list(opt):
        if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
    model, outp = a[0], a[1]
    temps = [float(x) for x in opt["--temps"].split(",")]
    eng = subprocess.Popen([opt["--engine"], model, "serve", "--spec", "auto", "--ctx", "8192"] + extra, stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True, bufsize=1)
    def recv():
        while True:
            line = eng.stdout.readline()
            if not line: raise SystemExit("engine exited")
            ev = json.loads(line)
            if ev.get("ev") == "error": raise SystemExit("engine error: " + line)
            return ev
    while recv().get("ev") != "ready": pass
    n_id = [0]
    def gen(text, T, spec, hs=True):
        n_id[0] += 1
        r = {"op": "generate", "id": str(n_id[0]), "input": [{"text": text}], "max_tokens": int(opt["--n"]), "temperature": T,
             "seed": 11, "ignore_eos": True, "speculation": spec, "head_screen": hs}
        if T > 0: r.update({"top_p": 0.95, "top_k": 40})
        eng.stdin.write(json.dumps(r) + "\n"); eng.stdin.flush()
        toks = []
        while True:
            ev = recv()
            if ev["ev"] == "tok": toks.append(ev["t"])
            elif ev["ev"] == "done": return toks, ev
    rows, bad = [], 0
    for name, think, user in prompts("tools/orn/spec_prompts.txt"):
        text = chat(user, think)
        for T in temps:
            t_off, d_off = gen(text, T, "off")
            t_a, d_a = gen(text, T, "auto")
            t_b, d_b = gen(text, T, "auto")
            ref_ok = True
            if T == 0:   # the full head as reference for greedy (the screened head must not change a token)
                t_ref, _ = gen(text, T, "off", False)
                ref_ok = t_ref == t_off
            ok = (t_off == t_a and ref_ok) if T == 0 else (t_a == t_b)
            bad += not ok
            row = {"task": name, "T": T, "ok": ok, "plain_tps": d_off["decode_tps"], "spec_tps": d_a["decode_tps"], "spec_tps2": d_b["decode_tps"],
                   "spec": d_a.get("spec"), "n": len(t_a), "same_as_plain": t_off == t_a}
            rows.append(row)
            sp = d_a.get("spec") or {}
            print(f"{name:12s} T={T:.1f} {'ok ' if ok else 'BAD'} plain {d_off['decode_tps']:6.2f} spec {d_a['decode_tps']:6.2f} "
                  f"tpr {sp.get('tokens_per_round', 0):.3f} acc {sp.get('accept_rate', 0):.3f} rounds {sp.get('rounds', 0)} plain_steps {sp.get('plain_steps', 0)}",
                  flush=True)
    for T in temps:
        r = [x for x in rows if x["T"] == T]
        p = sum(x["n"] for x in r) / sum(x["n"] / x["plain_tps"] for x in r)
        s = sum(x["n"] for x in r) / sum(x["n"] / x["spec_tps"] for x in r)
        print(f"T={T:.1f}: plain {p:.2f} -> speculative {s:.2f} tok/s ({s / p:.3f}x); {sum(not x['ok'] for x in r)} mismatches")
    json.dump(rows, open(outp, "w"), indent=1)
    eng.stdin.write('{"op":"quit"}\n'); eng.stdin.flush()
    try: eng.wait(timeout=30)
    except Exception: eng.kill()
    print("RESULT:", "all checks passed" if bad == 0 else f"{bad} mismatches")
    sys.exit(1 if bad else 0)

main()
