#!/usr/bin/env python3
"""First-draft catch-up at a long prompt, through the engine's line protocol: a prompt of N tokens (TEXT_FILE's ids
repeated) is prefilled with "speculation": "off" and 16 generated tokens; then the same prompt again (reused from the
end-of-prompt checkpoint) with 16 tokens under "off" and under "k1" (the first round must first fill the MTP cache over
the whole prompt). catch-up ~= decode_s(k1) - decode_s(off) + (time saved by speculation on 16 tokens, small).
Usage: catchup.py OUT.json TEXT_FILE N -- ENGINE ARGV...   (run with the model loaded; engine with --ctx >= N + 64)"""
import json, subprocess, sys, time


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    eng = argv[cut + 1:]
    out, text_file, N = argv[0], argv[1], int(argv[2])
    p = subprocess.Popen(eng, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out + ".engine.log", "w"), text=True, bufsize=1)

    def send(o):
        p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

    def recv(ev, toks=None):
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit("engine exited")
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if toks is not None and o.get("ev") == "tok":
                toks.append(o["t"])
            if o.get("ev") == ev:
                return o
            if o.get("ev") == "error":
                raise SystemExit("engine error: %s" % o)

    recv("ready")
    send({"op": "tokenize", "rid": "t", "text": open(text_file, encoding="utf-8").read()})
    base = recv("tokens")["ids"]
    ids = (base * (N // max(1, len(base)) + 1))[:N]
    res = []
    for name, mode in (("prefill_off", "off"), ("reuse_off", "off"), ("reuse_k1", "k1"), ("reuse_off2", "off"), ("reuse_k1b", "k1"), ("reuse_auto", "auto")):
        t0 = time.time()
        send({"op": "generate", "id": name, "input": [{"ids": ids}], "max_tokens": 16, "temperature": 0, "speculation": mode, "ignore_eos": True})
        toks = []
        d = recv("done", toks)
        r = {"run": name, "wall_s": round(time.time() - t0, 3), "reused": d.get("reused"), "prefill_s": d.get("prefill_s"),
             "decode_s": d.get("decode_s"), "gen": d.get("gen_tokens"), "spec": d.get("spec"), "ids": toks}
        res.append(r)
        print(json.dumps(r), flush=True)
    send({"op": "quit"})
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    by = {r["run"]: r for r in res}
    cu = by["reuse_k1"]["decode_s"] - by["reuse_off"]["decode_s"]
    same = {a: by[a]["ids"][:16] == by["reuse_off"]["ids"][:16] for a in ("reuse_k1", "reuse_k1b")}
    summary = {"prompt_tokens": N, "catchup_s_estimate": round(cu, 3), "greedy_off_eq": dict(same, reuse_auto=by["reuse_auto"]["ids"][:16] == by["reuse_off"]["ids"][:16]), "runs": res}
    json.dump(summary, open(out, "w"), indent=1)
    print("decode k1/auto vs off: %.3f / %.3f / %.3f s at %d tokens" % (by["reuse_off"]["decode_s"], by["reuse_k1"]["decode_s"], by["reuse_auto"]["decode_s"], N))


if __name__ == "__main__":
    main()
