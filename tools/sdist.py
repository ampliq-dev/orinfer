#!/usr/bin/env python3
"""Full-model distribution check of sampled speculation through the engine's line protocol (the serve path).

For each prompt and temperature, the first L generated token ids over N seeds with "speculation": "off" against
"speculation": "kK" (K drafts every round: drafts are both accepted and rejected); seeds of the two arms are
disjoint. Two-sample chi-square on the joint L-token sequences (equal arm sizes: sum (a-b)^2/(a+b) over cells with
a+b >= 10, the rest pooled into one cell), Wilson-Hilferty p-value; also the total variation of the first-token
marginal. Pass: p > ALPHA for every (prompt, temperature).

Usage: sdist.py OUT.json --prompts "text1|text2" --temps 0.5,1.0 --seeds N --len L --k K [--extra JSON] -- ENGINE ARGV...
(run with the model loaded; the engine is started once and quit at the end)"""
import json, math, subprocess, sys, time

ALPHA = 1e-3


def wh_pvalue(x2, df):
    if df <= 0:
        return 1.0
    z = ((x2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def two_sample(A, B):
    keys = set(A) | set(B)
    x2, cells, ra, rb = 0.0, 0, 0, 0
    for k in keys:
        a, b = A.get(k, 0), B.get(k, 0)
        if a + b >= 10:
            x2 += (a - b) ** 2 / (a + b); cells += 1
        else:
            ra += a; rb += b
    if ra + rb > 0:
        x2 += (ra - rb) ** 2 / (ra + rb); cells += 1
    return x2, cells - 1, wh_pvalue(x2, cells - 1)


def tv(A, B, n):
    keys = set(A) | set(B)
    return 0.5 * sum(abs(A.get(k, 0) - B.get(k, 0)) for k in keys) / n


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    eng, argv = argv[cut + 1:], argv[:cut]
    out = argv[0]
    opt = {argv[i][2:]: argv[i + 1] for i in range(1, len(argv), 2)}
    prompts = opt["prompts"].split("|")
    temps = [float(t) for t in opt.get("temps", "0.5,1.0").split(",")]
    N, L, K = int(opt.get("seeds", "1000")), int(opt.get("len", "4")), int(opt.get("k", "3"))
    extra = json.loads(opt.get("extra", "{}"))   # further request fields (penalties, top_p, ...)
    p = subprocess.Popen(eng, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out + ".engine.log", "w"), text=True, bufsize=1)

    def send(o):
        p.stdin.write(json.dumps(o) + "\n"); p.stdin.flush()

    def recv():
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit("engine exited")
            try:
                return json.loads(line)
            except ValueError:
                continue

    while recv().get("ev") != "ready":
        pass
    results, ok_all, t0 = [], True, time.time()
    for pi, text in enumerate(prompts):
        send({"op": "tokenize", "rid": "t", "text": text})
        ev = recv()
        while ev.get("ev") != "tokens":
            ev = recv()
        ids = ev["ids"]
        for T in temps:
            H = {"off": {}, "spec": {}}
            F = [{"off": {}, "spec": {}} for _ in range(L)]
            drafted = accepted = 0
            for arm, mode in (("off", "off"), ("spec", "k%d" % K)):
                for s in range(N):
                    seed = 1 + 2 * s + (arm == "spec") + 100000 * pi + int(T * 1000) * 1000000
                    req = {"op": "generate", "id": "g", "input": [{"ids": ids}], "max_tokens": L, "temperature": T, "top_k": 0, "top_p": 1.0,
                           "seed": seed, "speculation": mode}
                    req.update(extra)
                    send(req)
                    toks = []
                    while True:
                        ev = recv()
                        if ev.get("ev") == "tok":
                            toks.append(ev["t"])
                        elif ev.get("ev") == "done":
                            sp = ev.get("spec") or {}
                            drafted += sp.get("drafted", 0); accepted += sp.get("accepted", 0)
                            break
                        elif ev.get("ev") == "error":
                            raise SystemExit("engine error: %s" % ev)
                    key = ",".join(map(str, toks))
                    H[arm][key] = H[arm].get(key, 0) + 1
                    for j in range(L):
                        t = toks[j] if j < len(toks) else -1
                        F[j][arm][t] = F[j][arm].get(t, 0) + 1
            x2, df, pv = two_sample(H["off"], H["spec"])
            pos = [two_sample(F[j]["off"], F[j]["spec"]) for j in range(L)]
            ok = pv > ALPHA and all(q[2] > ALPHA for q in pos)
            ok_all &= ok
            r = {"prompt": pi, "temp": T, "seeds": N, "len": L, "k": K, "distinct_sequences": len(set(H["off"]) | set(H["spec"])),
                 "chi2": round(x2, 1), "df": df, "p": pv, "tv_joint": round(tv(H["off"], H["spec"], N), 4),
                 "pos_p": [round(q[2], 4) for q in pos], "pos_df": [q[1] for q in pos],
                 "tv_pos": [round(tv(F[j]["off"], F[j]["spec"], N), 4) for j in range(L)], "drafted": drafted, "accepted": accepted,
                 "accept_rate": round(accepted / max(drafted, 1), 3), "ok": ok, "elapsed_s": round(time.time() - t0)}
            results.append(r)
            print(json.dumps(r), flush=True)
    send({"op": "quit"})
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
    json.dump({"alpha": ALPHA, "results": results, "pass": ok_all}, open(out, "w"), indent=1)
    print("PASSED" if ok_all else "FAILED", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
