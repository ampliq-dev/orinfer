#!/usr/bin/env python3
"""Offline simulator of the speculative gate on per-position logs (`orinfer M slog`, greedy).

A slog file holds the prompt and, for every generated position, the pending token, the DSpark drafter's 7 drafts with
their confidences and second choices. Greedy output does not depend on the gate, so any gate policy can be replayed
exactly from one log: accepted drafts = drafts equal to the logged continuation. Round costs come from the fixed cost
table (engine/inkling/spec_costs.h). Prints simulated tok/s, tokens per round and source shares per policy, and the
candidate-tree statistics (second choice at the first rejected position).

  python3 tools/spec_sim.py LOGDIR [--file UD|AD] [--policy dspark,lookup,both,...] [--tree]
"""
import argparse, glob, math, os, re, sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPTHS = [0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def load_costs(fname):
    src = open(os.path.join(REPO, "engine/inkling/spec_costs.h")).read()
    i = src.index('"%s"' % fname)
    nums = re.findall(r"\{([\d., ]+)\}", src[i:i + 4000])
    rows = [[float(x) for x in n.split(",")] for n in nums if n.strip() and n.strip() != "0"]
    return {"plain": rows[0], "draft": rows[1], "ver": [None] + rows[2:10]}


def at(y, pos):
    if pos <= 0: return y[0]
    for i in range(1, len(DEPTHS)):
        if pos <= DEPTHS[i]:
            return y[i - 1] + (y[i] - y[i - 1]) * (pos - DEPTHS[i - 1]) / (DEPTHS[i] - DEPTHS[i - 1])
    return y[-1]


def load_calib():
    src = open(os.path.join(REPO, "engine/inkling/spec_calib.h")).read()
    body = src[src.index("kCalPrior"):]
    pairs = [(float(a), float(b)) for a, b in re.findall(r"\{(\d+), (\d+)\}", body)]
    return [pairs[0:10], pairs[10:20]]


def read_slog(path, df2=False):
    """df2: the DSpark drafts / confidences replaced by the DFlash2 drafts of <path>.df2 (tools/dflash2_offline.py)"""
    alt = {}
    if df2:
        for line in open(path + ".df2"):
            f = line.split()
            alt[int(f[1])] = ([int(x) for x in f[2:9]], [float(x) for x in f[9:16]])
    prompt, steps = [], []
    for line in open(path):
        f = line.split()
        if not f: continue
        if f[0] == "P": prompt = [int(x) for x in f[2:]]
        elif f[0] == "S":
            v = f[1:]
            pos, tok = int(v[0]), int(v[1])
            d = [int(x) for x in v[2:9]]; c = [float(x) for x in v[9:16]]
            s2 = [int(x) for x in v[16:23]]; c2 = [float(x) for x in v[23:30]]
            if df2:
                if pos not in alt: break
                d, c = alt[pos]
            steps.append((pos, tok, d, c, s2, c2))
    return prompt, steps


# ------------------------------------------------------------------------------------------------ lookup proposer
class Lookup:
    """Latest earlier occurrence of the sequence's suffix; continuation as the draft (mirrors engine/core/lookup.h)."""
    def __init__(self, ng=3, maxcand=16, mcap=64):
        self.ng, self.maxcand, self.mcap = ng, maxcand, mcap
        self.h = []; self.idx = defaultdict(list)

    def push(self, t):
        self.h.append(t)
        p = len(self.h) - 1
        if p + 1 >= self.ng:
            key = tuple(self.h[p - self.ng + 1:p + 1])
            if min(key) >= 0: self.idx[key].append(p)

    def propose(self, kmax):
        """draft continuation of h (the pending token is h[-1]); returns (tokens, match length)."""
        h, n = self.h, len(self.h)
        if n < self.ng: return [], 0
        key = tuple(h[n - self.ng:])
        if min(key) < 0: return [], 0
        cands = self.idx.get(key, [])
        best, bm = -1, 0
        for i in reversed(cands[-self.maxcand - 1:]):
            if i >= n - 1: continue
            m = self.ng
            while m < self.mcap and i - m >= 0 and h[i - m] >= 0 and h[i - m] == h[n - 1 - m]: m += 1
            if m > bm: best, bm = i, m
        if best < 0: return [], 0
        out = []
        for j in range(best + 1, min(best + 1 + kmax, n)):
            if h[j] < 0: break
            out.append(h[j])
        return out, bm


LBINS = [0, 3, 4, 5, 7, 10, 15, 25, 50, 100, 10 ** 9]   # match length bins [LBINS[i], LBINS[i+1])


def lbin(m):
    for i in range(len(LBINS) - 1):
        if m < LBINS[i + 1]: return i
    return len(LBINS) - 2


# ------------------------------------------------------------------------------------------------ simulation
def table(prior, w, p0):
    n = [4.0] * NLB; a = [4.0 * p0] * NLB
    for i, (n_, a_) in enumerate(prior or []):
        if n_ >= 4: n[i] = min(n_, w); a[i] = n[i] * a_ / n_
    return n, a


NLB = len(LBINS) - 1


class Sim:
    """policy keys: dspark (bool), lookup (bool), k (DSpark max drafts), kL (lookup max drafts), tau (skip drafting when
    the marginal acceptance of the first lookup token >= tau), lw (prior weight), shadow (learn lookup tables from every
    round's committed tokens)"""
    def __init__(self, costs, calib, pol, lprior=None, ng=3):
        self.c, self.cal0, self.p = costs, calib, pol
        self.lprior = lprior or {}
        self.ng = ng

    def run(self, prompt, steps, nmax=None, collect=None):
        p, c = self.p, self.c
        N = len(steps) if nmax is None else min(nmax, len(steps))
        gen = [s[1] for s in steps]
        n0 = len(prompt)
        cn = [4.0] * 10; ca = [4.0 * (i + 0.5) / 10 for i in range(10)]
        for i in range(10):
            n_, a_ = self.cal0[0][i]
            if n_ >= 4: w = min(n_, 32.0); cn[i] = w; ca[i] = w * a_ / n_
        lw = p.get("lw", 32.0)
        T = {k: table(self.lprior.get(k), lw, {"M": 0.5, "A": 0.9, "D": 0.2}[k]) for k in "MAD"}
        ratio, plain_left, backoff, waste = 1.0, 0, 8, 0
        lk = Lookup(self.ng)
        for t in prompt: lk.push(t)
        g, ms = 0, 0.0
        st = defaultdict(float)
        tau = p.get("tau", 0.9)

        def lval(L, m, which, d=None):   # best (value, k) of verifying k lookup drafts; which: "M" or "AD"
            ek, run, best, bv = 1.0, 1.0, 0, 0.0
            agree = True
            for k in range(1, len(L) + 1):
                b = lbin(m + k - 1)
                if which == "M": n_, a_ = T["M"][0][b], T["M"][1][b]
                else:
                    agree = agree and d[k - 1] == L[k - 1]
                    tb = T["A"] if agree else T["D"]; n_, a_ = tb[0][b], tb[1][b]
                run *= a_ / n_; ek += run
                v = ek / cv(k + 1)
                if v > bv: bv, best = v, k
            return bv, best

        def learn(L, m, known, which, d=None):   # lookup tokens vs the committed tokens gen[g+1 .. g+known]
            agree = True
            for j in range(min(len(L), known)):
                ok = L[j] == gen[g + 1 + j]
                b = lbin(m + j)
                if "M" in which: T["M"][0][b] += 1; T["M"][1][b] += ok
                if "AD" in which:
                    agree = agree and d[j] == L[j]
                    tb = T["A"] if agree else T["D"]; tb[0][b] += 1; tb[1][b] += ok
                if not ok: break

        while g < N:
            pos = n0 + g
            tok, d, conf, s2, c2 = steps[g][1], steps[g][2], steps[g][3], steps[g][4], steps[g][5]
            lk.push(tok)
            cp = at(c["plain"], pos); cd = at(c["draft"], pos)
            cv = lambda R: at(c["ver"][R], pos)
            left = N - g
            plainval = 1.0 / cp
            L, m = [], 0
            if p.get("lookup"):
                kmaxL = int(min(p.get("kL", 7), left - 1))
                if kmaxL > 0: L, m = lk.propose(kmaxL)
            dspark_ok = p.get("dspark", True) and plain_left == 0 and left > 1
            drafted, k, src, agr = False, 0, None, 0
            if L:
                vM, kM = lval(L, m, "M")
                b0 = lbin(m)
                pfirst = T["M"][1][b0] / T["M"][0][b0]
                if kM and vM > plainval and (pfirst >= tau or (not dspark_ok and p.get("pauseL", 0))):
                    k, src = kM, "L"
            if src is None and dspark_ok:
                drafted = True
                ms += cd; st["ms_draft"] += cd
                kmax = int(min(p.get("k", 3), 7, left - 1))
                agr = 0
                if L and p.get("boost", 1):
                    while agr < min(len(L), kmax) and d[agr] == L[agr]: agr += 1
                ek, run, best, bv = 1.0, 1.0, 0, plainval
                for kk in range(1, kmax + 1):
                    if kk <= agr:   # the lookup draft agrees up to here: its agreement table
                        bb = lbin(m + kk - 1); run *= T["A"][1][bb] / T["A"][0][bb]
                    else:
                        b = min(9, max(0, int(conf[kk - 1] * 10)))
                        run *= ca[b] / cn[b]
                    ek += run
                    v = ek / cv(kk + 1)
                    if v > bv: bv, best = v, kk
                k, src = best, "D"
                if L:
                    vL, kL = lval(L, m, "AD", d)
                    if kL and vL > bv: k, src = kL, "L"
                if k == 0: st["wasted"] += 1; src = None
            if k == 0:
                if plain_left > 0: plain_left -= 1
                ms += cp; st["plain"] += 1
                if drafted: ratio = 0.85 * ratio + 0.15 * (cp / (cd + cp))
                if L and p.get("shadow", 1): learn(L, m, 1, "M" + ("AD" if drafted else ""), d)
                g += 1
            else:
                drafts = L[:k] if src == "L" else d[:k]
                a = 0
                while a < k and g + 1 + a < len(gen) and drafts[a] == gen[g + 1 + a]: a += 1
                if p.get("debug") and src == "L":
                    aD = 0
                    while aD < 7 and g + 1 + aD < len(gen) and d[aD] == gen[g + 1 + aD]: aD += 1
                    agr = 0
                    while agr < min(len(L), 7) and d[agr] == L[agr]: agr += 1
                    print("  L g=%d m=%d k=%d a=%d drafted=%d agree=%d dspark_a=%d" % (g, m, k, a, drafted, agr, aD))
                kept = min(a + 1, N - g)
                R = k + 1
                ms += cv(R)
                st["rounds_" + src] += 1; st["kept_" + src] += kept; st["drafted_" + src] += k; st["acc_" + src] += a
                st["w%d" % R] += 1
                if src == "D":
                    for j in range(min(k, a + 1)):
                        if j < agr: continue
                        b = min(9, max(0, int(conf[j] * 10))); cn[b] += 1; ca[b] += 1 if j < a else 0
                    if collect is not None and a < k:
                        collect.append((a, d[a], s2[a], c2[a], gen[g + 1 + a] if g + 1 + a < len(gen) else -1, k))
                if L and (src == "L" or p.get("shadow", 1)):
                    learn(L, m, min(a + 1, k + 1) if src == "D" else min(a + 1, k), "M" + ("AD" if drafted else ""), d)
                if drafted: ratio = 0.85 * ratio + 0.15 * (kept * cp / (cd + cv(R)))
                for j in range(1, kept): lk.push(gen[g + j])
                g += kept
            if drafted:
                waste = waste + 1 if k == 0 else 0
                if ratio < 0.85 or waste >= 3:
                    plain_left = backoff; backoff = min(backoff * 2, 256); ratio = 1.0; waste = 0
                elif ratio > 1.05:
                    backoff = 8
        st["ms"] = ms; st["n"] = N
        return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir")
    ap.add_argument("--file", default="UD")
    ap.add_argument("--glob", default="*.slog")
    ap.add_argument("--policy", default="dspark,lookup,both")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--tree", action="store_true")
    ap.add_argument("--ng", type=int, default=3)
    ap.add_argument("--lstats", action="store_true", help="lookup acceptance by match-length bin (for the prior)")
    ap.add_argument("--lprior", default="", help="lookup prior JSON (--lstats output on held-out logs)")
    ap.add_argument("--wide-slope", type=float, default=0.0)
    ap.add_argument("--df2", action="store_true", help="DFlash2 drafts (<slog>.df2) in place of DSpark's")
    ap.add_argument("--calib-glob", default="", help="confidence calibration prior from these logs' drafts (with --df2: DFlash2's)")
    ap.add_argument("--draft-add", type=float, default=0.0, help="ms added to the draft cost (another drafter)")
    ap.add_argument("--ver", default="", help="verify costs R=1..8 at depth 0 (comma list), scaled with depth like the table")
    ap.add_argument("--set", default="", help="policy overrides k=v,k=v")
    a = ap.parse_args()
    costs = load_costs("Inkling-2-Mini-%s.gguf" % ("UD-IQ4_XS" if a.file == "UD" else "AD-Q4_K"))
    if a.wide_slope > 0:   # hypothetical verify costs beyond 4 rows: ver[4] + (R - 4) * slope (scaled with depth)
        for R in range(5, 9):
            costs["ver"][R] = [v4 + (R - 4) * a.wide_slope * v4 / costs["ver"][4][0] for v4 in costs["ver"][4]]
    if a.draft_add: costs["draft"] = [x + a.draft_add for x in costs["draft"]]
    if a.ver:
        v = [float(x) for x in a.ver.split(",")]
        for R in range(1, 9): costs["ver"][R] = [y * v[R - 1] / costs["ver"][R][0] for y in costs["ver"][R]]
    calib = load_calib()
    if a.calib_glob:   # {observations, accepted} per confidence bin over every position (drafts up to the first rejection)
        tot = [[0, 0] for _ in range(10)]
        for fpath in sorted(glob.glob(os.path.join(a.logdir, a.calib_glob))):
            _, st_ = read_slog(fpath, a.df2)
            gen_ = [x[1] for x in st_]
            for g_ in range(len(st_)):
                d_, c_ = st_[g_][2], st_[g_][3]
                for j in range(7):
                    if g_ + 1 + j >= len(gen_): break
                    b = min(9, max(0, int(c_[j] * 10))); ok = d_[j] == gen_[g_ + 1 + j]
                    tot[b][0] += 1; tot[b][1] += ok
                    if not ok: break
        calib = [[tuple(x) for x in tot], calib[1]]
        print("calibration prior", tot)
    pols = {
        "dspark": {"dspark": True},
        "lookup": {"dspark": False, "lookup": True},
        "both": {"dspark": True, "lookup": True},
    }
    files = sorted(glob.glob(os.path.join(a.logdir, a.glob)))
    if a.lstats:   # every position: lookup proposal vs the continuation, per match-length bin; A / D: DSpark agrees
        import json        # with the lookup prefix up to that draft / not
        tot = {k: [[0, 0] for _ in range(NLB)] for k in "MAD"}
        for fpath in files:
            prompt, steps = read_slog(fpath)
            gen = [s_[1] for s_ in steps]
            lk = Lookup(a.ng)
            for t in prompt: lk.push(t)
            for g in range(len(steps)):
                lk.push(gen[g])
                toks, m = lk.propose(7)
                d = steps[g][2]; agree = True
                for j, t in enumerate(toks):
                    if g + 1 + j >= len(gen): break
                    b = lbin(m + j); ok = t == gen[g + 1 + j]
                    agree = agree and d[j] == t
                    for key in ("M", "A" if agree else "D"):
                        tot[key][b][0] += 1; tot[key][b][1] += ok
                    if not ok: break
        print(json.dumps(tot))
        return
    lprior = None
    if a.lprior:
        import json
        lprior = json.load(open(a.lprior))
    for pname in a.policy.split(","):
        pol = dict(pols[pname])
        for kv in filter(None, a.set.split(",")):
            k, v = kv.split("="); pol[k] = float(v)
        sim = Sim(costs, calib, pol, lprior=lprior, ng=a.ng)
        for fpath in files:
            prompt, steps = read_slog(fpath, a.df2)
            col = [] if a.tree else None
            st = sim.run(prompt, steps, a.n, col)
            rounds = st["rounds_D"] + st["rounds_L"]
            kept = st["kept_D"] + st["kept_L"]
            print("%-8s %-28s %6.2f tok/s  n %3d  rounds D %3d L %3d  tok/round %.2f  acc D %.2f L %.2f  plain %3d wasted %3d" % (
                pname, os.path.basename(fpath), 1000 * st["n"] / st["ms"], st["n"], st["rounds_D"], st["rounds_L"],
                kept / rounds if rounds else 0, st["acc_D"] / st["drafted_D"] if st["drafted_D"] else 0,
                st["acc_L"] / st["drafted_L"] if st["drafted_L"] else 0, st["plain"], st["wasted"]))
            if a.tree and col:
                n2 = sum(1 for x in col if x[4] == x[2])
                print("   tree: %d rounds with a rejection, target token = drafter's 2nd choice in %d (%.1f%%)" % (len(col), n2, 100 * n2 / len(col)))


if __name__ == "__main__":
    main()
