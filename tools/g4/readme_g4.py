#!/usr/bin/env python3
"""README.txt of a new GigaChat4 bundle from the previous one: paths and revision, the new bench table, sampling and
catch-up notes. usage: readme_g4.py NEW_BUNDLE OLD_BUNDLE REV"""
import json, subprocess, sys
b, old, rev = sys.argv[1], sys.argv[2], sys.argv[3]
oldrev = old.rstrip("/").split("/")[-1].split("-")[0]
t = open(old + "/README.txt").read().replace(old, b).replace("g4-spec " + oldrev, "g4-spec " + rev)
tab = subprocess.run(["python3", "/data/orinfer-orns/tools/orn/bench_table.py", b + "/bench.json"], capture_output=True, text=True).stdout
a = t.index("| task |"); z = t.index("\n", t.index("| all |")) + 1
t = t[:a] + tab + t[z:]
cu = json.load(open(b + "/catchup.json"))
run = {r["run"]: r for r in cu["runs"]}
gc = [l.strip() for l in open(b + "/gcheck.json.engine.log") if "gsample check" in l]
t += ("\nSampling (T > 0) runs on the GPU (engine/gpu_sample.cuh): candidate lists byte-identical to the host sampler's, so a"
      " seed gives the same stream; check mode on this file (penalties, top_p 0.95, plain steps, drafts, verify rows): %s.\n"
      "First-draft catch-up at a 30,000-token prompt (tools/catchup.py, greedy, prompt reused from its checkpoint): 16 tokens"
      " decode in %.2f s with speculation against %.2f s without, so the catch-up costs about %.2f s.\n"
      % (gc[-1] if gc else "not run", run["reuse_k1"]["decode_s"], run["reuse_off"]["decode_s"], cu["catchup_s_estimate"]))
open(b + "/README.txt", "w").write(t)
