#!/bin/bash
# Full-model batch with attention stubs: dequantization hashes, then S1 (24 tokens) forced and free-running
# against the FP64 unit dumps, and the 140-token FP64 set. Run under: GPU_RUN_GB=26 gpu-run model <this>
set -u
G=/data/orinfer-g4a/build/g4/g4
O=/data/orinfer-g4a-out
U=/data/orinfer-gref-out/unit/s1
R140=/data/orinfer-gref-out/s1
mkdir -p $O/runs
echo "== deqcheck"; /usr/bin/time -v $G deqcheck --out $O/deq/g4_hash.txt 2>&1 | grep -E "arena|loaded|formats|Maximum resident|Elapsed"
echo "== s1 forced"; $G run --tokens $U/tokens.i32 --ref $U --force $U --dump $O/runs/s1_forced --logits $O/runs/s1_forced.logits 2>&1 | tail -6
echo "== s1 free"; $G run --tokens $U/tokens.i32 --ref $U --dump $O/runs/s1_free --logits $O/runs/s1_free.logits 2>&1 | tail -4
echo "== s1 free graph (determinism / eager = graph)"; $G run --tokens $U/tokens.i32 --ref $U --logits $O/runs/s1_free_graph.logits 2>&1 | tail -3
$G run --tokens $U/tokens.i32 --ref $U --logits $O/runs/s1_free_graph2.logits 2>&1 | tail -1
echo "== s140 free"; $G run --tokens $R140/../tok/s1.i32 --ref $R140 --dump $O/runs/s140_free --logits $O/runs/s140_free.logits 2>&1 | tail -4
echo "== s140 forced"; $G run --tokens $R140/../tok/s1.i32 --ref $R140 --force $R140 --dump $O/runs/s140_forced --logits $O/runs/s140_forced.logits 2>&1 | tail -4
echo done
