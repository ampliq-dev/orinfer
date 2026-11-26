#!/bin/bash
# Full-model runs with the real GDN block (MLA stubbed from the FP64 mla_gated): S1 forced/free, 140-token set.
# Run under: GPU_RUN_GB=26 gpu-run model <this>
set -u
G=/data/orinfer-g4a/build/g4/g4_gdn
O=/data/orinfer-g4a-out/runs
U=/data/orinfer-gref-out/unit/s1
R140=/data/orinfer-gref-out/s1
mkdir -p $O
echo "== deqcheck"; /data/orinfer-g4a/build/g4/g4 deqcheck --out /data/orinfer-g4a-out/deq/g4_hash.txt 2>&1 | grep -E "arena|loaded|formats"
free -g | head -2
echo "== gdn s1 forced"; $G run --tokens $U/tokens.i32 --ref $U --force $U --dump $O/gdn_s1_forced --logits $O/gdn_s1_forced.logits 2>&1 | tail -4
echo "== gdn s1 free"; $G run --tokens $U/tokens.i32 --ref $U --dump $O/gdn_s1_free --logits $O/gdn_s1_free.logits 2>&1 | tail -3
echo "== gdn s1 graph x2"; $G run --tokens $U/tokens.i32 --ref $U --logits $O/gdn_s1_g1.logits 2>&1 | tail -2
$G run --tokens $U/tokens.i32 --ref $U --logits $O/gdn_s1_g2.logits 2>&1 | tail -1
echo "== gdn s140 forced"; $G run --tokens $R140/../tok/s1.i32 --ref $R140 --force $R140 --dump $O/gdn_s140_forced --logits $O/gdn_s140_forced.logits 2>&1 | tail -3
echo "== gdn s140 free"; $G run --tokens $R140/../tok/s1.i32 --ref $R140 --dump $O/gdn_s140_free --logits $O/gdn_s140_free.logits 2>&1 | tail -3
echo done
