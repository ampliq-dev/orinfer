#!/bin/bash
# Optional shared-machine hook: set GPU_RUN to a wrapper that takes (mode, command...) and serialises
# model loads (GPU_RUN_GB is passed through for wrappers that use it); empty = run the command directly.
GR_WRAP=${GPU_RUN:-}
gr() { _gr_mode=$1; shift; if [ -n "$GR_WRAP" ]; then "$GR_WRAP" "$_gr_mode" "$@"; else "$@"; fi; }
# stage 2 chain: routing on generated text, corpus generation, expert bench, stage-1 MTP regression (merged binary)
cd /data/orinfer-orns
O=/data/orinfer-orns-out
D=$O/routes
F=$(ls $D/*.i32 | grep -v "\.routes\." | tr "\n" "," | sed "s/,$//")
GPU_RUN_GB=24 gr model build/orn/orn routes --tokens $F > $O/routes.log 2>&1
/data/locks/wait-free 44 || { echo "wait-free failed" > $O/chain2.err; exit 1; }
GPU_RUN_GB=24 gr model build/orn/orn runs --script tools/orn/corpus_gen.txt --max-ctx 2048 > $O/corpus_gen.txt 2> $O/corpus_gen.err
GPU_RUN_GB=6 gr bench bash tools/orn/job_xbench.sh 0-7 > $O/xbench_0-7.log 2>&1
GPU_RUN_GB=6 gr bench bash tools/orn/job_xbench.sh 32-39 > $O/xbench_32-39.log 2>&1
GPU_RUN_GB=3 gr build bash tools/orn/job_mtpcheck.sh > $O/mtpcheck2.log 2>&1
touch $O/chain2.done
