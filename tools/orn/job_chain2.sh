#!/bin/bash
# stage 2 chain: routing on generated text, corpus generation, expert bench, stage-1 MTP regression (merged binary)
cd /data/orinfer-orns
O=/data/orinfer-orns-out
D=$O/routes
F=$(ls $D/*.i32 | grep -v "\.routes\." | tr "\n" "," | sed "s/,$//")
build/orn/orn routes --tokens $F > $O/routes.log 2>&1
build/orn/orn runs --script tools/orn/corpus_gen.txt --max-ctx 2048 > $O/corpus_gen.txt 2> $O/corpus_gen.err
bash tools/orn/job_xbench.sh 0-7 > $O/xbench_0-7.log 2>&1
bash tools/orn/job_xbench.sh 32-39 > $O/xbench_32-39.log 2>&1
bash tools/orn/job_mtpcheck.sh > $O/mtpcheck2.log 2>&1
touch $O/chain2.done
