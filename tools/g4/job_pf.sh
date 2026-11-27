#!/bin/bash
# Prompt path in the full pipeline (Session): token path vs chunk path on graded sequences and real chat prompts.
# Run under: GPU_RUN_GB=26 /data/locks/gpu-run model bash tools/g4/job_pf.sh [extra pfcheck args]
set -u
cd /data/orinfer-g4a
G=${G4:-build/g4/g4_full}
R=/data/orinfer-giga-ref; C=$R/chat; P=/data/orinfer-g4a-out/pf
CH=$C/en_reason.prompt.txt,$C/en_noreason.prompt.txt,$C/en_multiturn.prompt.txt,$C/ru_reason.prompt.txt,$C/ru_noreason.prompt.txt,$C/tool_call.prompt.txt,$C/tool_call_reason.prompt.txt,$C/tool_result.prompt.txt
echo "== graded sequences + rendered chat prompts"
$G pfcheck --tokens /data/orinfer-gref-out/unit/s1/tokens.i32,/data/orinfer-gref-out/tok/s1.i32,$R/s2/tokens.i32,$R/s5/tokens.i32 --chat $CH --gen 32 --split 300 --show --ctx 4096 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^graph"
echo "== long chat prompts (reasoning on)"
$G pfcheck --chat-user $P/long_en.txt,$P/long_ru.txt,$P/long_en2.txt --think --gen 48 --split 300 --show --ctx 4096 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^graph"
echo done
