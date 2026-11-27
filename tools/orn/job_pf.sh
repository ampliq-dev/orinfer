#!/bin/bash
# Chunk-path verification runs in one model load:
#   GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_pf.sh [SCRIPT] [OUTDIR] [--model M ...]
# SCRIPT lines use S1 / R1 / T4 / R4 / P3 / O placeholders (tools/orn/pf_s1.txt).
set -u
cd /data/orinfer-orn
SC=${1:-tools/orn/pf_s1.txt}; O=${2:-/data/orinfer-orn-out/pf}; shift 2 || true
mkdir -p $O
R1=${R1:-/data/orinfer-ornith-ref/ref64/s1}; R4=${R4:-/data/orinfer-orn-out/ref400}
sed -e "s|S1|/data/orinfer-ornith-ref/dumps/s1.i32|g; s|R1|$R1|g; s|T4|/data/orinfer-orn-out/text400.i32|g; s|R4|$R4|g; s|P3|/data/orinfer-orn-out/pf/p3k.i32|g; s|O/|$O/|g" $SC > $O/script.txt
build/orn/orn runs --script $O/script.txt --max-ctx 4096 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state:"
echo "exit ${PIPESTATUS[0]}"
# prompt checkpoints (restored vs fresh) and a long chat prompt through gen (EXTRA=0 skips them)
if [ "${EXTRA:-1}" = 1 ]; then
  /data/locks/wait-free 44 || { echo "wait-free failed"; exit 1; }
  echo "== ckcheck (3,577 tokens, A 2,401, D 1,500, checkpoints every 1,024)"
  build/orn/orn ckcheck --tokens /data/orinfer-orn-out/pf/p3k.i32 --a 2401 --d 1500 --gen 16 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state:"
  /data/locks/wait-free 44 || { echo "wait-free failed"; exit 1; }
  echo "== gen: 8,969-token needle prompt (chat) through the chunk path"
  build/orn/orn gen --prompt-file /data/orinfer-orn-out/pf/p9k.txt --ctx 16384 -n 100 "$@" 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state:\|^graph"
fi
