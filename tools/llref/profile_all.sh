#!/bin/bash
# Re-runs the leg-1 llama.cpp profiles (nsys, node-level CUDA graph trace) and prints the budgets.
# usage: profile_all.sh [outdir]   (default /data/prof). One GPU job at a time; nothing else running.
set -e
OUT=${1:-/data/prof}
M=/data/models/Inkling-2-Mini-AD-Q4_K.gguf
L=/data/orinfer/tools/llref/llbench
NSYS=/usr/local/cuda/bin/nsys
PY=/data/orinfer/tools/llref/nsys_budget.py
mkdir -p "$OUT"; cd "$OUT"
run() { # name prefix skip args...
  local name=$1 prefix=$2 skip=$3; shift 3
  $NSYS profile -o "$name" -f true -t cuda,nvtx --cuda-graph-trace=node -s none --cpuctxsw=none "$L" "$M" "$@" 2>&1 | grep RESULT
  $NSYS export -t sqlite -f true -o "$name.sqlite" "$name.nsys-rep" >/dev/null 2>&1
  python3 -I "$PY" "$name.sqlite" "$prefix" --skip $skip --names > "$name.budget.txt"
  head -12 "$name.budget.txt"
}
for n in 1 2 4 8; do run "dec$n" decode 2 decode 256 $n 12; done
run pp256 prefill 1 prefill 0 256 3
run pp2048 prefill 1 prefill 0 2048 2
run pp256d8k prefill 1 prefill 8192 256 2
