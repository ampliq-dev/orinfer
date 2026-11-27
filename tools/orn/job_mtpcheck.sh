#!/bin/bash
# MTP block alone vs llama.cpp's MTP dumps (s1, zero-row convention) and the FP64 reference (cmp/s1_mtp, zero row,
# trunk routing forced to llama.cpp's). Small process (blk.40 + globals): run under
#   GPU_RUN_GB=3 /data/locks/gpu-run build bash tools/orn/job_mtpcheck.sh [MODEL]
set -u
cd /data/orinfer-orns
B=build/orn/orn
M=${1:-/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf}
R=/data/orinfer-ornith-ref
TK=$R/dumps/s1.i32
L=$R/dumps/s1
F=$R/cmp/s1_mtp
echo "== llama.cpp s1, free MTP routing"; $B mtpcheck --model $M --tokens $TK --hin $L/h_nextn.c0.f32 --zero-row --ref $L --ref-kind llama --ref-off 0 2>&1 | grep -v "^load\|tensors"
echo "== llama.cpp s1, MTP routing forced to llama.cpp's"; $B mtpcheck --model $M --tokens $TK --hin $L/h_nextn.c0.f32 --zero-row --ref $L --ref-kind llama --ref-off 0 --force $L/mtp.ffn_moe_topk-40.c0.i32 2>&1 | grep -E "^  |entries|forced"
echo "== FP64 s1 (zero row), free"; $B mtpcheck --model $M --tokens $TK --hin $F/result_norm.f64 --zero-row --ref $F --ref-kind fp64 --ref-off 1 2>&1 | grep -E "^  |entries"
echo "== FP64 s1 (zero row), MTP routing forced to FP64's"; $B mtpcheck --model $M --tokens $TK --hin $F/result_norm.f64 --zero-row --ref $F --ref-kind fp64 --ref-off 1 --force $F/mtp_topk-40.i32 2>&1 | grep -E "^  |entries|forced"
echo "== FP64 s1, forced, --out-f32"; $B mtpcheck --model $M --tokens $TK --hin $F/result_norm.f64 --zero-row --ref $F --ref-kind fp64 --ref-off 1 --force $F/mtp_topk-40.i32 --out-f32 2>&1 | grep -E "^  |entries"
echo done
