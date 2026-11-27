#!/bin/bash
# Depth sanity (model slot, not exclusive): decode speed at ~30k with both attention kernels, and needle answers
# after ~8k- and ~30k-token prompts.   GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_depth.sh
cd /data/orinfer-orn
B=build/orn/orn; O=/data/orinfer-orn-out/depth; mkdir -p $O
F="^arena\|^loaded\|^formats\|^state\|^graph"
P=/data/venv/bin/python
$P -I tools/orn/depth_prompt.py 8000 $O/p8k.txt; $P -I tools/orn/depth_prompt.py 29500 $O/p30k.txt
echo "== needle 8k"; $B gen --prompt-file $O/p8k.txt --ctx 32768 -n 120 2>&1 | grep -v "$F"
echo "== needle 30k"; $B gen --prompt-file $O/p30k.txt --ctx 32768 -n 120 2>&1 | grep -v "$F"
echo "== bench depth 30000 (non-exclusive)"; $B bench --depth 30000 --tg 64 --both-att --max-ctx 32768 2>&1 | grep -E "^tg"
echo done
