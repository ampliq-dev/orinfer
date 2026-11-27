#!/bin/bash
# ~30k-token needle prompt (model slot):  GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_needle30k.sh
cd /data/orinfer-orn
O=/data/orinfer-orn-out/depth; mkdir -p $O
/data/venv/bin/python -I tools/orn/depth_prompt.py 29000 $O/p30k.txt
build/orn/orn gen --prompt-file $O/p30k.txt --ctx 32768 -n 120 2>&1 | grep -v "^arena\|^loaded\|^formats\|^state\|^graph"
