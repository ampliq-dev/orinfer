#!/bin/bash
# Stage 4/5: gen (English and Russian, reasoning off and on) and the JSON-lines serve protocol.
# Run under: GPU_RUN_GB=24 /data/locks/gpu-run model bash tools/orn/job_gen.sh
set -u
cd /data/orinfer-orn
B=build/orn/orn
F="^arena\|^loaded\|^formats\|^state\|^graph"
echo "== gen en"; $B gen -p "Explain in two sentences why the sky is blue." -n 150 2>&1 | grep -v "$F"
echo "== gen ru"; $B gen -p "Почему небо голубое? Ответь в двух предложениях." -n 150 2>&1 | grep -v "$F"
echo "== gen ru, system, reasoning on"; $B gen --system "Ты полезный ассистент." -p "Назови три крупнейших реки России и кратко опиши каждую." --think -n 900 2>&1 | grep -v "$F"
echo "== gen en, reasoning on"; $B gen -p "A train leaves at 14:35 and arrives at 17:10. How long is the trip? Answer briefly." --think -n 600 2>&1 | grep -v "$F"
echo "== gen sampled"; $B gen -p "Write a haiku about the sea." --temp 0.6 --top-p 0.95 --top-k 20 --seed 3 -n 80 2>&1 | grep -v "$F"
echo "== serve smoke"; /data/venv/bin/python -I tools/orn/serve_smoke.py $B 2>&1 | grep -v "$F"
echo done
