#!/usr/bin/env python3
"""Resident engine memory, old vs new binary: MemAvailable drop and engine RSS once loaded (and after an image request).
    gpu-run model venv/python serve/tests/mem_check.py BIN [BIN...]   (ctx 32768, the server's engine arguments)"""
import base64, hashlib, os, sys, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from engine import EngineProcess  # noqa: E402


def avail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024


def rss(pid):
    for line in open("/proc/%d/status" % pid):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024


raw = open("/data/orinfer-vision-ref/img/dl/The_Earth_seen_from_Apollo_17.jpg", "rb").read()
seg = {"image": {"data": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}}
for b in sys.argv[1:]:
    time.sleep(5)
    a0 = avail()
    eng = EngineProcess([b, "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "serve", "--ctx", "32768", "--ckpts", "4", "--snap-every", "256"],
                        log_path="/tmp/mem_check.log")
    eng.start()
    assert eng.wait_ready(300)
    time.sleep(2)
    a1, r1 = avail(), rss(eng.pid)
    q = eng.generate(uuid.uuid4().hex[:8], {"input": [{"text": "<|message_user|><|content_image|>"}, seg,
                                                      {"text": "<|end_message|><|message_user|><|content_text|>What is this?<|end_message|><|message_model|>"}],
                                            "max_tokens": 8, "temperature": 0})
    while q.get(timeout=600)["ev"] != "done":
        pass
    a2, r2 = avail(), rss(eng.pid)
    st = eng.status()
    print("%s: MemAvailable drop %d MiB at ready, %d MiB after a 4,032-token image; engine RSS %d / %d MiB; ready spec_mib %s; image cache %s"
          % (os.path.basename(b), a0 - a1, a0 - a2, r1, r2, eng.ready_info.get("spec_mib"), st.get("image_cache")), flush=True)
    eng.stop()
