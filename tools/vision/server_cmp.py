#!/usr/bin/env python3
"""Send the vision verification prompts to a running llama-server (--mmproj) and save the greedy outputs.
usage: server_cmp.py PORT OUTDIR IMGDIR
Writes OUTDIR/<case>.json (raw responses) and OUTDIR/<case>.ids (generated token ids, one line per turn)."""
import base64, json, sys, urllib.request
from pathlib import Path

port, out, img = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
URL = f"http://127.0.0.1:{port}/v1/chat/completions"

def image_part(p):
    mime = "image/png" if p.suffix == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()}}

def ask(messages, n, effort):
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "top_k": 1, "cache_prompt": False,
            "logprobs": True, "top_logprobs": 2, "chat_template_kwargs": {"reasoning_effort": effort}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())

CASES = [  # name, images, question, max tokens, effort, follow-up question
    ("shapes", ["shapes.png"], "Describe this image in detail.", 64, 0.9, None),
    ("photo", ["test-1.jpeg"], "Describe this image in detail.", 64, 0.9, None),
    ("terminal", ["terminal.png"], "What does this screenshot show? Quote the error message exactly.", 64, 0.9, None),
    ("two", ["test-1.jpeg", "chart.png"], "Compare these two images.", 64, 0.9, None),
    ("earth", ["dl/The_Earth_seen_from_Apollo_17.jpg"], "What is in this photo?", 64, 0.9, None),
    ("chat", ["chart.png"], "Which fruit sold the most? Answer briefly.", 1500, 0.2, "And which sold the least?"),
]
only = sys.argv[4:]
for name, imgs, q, n, effort, follow in CASES:
    if only and name not in only:
        continue
    msgs = [{"role": "user", "content": [image_part(img / i) for i in imgs] + [{"type": "text", "text": q}]}]
    turns = [ask(msgs, n, effort)]
    if follow:
        m = turns[0]["choices"][0]["message"]
        a = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            a["reasoning_content"] = m["reasoning_content"]
        msgs += [a, {"role": "user", "content": [{"type": "text", "text": follow}]}]
        turns.append(ask(msgs, 64, effort))
    (out / f"{name}.json").write_text(json.dumps(turns, indent=1))
    with open(out / f"{name}.ids", "w") as f:
        for r in turns:
            f.write(" ".join(str(t["id"]) for t in r["choices"][0]["logprobs"]["content"]) + "\n")
    for r in turns:
        c = r["choices"][0]
        print(f"{name}: prompt_tokens {r['usage']['prompt_tokens']} completion {r['usage']['completion_tokens']} finish {c['finish_reason']}")
