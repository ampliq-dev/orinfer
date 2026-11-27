#!/usr/bin/env python3
"""Render the recorded llama-server chat requests (text-only cases of /data/orinfer-ornith-ref/chat) with the
ornith profile and compare with the prompts llama-server rendered.  usage: check_render.py [CHAT_DIR]"""
import glob
import json
import os
import sys

SERVE = os.environ.get("ORINFER_SERVE", "/data/orinfer-gserve/serve")
sys.path.insert(0, SERVE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat  # noqa: E402
import ornith  # noqa: E402

d = sys.argv[1] if len(sys.argv) > 1 else "/data/orinfer-ornith-ref/chat"
prof = ornith.OrnithProfile()
tmpl = prof.load_template(ornith.TEMPLATE)
ok = bad = 0
for rq in sorted(glob.glob(os.path.join(d, "*.request.json"))):
    case = os.path.basename(rq)[:-len(".request.json")]
    if case.startswith("img_"):
        continue
    body = json.load(open(rq))
    msgs = chat.normalize_openai(body["messages"], None)
    tools = chat.normalize_tools(body.get("tools"))
    r = prof.openai_reasoning(body, {})
    prompt, ctx = prof.render(tmpl, msgs, tools, r)
    want = open(os.path.join(d, case + ".prompt.txt"), encoding="utf-8").read()
    same = prompt == want
    ok += same; bad += not same
    print(f"{case:20s} reasoning {r!s:5s} start {ctx['start']:9s} {'identical' if same else 'DIFFERENT'}")
    if not same:
        print("  ours:", repr(prompt[-200:])); print("  want:", repr(want[-200:]))
print(f"{ok} identical, {bad} different")
