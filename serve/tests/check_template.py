#!/usr/bin/env python3
"""Checks serve/chat.py's template rendering against llama.cpp's own template application, token for token.

Run on the Jetson (needs build/lltmpl, built from serve/tools/lltmpl.cpp; loads only the GGUF vocab):
    /data/venv/bin/python serve/tests/check_template.py
llama.cpp is given the original chat_template.jinja (the GGUF-embedded copy lacks the add_generation_prompt
block, so llama.cpp with the embedded template would not end the prompt with <|message_model|>).
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import chat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL = "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"
TEMPLATE = "/data/models/inkling2-mini-orig/chat_template.jinja"
LLTMPL = os.path.join(ROOT, "build", "lltmpl")

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                                                           "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": "Web search",
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}

CASES = {
    "system+user, effort low": {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi there"}], "reasoning_effort": "low"},
    "user only, default effort": {"messages": [{"role": "user", "content": "What is 2+2?"}]},
    "multi-turn, no reasoning in history": {"messages": [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Name a prime."},
        {"role": "assistant", "content": "7"},
        {"role": "user", "content": "Another one?"}], "reasoning_effort": "high"},
    "multi-turn, reasoning kept": {"messages": [
        {"role": "user", "content": "Name a prime."},
        {"role": "assistant", "content": "7", "reasoning_content": "Small primes: 2, 3, 5, 7. Pick 7."},
        {"role": "user", "content": "Why?"}], "reasoning_effort": 0.5},
    "unicode, newlines, code": {"messages": [
        {"role": "user", "content": "Übersetze: «привет» 你好 👋\n```python\nprint('x')\n```\n\ttab"}], "reasoning_effort": "none"},
    "multi-part user content": {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]},
    "developer role": {"messages": [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hello"}], "reasoning_effort": "medium"},
    "tools + call + result": {"messages": [
        {"role": "system", "content": "Use tools when needed."},
        {"role": "user", "content": "Weather in Zürich?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                             "function": {"name": "get_weather", "arguments": "{\"unit\": \"c\", \"city\": \"Zürich\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 3, \"sky\": \"cloudy\"}"},
        {"role": "user", "content": "And tomorrow?"}],
        "tools": [WEATHER, SEARCH], "reasoning_effort": "low"},
    "tools, nested args, reasoning + content + call": {"messages": [
        {"role": "user", "content": "Search two things"},
        {"role": "assistant", "content": "Searching.", "reasoning_content": "Need search.",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{\"q\": \"a b\", \"opts\": {\"z\": 1, \"a\": [1, 2.5, null, true]}}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"}],
        "tools": [SEARCH]},
    "empty system, xhigh": {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "x"}], "reasoning_effort": "xhigh"},
}


def run(args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def main():
    tmpl = chat.ChatTemplate(TEMPLATE)
    ok = 0
    with tempfile.TemporaryDirectory(dir=os.path.join(ROOT, ".scratch")) as td:
        for name, req in CASES.items():
            rp = os.path.join(td, "req.json")
            with open(rp, "w") as f:
                json.dump(req, f)
            out = run([LLTMPL, MODEL, rp, TEMPLATE]).split("\n")
            ref_text, ref_ids = json.loads(out[0]), out[1].split()
            mine = tmpl.render(chat.normalize_openai(req["messages"]), tools=chat.normalize_tools(req.get("tools")),
                               reasoning_effort=chat.parse_effort(req.get("reasoning_effort")))
            tp = os.path.join(td, "mine.txt")
            with open(tp, "w", encoding="utf-8") as f:
                f.write(mine)
            my_ids = run([LLTMPL, MODEL, "--tokenize", tp]).split()
            same = my_ids == ref_ids
            ok += same
            print("%-48s %s  (%d tokens)" % (name, "IDENTICAL" if same else "DIFFERENT", len(ref_ids)))
            if not same:
                print("  llama.cpp:", json.dumps(ref_text, ensure_ascii=False))
                print("  ours     :", json.dumps(mine, ensure_ascii=False))
    print("%d/%d conversations give identical token ids" % (ok, len(CASES)))
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
