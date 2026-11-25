#!/usr/bin/env python3
"""Scripted stand-in for `orinfer <model> serve`: same JSON-lines protocol, no GPU, no model.

    python serve/mock_engine.py [--ctx 4096] [--load-delay 0.2] [--token-delay 0.002]

Tokenizer: control tokens like <|message_model|> get their real ids; other text is split into words (each
word with its leading whitespace is one token, ids from 1000 up, stable per process).
The reply is chosen from the last user message:
  [[tool]]   a tool call to the first declared tool (reasoning first)
  [[badtool]] a tool-call block whose JSON is broken
  [[long]]   ~3000 content tokens (for cancel tests); [[slow]] 30 ms per token
  [[stop]]   content "alpha beta STOP gamma delta"
  [[crash]]  the process exits mid-generation
  otherwise  reasoning "Thinking about: <text>" then content "Echo: <text>"
"""
import argparse
import json
import queue
import re
import sys
import threading
import time

SPECIALS = {
    "<|endoftext|>": 199999, "<|message_user|>": 200000, "<|message_model|>": 200001, "<|message_system|>": 200002,
    "<|message_tool|>": 200003, "<|content_text|>": 200004, "<|content_image|>": 200005, "<|content_model_end_sampling|>": 200006,
    "<|content_thinking|>": 200008, "<|end_message|>": 200010, "<|content_xml|>": 200024, "<|content_invoke_tool_json|>": 200049,
}
SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")
EOG = 200006
out_lock = threading.Lock()


def emit(obj):
    with out_lock:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class Vocab:
    def __init__(self):
        self.ids = dict(SPECIALS)
        self.text = {v: k for k, v in SPECIALS.items()}
        self.lock = threading.Lock()

    def tok(self, text):
        out = []
        with self.lock:
            for part in SPECIAL_RE.split(text):
                if not part:
                    continue
                if part in SPECIALS:
                    out.append(SPECIALS[part])
                    continue
                for w in re.findall(r"\s*\S+|\s+", part):
                    if w not in self.ids:
                        i = 1000 + len(self.ids)
                        self.ids[w] = i
                        self.text[i] = w
                    out.append(self.ids[w])
        return out

    def detok(self, ids):
        with self.lock:
            return "".join(self.text.get(i, "") for i in ids)


class Mock:
    def __init__(self, a):
        self.a = a
        self.v = Vocab()
        self.q = queue.Queue()
        self.cancel = threading.Event()
        self.cur = None
        self.kv = []
        self.prompt_ckpts = []
        self.cancelled = set()
        self.served = 0

    def build(self, req):
        ids = []
        if "input" not in req:
            return self.v.tok(req.get("text", "")), None
        for seg in req.get("input") or []:
            if "ids" in seg:
                ids += [int(x) for x in seg["ids"]]
            elif "text" in seg:
                ids += self.v.tok(seg["text"])
            elif "image" in seg:
                return None, "image segments are not supported by this engine build"
            else:
                return None, "unknown input segment"
        return ids, None

    def reader(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError as e:
                emit({"ev": "error", "id": "", "code": "bad_json", "msg": str(e)})
                continue
            op, rid = r.get("op"), r.get("rid", "")
            if op == "cancel":
                if not r.get("id") or r.get("id") == self.cur:
                    self.cancel.set()
                else:
                    self.cancelled.add(r.get("id"))
            elif op == "tokenize":
                ids, err = self.build(r)
                emit({"ev": "tokens", "rid": rid, "ids": ids} if err is None else {"ev": "error", "rid": rid, "code": "bad_request", "msg": err})
            elif op == "detokenize":
                emit({"ev": "text", "rid": rid, "text": self.v.detok(r.get("ids") or [])})
            elif op == "status":
                emit({"ev": "status", "rid": rid, "busy": self.cur is not None, "current": self.cur or "", "pos": len(self.kv),
                      "ctx": self.a.ctx, "queued": self.q.qsize(), "served": self.served, "gpu_free_mib": 0, "gpu_total_mib": 0})
            else:
                self.q.put(r)
        self.cancel.set()
        self.q.put({"op": "quit"})

    def script(self, prompt_text):
        users = prompt_text.split("<|message_user|>")
        last = users[-1].split("<|end_message|>")[0].replace("<|content_text|>", "") if len(users) > 1 else prompt_text[-200:]
        last = last.strip()
        think = "<|content_thinking|>Thinking about: " + last[:60] + "<|end_message|>"
        if "[[tool]]" in last and "tool_declare" in prompt_text:
            m = re.search(r'"name":"([^"]+)"', prompt_text)
            name = m.group(1) if m else "tool"
            return think + "<|message_model|>" + name + '<|content_invoke_tool_json|>{"name":"%s","args":{"city":"Paris","days":2}}<|end_message|>' % name
        if "[[badtool]]" in last:
            return think + '<|message_model|>x<|content_invoke_tool_json|>{"name": broken<|end_message|>'
        if "[[long]]" in last:
            return think + "<|message_model|><|content_text|>" + " ".join("word%d" % i for i in range(3000)) + "<|end_message|>"
        if "[[stop]]" in last:
            return think + "<|message_model|><|content_text|>alpha beta STOP gamma delta<|end_message|>"
        if "[[unicode]]" in last:
            return think + "<|message_model|><|content_text|>Grüße 👋 你好<|end_message|>"
        return think + "<|message_model|><|content_text|>Echo: " + last + "<|end_message|>"

    def generate(self, r):
        gid = r.get("id", "")
        if gid in self.cancelled:
            self.cancelled.discard(gid)
            emit({"ev": "done", "id": gid, "reason": "cancel", "prompt_tokens": 0, "gen_tokens": 0})
            return
        self.cur = gid
        self.cancel.clear()
        ids, err = self.build(r)
        try:
            if err:
                emit({"ev": "error", "id": gid, "code": "bad_request", "msg": err})
                return
            n = len(ids)
            if n == 0:
                emit({"ev": "error", "id": gid, "code": "bad_request", "msg": "empty prompt"})
                return
            if n >= self.a.ctx:
                emit({"ev": "error", "id": gid, "code": "context_overflow", "msg": "prompt has %d tokens, the context holds %d" % (n, self.a.ctx)})
                return
            t0 = time.time()
            reuse, src = 0, "cold"
            if r.get("cache", True):
                if self.kv and len(self.kv) <= n and ids[:len(self.kv)] == self.kv:
                    reuse, src = len(self.kv), "live"
                for c in self.prompt_ckpts:
                    if reuse < len(c) <= n and ids[:len(c)] == c:
                        reuse, src = len(c), "prompt_ckpt"
            self.kv = list(ids)
            if r.get("checkpoint", True):
                self.prompt_ckpts = (self.prompt_ckpts + [list(ids)])[-4:]
            time.sleep(self.a.prefill_delay)
            pf = time.time() - t0
            emit({"ev": "prefill", "id": gid, "prompt_tokens": n, "reused": reuse, "source": src, "swa_restored": False, "prefill_s": pf})
            text = self.v.detok(ids)
            delay = 0.03 if "[[slow]]" in text.split("<|message_user|>")[-1] else self.a.token_delay
            out = self.v.tok(self.script(text)) + [EOG]
            maxn = int(r.get("max_tokens", 1024))
            stop_ids = set(r.get("stop_ids") or [])
            reason, ng = "length", 0
            t1 = time.time()
            for t in out:
                if self.cancel.is_set():
                    reason = "cancel"
                    break
                if ng >= maxn:
                    reason = "length"
                    break
                if "[[crash]]" in text and ng == 3:
                    sys.stderr.write("mock: crashing on purpose\n")
                    sys.stderr.flush()
                    import os
                    os._exit(3)
                time.sleep(delay)
                ng += 1
                if t == EOG or t in stop_ids:
                    emit({"ev": "tok", "id": gid, "t": t, "s": "", "sp": True, "final": True})
                    reason = "stop"
                    break
                emit({"ev": "tok", "id": gid, "t": t, "s": self.v.text.get(t, ""), "sp": t >= 199998})
                self.kv.append(t)
            dec = time.time() - t1
            emit({"ev": "done", "id": gid, "reason": reason, "prompt_tokens": n, "reused": reuse, "source": src, "prefilled": n - reuse,
                  "gen_tokens": ng, "last": -1, "prefill_s": pf, "decode_s": dec, "prefill_tps": (n - reuse) / max(pf, 1e-9),
                  "decode_tps": ng / max(dec, 1e-9), "pos": len(self.kv), "seed": r.get("seed", 0)})
        finally:
            self.cur = None
            self.served += 1

    def run(self):
        time.sleep(self.a.load_delay)
        emit({"ev": "ready", "model": "mock", "ctx": self.a.ctx, "vocab": 200058, "load_s": self.a.load_delay, "eog": [EOG], "pid": 0,
              "prefill_chunk": 2048})
        threading.Thread(target=self.reader, daemon=True).start()
        while True:
            r = self.q.get()
            op = r.get("op")
            if op == "generate":
                self.generate(r)
            elif op == "reset":
                self.kv, self.prompt_ckpts = [], []
                emit({"ev": "reset", "rid": r.get("rid", "")})
            elif op == "quit":
                emit({"ev": "bye"})
                return 0
            else:
                emit({"ev": "error", "id": r.get("id", ""), "code": "bad_request", "msg": "unknown op '%s'" % op})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--load-delay", type=float, default=0.2)
    ap.add_argument("--token-delay", type=float, default=0.002)
    ap.add_argument("--prefill-delay", type=float, default=0.01)
    a, _ = ap.parse_known_args()
    sys.exit(Mock(a).run())


if __name__ == "__main__":
    main()
