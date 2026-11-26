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
Images: {"image": {"data": BASE64, "sha256": HEX}} segments take ceil(w/40) * ceil(h/40) positions (capped at 4096)
for PNGs (size from the IHDR chunk), 64 for JPEGs; anything else is "cannot decode image". An embedding cache is
simulated (same keys, reported like the real engine's "vision" stats).
Speculation: "speculation": "auto" (the default, --spec) emits the tokens in bursts of 1-4 (cycling), as verify rounds do,
and checks for a cancel only between bursts; "off" one at a time. done carries a "spec" report like the real engine's.
"""
import argparse
import base64
import binascii
import hashlib
import json
import struct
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
        self.iids = {}          # image key -> iid
        self.emb_cache = set()  # keys with "embeddings"
        self.encodes = 0

    def image(self, seg):
        im = seg["image"]
        data = im.get("data") if isinstance(im, dict) else im
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError, TypeError):
            return None, "image data is not valid base64"
        if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
            w, h = struct.unpack(">II", raw[16:24])
            if w * h > 50e6:
                return None, "image too large: %d x %d px (%.1f megapixels); the limit is 50 megapixels" % (w, h, w * h / 1e6)
            rows = min(-(-w // 40) * -(-h // 40), 4096)
        elif raw[:3] == b"\xff\xd8\xff":
            rows = 64
        else:
            return None, "cannot decode image: unknown image type"
        key = (im.get("sha256") if isinstance(im, dict) else None) or hashlib.sha256(raw).hexdigest()
        iid = self.iids.setdefault(key, len(self.iids))
        return (key, [-1 - (iid * 8192 + r) for r in range(rows)]), None

    def build(self, req, spans=None):
        ids = []
        if "input" not in req:
            return self.v.tok(req.get("text", "")), None
        for seg in req.get("input") or []:
            if "ids" in seg:
                ids += [int(x) for x in seg["ids"]]
            elif "text" in seg:
                ids += self.v.tok(seg["text"])
            elif "image" in seg:
                r, err = self.image(seg)
                if err:
                    return None, err
                if spans is not None:
                    spans.append((len(ids), len(r[1]), r[0]))
                ids += r[1]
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
                emit({"ev": "tokens", "rid": rid, "ids": ids, "image_tokens": sum(1 for t in ids if t < 0)} if err is None
                     else {"ev": "error", "rid": rid, "code": "bad_request", "msg": err})
            elif op == "detokenize":
                emit({"ev": "text", "rid": rid, "text": self.v.detok(r.get("ids") or [])})
            elif op == "status":
                emit({"ev": "status", "rid": rid, "busy": self.cur is not None, "current": self.cur or "", "pos": len(self.kv),
                      "ctx": self.a.ctx, "queued": self.q.qsize(), "served": self.served, "gpu_free_mib": 0, "gpu_total_mib": 0,
                      "vision": True, "image_cache": {"entries": len(self.emb_cache), "encodes": self.encodes},
                      "speculation": {"default": self.a.spec, "drafter": "mock", "requests": self.served}})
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
        spans = []
        ids, err = self.build(r, spans)
        try:
            if err:
                emit({"ev": "error", "id": gid, "code": "bad_request", "msg": err})
                return
            n = len(ids)
            if r.get("speculation") not in (None, "auto", "off"):
                emit({"ev": "error", "id": gid, "code": "bad_request", "msg": "speculation must be \"auto\" or \"off\""})
                return
            if 1024 < int(r.get("top_k", 0)) < 200058:
                emit({"ev": "error", "id": gid, "code": "bad_request", "msg": "top_k above 1024 is not supported"})
                return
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
            enc = hit = inpre = 0
            for pos, rows, key in spans:
                if pos + rows <= reuse:
                    inpre += 1
                elif key in self.emb_cache:
                    hit += 1
                else:
                    enc += 1
                    self.encodes += 1
                    self.emb_cache.add(key)
            vision = {"images": len(spans), "image_tokens": sum(s[1] for s in spans), "images_encoded": enc, "images_cached": hit,
                      "images_in_reused_prefix": inpre, "encode_s": 0.001 * enc}
            self.kv = list(ids)
            if r.get("checkpoint", True):
                self.prompt_ckpts = (self.prompt_ckpts + [list(ids)])[-4:]
            time.sleep(self.a.prefill_delay)
            pf = time.time() - t0
            emit({"ev": "prefill", "id": gid, "prompt_tokens": n, "reused": reuse, "source": src, "swa_restored": False, "prefill_s": pf,
                  "vision": vision})
            text = self.v.detok(ids)
            delay = 0.03 if "[[slow]]" in text.split("<|message_user|>")[-1] else self.a.token_delay
            out = self.v.tok(self.script(text)) + [EOG]
            maxn = int(r.get("max_tokens", 1024))
            stop_ids = set(r.get("stop_ids") or [])
            mode = r.get("speculation") or self.a.spec
            reason, ng, i, burst, rounds, plain = "length", 0, 0, 0, 0, 0
            t1 = time.time()
            while i < len(out):
                if self.cancel.is_set():
                    reason = "cancel"
                    break
                if ng >= maxn:
                    reason = "length"
                    break
                if "[[crash]]" in text and ng >= 3:
                    sys.stderr.write("mock: crashing on purpose\n")
                    sys.stderr.flush()
                    import os
                    os._exit(3)
                k = 1
                if mode == "auto":
                    burst = burst % 4 + 1
                    k = burst
                    rounds += k > 1
                    plain += k == 1
                else:
                    plain += 1
                time.sleep(delay * k)  # same time per token as one at a time
                done_now = False
                for t in out[i:i + k]:
                    if ng >= maxn:
                        break
                    i += 1
                    ng += 1
                    if t == EOG or t in stop_ids:
                        emit({"ev": "tok", "id": gid, "t": t, "s": "", "sp": True, "final": True})
                        reason, done_now = "stop", True
                        break
                    emit({"ev": "tok", "id": gid, "t": t, "s": self.v.text.get(t, ""), "sp": t >= 199998})
                    self.kv.append(t)
                if done_now:
                    break
            dec = time.time() - t1
            spec = {"mode": mode, "fallback": "", "rounds": rounds, "plain_steps": plain, "tokens_per_round": 2.5 if rounds else 0.0,
                    "drafted": 3 * rounds, "accepted": 2 * rounds, "accept_rate": 0.667 if rounds else 0.0, "wasted_drafts": 0}
            emit({"ev": "done", "id": gid, "reason": reason, "prompt_tokens": n, "reused": reuse, "source": src, "prefilled": n - reuse,
                  "gen_tokens": ng, "last": -1, "prefill_s": pf, "decode_s": dec, "prefill_tps": (n - reuse) / max(pf, 1e-9),
                  "decode_tps": ng / max(dec, 1e-9), "pos": len(self.kv), "seed": r.get("seed", 0), "vision": vision, "spec": spec})
        finally:
            self.cur = None
            self.served += 1

    def run(self):
        time.sleep(self.a.load_delay)
        emit({"ev": "ready", "model": "mock", "ctx": self.a.ctx, "vocab": 200058, "load_s": self.a.load_delay, "eog": [EOG], "pid": 0,
              "prefill_chunk": 2048, "vision": True, "image_max_tokens": 4096})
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
    ap.add_argument("--spec", default="auto")
    a, _ = ap.parse_known_args()
    sys.exit(Mock(a).run())


if __name__ == "__main__":
    main()
