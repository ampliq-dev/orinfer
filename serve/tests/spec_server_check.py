#!/usr/bin/env python3
"""Speculative decoding through the real HTTP server (loads the model): auto vs off, both APIs.

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/spec_server_check.py [--weights ud|ad]

Starts server + engine on 127.0.0.1:18082 and checks, at temperature 0, that "speculation": "auto" and "off" return
identical text (and identical usage / finish) for: a plain prompt; a multi-turn chat that reuses the prefix (prompt
checkpoint); a regenerated turn (prompt checkpoint with its logits, no prefill); a completion resumed from a decode
checkpoint; a prompt with an image and a turn after it; a request cut by a stop sequence; one cut by max_tokens; a
tool call; streaming vs non-streaming. Also: the drafter state after a checkpoint restore equals a cold run's (same
gate decisions), seeded temperature-1 requests sent twice return the same text, cancel on client disconnect in the
middle of a speculative generation, timings / status report speculation. Writes .scratch/spec_server_<weights>.json.
"""
import argparse
import base64
import http.client
import json
import os
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
ROOT = os.path.dirname(SERVE)
sys.path.insert(0, SERVE)
import server  # noqa: E402

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18082"))   # ORINFER_TEST_PORT: another port when the default is taken
SCR = os.path.join(ROOT, ".scratch")
IMG = "/data/orinfer-vision-ref/img/chart.png"
REPORT = []


def req(method, path, body=None, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    try:
        return r.status, json.loads(data)
    except ValueError:
        return r.status, data


def sse(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    evs, ev = [], None
    for raw in r:
        line = raw.decode("utf-8").rstrip("\n")  # strict: a broken UTF-8 sequence raises
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            d = line[6:]
            evs.append((ev, d if d == "[DONE]" else json.loads(d)))
            ev = None
    c.close()
    return r.status, evs


def show(name, ok, detail):
    print("%-4s %-50s %s" % ("OK" if ok else "FAIL", name, detail), flush=True)
    REPORT.append({"case": name, "ok": bool(ok), "detail": detail})


def chat(messages, mode, **kw):
    body = {"messages": messages, "temperature": 0, "reasoning_effort": "low", "max_tokens": 600, "speculation": mode}
    body.update(kw)
    st, b = req("POST", "/v1/chat/completions", body)
    if st != 200:
        raise RuntimeError("%s %s" % (st, b))
    return b


def msg(b):
    m = b["choices"][0]["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]  # ids are random
    return (m.get("reasoning_content") or "", m.get("content") or "", json.dumps(calls), b["choices"][0]["finish_reason"],
            b["usage"]["completion_tokens"], b["usage"]["prompt_tokens"])


def sp(b):
    s = b["timings"].get("speculation") or {}
    return "%s rounds %d tok/round %.2f acc %.2f plain %d" % (s.get("mode"), s.get("rounds", 0), s.get("tokens_per_round", 0),
                                                          s.get("accept_rate", 0), s.get("plain_steps", 0))


def gate(b):
    s = b["timings"].get("speculation") or {}
    return (s.get("rounds"), s.get("plain_steps"), s.get("drafted"), s.get("accepted"), s.get("wasted_drafts"), json.dumps(s.get("drafts_per_round")))


def same(name, a, b, extra_ok=True, extra=""):
    ma, mb = msg(a), msg(b)
    ok = ma == mb and extra_ok
    det = "%s; finish %s/%s, completion %d/%d, prompt %d, cache %s/%d vs %s/%d | auto: %s%s" % (
        "identical" if ma == mb else "DIFFER (%s)" % ", ".join(k for k, x, y in zip(("reasoning", "content", "tools", "finish", "usage", "prompt"), ma, mb) if x != y),
        ma[3], mb[3], ma[4], mb[4], ma[5], a["timings"]["cache_source"], a["timings"]["cache_n"], b["timings"]["cache_source"],
        b["timings"]["cache_n"], sp(b), extra)
    show(name, ok, det)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ud")
    ap.add_argument("--engine", help="engine binary (default: the config's)")
    args = ap.parse_args()
    os.makedirs(SCR, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": args.weights,
                                                                    "engine": args.engine})
    cfg["log"] = os.path.join(SCR, "spec_server.log")
    cfg["engine_log"] = os.path.join(SCR, "spec_server_engine.log")
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t0 = time.time()
    app.start()
    try:
        while time.time() - t0 < 300:
            st, h = req("GET", "/health")
            if st == 200 and h.get("loaded"):
                break
            time.sleep(1)
        st, s = req("GET", "/status.json")
        show("load + status speculation", st == 200 and s.get("speculation", {}).get("default") == "auto",
             "loaded in %.1f s; %s" % (time.time() - t0, json.dumps(s.get("speculation"))))

        # 1. plain prompt, both cold
        u = [{"role": "user", "content": "Write a Python function that merges overlapping intervals, with a docstring and three unit tests."}]
        a = chat(u, "off", cache_prompt=False)
        b = chat(u, "auto", cache_prompt=False)
        same("plain prompt (cold vs cold)", a, b)
        # 2. regenerate: the same prompt again restores the prompt checkpoint with its logits (no prefill); the drafter's
        #    context and Markov state come from the checkpoint: same gate decisions as the cold run
        c = chat(u, "auto")
        same("regenerate (prompt checkpoint, no prefill)", a, c, gate(c) == gate(b) and c["timings"]["prompt_n"] == 0,
             " | gate decisions %s cold" % ("= " if gate(c) == gate(b) else "!="))

        # 3. multi-turn chat reusing the prefix (answers sent back without reasoning: prompt checkpoint)
        def convo(mode, tag):
            msgs = [{"role": "system", "content": "You are a concise assistant (%s)." % tag},
                    {"role": "user", "content": "Give me three facts about the Moon, as a numbered list."}]
            out = []
            for follow in ["Now one fact about Mars.", "Which of these two bodies is larger?"]:
                r = chat(msgs, mode)
                out.append(r)
                msgs = msgs + [{"role": "assistant", "content": r["choices"][0]["message"]["content"] or ""}, {"role": "user", "content": follow}]
            out.append(chat(msgs, mode))
            return out, msgs
        A, _ = convo("off", "conv")
        B, msgs = convo("auto", "conv")
        for i in range(3):
            same("multi-turn chat, turn %d" % (i + 1), A[i], B[i], i == 0 or B[i]["timings"]["cache_source"] == A[i]["timings"]["cache_source"] == "prompt_ckpt")
        cold = chat(msgs, "auto", cache_prompt=False)
        same("turn 3 cold vs from checkpoint (auto)", cold, B[2], gate(cold) == gate(B[2]), " | gate decisions %s" % ("equal" if gate(cold) == gate(B[2]) else "DIFFER"))

        # 4. completion resumed from a decode checkpoint (prompt = an earlier prompt + most of its generated text)
        p = "Here is a long, detailed essay about the history of the printing press:\n\n"
        res = {}
        for mode in ("off", "auto"):
            st, r1 = req("POST", "/v1/completions", {"prompt": p, "max_tokens": 700, "temperature": 0, "speculation": mode, "ignore_eos": True})
            txt = r1["choices"][0]["text"]
            p2 = p + txt[:int(len(txt) * 0.85)] + " In short,"
            st, r2 = req("POST", "/v1/completions", {"prompt": p2, "max_tokens": 64, "temperature": 0, "speculation": mode})
            res[mode] = (r1, r2)
        (a1, a2), (b1, b2) = res["off"], res["auto"]
        ok = a1["choices"][0]["text"] == b1["choices"][0]["text"] and a2["choices"][0]["text"] == b2["choices"][0]["text"]
        show("completion resumed from a decode checkpoint", ok and a2["timings"]["cache_source"] == b2["timings"]["cache_source"] == "decode_ckpt"
             and a2["timings"]["cache_n"] == b2["timings"]["cache_n"],
             "700-token text %s, resumed text %s, cache %s/%d vs %s/%d | auto: %s / %s" % (
                 "identical" if a1["choices"][0]["text"] == b1["choices"][0]["text"] else "DIFFER",
                 "identical" if a2["choices"][0]["text"] == b2["choices"][0]["text"] else "DIFFER",
                 a2["timings"]["cache_source"], a2["timings"]["cache_n"], b2["timings"]["cache_source"], b2["timings"]["cache_n"], sp(b1), sp(b2)))

        # 5. image prompt and a turn after it
        with open(IMG, "rb") as f:
            url = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        def img_convo(mode):
            m1 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this chart briefly."}]}]
            r1 = chat(m1, mode)
            m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"] or ""}, {"role": "user", "content": "Which value is the largest?"}]
            return r1, chat(m2, mode)
        (a1, a2), (b1, b2) = img_convo("off"), img_convo("auto")
        same("image prompt", a1, b1)
        same("image conversation, turn 2", a2, b2, b2["timings"]["cache_source"] == a2["timings"]["cache_source"])

        # 6. stop sequence and max_tokens cutting the answer; Anthropic endpoint too
        u6 = [{"role": "user", "content": "List the numbers 1 to 20, one per line, nothing else."}]
        a, b = chat(u6, "off", stop=["7"]), chat(u6, "auto", stop=["7"])
        same("stop sequence", a, b, "7" not in (b["choices"][0]["message"]["content"] or ""))
        for mt in (40, 77):
            a, b = chat(u6, "off", max_tokens=mt), chat(u6, "auto", max_tokens=mt)
            same("max_tokens %d" % mt, a, b, b["usage"]["completion_tokens"] == mt and b["choices"][0]["finish_reason"] == "length")
        an = {}
        for mode in ("off", "auto"):
            st, r = req("POST", "/v1/messages", {"max_tokens": 600, "temperature": 0, "reasoning_effort": "low", "stop_sequences": ["7"],
                                                 "speculation": mode, "messages": u6})
            an[mode] = r
        show("anthropic stop sequence", json.dumps(an["off"]["content"]) == json.dumps(an["auto"]["content"]) and an["off"]["usage"] == an["auto"]["usage"]
             and an["auto"]["stop_reason"] == "stop_sequence", "usage %s / %s, stop %s" % (an["off"]["usage"], an["auto"]["usage"], an["auto"]["stop_reason"]))

        # 7. tool call
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                                                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        u7 = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        a, b = chat(u7, "off", tools=tools), chat(u7, "auto", tools=tools)
        same("tool call", a, b, b["choices"][0]["finish_reason"] == "tool_calls")

        # 8. streaming in bursts: the stream reassembles to the non-streaming answer; UTF-8 and the reasoning split hold
        u8 = [{"role": "user", "content": "Write one short line in each of German (with umlauts), Japanese and Russian, then two emoji."}]
        ref = chat(u8, "auto", cache_prompt=False)
        st, evs = sse("/v1/chat/completions", {"messages": u8, "temperature": 0, "reasoning_effort": "low", "max_tokens": 600, "stream": True,
                                               "speculation": "auto", "cache_prompt": False, "stream_options": {"include_usage": True}})
        chunks = [d for _, d in evs if d != "[DONE]"]
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c.get("choices"))
        usage = [c["usage"] for c in chunks if c.get("usage")]
        r, cc = ref["choices"][0]["message"].get("reasoning_content") or "", ref["choices"][0]["message"].get("content") or ""
        show("stream in bursts == non-stream", content == cc and reasoning == r and usage and usage[0]["completion_tokens"] == ref["usage"]["completion_tokens"]
             and evs[-1][1] == "[DONE]" and "�" not in content,
             "%d chunks, content %r, usage %s" % (len(chunks), content[:80], usage[0] if usage else None))
        st, evs = sse("/v1/messages", {"max_tokens": 600, "temperature": 0, "stream": True, "reasoning_effort": "low", "speculation": "auto", "messages": u8})
        types = [e for e, _ in evs]
        text = "".join(d["delta"].get("text", "") for e, d in evs if e == "content_block_delta")
        show("anthropic stream in bursts", types[0] == "message_start" and types[-1] == "message_stop" and text == cc,
             "%d events, text %s" % (len(evs), "= non-stream" if text == cc else "DIFFERS: %r" % text[:80]))

        # 9. seeded temperature 1, sent twice
        for mode in ("auto", "off"):
            kw = dict(temperature=1.0, seed=1234, max_tokens=300)
            x, y = chat(u, mode, **kw), chat(u, mode, **kw)
            show("seeded T=1 twice (%s)" % mode, msg(x) == msg(y), "cache %s then %s | %s" % (x["timings"]["cache_source"], y["timings"]["cache_source"], sp(x)))
        kw = dict(temperature=1.0, top_k=0, top_p=1.0, seed=99, max_tokens=300)
        x, y = chat(u, "auto", **kw), chat(u, "auto", cache_prompt=False, **kw)
        show("seeded T=1 top-k 0 (checkpoint vs cold)", msg(x) == msg(y) and gate(x) == gate(y), sp(x))

        # 10. cancel on client disconnect in the middle of a speculative generation; the next request works
        s = socket.create_connection(("127.0.0.1", PORT))
        body = json.dumps({"messages": [{"role": "user", "content": "Write a very long, detailed essay about the history of mathematics."}],
                           "stream": True, "temperature": 0, "reasoning_effort": "high", "max_tokens": 4000, "speculation": "auto"}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        got = b""
        while got.count(b"data: ") < 60:
            got += s.recv(65536)
        s.close()
        tc = time.time()
        while time.time() - tc < 10:
            st, stt = req("GET", "/status.json")
            if stt["current"] is None:
                break
            time.sleep(0.05)
        idle = time.time() - tc  # measured before the next request
        r0 = stt["recent"][0]
        nxt = chat(u6, "auto", max_tokens=40)
        show("cancel on disconnect (auto)", r0["finish"] == "cancel" and stt["current"] is None and nxt["usage"]["completion_tokens"] == 40,
             "idle %.2f s after close, %d tokens, %s; next request ok" % (idle, r0["gen_tokens"], json.dumps(r0.get("speculation"))))

        st, s = req("GET", "/status.json")
        show("status totals", s["speculation"].get("rounds", 0) > 0, json.dumps(s["speculation"]))
        st, m = req("GET", "/metrics")
        show("metrics", "orinfer_spec_accept_rate" in m, "")
    finally:
        app.shutdown()
        srv.shutdown()
        srv.server_close()
        with open(os.path.join(SCR, "spec_server_%s.json" % args.weights), "w") as f:
            json.dump(REPORT, f, indent=1)
    bad = [r["case"] for r in REPORT if not r["ok"]]
    print("RESULT:", "all %d checks passed" % len(REPORT) if not bad else "FAILED: %s" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
