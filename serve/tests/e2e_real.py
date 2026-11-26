#!/usr/bin/env python3
"""End-to-end check of the API server against the REAL engine (Jetson; loads the model, ~18 GB).

    /data/locks/gpu-run model /data/venv/bin/python serve/tests/e2e_real.py

Starts server + engine on 127.0.0.1:18081 (serve/orinfer.json with host/port/log overridden), then:
chat completion, streamed chat, multi-turn chat with prefix reuse (reasoning dropped and reasoning kept),
cancel by client disconnect, Anthropic messages (plain + stream), text completion, a tool call, a stop
sequence, context overflow. Prints a report and writes .scratch/e2e_real.json. Everything is stopped at the end.
"""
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

PORT = int(os.environ.get("ORINFER_TEST_PORT", "18081"))   # ORINFER_TEST_PORT: another port when the default is taken
SCR = os.path.join(ROOT, ".scratch")
REPORT = {}


def req(method, path, body=None, timeout=600):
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
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    t0 = time.time()
    c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    evs, first, ev = [], None, None
    for raw in r:
        line = raw.decode().rstrip("\n")
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            d = line[6:]
            if first is None and d != "[DONE]" and ('"content"' in d or "reasoning_content" in d or "_delta" in d) and '"role"' not in d:
                first = time.time() - t0
            evs.append((ev, d if d == "[DONE]" else json.loads(d)))
            ev = None
    c.close()
    return r.status, evs, first


def chat(messages, **kw):
    body = {"messages": messages, "temperature": 0, "reasoning_effort": "low", "max_tokens": 1500}
    body.update(kw)
    t0 = time.time()
    st, b = req("POST", "/v1/chat/completions", body)
    return st, b, time.time() - t0


def show(name, ok, detail):
    print("%-4s %-38s %s" % ("OK" if ok else "FAIL", name, detail), flush=True)
    REPORT[name] = {"ok": bool(ok), "detail": detail}


def status():
    return req("GET", "/status.json")[1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="ud | ad (default: the config's)")
    ap.add_argument("--engine", help="engine binary (default: the config's)")
    args = ap.parse_args()
    os.makedirs(SCR, exist_ok=True)
    cfg = server.load_config(os.path.join(SERVE, "orinfer.json"), {"host": "127.0.0.1", "port": PORT, "weights": args.weights,
                                                                    "engine": args.engine})
    cfg["log"] = os.path.join(SCR, "e2e_server.log")
    cfg["engine_log"] = os.path.join(SCR, "e2e_engine.log")
    print("weights %s, engine %s, speculation %s" % (cfg["weights"], cfg["engine"], cfg.get("speculation")), flush=True)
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
        show("health / load", h.get("loaded"), "loaded in %.1f s (engine says %.1f s)" % (time.time() - t0, app.engine.ready_info.get("load_s", 0)))

        # 1. plain chat completion
        st, b, dt = chat([{"role": "user", "content": "What is the capital of France? One word."}])
        m = b["choices"][0]["message"] if st == 200 else {}
        show("chat completion", st == 200 and "paris" in (m.get("content") or "").lower(),
             "%.1f s, content=%r, reasoning %d chars, usage=%s, decode %.1f t/s" % (
                 dt, (m.get("content") or "")[:80], len(m.get("reasoning_content") or ""), b.get("usage"), b.get("timings", {}).get("predicted_per_second", 0)))

        # 2. streamed chat
        st, evs, first = sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 5, comma-separated."}],
                                                      "stream": True, "temperature": 0, "reasoning_effort": "low", "max_tokens": 800,
                                                      "stream_options": {"include_usage": True}})
        chunks = [d for _, d in evs if d != "[DONE]"]
        content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))
        nreason = sum(1 for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("reasoning_content"))
        fin = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0]["finish_reason"]]
        show("streamed chat", st == 200 and "1" in content and "5" in content and evs[-1][1] == "[DONE]",
             "%d chunks (%d reasoning), first delta after %.2f s, content=%r, finish=%s, usage chunk=%s" % (
                 len(chunks), nreason, first or -1, content[:60], fin, "usage" in chunks[-1]))

        # 3. multi-turn chat, reasoning dropped (prompt checkpoint path)
        sysmsg = {"role": "system", "content": "You are a concise assistant."}
        msgs = [sysmsg, {"role": "user", "content": "Give me three facts about the Moon, as a numbered list."}]
        turns = []
        for k, follow in enumerate(["Now one fact about Mars.", "Which of these two bodies is larger?", "Answer the last question in French."]):
            st, b, dt = chat(msgs)
            tm, u = b["timings"], b["usage"]
            turns.append({"turn": k + 1, "prompt": u["prompt_tokens"], "cached": tm["cache_n"], "source": tm["cache_source"],
                          "prefilled": tm["prompt_n"], "ttft_ms": tm["ttft_ms"], "prefill_ms": tm["prompt_ms"], "gen": u["completion_tokens"]})
            msgs = msgs + [{"role": "assistant", "content": b["choices"][0]["message"]["content"] or ""}, {"role": "user", "content": follow}]
        st, b, dt = chat(msgs)
        tm, u = b["timings"], b["usage"]
        turns.append({"turn": 4, "prompt": u["prompt_tokens"], "cached": tm["cache_n"], "source": tm["cache_source"], "prefilled": tm["prompt_n"],
                      "ttft_ms": tm["ttft_ms"], "prefill_ms": tm["prompt_ms"], "gen": u["completion_tokens"]})
        ok = all(t["cached"] > 0 and t["source"] == "prompt_ckpt" for t in turns[1:])
        show("multi-turn, reasoning dropped", ok, json.dumps(turns))
        print("     last answer:", repr((b["choices"][0]["message"]["content"] or "")[:120]))

        # 4. multi-turn with reasoning sent back (live-state path when retokenization matches)
        msgs = [{"role": "user", "content": "Name a prime number between 10 and 20."}]
        turns = []
        for follow in ["Is it odd?", "Double it."]:
            st, b, dt = chat(msgs)
            tm, u = b["timings"], b["usage"]
            turns.append({"prompt": u["prompt_tokens"], "cached": tm["cache_n"], "source": tm["cache_source"], "prefilled": tm["prompt_n"],
                          "ttft_ms": tm["ttft_ms"]})
            mm = b["choices"][0]["message"]
            msgs = msgs + [{"role": "assistant", "content": mm["content"] or "", "reasoning_content": mm.get("reasoning_content") or ""},
                           {"role": "user", "content": follow}]
        st, b, dt = chat(msgs)
        tm, u = b["timings"], b["usage"]
        turns.append({"prompt": u["prompt_tokens"], "cached": tm["cache_n"], "source": tm["cache_source"], "prefilled": tm["prompt_n"], "ttft_ms": tm["ttft_ms"]})
        show("multi-turn, reasoning kept", all(t["cached"] > 0 for t in turns[1:]), json.dumps(turns))

        # 5. cancel by client disconnect (streaming)
        s = socket.create_connection(("127.0.0.1", PORT))
        body = json.dumps({"messages": [{"role": "user", "content": "Write a very long, detailed essay about the history of mathematics."}],
                           "stream": True, "reasoning_effort": "high", "max_tokens": 4000}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        got = b""
        while got.count(b"data: ") < 40:
            got += s.recv(65536)
        s.close()
        tc = time.time()
        while time.time() - tc < 10:
            stt = status()
            if stt["current"] is None:
                break
            time.sleep(0.05)
        r0 = stt["recent"][0]
        show("cancel on disconnect", r0["finish"] == "cancel" and stt["current"] is None,
             "engine idle %.2f s after the client closed; %d tokens generated; finish=%s status=%s" % (time.time() - tc, r0["gen_tokens"], r0["finish"], r0["status"]))
        # 5b. cancel of a non-streaming request
        s = socket.create_connection(("127.0.0.1", PORT))
        body = json.dumps({"messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}], "max_tokens": 4000}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(3)
        s.close()
        tc = time.time()
        while time.time() - tc < 10:
            stt = status()
            if stt["current"] is None:
                break
            time.sleep(0.05)
        r0 = stt["recent"][0]
        show("cancel non-streaming", r0["finish"] == "cancel", "engine idle %.2f s after close; %d tokens; finish=%s" % (time.time() - tc, r0["gen_tokens"], r0["finish"]))

        # 6. Anthropic messages, plain and streamed
        st, b = req("POST", "/v1/messages", {"model": "x", "max_tokens": 800, "temperature": 0, "reasoning_effort": "low",
                                             "messages": [{"role": "user", "content": "Say hello in Spanish, one word."}]})
        kinds = [c["type"] for c in b.get("content", [])]
        text = "".join(c.get("text", "") for c in b.get("content", []) if c["type"] == "text")
        show("anthropic messages", st == 200 and "text" in kinds, "blocks=%s text=%r stop=%s usage=%s" % (kinds, text[:40], b.get("stop_reason"), b.get("usage")))
        st, evs, first = sse("/v1/messages", {"max_tokens": 800, "temperature": 0, "stream": True, "reasoning_effort": "low",
                                              "messages": [{"role": "user", "content": "Say goodbye in German, one word."}]})
        types = [e for e, _ in evs]
        blocks = [d["content_block"]["type"] for e, d in evs if e == "content_block_start"]
        text = "".join(d["delta"].get("text", "") for e, d in evs if e == "content_block_delta")
        show("anthropic stream", st == 200 and types[0] == "message_start" and types[-1] == "message_stop",
             "%d events, blocks=%s, text=%r" % (len(evs), blocks, text[:40]))

        # 7. raw text completion
        st, b = req("POST", "/v1/completions", {"prompt": "The three primary colors are", "max_tokens": 24, "temperature": 0})
        show("text completion", st == 200 and b["choices"][0]["text"], "text=%r finish=%s" % (b["choices"][0]["text"][:80] if st == 200 else b, b.get("choices", [{}])[0].get("finish_reason")))

        # 8. tool call
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                                                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        st, b, dt = chat([{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}], tools=tools)
        ch = b["choices"][0]
        tcs = ch["message"].get("tool_calls") or []
        show("tool call (openai)", st == 200 and tcs and tcs[0]["function"]["name"] == "get_weather",
             "finish=%s calls=%s content=%r" % (ch["finish_reason"], [(t["function"]["name"], t["function"]["arguments"]) for t in tcs], (ch["message"].get("content") or "")[:60]))
        if tcs:
            msgs = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}, ch["message"],
                    {"role": "tool", "tool_call_id": tcs[0]["id"], "content": json.dumps({"temp_c": 14, "sky": "light rain"})}]
            st, b, dt = chat(msgs, tools=tools)
            show("tool result round trip", st == 200 and b["choices"][0]["message"]["content"],
                 "answer=%r cached=%s" % ((b["choices"][0]["message"]["content"] or "")[:100], b["timings"]["cache_n"]))

        # 9. stop sequence on real output
        st, b, dt = chat([{"role": "user", "content": "List the numbers 1 to 10, one per line, nothing else."}], stop=["5"])
        c = b["choices"][0]["message"]["content"] or ""
        show("stop sequence", st == 200 and "5" not in c and "6" not in c, "content=%r finish=%s" % (c, b["choices"][0]["finish_reason"]))

        # 10. context overflow
        st, b = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "lorem ipsum " * 40000}]})
        show("context overflow -> 400", st == 400 and b["error"]["code"] == "context_length_exceeded", b["error"]["message"][:120] if st == 400 else str(st))

        stt = status()
        show("status endpoint", stt["engine"]["loaded"], "requests=%s last=%s mem=%s" % (stt["requests"], stt["last"], stt["memory"]))
    finally:
        app.shutdown()
        srv.shutdown()
        srv.server_close()
        with open(os.path.join(SCR, "e2e_real_%s.json" % cfg["weights"]), "w") as f:
            json.dump(REPORT, f, indent=1)
    bad = [k for k, v in REPORT.items() if not v["ok"]]
    print("RESULT:", "all checks passed" if not bad else "FAILED: %s" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
