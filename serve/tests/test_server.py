#!/usr/bin/env python3
"""API tests against the mock engine (no GPU, no model; runs anywhere with Python 3 + jinja2).

    python3 serve/tests/test_server.py            # or: python3 -m unittest serve/tests/test_server.py -v

Needs the model's chat template; set ORINFER_TEMPLATE if it is not at the Jetson path.
Covers: health/models, chat completions (stream + non-stream, reasoning split, usage, stop sequences, tools),
completions, Anthropic messages (stream + non-stream, thinking, tool_use), cancel on client disconnect,
FIFO queueing, context overflow, malformed input, images (data URLs, Anthropic base64, cache / reuse reporting,
remote URL / bad base64 / undecodable / oversized / overflow errors), API key, engine crash + restart.
"""
import base64
import http.client
import json
import os
import socket
import struct
import sys
import threading
import time
import unittest
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SERVE = os.path.dirname(HERE)
sys.path.insert(0, SERVE)
import server  # noqa: E402

TEMPLATE = os.environ.get("ORINFER_TEMPLATE", "/data/models/inkling2-mini-orig/chat_template.jinja")
if not os.path.exists(TEMPLATE):
    alt = os.path.join(HERE, "fixtures", "chat_template.jinja")
    TEMPLATE = alt if os.path.exists(alt) else TEMPLATE

def png(w, h, header_only=False):
    """A valid w x h grey PNG (or just its signature + IHDR, which is all a size probe reads)."""
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    if header_only:
        return out
    raw = b"".join(b"\x00" + bytes((x * 7 + y * 3) & 255 for x in range(w)) for y in range(h))
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def data_url(b, mt="image/png"):
    return "data:%s;base64,%s" % (mt, base64.b64encode(b).decode())


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "weather",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}


def start(api_key=None, ctx=4096, token_delay=0.002):
    cfg = server.load_config(None, {})
    cfg.update({"engine_cmd": [sys.executable, os.path.join(SERVE, "mock_engine.py"), "--ctx", str(ctx), "--load-delay", "0.1",
                               "--token-delay", str(token_delay)],
                "chat_template": TEMPLATE, "api_key": api_key, "host": "127.0.0.1", "port": 0, "max_queue": 8,
                "restart_on_crash": True, "model_name": "test-model"})
    app = server.App(cfg)
    srv = server.make_server(app, "127.0.0.1", 0)
    app.start()
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    assert app.engine.wait_ready(10)
    return app, srv, srv.server_address[1]


class Base(unittest.TestCase):
    api_key = None
    ctx = 4096

    @classmethod
    def setUpClass(cls):
        cls.app, cls.srv, cls.port = start(cls.api_key, cls.ctx)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.app.shutdown()

    def req(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        txt = r.read().decode()
        c.close()
        try:
            return r.status, json.loads(txt) if txt else None
        except ValueError:
            return r.status, txt

    def sse(self, path, body, headers=None):
        """Returns (status, list of (event, data)) for a streaming request."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        c.request("POST", path, body=json.dumps(body).encode(), headers=h)
        r = c.getresponse()
        if r.status != 200:
            out = r.read().decode()
            c.close()
            return r.status, json.loads(out)
        events, ev = [], None
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                d = line[6:]
                events.append((ev, d if d == "[DONE]" else json.loads(d)))
                ev = None
        c.close()
        return 200, events

    def chat(self, text, **kw):
        body = {"model": "x", "messages": [{"role": "user", "content": text}]}
        body.update(kw)
        return self.req("POST", "/v1/chat/completions", body)


class TestBasics(Base):
    def test_health_models(self):
        st, b = self.req("GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(b["loaded"], True)
        self.assertEqual(b["status"], "ok")
        st, b = self.req("GET", "/v1/models")
        self.assertEqual(b["data"][0]["id"], "test-model")
        self.assertEqual(b["data"][0]["meta"]["context_length"], self.ctx)

    def test_web_pages(self):
        for p in ("/", "/status"):
            st, b = self.req("GET", p)
            self.assertEqual(st, 200)
            self.assertIn("<html", b.lower())

    def test_chat_nonstream(self):
        st, b = self.chat("hello there", temperature=0)
        self.assertEqual(st, 200, b)
        m = b["choices"][0]["message"]
        self.assertEqual(m["content"], "Echo: hello there")
        self.assertEqual(m["reasoning_content"], "Thinking about: hello there")
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        u = b["usage"]
        self.assertGreater(u["prompt_tokens"], 5)
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])
        self.assertGreater(u["completion_tokens_details"]["reasoning_tokens"], 0)
        self.assertIn("predicted_per_second", b["timings"])

    def test_chat_stream(self):
        st, evs = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "stream me"}], "stream": True,
                                                    "stream_options": {"include_usage": True}})
        self.assertEqual(st, 200)
        self.assertEqual(evs[-1][1], "[DONE]")
        chunks = [d for _, d in evs[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks if c["choices"])
        self.assertEqual(content, "Echo: stream me")
        self.assertEqual(reasoning, "Thinking about: stream me")
        fin = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        self.assertEqual(fin[0]["choices"][0]["finish_reason"], "stop")
        self.assertIn("usage", chunks[-1])
        self.assertEqual(chunks[-1]["choices"], [])

    def test_max_tokens_length(self):
        st, b = self.chat("[[long]] go", max_tokens=20)
        self.assertEqual(b["choices"][0]["finish_reason"], "length")
        self.assertEqual(b["usage"]["completion_tokens"], 20)
        st, b = self.chat("[[long]] go", max_completion_tokens=7)
        self.assertEqual(b["usage"]["completion_tokens"], 7)

    def test_stop_sequence(self):
        st, b = self.chat("[[stop]]", stop=["STOP"])
        self.assertEqual(b["choices"][0]["message"]["content"], "alpha beta ")
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        st, evs = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "[[stop]]"}], "stream": True, "stop": "TOP g"})
        content = "".join(d["choices"][0]["delta"].get("content") or "" for _, d in evs[:-1] if d["choices"])
        self.assertEqual(content, "alpha beta S")
        self.assertNotIn("gamma", content)

    def test_completions(self):
        st, b = self.req("POST", "/v1/completions", {"prompt": "<|message_user|><|content_text|>hi<|end_message|><|message_model|>", "max_tokens": 50})
        self.assertEqual(st, 200, b)
        self.assertIn("Echo: hi", b["choices"][0]["text"])
        self.assertEqual(b["object"], "text_completion")
        st, evs = self.sse("/v1/completions", {"prompt": "<|message_user|><|content_text|>yo<|end_message|><|message_model|>", "stream": True})
        text = "".join(d["choices"][0]["text"] for _, d in evs[:-1] if d["choices"])
        self.assertIn("Echo: yo", text)
        st, b = self.req("POST", "/v1/completions", {"prompt": [200000, 200004, 1005], "max_tokens": 5})
        self.assertEqual(st, 200, b)

    def test_messages_nonstream(self):
        st, b = self.req("POST", "/v1/messages", {"model": "x", "max_tokens": 200, "system": "be nice",
                                                  "messages": [{"role": "user", "content": "anthropic hi"}]})
        self.assertEqual(st, 200, b)
        self.assertEqual(b["type"], "message")
        self.assertEqual([c["type"] for c in b["content"]], ["thinking", "text"])
        self.assertEqual(b["content"][1]["text"], "Echo: anthropic hi")
        self.assertEqual(b["stop_reason"], "end_turn")
        self.assertGreater(b["usage"]["output_tokens"], 0)
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 200, "thinking": {"type": "disabled"},
                                                  "messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]})
        self.assertEqual([c["type"] for c in b["content"]], ["text"])

    def test_messages_stream(self):
        st, evs = self.sse("/v1/messages", {"max_tokens": 200, "stream": True, "messages": [{"role": "user", "content": "s"}]})
        types = [e for e, _ in evs]
        self.assertEqual(types[0], "message_start")
        self.assertEqual(types[-1], "message_stop")
        self.assertIn("content_block_start", types)
        starts = [d["content_block"]["type"] for e, d in evs if e == "content_block_start"]
        self.assertEqual(starts, ["thinking", "text"])
        text = "".join(d["delta"].get("text", "") for e, d in evs if e == "content_block_delta")
        self.assertEqual(text, "Echo: s")
        md = [d for e, d in evs if e == "message_delta"][0]
        self.assertEqual(md["delta"]["stop_reason"], "end_turn")

    def test_messages_stop_and_max(self):
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 200, "stop_sequences": ["STOP"], "messages": [{"role": "user", "content": "[[stop]]"}]})
        self.assertEqual(b["stop_reason"], "stop_sequence")
        self.assertEqual(b["stop_sequence"], "STOP")
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": "[[long]]"}]})
        self.assertEqual(b["stop_reason"], "max_tokens")

    def test_count_tokens(self):
        st, b = self.req("POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "count me"}]})
        self.assertEqual(st, 200)
        self.assertGreater(b["input_tokens"], 3)

    def test_tools_openai(self):
        msgs = [{"role": "user", "content": "[[tool]] weather?"}]
        st, b = self.req("POST", "/v1/chat/completions", {"messages": msgs, "tools": [WEATHER]})
        self.assertEqual(st, 200, b)
        ch = b["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        tc = ch["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Paris", "days": 2})
        self.assertIsNone(ch["message"]["content"])
        # round trip: send the call and its result back
        msgs += [ch["message"], {"role": "tool", "tool_call_id": tc["id"], "content": "sunny"}, {"role": "user", "content": "thanks"}]
        st, b = self.req("POST", "/v1/chat/completions", {"messages": msgs, "tools": [WEATHER]})
        self.assertEqual(st, 200, b)
        self.assertEqual(b["choices"][0]["message"]["content"], "Echo: thanks")
        # streamed
        st, evs = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "[[tool]]"}], "tools": [WEATHER], "stream": True})
        calls = [d["choices"][0]["delta"]["tool_calls"] for _, d in evs[:-1] if d["choices"] and d["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual(calls[0][0]["function"]["name"], "get_weather")
        self.assertEqual([d["choices"][0]["finish_reason"] for _, d in evs[:-1] if d["choices"] and d["choices"][0]["finish_reason"]], ["tool_calls"])

    def test_tools_broken_json_is_content(self):
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "[[badtool]]"}], "tools": [WEATHER]})
        m = b["choices"][0]["message"]
        self.assertNotIn("tool_calls", m)
        self.assertIn("broken", m["content"])

    def test_tools_anthropic(self):
        tools = [{"name": "get_weather", "description": "w", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 300, "tools": tools, "messages": [{"role": "user", "content": "[[tool]]"}]})
        self.assertEqual(st, 200, b)
        self.assertEqual(b["stop_reason"], "tool_use")
        tu = [c for c in b["content"] if c["type"] == "tool_use"][0]
        self.assertEqual(tu["input"], {"city": "Paris", "days": 2})
        msgs = [{"role": "user", "content": "[[tool]]"}, {"role": "assistant", "content": b["content"]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": "sunny"}, {"type": "text", "text": "ok?"}]}]
        st, b2 = self.req("POST", "/v1/messages", {"max_tokens": 300, "tools": tools, "messages": msgs})
        self.assertEqual(st, 200, b2)
        self.assertEqual(b2["content"][-1]["text"], "Echo: ok?")
        st, evs = self.sse("/v1/messages", {"max_tokens": 300, "tools": tools, "stream": True, "messages": [{"role": "user", "content": "[[tool]]"}]})
        starts = [d["content_block"]["type"] for e, d in evs if e == "content_block_start"]
        self.assertEqual(starts, ["thinking", "tool_use"])
        pj = "".join(d["delta"].get("partial_json", "") for e, d in evs if e == "content_block_delta")
        self.assertEqual(json.loads(pj), {"city": "Paris", "days": 2})

    def test_unicode(self):
        st, b = self.chat("[[unicode]]")
        self.assertEqual(b["choices"][0]["message"]["content"], "Grüße 👋 你好")

    def test_prefix_reuse_reported(self):
        msgs = [{"role": "user", "content": "first turn"}]
        st, b = self.req("POST", "/v1/chat/completions", {"messages": msgs})
        msgs += [{"role": "assistant", "content": b["choices"][0]["message"]["content"]}, {"role": "user", "content": "second"}]
        st, b2 = self.req("POST", "/v1/chat/completions", {"messages": msgs})
        self.assertEqual(b2["usage"]["prompt_tokens_details"]["cached_tokens"], b["usage"]["prompt_tokens"])
        self.assertEqual(b2["timings"]["cache_source"], "prompt_ckpt")

    def test_status(self):
        self.chat("status test")
        st, b = self.req("GET", "/status.json")
        self.assertEqual(st, 200)
        for k in ("uptime_s", "queue_length", "current", "last", "memory", "engine", "recent"):
            self.assertIn(k, b)
        self.assertTrue(b["engine"]["loaded"])
        self.assertIn("decode_tps", b["last"])
        st, txt = self.req("GET", "/metrics")
        self.assertIn("orinfer_queue_length", txt)


class TestSpeculation(Base):
    """The speculation field, the GPU-sampler option checks, exact usage with stop sequences while tokens arrive in bursts."""

    def test_speculation_field(self):
        for mode in ("auto", "off"):
            st, b = self.chat("spec %s" % mode, speculation=mode)
            self.assertEqual(st, 200)
            self.assertEqual(b["timings"]["speculation"]["mode"], mode)
        st, b = self.chat("spec default")
        self.assertEqual(b["timings"]["speculation"]["mode"], "auto")
        st, b = self.chat("spec bad", speculation="maybe")
        self.assertEqual(st, 400)
        self.assertEqual(b["error"]["param"], "speculation")
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 50, "speculation": "off", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(b["timings"]["speculation"]["mode"], "off")
        st, b = self.req("GET", "/status.json")
        self.assertEqual(b["speculation"]["config_default"], "auto")
        self.assertIn("speculation", b["recent"][0])

    def test_sampling_option_checks(self):
        self.assertEqual(self.chat("k", top_k=5000)[0], 400)
        self.assertEqual(self.chat("k", top_k=1024)[0], 200)
        self.assertEqual(self.chat("k", top_k=300000)[0], 200)   # the whole vocabulary = no truncation
        self.assertEqual(self.chat("b", logit_bias={"abc": 1})[0], 400)
        self.assertEqual(self.chat("b", logit_bias={"5": 200})[0], 400)
        self.assertEqual(self.chat("b", logit_bias={"5": -100, "7": 2.5})[0], 200)
        self.assertEqual(self.chat("u", repeat_penalty=1.1)[0], 400)
        self.assertEqual(self.chat("u", repeat_penalty=1.0)[0], 200)
        self.assertEqual(self.chat("u", top_logprobs=3)[0], 400)
        self.assertEqual(self.chat("u", ignore_eos="yes")[0], 400)

    def test_usage_exact_with_stop_in_a_burst(self):
        think = "<|content_thinking|>Thinking about: [[stop]]<|end_message|>"
        st, tk = self.req("POST", "/tokenize", {"content": think + "<|message_model|><|content_text|>alpha beta STOP"})
        want = len(tk["tokens"])
        for mode in ("auto", "off"):
            st, b = self.chat("[[stop]]", stop=["STOP"], speculation=mode)
            self.assertEqual(b["choices"][0]["message"]["content"], "alpha beta ")
            self.assertEqual(b["choices"][0]["finish_reason"], "stop")
            self.assertEqual(b["usage"]["completion_tokens"], want, mode)
            st, evs = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "[[stop]]"}], "stream": True, "stop": "STOP",
                                                        "speculation": mode, "stream_options": {"include_usage": True}})
            self.assertEqual(evs[-2][1]["usage"]["completion_tokens"], want)
            # max_tokens reached by the very token that completes the stop sequence: still a stop
            st, b = self.chat("[[stop]]", stop=["STOP"], speculation=mode, max_tokens=want)
            self.assertEqual(b["choices"][0]["finish_reason"], "stop")
            self.assertEqual(b["usage"]["completion_tokens"], want)
            st, b = self.req("POST", "/v1/messages", {"max_tokens": 200, "stop_sequences": ["STOP"], "speculation": mode,
                                                      "messages": [{"role": "user", "content": "[[stop]]"}]})
            self.assertEqual(b["usage"]["output_tokens"], want)
            self.assertEqual(b["stop_reason"], "stop_sequence")

    def test_stream_in_bursts(self):
        st, b = self.chat("[[unicode]]", speculation="auto")
        st, evs = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": "[[unicode]]"}], "stream": True, "speculation": "auto"})
        chunks = [d for _, d in evs if d != "[DONE]" and d.get("choices")]
        content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks)
        self.assertEqual(content, b["choices"][0]["message"]["content"])
        self.assertEqual(content, "Grüße 👋 你好")
        self.assertEqual(reasoning, b["choices"][0]["message"]["reasoning_content"])
        st, b = self.chat("[[tool]] weather", tools=[WEATHER], speculation="auto")
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")


class TestErrors(Base):
    ctx = 300

    def test_malformed(self):
        st, b = self.req("POST", "/v1/chat/completions", raw=b"{not json")
        self.assertEqual(st, 400)
        self.assertIn("not valid JSON", b["error"]["message"])
        st, b = self.req("POST", "/v1/chat/completions", raw=b"[1,2]")
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/chat/completions", raw=b"")
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "wizard", "content": "x"}]})
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": 5}]})
        self.assertEqual(st, 400)
        st, b = self.chat("x", temperature="hot")
        self.assertEqual(st, 400)
        self.assertEqual(b["error"]["param"], "temperature")
        st, b = self.chat("x", max_tokens=-1)
        self.assertEqual(st, 400)
        st, b = self.chat("x", n=2)
        self.assertEqual(st, 400)
        st, b = self.chat("x", reasoning_effort="extreme")
        self.assertEqual(st, 400)
        st, b = self.chat("x", stop=[1, 2])
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/messages", raw=b"nope")
        self.assertEqual(st, 400)
        self.assertEqual(b["type"], "error")
        st, b = self.req("POST", "/v1/nothing", {})
        self.assertEqual(st, 404)
        st, b = self.req("GET", "/v1/nothing")
        self.assertEqual(st, 404)
        st, b = self.req("POST", "/v1/completions", {"prompt": {"a": 1}})
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{oops"}}]}]})
        self.assertEqual(st, 400)
        # still healthy afterwards
        st, b = self.chat("still alive")
        self.assertEqual(st, 200)

    def test_garbage_socket(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"\x00\x01garbage\r\n\r\n")
        s.recv(1000)
        s.close()
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{\"a\":")
        s.close()
        st, b = self.chat("after garbage")
        self.assertEqual(st, 200)

    def test_image_context_overflow(self):
        # 1000 x 600 px = 25 x 15 = 375 image tokens > ctx 300
        img = {"type": "image_url", "image_url": {"url": data_url(png(1000, 600))}}
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": [img, {"type": "text", "text": "hi"}]}]})
        self.assertEqual(st, 400, b)
        self.assertEqual(b["error"]["code"], "context_length_exceeded")
        self.assertIn("375 of them for images", b["error"]["message"])
        st, b = self.chat("still alive")
        self.assertEqual(st, 200)

    def test_context_overflow(self):
        long = " ".join("w%d" % i for i in range(400))
        st, b = self.chat(long)
        self.assertEqual(st, 400)
        self.assertEqual(b["error"]["code"], "context_length_exceeded")
        self.assertIn("300", b["error"]["message"])
        st, b = self.req("POST", "/v1/messages", {"max_tokens": 10, "messages": [{"role": "user", "content": long}]})
        self.assertEqual(st, 400)
        self.assertEqual(b["type"], "error")
        st, b = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": long}], "stream": True})
        self.assertEqual(st, 400)
        st, b = self.req("POST", "/v1/completions", {"prompt": long})
        self.assertEqual(st, 400)


class TestImages(Base):
    def ask(self, content, path="/v1/chat/completions", **kw):
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": 200}
        body.update(kw)
        return self.req("POST", path, body)

    def test_openai_image_and_cache(self):
        img = png(640, 320)  # 16 x 8 = 128 image tokens
        content = [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": data_url(img)}}]
        st, b = self.ask(content, reasoning_effort="low")
        self.assertEqual(st, 200, b)
        self.assertTrue(b["choices"][0]["message"]["content"].startswith("Echo: "))  # the mock echoes the last block
        u, t = b["usage"], b["timings"]
        self.assertEqual(u["prompt_tokens_details"]["image_tokens"], 128)
        self.assertGreater(u["prompt_tokens"], 128)
        self.assertEqual(t["images"], 1)
        self.assertEqual(t["image_tokens"], 128)
        self.assertIn("encode_ms", t)
        # the same image with a different system prompt: cold prefill, embeddings from the cache
        st, b2 = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "system", "content": "other"},
                                                                        {"role": "user", "content": content}]})
        self.assertEqual(st, 200, b2)
        self.assertEqual(b2["timings"]["images_encoded"], 0)
        self.assertEqual(b2["timings"]["images_cached"], 1)
        # image_url as a plain string and the Responses-style input_image part
        st, b3 = self.ask([{"type": "input_image", "image_url": data_url(img)}, "and this?"])
        self.assertEqual(st, 200, b3)
        self.assertEqual(b3["usage"]["prompt_tokens_details"]["image_tokens"], 128)

    def test_two_turns_reuse_image_prefix(self):
        img = png(400, 400)  # 100 tokens
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(img)}}, {"type": "text", "text": "turn one"}]}]
        st, b = self.req("POST", "/v1/chat/completions", {"messages": msgs})
        self.assertEqual(st, 200, b)
        msgs += [{"role": "assistant", "content": b["choices"][0]["message"]["content"]}, {"role": "user", "content": "turn two"}]
        st, b2 = self.req("POST", "/v1/chat/completions", {"messages": msgs})
        self.assertEqual(st, 200, b2)
        self.assertEqual(b2["usage"]["prompt_tokens_details"]["cached_tokens"], b["usage"]["prompt_tokens"])
        self.assertEqual(b2["timings"]["images_in_reused_prefix"], 1)
        self.assertEqual(b2["timings"]["images_encoded"], 0)
        self.assertEqual(b2["usage"]["prompt_tokens_details"]["image_tokens"], 100)

    def test_stream_image(self):
        st, ev = self.sse("/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url(png(80, 80))}}, {"type": "text", "text": "streamed"}]}],
            "stream": True, "stream_options": {"include_usage": True}})
        self.assertEqual(st, 200)
        usage = [d for _, d in ev if isinstance(d, dict) and d.get("usage")]
        self.assertEqual(usage[-1]["usage"]["prompt_tokens_details"]["image_tokens"], 4)

    def test_anthropic_image(self):
        src = {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png(120, 80)).decode()}
        body = {"max_tokens": 100, "messages": [{"role": "user", "content": [{"type": "image", "source": src}, {"type": "text", "text": "describe"}]}]}
        st, b = self.req("POST", "/v1/messages", body)
        self.assertEqual(st, 200, b)
        self.assertEqual(b["content"][-1]["text"], "Echo: describe")
        self.assertEqual(b["timings"]["image_tokens"], 6)
        st, c = self.req("POST", "/v1/messages/count_tokens", body)
        self.assertEqual(st, 200)
        self.assertEqual(c["input_tokens"], b["usage"]["input_tokens"] + b["usage"]["cache_read_input_tokens"])
        # images inside a tool result
        body2 = {"max_tokens": 50, "tools": [{"name": "shot", "input_schema": {"type": "object"}}], "messages": [
            {"role": "user", "content": "take a screenshot"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "here"}, {"type": "image", "source": src}]}]}]}
        st, b2 = self.req("POST", "/v1/messages", body2)
        self.assertEqual(st, 200, b2)
        self.assertEqual(b2["timings"]["image_tokens"], 6)

    def test_image_errors(self):
        def err(content, path="/v1/chat/completions"):
            if path == "/v1/messages":
                st, b = self.req("POST", path, {"max_tokens": 10, "messages": [{"role": "user", "content": content}]})
                self.assertEqual(st, 400, b)
                return b["error"]["message"]
            st, b = self.ask(content)
            self.assertEqual(st, 400, b)
            return b["error"]["message"]
        m = err([{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}])
        self.assertIn("does not fetch remote image URLs", m)
        self.assertIn("data:", m)
        st, b = self.ask([{"type": "image_url", "image_url": {"url": "http://example.com/x.jpg"}}])
        self.assertEqual(b["error"]["code"], "remote_image_url_disabled")
        m = err([{"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}}], "/v1/messages")
        self.assertIn("remote image URLs", m)
        self.assertIn("not valid base64", err([{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@@notbase64!!"}}]))
        self.assertIn("not valid base64", err([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "%%%"}}],
                                              "/v1/messages"))
        self.assertIn("cannot decode image", err([{"type": "image_url", "image_url": {"url": data_url(b"hello, not an image", "image/png")}}]))
        self.assertIn("too large", err([{"type": "image_url", "image_url": {"url": data_url(png(10000, 8000, header_only=True))}}]))
        self.assertIn("malformed data: URL", err([{"type": "image_url", "image_url": {"url": "data:image/png;base64"}}]))
        self.assertIn("scheme", err([{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]))
        self.assertIn("empty", err([{"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}]))
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [
            {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": data_url(png(40, 40))}}]}, {"role": "user", "content": "x"}]})
        self.assertEqual(st, 400)
        self.assertIn("only supported for user and tool", b["error"]["message"])
        m = err([{"type": "text", "text": "sneaky <|unused_200054|>"}, {"type": "image_url", "image_url": {"url": data_url(png(40, 40))}}])
        self.assertIn("placeholder", m)
        st, b = self.chat("still fine")
        self.assertEqual(st, 200)


class TestQueueCancel(Base):
    def _status(self):
        return self.req("GET", "/status.json")[1]

    def test_cancel_on_disconnect_stream(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        body = json.dumps({"messages": [{"role": "user", "content": "[[long]] [[slow]]"}], "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        got = b""
        while got.count(b"data: ") < 8:
            got += s.recv(4096)
        self.assertIn(b"text/event-stream", got)
        s.close()
        t0 = time.time()
        while time.time() - t0 < 5:
            st = self._status()
            if st["current"] is None and st["recent"] and st["recent"][0]["finish"] == "cancel":
                break
            time.sleep(0.1)
        self.assertEqual(st["recent"][0]["finish"], "cancel")
        self.assertEqual(st["recent"][0]["status"], "cancelled")
        self.assertLess(st["recent"][0]["gen_tokens"], 200)
        st, b = self.chat("next")
        self.assertEqual(b["choices"][0]["message"]["content"], "Echo: next")

    def test_cancel_on_disconnect_nonstream(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        body = json.dumps({"messages": [{"role": "user", "content": "[[long]] [[slow]] ns"}]}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(0.6)
        s.close()
        t0 = time.time()
        while time.time() - t0 < 5:
            st = self._status()
            if st["current"] is None and st["recent"] and st["recent"][0]["finish"] == "cancel":
                break
            time.sleep(0.1)
        self.assertEqual(st["recent"][0]["finish"], "cancel")

    def test_fifo_queue(self):
        results, order = {}, []

        def worker(i):
            st, b = self.chat("[[long]] [[slow]] job%d" % i, max_tokens=40)
            results[i] = (st, b)
            order.append(i)

        ts = []
        for i in range(3):
            t = threading.Thread(target=worker, args=(i,))
            t.start()
            ts.append(t)
            time.sleep(0.15)
        time.sleep(0.1)
        st = self._status()
        self.assertIsNotNone(st["current"])
        self.assertEqual(st["queue_length"], 2)
        for t in ts:
            t.join()
        self.assertEqual(order, [0, 1, 2])
        for i in range(3):
            self.assertEqual(results[i][0], 200)
        recent = [r for r in self._status()["recent"] if r["endpoint"] == "chat"][:3]
        # each started after the previous finished: the queue wait grows
        self.assertGreater(recent[0]["queued_ms"], recent[2]["queued_ms"])

    def _idle(self):
        t0 = time.time()
        while time.time() - t0 < 30:
            st = self._status()
            if st["current"] is None and st["queue_length"] == 0:
                return
            time.sleep(0.1)

    def setUp(self):
        self._idle()

    def test_queued_client_leaves(self):
        def long_job():
            self.chat("[[long]] [[slow]] holder", max_tokens=100)

        t = threading.Thread(target=long_job)
        t.start()
        time.sleep(0.2)
        s = socket.create_connection(("127.0.0.1", self.port))
        body = json.dumps({"messages": [{"role": "user", "content": "waiter"}]}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        time.sleep(0.3)
        self.assertEqual(self._status()["queue_length"], 1)
        s.close()
        time.sleep(1.0)
        self.assertEqual(self._status()["queue_length"], 0)
        t.join()


class TestAuth(Base):
    api_key = "s3cret"

    def test_auth(self):
        st, b = self.req("GET", "/health")
        self.assertEqual(st, 200)
        st, b = self.req("GET", "/v1/models")
        self.assertEqual(st, 401)
        st, b = self.req("POST", "/v1/messages", {"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(st, 401)
        self.assertEqual(b["error"]["type"], "authentication_error")
        st, b = self.req("GET", "/v1/models", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(st, 200)
        st, b = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "k"}]}, headers={"x-api-key": "s3cret"})
        self.assertEqual(st, 200)
        st, b = self.req("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(st, 401)
        st, b = self.req("GET", "/")
        self.assertEqual(st, 200)


class TestCrash(Base):
    def test_engine_crash_and_restart(self):
        self.app.cfg["restart_on_crash"] = True
        st, b = self.chat("[[crash]]")
        self.assertEqual(st, 500)
        self.assertEqual(b["error"]["code"], "engine_crashed")
        # supervisor restarts after its backoff (5 s)
        t0 = time.time()
        while time.time() - t0 < 20:
            st, h = self.req("GET", "/health")
            if st == 200:
                break
            self.assertEqual(st, 503)
            self.assertFalse(h["loaded"])
            time.sleep(0.3)
        self.assertEqual(st, 200)
        st, b = self.chat("back")
        self.assertEqual(b["choices"][0]["message"]["content"], "Echo: back")


if __name__ == "__main__":
    unittest.main(verbosity=2)
