# Cancel during a long prefill through the HTTP server (running on PORT): a client that disconnects mid-prompt, then
# the same long prompt again (reuses interval checkpoints of the abandoned prompt, must answer as a cold run does),
# then a short question (must answer as a cold run does).
# usage: http_cancel.py PORT LONG_FILE GEN_TEXT (the same binary's `gen --think` output for LONG_FILE: cold reference)
import http.client, json, sys, time
PORT, LONG = int(sys.argv[1]), sys.argv[2]
norm = lambda x: " ".join(x.split())
EXP_LONG = norm(open(sys.argv[3]).read())[:300]
def body(content, maxt, stream=False):
    return json.dumps({"model": "gigachat4", "temperature": 0, "max_tokens": maxt, "stream": stream,
                       "messages": [{"role": "user", "content": content}], "chat_template_kwargs": {"reasoning": True}})
def post(b, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request("POST", "/v1/chat/completions", body=b, headers={"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read()); c.close(); return d
def status():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10); c.request("GET", "/status.json")
    d = json.loads(c.getresponse().read()); c.close(); return d
def show(tag, d, exp, field="content"):
    m = d["choices"][0]["message"]; t = d.get("timings", {})
    ans = norm(m.get(field) or "")
    print(f"[{tag}] reused {t.get('cache_n')} ({t.get('cache_source')}), prefilled {t.get('prompt_n')} at {t.get('prompt_per_second')} tok/s, "
          f"gen {t.get('predicted_n')} at {t.get('predicted_per_second')} tok/s")
    print("   answer:", ans[:240].replace("\n", " "))
    n = min(len(exp), len(ans), 240)
    same = n > 50 and ans[:n] == exp[:n]
    print(f"   matches the cold answer (first {n} chars):", same)
    return same
long_text = open(LONG).read()
d0 = post(body("Explain in two sentences why the sky is blue.", 400))
EXP_SHORT = norm(d0["choices"][0]["message"].get("content") or "")
print("cold short answer:", EXP_SHORT[:200])
# 1. streaming request over a raw socket, client disconnects after 6 s (mid-prefill of ~30k tokens)
import socket
payload = body(long_text, 2000, stream=True).encode()
sk = socket.create_connection(("127.0.0.1", PORT), timeout=1.0)
sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "
           + str(len(payload)).encode() + b"\r\n\r\n" + payload)
t0 = time.time()
got = b""
while time.time() - t0 < 6:
    try:
        x = sk.recv(4096)
        if not x: break
        got += x
    except socket.timeout:
        pass
sk.close()
print(f"disconnected after {time.time() - t0:.1f} s, {len(got)} bytes received")
time.sleep(3)
st = status()
print("server status after disconnect: engine", json.dumps(st.get("engine")), "last", json.dumps({k: st.get("last", {}).get(k) for k in ("status", "prompt_tokens", "reused_tokens", "gen_tokens", "finish")}))
ok = True
ok &= show("same long prompt again (reasoning vs gen's cold output)", post(body(long_text, 400)), EXP_LONG[:240], "reasoning_content")
ok &= show("short question", post(body("Explain in two sentences why the sky is blue.", 400)), EXP_SHORT)
print("cancel test:", "PASS" if ok else "FAIL")
