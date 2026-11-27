# Long prompts through the HTTP server (already running on PORT): each file as one user message; prints the prompt
# speed from `timings` and the answer. usage: http_long.py PORT file[:think|:nothink][:max_tokens] ...
import json, sys, time, urllib.request
PORT = int(sys.argv[1])
for spec in sys.argv[2:]:
    parts = spec.split(":")
    f = parts[0]
    think = not (len(parts) > 1 and parts[1] == "nothink")
    maxt = int(parts[2]) if len(parts) > 2 else 1500
    body = {"model": "gigachat4", "temperature": 0, "max_tokens": maxt,
            "messages": [{"role": "user", "content": open(f).read()}], "chat_template_kwargs": {"reasoning": think}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=1800) as h:
        d = json.loads(h.read())
    wall = time.time() - t0
    m = d["choices"][0]["message"]; t = d.get("timings", {}); u = d.get("usage", {})
    print(f"== {f.split('/')[-1]} (reasoning {'on' if think else 'off'}): prompt {u.get('prompt_tokens')} tokens, reused "
          f"{t.get('cache_n')} ({t.get('cache_source')}), prefilled {t.get('prompt_n')} in {t.get('prompt_ms')} ms = "
          f"{t.get('prompt_per_second')} tok/s; ttft {t.get('ttft_ms')} ms; gen {t.get('predicted_n')} at "
          f"{t.get('predicted_per_second')} tok/s; finish {d['choices'][0].get('finish_reason')}; wall {wall:.1f} s")
    print("   reasoning:", (m.get("reasoning_content") or "")[:400].replace("\n", " "))
    print("   answer:   ", (m.get("content") or "")[:1500].replace("\n", " "))
    sys.stdout.flush()
