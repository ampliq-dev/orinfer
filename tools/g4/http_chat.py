# HTTP checks of the prompt path and checkpoints (server already running on PORT): long prompts, a three-turn chat
# with reasoning on (reuse on turns 2 and 3), regenerate (same text from a checkpoint), en / ru answers.
import json, sys, time, urllib.request
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
LONG = sys.argv[2:]
def req(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=900) as f:
        d = json.loads(f.read())
    d["_wall"] = time.time() - t0
    return d
def show(tag, d):
    m = d["choices"][0]["message"]; t = d.get("timings", {}); u = d.get("usage", {})
    print(f"[{tag}] prompt {u.get('prompt_tokens')} reused {u.get('prompt_tokens_details', {}).get('cached_tokens')} ({t.get('cache_source')}) "
          f"prefilled {t.get('prompt_n')} in {t.get('prompt_ms')} ms = {t.get('prompt_per_second')} tok/s; gen {t.get('predicted_n')} "
          f"at {t.get('predicted_per_second')} tok/s; wall {d['_wall']:.1f} s")
    print("   reasoning:", (m.get("reasoning_content") or "")[:160].replace("\n", " "))
    print("   answer:   ", (m.get("content") or "")[:300].replace("\n", " "))
base = {"model": "gigachat4", "temperature": 0, "max_tokens": 600}
for f in LONG:
    txt = open(f).read()
    show("long " + f.split("/")[-1], req(dict(base, max_tokens=300, messages=[{"role": "user", "content": txt}])))
# three-turn chat, reasoning on (profile default)
msgs = [{"role": "user", "content": "Придумай короткое название для кофейни у моря. Только название."}]
turns = ["Теперь придумай для неё слоган из пяти слов.", "Translate the name and the slogan into English."]
answers = []
for k in range(3):
    d = req(dict(base, messages=msgs)); show(f"turn {k + 1}", d)
    a = d["choices"][0]["message"]["content"] or ""
    answers.append((list(msgs), a))
    if k < 2:
        msgs = msgs + [{"role": "assistant", "content": a}, {"role": "user", "content": turns[k]}]
# regenerate turn 2 (same request): restored from a checkpoint, must give the same greedy text
d = req(dict(base, messages=answers[1][0])); show("turn 2 regenerated", d)
print("   regenerate identical to turn 2:", (d["choices"][0]["message"]["content"] or "") == answers[1][1])
show("en", req(dict(base, max_tokens=300, messages=[{"role": "user", "content": "Explain in two sentences why the sky is blue."}])))
show("ru", req(dict(base, max_tokens=300, messages=[{"role": "user", "content": "Почему небо голубое? Ответь в двух предложениях."}])))
with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/status.json", timeout=10) as f:
    print("status:", f.read()[:1200].decode(errors="replace"))
