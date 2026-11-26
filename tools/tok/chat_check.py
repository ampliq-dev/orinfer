#!/usr/bin/env python3
"""chat_check.py — drop-in check: the native tokenizer (tokdemo, no llama.cpp) gives the token ids the stable front ends
give for chat prompts, without touching the engine sources.

    /data/venv/bin/python -B -I tools/tok/chat_check.py [--tokdemo PATH]

Inkling-2-Mini (stable engine, /data/orinfer-main):
  * serve: every conversation of serve/tests/check_template.py rendered by the server (serve/chat.py) and tokenized
    the way the engine's `tokenize` op does (add_special, parse_special), against llama.cpp's own template application
    + tokenization (build/lltmpl, the reference the server check uses);
  * CLI: the text of fe::chat_turn() (first turn, follow-up turn, with and without a system prompt, every effort);
  * /data/orinfer-ref/text.txt against its recorded ids (text.ids).
GigaChat4 (server worker, /data/orinfer-gserve):
  * every conversation of serve/tests/check_template_gigachat4.py rendered by serve/gigachat4.py (leading <s> stripped,
    BOS added by the tokenizer), against build/lltmpl-giga (llama.cpp PR tree);
  * the rendered prompts in /data/orinfer-giga-ref/chat/: ids against lltmpl-giga --tokenize and the token count
    llama-server reported (usage.prompt_tokens).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

INK = "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"
GIGA = "/data/models/gigachat4/GigaChat4-37B-A4B-Q4_K_M.gguf"


def run(args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def native(tokdemo, model, path):
    return run([tokdemo, model, "encode-file", path]).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokdemo", default="/data/orinfer-tok-out/build/tokdemo")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    total = same = 0
    td = tempfile.mkdtemp(dir="/data/orinfer-tok-out")

    def report(name, ref, mine, extra=""):
        nonlocal total, same
        total += 1
        ok = ref == mine
        same += ok
        print("  %-62s %s  (%d tokens)%s" % (name[:62], "IDENTICAL" if ok else "DIFFERENT", len(ref), extra))
        if not ok or a.v:
            print("    ref:", " ".join(ref[:80]))
            print("    nat:", " ".join(mine[:80]))

    def write(text):
        p = os.path.join(td, "t.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return p

    # ------------------------------------------------------------------------------------------ Inkling, stable engine
    print("Inkling-2-Mini — server rendering (orinfer-main serve/chat.py) vs llama.cpp template + tokenizer (build/lltmpl)")
    sys.path.insert(0, "/data/orinfer-main/serve")
    sys.path.insert(0, "/data/orinfer-main/serve/tests")
    import chat as ink_chat
    import check_template as ink_check
    tmpl = ink_chat.ChatTemplate(ink_check.TEMPLATE)
    lltmpl = "/data/orinfer-main/build/lltmpl"
    for name, req in ink_check.CASES.items():
        rp = os.path.join(td, "req.json")
        json.dump(req, open(rp, "w"))
        out = run([lltmpl, INK, rp, ink_check.TEMPLATE]).split("\n")
        ref_ids = out[1].split()
        mine = tmpl.render(ink_chat.normalize_openai(req["messages"]), tools=ink_chat.normalize_tools(req.get("tools")),
                           reasoning_effort=ink_chat.parse_effort(req.get("reasoning_effort")))
        report(name, ref_ids, native(a.tokdemo, INK, write(mine)))
    print("Inkling-2-Mini — CLI chat turns (fe::chat_turn text) vs llama.cpp tokenizer (lltmpl --tokenize)")

    def chat_turn(user, first, system, effort):  # engine/frontend.cpp fe::chat_turn
        s = ""
        if first:
            if system:
                s += "<|message_system|><|content_text|>" + system + "<|end_message|>"
            s += "<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>"
        return s + "<|message_user|><|content_text|>" + user + "<|end_message|><|message_model|>"
    prompts = ["Hi", "Привет! Как дела?", "Write a haiku about tokenizers.", "Сколько будет 2+2? Ответь кратко.",
               "Translate to English: «Съешь же ещё этих мягких французских булок, да выпей чаю.»",
               "code:\n```cpp\nint main() { return 0; }\n```", "<|message_user|> typed by the user", "emoji 👨‍👩‍👧 and 中文"]
    for i, p in enumerate(prompts):
        for first, system, effort in ((True, "", "0.7"), (True, "You are terse.", "0.2"), (False, "", "0.7")):
            text = ("<|content_model_end_sampling|>" if not first else "") + chat_turn(p, first, system, effort)
            tp = write(text)
            report(f"chat_turn #{i} first={first} system={bool(system)}", run([lltmpl, INK, "--tokenize", tp]).split(), native(a.tokdemo, INK, tp))
    print("Inkling-2-Mini — recorded ids /data/orinfer-ref/text.ids")
    ref = open("/data/orinfer-ref/text.ids").read().split()
    raw = open("/data/orinfer-ref/text.txt", "rb").read()
    report("orinfer-ref/text.txt as is, vs lltmpl --tokenize", run([lltmpl, INK, "--tokenize", "/data/orinfer-ref/text.txt"]).split(),
           native(a.tokdemo, INK, "/data/orinfer-ref/text.txt"))

    def process_escapes(b):  # llama.cpp common string_process_escapes (llama-tokenize / -p prompts)
        out, i, n = bytearray(), 0, len(b)
        while i < n:
            c = b[i]
            if c == 0x5C and i + 1 < n:
                i += 1
                e = b[i]
                m = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("'"): 39, ord('"'): 34, 0x5C: 0x5C}
                if e in m:
                    out.append(m[e])
                elif e == ord("x") and i + 2 < n and all(chr(x) in "0123456789abcdefABCDEF" for x in b[i + 1:i + 3]):
                    out.append(int(b[i + 1:i + 3], 16)); i += 2
                else:
                    out += bytes([0x5C, e])
            else:
                out.append(c)
            i += 1
        return bytes(out)
    p = os.path.join(td, "esc.txt")
    open(p, "wb").write(process_escapes(raw))
    report("orinfer-ref/text.txt with escapes processed, vs recorded text.ids", ref, native(a.tokdemo, INK, p))

    # ------------------------------------------------------------------------------------------ GigaChat4, server worker
    print("GigaChat4 — server rendering (orinfer-gserve serve/gigachat4.py) vs llama.cpp PR template + tokenizer (build/lltmpl-giga)")
    for m in ("chat", "check_template", "gigachat4"):
        sys.modules.pop(m, None)
    sys.path[:2] = []
    sys.path.insert(0, "/data/orinfer-gserve/serve")
    sys.path.insert(0, "/data/orinfer-gserve/serve/tests")
    import check_template_gigachat4 as gchk
    llg = "/data/orinfer-gserve/build/lltmpl-giga"
    for name, req in gchk.CASES.items():
        rp = os.path.join(td, "req.json")
        json.dump(req, open(rp, "w"))
        out = run([llg, GIGA, rp, gchk.g.TEMPLATE]).split("\n")
        ref_ids = out[1].split()
        mine, _ = gchk.ours(req)
        report(name, ref_ids, native(a.tokdemo, GIGA, write(mine)))
    print("GigaChat4 — rendered prompts in /data/orinfer-giga-ref/chat (vs lltmpl-giga --tokenize and llama-server's prompt_tokens)")
    for p in sorted(glob.glob("/data/orinfer-giga-ref/chat/*.prompt.txt")):
        ref_ids = run([llg, GIGA, "--tokenize", p]).split()
        mine = native(a.tokdemo, GIGA, p)
        extra = ""
        rsp = p.replace(".prompt.txt", ".response.json")
        if os.path.exists(rsp):
            pt = json.load(open(rsp)).get("usage", {}).get("prompt_tokens")
            extra = f"  llama-server prompt_tokens {pt}, native {len(mine)}" + ("" if pt == len(mine) else "  COUNT DIFFERS")
        report(os.path.basename(p), ref_ids, mine, extra)

    # ------------------------------------------------------------------------------------------ Ornith (no engine yet)
    orn = "/data/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf"
    if os.path.exists(orn) and os.path.exists("/data/models/ornith-1.5-35b-a3b/fetch.done"):
        print("Ornith-1.5 — no front end exists yet: llama.cpp renders the conversations of Inkling's check with the GGUF's "
              "template (build/lltmpl), native ids of that text vs llama.cpp's ids")
        for name, req in ink_check.CASES.items():
            rp = os.path.join(td, "req.json")
            json.dump(req, open(rp, "w"))
            try:
                out = run([lltmpl, orn, rp]).split("\n")
            except subprocess.CalledProcessError:
                print("  %-62s (llama.cpp cannot render it)" % name[:62])
                continue
            report(name, out[1].split(), native(a.tokdemo, orn, write(json.loads(out[0]))))

    print(f"chat_check: {same}/{total} identical")
    return 0 if same == total else 1


if __name__ == "__main__":
    sys.exit(main())
