#!/usr/bin/env python3
"""Drive the orinfer web chat in headless Firefox via geckodriver (plain WebDriver HTTP, no selenium).
usage: webui_test.py BASE_URL IMGDIR OUTDIR   (geckodriver listening on 127.0.0.1:4444)"""
import base64
import json
import os
import sys
import time
import urllib.request

BASE, IMG, OUT = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
WD = "http://127.0.0.1:4444"
RES = []


def call(method, path, body=None):
    req = urllib.request.Request(WD + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read().decode())["value"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()[:500])


sid = call("POST", "/session", {"capabilities": {"alwaysMatch": {"moz:firefoxOptions": {"args": ["-headless", "-width", "1280", "-height", "1000"]}}}})["sessionId"]
S = "/session/" + sid


def js(script, *args):
    return call("POST", S + "/execute/sync", {"script": script, "args": list(args)})


def jsa(script, *args):  # async: the last argument is the callback
    return call("POST", S + "/execute/async", {"script": script, "args": list(args)})


def find(css):
    return call("POST", S + "/element", {"using": "css selector", "value": css})["element-6066-11e4-a52e-4f735466cecf"]


def shot(name):
    png = base64.b64decode(call("GET", S + "/screenshot"))
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(png)


def check(name, ok, detail=""):
    RES.append((name, bool(ok)))
    print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def wait_idle(timeout=300):
    t0 = time.time()
    time.sleep(1)
    while time.time() - t0 < timeout:
        if js("return document.getElementById('sendBtn').textContent") == "Send":
            return True
        time.sleep(1)
    return False


def last_assistant():
    return js("""const ms = [...document.querySelectorAll('.msg.assistant')]; const m = ms[ms.length - 1];
                 return m ? {content: m.querySelector('.bubble').textContent, stats: m.querySelector('.stats').textContent,
                 err: (m.querySelector('.err') || {}).textContent || ''} : null;""")


try:
    call("POST", S + "/url", {"url": BASE + "/"})
    js("localStorage.clear(); localStorage.setItem('orinfer.settings', JSON.stringify({effort: 'low', temp: 0, max: 1500}));")
    call("POST", S + "/url", {"url": BASE + "/"})
    time.sleep(2)
    check("page loads, no external resources",
          js("return [...document.querySelectorAll('script[src],link[href],img[src]')].every(e => !/^https?:/.test(e.src || e.href) || (e.src || e.href).startsWith(location.origin))"))
    check("health shows ready", js("return document.getElementById('healthTxt').textContent") == "ready")

    # 1. file picker: WebDriver sends the file path to the <input type=file> (what choosing a file in the dialog does)
    el = find("#fileInput")
    try:
        call("POST", S + "/element/%s/value" % el, {"text": os.environ.get("PICK_FILE", os.path.join(IMG, "chart.png"))})
        how = "send-keys on the file input"
    except RuntimeError as e:
        print("send-keys failed (%s); falling back to setting input.files" % str(e)[:120])
        how = "input.files + change event"
        b64 = base64.b64encode(open(os.path.join(IMG, "chart.png"), "rb").read()).decode()
        js("""const b = Uint8Array.from(atob(arguments[0]), c => c.charCodeAt(0)); const dt = new DataTransfer();
              dt.items.add(new File([b], 'chart.png', {type: 'image/png'})); const i = document.getElementById('fileInput');
              i.files = dt.files; i.dispatchEvent(new Event('change'));""", b64)
    time.sleep(1.5)
    chips = js("return [...document.querySelectorAll('#pending .chip span')].map(e => e.textContent)")
    check("file picker attaches a pending image (%s)" % how, chips == ["~108 tok"], str(chips))
    shot("ui_1_pending.png")
    inp = find("#input")
    call("POST", S + "/element/%s/value" % inp, {"text": "Which fruit sold the most? Answer briefly."})
    call("POST", S + "/element/%s/click" % find("#sendBtn"), {})
    ok = wait_idle()
    a = last_assistant()
    thumbs = js("return document.querySelectorAll('.msg.user .thumbs img').length")
    check("image message answered", ok and a and a["content"].strip() and not a["err"], json.dumps(a))
    check("user message shows the thumbnail", thumbs == 1, "thumbs=%s" % thumbs)
    check("stats show image tokens", a and "108 image tokens" in a["stats"], a and a["stats"])
    check("pending strip cleared after send", js("return document.querySelectorAll('#pending .chip').length") == 0)
    shot("ui_2_answer.png")

    # 2. second turn, text only: the image comes from IndexedDB, the server reuses the prefix
    call("POST", S + "/element/%s/value" % inp, {"text": "And which sold the least?"})
    call("POST", S + "/element/%s/click" % find("#sendBtn"), {})
    ok = wait_idle()
    a = last_assistant()
    check("second turn answered, image re-sent and reused (cached)", ok and a and "(cached)" in a["stats"] and "reused" in a["stats"], json.dumps(a))

    # 3. paste: a real clipboard paste -- the PNG is written to the (headless) system clipboard, then Ctrl+V is
    # pressed in the textarea (needs a secure context, so run this test against http://127.0.0.1:PORT)
    call("POST", S + "/element/%s/click" % inp, {})
    b64 = base64.b64encode(open(os.path.join(IMG, "shapes.png"), "rb").read()).decode()
    r = jsa("""const cb = arguments[arguments.length - 1]; const b = Uint8Array.from(atob(arguments[0]), c => c.charCodeAt(0));
              navigator.clipboard.write([new ClipboardItem({'image/png': new Blob([b], {type: 'image/png'})})]).then(() => cb('ok'), e => cb('fail: ' + e));""", b64)
    call("POST", S + "/actions", {"actions": [{"type": "key", "id": "kb", "actions": [{"type": "keyDown", "value": "\ue009"}, {"type": "keyDown", "value": "v"},
                                                                                    {"type": "keyUp", "value": "v"}, {"type": "keyUp", "value": "\ue009"}]}]})
    time.sleep(1.5)
    chips = js("return [...document.querySelectorAll('#pending .chip span')].map(e => e.textContent)")
    check("paste (clipboard write %s, then Ctrl+V) attaches the image" % r, chips == ["~128 tok"], str(chips))

    # 4. drag and drop: dragenter shows the overlay, drop attaches
    b64j = base64.b64encode(open(os.path.join(IMG, "test-1.jpeg"), "rb").read()).decode()
    over = js("""const b = Uint8Array.from(atob(arguments[0]), c => c.charCodeAt(0)); const dt = new DataTransfer();
          dt.items.add(new File([b], 'photo.jpeg', {type: 'image/jpeg'})); window.__dt = dt;
          document.querySelector('.main').dispatchEvent(new DragEvent('dragenter', {dataTransfer: dt, bubbles: true, cancelable: true}));
          return document.getElementById('dropzone').classList.contains('on');""", b64j)
    check("dragging files shows the drop overlay", over)
    shot("ui_3_dragover.png")
    js("""document.querySelector('.main').dispatchEvent(new DragEvent('drop', {dataTransfer: window.__dt, bubbles: true, cancelable: true}));""")
    time.sleep(1.5)
    chips = js("return [...document.querySelectorAll('#pending .chip span')].map(e => e.textContent)")
    check("drop attaches the image (2 pending now)", chips == ["~128 tok", "~208 tok"] and
          not js("return document.getElementById('dropzone').classList.contains('on')"), str(chips))
    # a non-image file is refused with a message
    js("""const dt = new DataTransfer(); dt.items.add(new File(['hello'], 'notes.txt', {type: 'text/plain'}));
          document.querySelector('.main').dispatchEvent(new DragEvent('drop', {dataTransfer: dt, bubbles: true, cancelable: true}));""")
    time.sleep(0.5)
    check("non-image file refused", "only images" in js("return document.getElementById('live').textContent") and
          js("return document.querySelectorAll('#pending .chip').length") == 2)
    shot("ui_4_two_pending.png")
    call("POST", S + "/element/%s/value" % inp, {"text": "Briefly: what is in each of these two images?"})
    call("POST", S + "/element/%s/click" % find("#sendBtn"), {})
    ok = wait_idle()
    a = last_assistant()
    check("two pasted/dropped images answered", ok and a and a["content"].strip() and "444 image tokens" in a["stats"], json.dumps(a))  # 108 + 128 + 208: every image of the conversation
    shot("ui_5_two_answer.png")

    # 5. lightbox
    js("document.querySelectorAll('.msg.user .thumbs img')[0].click()")
    time.sleep(1)
    lb = js("const l = document.getElementById('lightbox'); return [l.classList.contains('on'), document.getElementById('lightboxImg').src.slice(0, 22)]")
    check("thumbnail opens the full image", lb[0] and lb[1].startswith("data:image/png;base64"), str(lb))
    shot("ui_6_lightbox.png")
    js("document.getElementById('lightbox').click()")

    # 6. reload: conversation, thumbnails and full images survive (localStorage + IndexedDB)
    call("POST", S + "/url", {"url": BASE + "/"})
    time.sleep(2)
    n = js("return [document.querySelectorAll('.msg').length, document.querySelectorAll('.msg.user .thumbs img').length]")
    check("reload keeps messages and thumbnails", n == [6, 3], str(n))
    call("POST", S + "/element/%s/value" % find("#input"), {"text": "Thanks. One word: which image showed a newspaper?"})
    call("POST", S + "/element/%s/click" % find("#sendBtn"), {})
    ok = wait_idle()
    a = last_assistant()
    check("after reload the images are read back from IndexedDB and reused", ok and a and not a["err"] and "(cached)" in a["stats"], json.dumps(a))
    shot("ui_7_after_reload.png")
finally:
    call("DELETE", S)
print("\n%d/%d passed" % (sum(o for _, o in RES), len(RES)))
