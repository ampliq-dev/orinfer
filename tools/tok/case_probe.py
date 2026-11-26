#!/usr/bin/env python3
"""case_probe.py — how often llama.cpp's Inkling tokenization (case lost above ASCII, see pretok.cpp O200K_COLLAPSED)
differs from the publisher's tokenizer (HF tokenizers / tiktoken, real Unicode case) on words that change letter
case inside a non-ASCII word or mix ASCII and non-ASCII letters.

    /data/venv/bin/python -B -I tools/tok/case_probe.py [--n 20000]
"""
import argparse
import random
import struct
import subprocess
import tempfile

M = "/data/models"
GGUF = f"{M}/Inkling-2-Mini-AD-Q4_K.gguf"
JSON = f"{M}/inkling2-mini-orig/tokenizer.json"
TIKTOKEN = f"{M}/inkling2-mini-orig/tiktoken/tokenizer.model"
TOKDEMO = "/data/orinfer-tok-out/build/tokdemo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    lo_ru, up_ru = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    lo_lat, up_lat = "àáâãäåæçèéêëìíîïñòóôõöøùúûüýÿœß", "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝŸŒ"
    lo_gr, up_gr = "αβγδεζηθικλμνξοπρστυφχψω", "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    asc_lo, asc_up = "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    scripts = [(lo_ru, up_ru), (lo_lat + asc_lo, up_lat + asc_up), (lo_gr, up_gr)]
    classes = {
        "lowerUpper (приветМир)": lambda lo, up: "".join(rng.choice(lo) for _ in range(rng.randint(2, 7))) + rng.choice(up) + "".join(rng.choice(lo) for _ in range(rng.randint(1, 6))),
        "UPPERlower (ПРИВЕТмир)": lambda lo, up: "".join(rng.choice(up) for _ in range(rng.randint(2, 6))) + "".join(rng.choice(lo) for _ in range(rng.randint(1, 6))),
        "UPPER word (ÇA, МИР)": lambda lo, up: "".join(rng.choice(up) for _ in range(rng.randint(2, 6))),
        "Capitalized (Привет)": lambda lo, up: rng.choice(up) + "".join(rng.choice(lo) for _ in range(rng.randint(2, 8))),
        "ascii+non-ascii (iPhoneПро)": lambda lo, up: rng.choice(["i", "e", "my", "Get"]) + rng.choice(up) + "".join(rng.choice(lo) for _ in range(rng.randint(1, 6))),
    }
    recs, labels = [], []
    for name, f in classes.items():
        for _ in range(a.n // len(classes)):
            lo, up = rng.choice(scripts)
            recs.append(rng.choice(["", " ", "(", "\n"]) + f(lo, up) + rng.choice(["", " ", ".", ",", "'s"]))
            labels.append(name)
    td = tempfile.mkdtemp(dir="/data/orinfer-tok-out")
    rp, ip = td + "/case.bin", td + "/case.ids"
    with open(rp, "wb") as o:
        for r in recs:
            b = r.encode()
            o.write(struct.pack("<I", len(b)) + b)
    import os
    def dump(env):
        subprocess.run([TOKDEMO, GGUF, "dump", rp, ip, "0", "0"], check=True, capture_output=True, env=dict(os.environ, **env))
        out = []
        with open(ip, "rb") as f:
            for _ in recs:
                n = struct.unpack("<I", f.read(4))[0]
                out.append(list(struct.unpack(f"<{n}i", f.read(4 * n))))
        return out
    ids = dump({})
    ids_pub = dump({"OTOK_PUBLISHER_SPLIT": "1"})
    from tokenizers import Tokenizer
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    import json
    hf = Tokenizer.from_file(JSON)
    pat = json.load(open(JSON))["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    tk = tiktoken.Encoding(name="p", pat_str=pat, mergeable_ranks=load_tiktoken_bpe(TIKTOKEN), special_tokens={})
    stat = {}
    ex = {}
    for r, lab, mine, pub in zip(recs, labels, ids, ids_pub):
        h = hf.encode(r, add_special_tokens=False).ids
        t = tk.encode_ordinary(r)
        s = stat.setdefault(lab, [0, 0, 0, 0, 0])
        s[4] += pub != h
        s[0] += 1
        s[1] += mine != h
        s[2] += mine != t
        s[3] += h != t
        if mine != h and len(ex.setdefault(lab, [])) < 3:
            ex[lab].append(f"{r!r}: llama.cpp {[hf.decode([x]) for x in mine]} publisher {[hf.decode([x]) for x in h]}")
    print("class                          inputs  llama.cpp!=HF  llama.cpp!=tiktoken  HF!=tiktoken  native(publisher_split)!=HF")
    for lab, s in stat.items():
        print(f"{lab:30s} {s[0]:6d} {s[1]:8d} ({100 * s[1] / s[0]:4.1f}%) {s[2]:8d} {s[3]:12d} {s[4]:12d}")
    for lab, e in ex.items():
        print(lab)
        for x in e:
            print("   ", x)


if __name__ == "__main__":
    main()
