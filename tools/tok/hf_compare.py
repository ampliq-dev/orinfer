#!/usr/bin/env python3
"""hf_compare.py — where the publisher's tokenizer (Hugging Face `tokenizers`, optionally tiktoken) and llama.cpp
disagree. llama.cpp's ids are taken from the native tokenizer's dump (tokdemo dump), which tokcheck shows to be
identical to llama.cpp on the same corpus.

  /data/venv/bin/python -I tools/tok/hf_compare.py --json tokenizer.json --records corpus.bin \
      --ids11 native_11.ids --ids00 native_00.ids [--tiktoken tokenizer.model] [--examples 12] [--report out.txt]

ids11 = add_special and parse_special on (compared with HF encode(add_special_tokens=True)); ids00 = both off
(compared with HF encode(add_special_tokens=False) with encode_special_tokens=True, and with tiktoken's
encode_ordinary). Records that are not valid UTF-8 cannot be given to either library and are counted separately.
Decoding: HF decode(ids, skip_special_tokens=False) of llama.cpp's ids must give back the input text.
"""
import argparse
import collections
import json
import struct
import sys


def records(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            n = struct.unpack("<I", h)[0]
            yield f.read(n)


def ids_file(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            n = struct.unpack("<I", h)[0]
            yield list(struct.unpack(f"<{n}i", f.read(4 * n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--ids11", required=True)
    ap.add_argument("--ids00", required=True)
    ap.add_argument("--tiktoken")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--report")
    ap.add_argument("--drop-normalizer", action="store_true", help="remove tokenizer.json's normalizer (to isolate its effect)")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    if a.drop_normalizer:
        j = json.load(open(a.json))
        j["normalizer"] = None
        hf = Tokenizer.from_str(json.dumps(j))
        hf_plain = Tokenizer.from_str(json.dumps(j))
    else:
        hf = Tokenizer.from_file(a.json)
        hf_plain = Tokenizer.from_file(a.json)
    hf_plain.encode_special_tokens = True
    pattern = None
    cfg = json.load(open(a.json))
    for p in cfg["pre_tokenizer"].get("pretokenizers", [cfg["pre_tokenizer"]]):
        if p.get("type") == "Split":
            pattern = p["pattern"]["Regex"]
    tk = None
    if a.tiktoken:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        ranks = load_tiktoken_bpe(a.tiktoken)
        tk = tiktoken.Encoding(name="publisher", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})

    idx = {}
    try:
        for line in open(a.records + ".index.tsv"):
            n, cls, _ = line.rstrip("\n").split("\t")
            idx[int(n)] = cls.split(":")[0]
    except OSError:
        pass

    stat = collections.Counter()
    by_cls = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    out = []

    def note(kind, k, text, ref, other, cls):
        stat[kind] += 1
        by_cls[kind][cls] += 1
        if len(examples[kind]) < a.examples:
            i = 0
            while i < len(ref) and i < len(other) and ref[i] == other[i]:
                i += 1
            lo = max(0, i - 3)
            seg_ref = ref[lo:i + 4]
            seg_oth = other[lo:i + 4]
            try:
                t_ref = [hf.decode([t], skip_special_tokens=False) for t in seg_ref]
                t_oth = [hf.decode([t], skip_special_tokens=False) for t in seg_oth]
            except Exception:
                t_ref, t_oth = [], []
            examples[kind].append(f"  record {k} ({cls}), first difference at token {i}:\n"
                                  f"    llama.cpp: {seg_ref} {t_ref!r}\n    other:     {seg_oth} {t_oth!r}")

    for k, (raw, i11, i00) in enumerate(zip(records(a.records), ids_file(a.ids11), ids_file(a.ids00))):
        cls = idx.get(k, "?")
        stat["records"] += 1
        stat["bytes"] += len(raw)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            stat["not valid UTF-8 (skipped)"] += 1
            continue
        if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            stat["not valid UTF-8 (skipped)"] += 1
            continue
        stat["records compared"] += 1
        stat["tokens compared (llama.cpp, special parsed)"] += len(i11)
        h11 = hf.encode(text, add_special_tokens=True).ids
        if h11 != i11:
            note("tokenize, special tokens parsed: llama.cpp != HF tokenizers", k, text, i11, h11, cls)
        h00 = hf_plain.encode(text, add_special_tokens=False).ids
        if h00 != i00:
            note("tokenize, plain text: llama.cpp != HF tokenizers", k, text, i00, h00, cls)
        if tk is not None:
            t00 = tk.encode_ordinary(text)
            if t00 != i00:
                note("tokenize, plain text: llama.cpp != tiktoken", k, text, i00, t00, cls)
            if t00 != h00:
                note("tokenize, plain text: HF tokenizers != tiktoken", k, text, h00, t00, cls)
        d = hf.decode(i00, skip_special_tokens=False)  # plain mode: no BOS, special-looking text is text
        bos = []
        if d != text:
            stat["decode: HF decode(llama.cpp ids) != input text"] += 1
            by_cls["decode: HF decode(llama.cpp ids) != input text"][cls] += 1
            if len(examples["decode"]) < a.examples:
                j = 0
                ref = "".join(bos) + text
                while j < len(d) and j < len(ref) and d[j] == ref[j]:
                    j += 1
                examples["decode"].append(f"  record {k} ({cls}) at char {j}: input {ref[max(0, j - 10):j + 10]!r} HF {d[max(0, j - 10):j + 10]!r}")

    for kk in ["records", "bytes", "not valid UTF-8 (skipped)", "records compared", "tokens compared (llama.cpp, special parsed)"]:
        out.append(f"{kk}: {stat[kk]}")
    for kind in by_cls:
        out.append(f"\n{kind}: {stat[kind]} records")
        out.append("  by class: " + ", ".join(f"{c} {n}" for c, n in by_cls[kind].most_common()))
    for kind, ex in examples.items():
        out.append(f"\nexamples — {kind}:")
        out += ex
    text = "\n".join(out)
    print(text)
    if a.report:
        open(a.report, "w").write(text + "\n")


if __name__ == "__main__":
    main()
