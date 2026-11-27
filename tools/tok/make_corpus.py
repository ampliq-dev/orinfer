#!/usr/bin/env python3
"""make_corpus.py — builds the tokenizer test corpus (records file for tools/tok/tokcheck).

    python3 -I tools/tok/make_corpus.py <out.bin> [--seed N] [--extra FILE ...]

Deterministic for a given seed and machine. Output: <out.bin> = concatenated [uint32 length][bytes] records and
<out.bin>.index.tsv = record number, class, bytes. Sources: the hand-written texts in tools/tok/corpus/, documents
and source code already on the machine (llama.cpp, orinfer, Python's standard library), the Unicode Character
Database files in /usr/share/unicode (emoji sequences, bidirectional and normalization test strings), and
generated classes (every code point, whitespace runs, numbers, combining marks, invalid UTF-8, control characters,
long tokens, megabyte inputs). Special tokens of the models are added by tokcheck itself (`specials`), and the chat
prompts by tools/tok/chat_ids.
"""
import bz2
import glob
import os
import random
import struct
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))


class Out:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.idx = open(path + ".index.tsv", "w")
        self.n = 0
        self.bytes = 0

    def add(self, cls, data):
        if isinstance(data, str):
            data = data.encode("utf-8", "surrogatepass")
        self.f.write(struct.pack("<I", len(data)))
        self.f.write(data)
        self.idx.write(f"{self.n}\t{cls}\t{len(data)}\n")
        self.n += 1
        self.bytes += len(data)


def read(path, limit=None):
    try:
        with open(path, "rb") as f:
            return f.read() if limit is None else f.read(limit)
    except OSError:
        return b""


def main():
    args = sys.argv[1:]
    out_path = args[0]
    seed = 1
    extra = []
    i = 1
    while i < len(args):
        if args[i] == "--seed":
            seed = int(args[i + 1]); i += 2
        elif args[i] == "--extra":
            extra.append(args[i + 1]); i += 2
        else:
            raise SystemExit("bad argument " + args[i])
    rng = random.Random(seed)
    o = Out(out_path)

    # ---------------------------------------------------------------- hand-written multilingual text
    texts = {}
    for p in sorted(glob.glob(os.path.join(HERE, "corpus", "*.txt"))) + extra:
        b = read(p)
        name = os.path.basename(p)
        texts[name] = b
        o.add("text:" + name, b)
        for para in b.split(b"\n\n"):
            o.add("para:" + name, para)
        for line in b.split(b"\n"):
            if line:
                o.add("line:" + name, line)
        s = b.decode("utf-8", "replace")
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            o.add(f"norm-{form}:" + name, unicodedata.normalize(form, s))
        o.add("upper:" + name, s.upper())
        o.add("lower:" + name, s.lower())
        o.add("crlf:" + name, s.replace("\n", "\r\n"))

    # ---------------------------------------------------------------- documents on the machine
    docs = []
    for pat in ["/data/orinfer-main/*.md", "/data/orinfer-main/serve/README.md", "/data/orinfer-gserve/serve/README.md",
                "/data/llama.cpp/docs/*.md", "/data/llama.cpp/docs/*/*.md", "/data/llama.cpp/README.md",
                "/data/models/*/README.md", "/data/orinfer-giga-ref/README.md"]:
        docs += sorted(glob.glob(pat))
    for p in docs:
        b = read(p, 200000)
        if b:
            o.add("doc:" + p, b)
    # llama.cpp's own tokenizer test inputs
    for p in sorted(glob.glob("/data/llama.cpp/models/*.inp")):
        for rec in read(p).split(b"\n__ggml_vocab_test__\n"):
            o.add("inp:" + os.path.basename(p), rec)

    # ---------------------------------------------------------------- source code
    code_pats = ["/data/llama.cpp/src/*.cpp", "/data/llama.cpp/src/*.h", "/data/llama.cpp/ggml/src/ggml-cuda/*.cu",
                 "/data/llama.cpp/ggml/src/ggml-cuda/*.cuh", "/data/llama.cpp/*.py", "/data/llama.cpp/gguf-py/gguf/*.py",
                 "/data/llama.cpp/tools/server/webui/src/**/*.ts", "/data/llama.cpp/tools/server/webui/src/**/*.svelte",
                 "/data/llama.cpp/examples/**/*.swift", "/data/llama.cpp/examples/**/*.kt", "/data/llama.cpp/examples/**/*.java",
                 "/data/llama.cpp/scripts/*.sh", "/data/llama.cpp/ggml/src/ggml-metal/*.metal",
                 "/data/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/*.comp", "/data/llama.cpp/CMakeLists.txt",
                 "/data/llama.cpp/grammars/*.gbnf", "/data/llama.cpp/models/templates/*.jinja",
                 "/data/orinfer-main/engine/*.cu", "/data/orinfer-main/engine/*.cuh", "/data/orinfer-main/serve/*.py",
                 "/data/orinfer-main/serve/web/*", "/usr/lib/python3.12/*.py", "/usr/lib/python3.12/json/*.py",
                 "/usr/share/unicode/emoji/emoji-test.txt"]
    files = []
    for pat in code_pats:
        files += sorted(glob.glob(pat, recursive=True))
    rng.shuffle(files)
    code_bytes = 0
    code_blobs = []
    for p in files:
        if code_bytes > 4_000_000 or not os.path.isfile(p):
            continue
        b = read(p, 60000)
        if not b:
            continue
        o.add("code:" + p, b)
        code_blobs.append(b)
        code_bytes += len(b)

    # ---------------------------------------------------------------- Unicode Character Database strings
    em = []
    for line in read("/usr/share/unicode/emoji/emoji-test.txt").decode().split("\n"):
        if ";" in line and not line.startswith("#"):
            cps = line.split(";")[0].split()
            em.append("".join(chr(int(c, 16)) for c in cps))
    for k in range(0, len(em), 64):
        o.add("emoji", "".join(em[k:k + 64]))
        o.add("emoji-spaced", " ".join(em[k:k + 64]))
        o.add("emoji-in-text", "".join(f"word{e}Слово{e} " for e in em[k:k + 64]))
    bidi = []
    for line in read("/usr/share/unicode/BidiCharacterTest.txt").decode().split("\n"):
        if line and not line.startswith("#") and ";" in line:
            try:
                bidi.append("".join(chr(int(c, 16)) for c in line.split(";")[0].split()))
            except ValueError:
                pass
    rng.shuffle(bidi)
    for k in range(0, min(len(bidi), 40000), 200):
        o.add("bidi", "\n".join(bidi[k:k + 200]))
    try:
        norm = bz2.decompress(read("/usr/share/unicode/NormalizationTest.txt.bz2")).decode()
    except Exception:
        norm = ""
    cols = []
    for line in norm.split("\n"):
        if line and not line.startswith(("#", "@")):
            f = line.split(";")
            try:
                cols.append([ "".join(chr(int(c, 16)) for c in f[j].split()) for j in range(5)])
            except (ValueError, IndexError):
                pass
    for k in range(0, len(cols), 300):
        part = cols[k:k + 300]
        for j, name in enumerate(["src", "nfc", "nfd", "nfkc", "nfkd"]):
            o.add("normtest-" + name, " ".join(c[j] for c in part))
        o.add("normtest-glued", "".join(c[0] + c[2] for c in part))

    # ---------------------------------------------------------------- every code point
    seps = ["", " ", "a", "A", "1", "\n", "́", "'s", "Я", "я", ".", " "]
    for blk in range(0, 0x110000, 256):
        if 0xD800 <= blk < 0xE000:
            continue
        if 0x31400 <= blk < 0xE0000 and blk % 4096:  # unassigned planes: sample one block in 16
            continue
        if 0xF0000 <= blk and blk % 8192:
            continue
        sep = seps[(blk // 256) % len(seps)]
        o.add(f"cpt:{blk:06X}", sep.join(chr(c) for c in range(blk, blk + 256)) + sep)
    # surrogates as raw 3-byte sequences (llama.cpp decodes them as code points)
    for blk in range(0xD800, 0xE000, 256):
        o.add(f"surrogate:{blk:04X}", b" ".join(chr(c).encode("utf-8", "surrogatepass") for c in range(blk, blk + 256)))

    # ---------------------------------------------------------------- whitespace
    ws = [c for c in range(0x110000) if chr(c).isspace()] + [0x1C, 0x1D, 0x1E, 0x1F, 0x200B, 0x2060, 0xFEFF, 0x180E]
    ws = sorted(set(ws))
    for c in ws:
        for n in (1, 2, 3, 4, 7, 8, 15, 16, 33, 64, 100):
            w = chr(c) * n
            o.add(f"ws:{c:04X}x{n}", f"a{w}b{w}\n{w}c {w}")
    for n in (1, 2, 3, 5, 8, 13, 100, 1000, 5000):
        for w in (" ", "\t", "\n", "\r\n", "\r", " \n", "\n ", "　", " ", "\v", "\f", " ", " \t"):
            o.add(f"wsrun:{ord(w[0]):04X}x{n}", w * n)
            o.add(f"wsrun-ctx:{ord(w[0]):04X}x{n}", "x" + w * n + "y")
    mix = [" ", "\t", "\n", "\r", " ", "　", " ", "\u0085", "\v", "\f"]
    for k in range(300):
        o.add("ws-mix", "".join(rng.choice(mix) for _ in range(rng.randint(1, 60))) + rng.choice(["", "a", "Б", "1", "!"]))
    for n in (20000, 25000):  # below llama.cpp's stack limit (see README)
        o.add(f"wslong:{n}", " " * n)
        o.add(f"wslong-nl:{n}", "\n" * n)
        o.add(f"wslong-ctx:{n}", "a" + " " * n + "b")

    # ---------------------------------------------------------------- numbers
    nums = ["0", "00", "007", "1234567890", "12345678901234567890", "3.14159", "-273.15", "1,234,567.89", "1 234 567,89",
            "1'234'567", "6.022e23", "1e-9", "1E+10", "0x7FFFFFFF", "0xdeadBEEF", "0b101010", "0o777", "1_000_000",
            "12/11/2026", "2026-11-27", "23:59:59.999", "+7 (495) 123-45-67", "192.168.0.84", "::1", "v1.2.3-rc.4+build.5",
            "١٢٣٤٥٦٧٨٩٠", "۱۲۳۴۵", "१२३४५", "১২৩", "๑๒๓", "１２３４５", "¹²³⁴⁵⁶⁷⁸⁹⁰", "₀₁₂₃₄", "½ ⅓ ¼ ⅕ ⅞", "Ⅰ Ⅱ Ⅲ Ⅻ ⅯⅯⅩⅩⅥ",
            "①②③⑩⑳", "𝟎𝟏𝟐𝟗", "50%", "$19.99", "€1.234,56", "¥1000", "№42", "3½", "1st 2nd 3rd 4th 21st 101st"]
    for s in nums:
        o.add("num", s)
        o.add("num-ctx", f"x{s}y {s}. ({s}) {s}%")
    for n in (1, 2, 3, 4, 5, 6, 7, 10, 11, 100, 1000, 10000):
        o.add(f"digits:{n}", "".join(str(rng.randint(0, 9)) for _ in range(n)))
        o.add(f"digits-ar:{n}", "".join(chr(0x660 + rng.randint(0, 9)) for _ in range(n)))
    for k in range(300):
        o.add("num-rand", " ".join(f"{rng.uniform(-1e6, 1e6):.{rng.randint(0, 8)}f}" for _ in range(rng.randint(1, 20))))

    # ---------------------------------------------------------------- mixed scripts, case, combining marks
    words = ["Москваcity", "東京Tower", "iPhoneПро", "Αlphaальфа", "СберBank", "приветWORLD", "ПРИВЕТworld", "ПриветМир",
             "приветМир", "ЁЖИКёжик", "naïve", "naïve", "é̂̃̄", "́abc", " ́ABC", "áA",
             "ǅemal", "ǄǅǆA", "ßA", "µA", "İx", "ıA", "ʰA", "ſ'S", "A'ſ", "I'M", "WE'RE", "dog's", "CAN'T", "he'll",
             "x‍y", "x‌y", "﻿BOM", "à́̂̃̄̅̆̇̈̉̊" * 3,
             "Z̴̡̢̛̖̗̘̙̜̝̞̟̠̤̥̦̩̪̫̬̭̮̯̰̱̲̳̹̺̻̼͇͈͉͍͎̀́̂̃̄̅̆̇̈̉̊̋̌̍̎̏̐̑̒̓̔̽̾̿̀́͂̓̈́͆͊͋͌̕̚ͅ͏͓͔͕͖͙͚͐͑͒͗͛ͣͤͥͦͧͨͩͪͫͬͭͮͯ͘͜͟͢͝͞͠͡algo", "ⅫⅠ", "𝐇𝐞𝐥𝐥𝐨", "Ｈｅｌｌｏ",
             "日本語テキストwithEnglish", "한국어Korean", "عربيArabic", "עבריתHebrew", "हिन्दीHindi", "x86_64", "C++17", "foo.bar()",
             "snake_case_name", "kebab-case-name", "SCREAMING_SNAKE", "camelCaseName", "PascalCaseName", "getHTTPResponse",
             "URLs/with/slashes//", "a/b\n/c", "!!!\r\n//", "...\n\n\n", "'''", "''s", "' s", "'S'", "'re'", "'LL", "'Ve"]
    for w in words:
        o.add("word", w)
        o.add("word-ctx", f" {w} {w}\n{w}.{w} ")
    for k in range(400):
        pool = "abcXYZабвЖЩЁ中文ひらカタ한글عبrשׁआक़ ́̈‍'sStTmMdDlLrReEvV0123456789.,!?/-_\n\t"
        o.add("mix-rand", "".join(rng.choice(pool) for _ in range(rng.randint(1, 80))))

    # ---------------------------------------------------------------- invalid and truncated UTF-8, control characters
    bad = [b"\x80", b"\xbf", b"\xc0\xaf", b"\xc1\xbf", b"\xe0\x80\xaf", b"\xf0\x80\x80\xaf", b"\xed\xa0\x80", b"\xed\xbf\xbf",
           b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80", b"\xf8\x88\x80\x80\x80", b"\xfc\x84\x80\x80\x80\x80", b"\xfe", b"\xff",
           b"\xc3", b"\xe2\x82", b"\xf0\x9f\x98", b"\xd0", b"\xe4\xb8", b"\xef\xbb\xbf", b"\xc3\x28", b"\xa0\xa1", b"\xe2\x28\xa1",
           b"\xe2\x82\x28", b"\xf0\x28\x8c\xbc", b"\xf0\x90\x28\xbc", b"\xf0\x28\x8c\x28"]
    for b in bad:
        o.add("bad", b)
        o.add("bad-ctx", b"abc" + b + b"def " + b + "Привет".encode() + b + b"\n" + b)
    for k in range(600):
        n = rng.randint(1, 64)
        o.add("bytes-rand", bytes(rng.randint(0, 255) for _ in range(n)))
        s = "".join(rng.choice("Привет мир hello 中文 😀") for _ in range(rng.randint(1, 30))).encode()
        cut = rng.randint(0, len(s))
        o.add("truncated", s[:cut] + (s[cut:cut + 1] if rng.random() < 0.5 else b"") + bytes([rng.randint(0x80, 0xff)]) + s[cut:])
    o.add("controls", "".join(chr(c) for c in range(0, 32)) + "\x7f" + "".join(chr(c) for c in range(0x80, 0xa0)))
    o.add("controls-ctx", "".join(f"a{chr(c)}b " for c in list(range(0, 32)) + [0x7f] + list(range(0x80, 0xa0))))
    o.add("nul", b"\x00")
    o.add("nul-ctx", b"abc\x00def\x00\x00 \x00\n\x00")

    # ---------------------------------------------------------------- long tokens
    for n in (100, 1000, 5000, 20000, 25000):
        for ch in ("a", "A", "я", "Я", "中", "!", ".", "-", "/", "_", "0", "́", "😀", "aB", "Ab", "абВ"):
            o.add(f"long:{ord(ch[0]):04X}x{n}", ch * (n // len(ch)))
    o.add("long-url", "https://example.com/" + "/".join(f"seg{k}" for k in range(3000)) + "?q=" + "x" * 5000)
    o.add("long-b64", "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") for _ in range(20000)) + "==")
    o.add("long-hex", "".join(rng.choice("0123456789abcdef") for _ in range(20000)))
    o.add("long-minified", ";".join(f"var a{k}=function(b){{return b*{k}+\"s{k}\"}}" for k in range(2000)))

    # ---------------------------------------------------------------- empty and tiny
    o.add("empty", b"")
    for c in [" ", "\n", "a", "'", "Я", "中", "😀", "́", "\x00", "<", "|", ">", "<|", "|>", "<s>", "</s>"]:
        o.add("tiny", c)

    # ---------------------------------------------------------------- megabyte inputs
    prose = b"\n\n".join(texts.values())
    def mb(parts, cls):
        buf = bytearray()
        k = 0
        while len(buf) < 1_000_000:
            buf += parts[k % len(parts)]
            buf += f"\n\n[{k}] ".encode()
            k += 1
        o.add(cls, bytes(buf[:1_048_576]))
    mb([prose], "mb:prose")
    mb(code_blobs[:200] or [prose], "mb:code")
    mixed = [texts.get("ru.txt", b""), code_blobs[0] if code_blobs else b"", "".join(em[:500]).encode(),
             bytes(rng.randint(0, 255) for _ in range(5000)), " \n\t　".encode() * 100, "1234567890".encode() * 300]
    mb(mixed, "mb:mixed")
    mb([texts.get("ru.txt", b"")], "mb:ru")

    o.f.close()
    o.idx.close()
    print(f"{out_path}: {o.n} records, {o.bytes} bytes")


if __name__ == "__main__":
    main()
