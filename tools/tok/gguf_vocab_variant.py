#!/usr/bin/env python3
"""gguf_vocab_variant.py — writes a tensor-less GGUF that carries all metadata of a model file (read sequentially, the
tensor data is never read) with some string keys replaced. Used to run another pre-tokenizer of llama.cpp over a real
vocabulary, e.g. the qwen35 splitter over Inkling's vocabulary before the Ornith file exists:

    python3 -I tools/tok/gguf_vocab_variant.py IN.gguf OUT.gguf tokenizer.ggml.pre=qwen35
"""
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    repl = dict(a.split("=", 1) for a in sys.argv[3:])
    f = open(src, "rb")
    rd = f.read
    assert rd(4) == b"GGUF"
    version = struct.unpack("<I", rd(4))[0]
    _nt, nkv = struct.unpack("<QQ", rd(16))
    out = []

    def rstr():
        n = struct.unpack("<Q", rd(8))[0]
        return rd(n)

    def raw_value(t):
        if t == 8:
            s = rstr()
            return struct.pack("<Q", len(s)) + s
        if t == 9:
            et = struct.unpack("<I", rd(4))[0]
            n = struct.unpack("<Q", rd(8))[0]
            parts = [struct.pack("<IQ", et, n)]
            if et == 8:
                for _ in range(n):
                    s = rstr()
                    parts.append(struct.pack("<Q", len(s)) + s)
            else:
                parts.append(rd(SIZES[et] * n))
            return b"".join(parts)
        return rd(SIZES[t])

    for _ in range(nkv):
        k = rstr()
        t = struct.unpack("<I", rd(4))[0]
        v = raw_value(t)
        key = k.decode()
        if key in repl:
            assert t == 8, key
            s = repl[key].encode()
            v = struct.pack("<Q", len(s)) + s
        out.append(struct.pack("<Q", len(k)) + k + struct.pack("<I", t) + v)
    with open(dst, "wb") as o:
        o.write(b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", 0, nkv))
        for b in out:
            o.write(b)
        pad = (-o.tell()) % 32
        o.write(b"\0" * pad)
    print(f"{dst}: {nkv} keys, 0 tensors, replaced {sorted(repl)}")


if __name__ == "__main__":
    main()
