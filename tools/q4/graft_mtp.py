"""Self-contained equivalent of the publisher's MTP/graft_mtp.py (no huggingface_hub).

Patches only the blk.40.* byte range of a GGUF in place, after sha256-verifying both the old
whole file and the resulting new whole file against the Hugging Face LFS hashes.
usage: tools/q4/graft_mtp.py FILE REPO_PATH OLD_SHA NEW_SHA
Needs python3 and curl.
"""
import hashlib, os, struct, subprocess, sys, tempfile

FIX = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
BASE = "https://huggingface.co/%s/resolve/main/%s" % (REPO, "%s")
CH = 64 << 20


def skip(b, p, t):
    if t in FIX:
        return p + FIX[t]
    if t == 8:
        return p + 8 + struct.unpack_from("<Q", b, p)[0]
    et, n = struct.unpack_from("<IQ", b, p)
    p += 12
    if et in FIX:
        return p + n * FIX[et]
    for _ in range(n):
        p = skip(b, p, et)
    return p


def header(b):
    _, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    p, align, offs = 24, 32, []
    for _ in range(nkv):
        kl = struct.unpack_from("<Q", b, p)[0]
        key = b[p + 8:p + 8 + kl]
        t = struct.unpack_from("<I", b, p + 8 + kl)[0]
        p += 12 + kl
        if key == b"general.alignment":
            align = struct.unpack_from("<I", b, p)[0]
        p = skip(b, p, t)
    for _ in range(nt):
        nl = struct.unpack_from("<Q", b, p)[0]
        name = b[p + 8:p + 8 + nl]
        p += 8 + nl
        nd = struct.unpack_from("<I", b, p)[0]
        p += 8 + 8 * nd
        offs.append((struct.unpack_from("<Q", b, p)[0], name.startswith(b"blk.40.")))
        p += 8
    offs.sort()
    mtp = [i for i, (_, m) in enumerate(offs) if m]
    if not mtp:
        sys.exit("no blk.40.* tensors found")
    data = p + (-p) % align
    lo = data + offs[mtp[0]][0]
    hi = data + offs[mtp[-1] + 1][0] if mtp[-1] + 1 < len(offs) else None
    return p, lo, hi, [offs[i][0] for i in mtp]


def fetch(path, a, b, out, header_only=False):
    url = BASE % path
    cmd = ["curl", "-sSL", "--fail", "--retry", "5", "--retry-all-errors", "-r", "%d-%d" % (a, b - 1), url, "-o", out]
    subprocess.run(cmd, check=True)
    n = os.path.getsize(out)
    if n != b - a:
        sys.exit("%s: expected %d bytes, got %d" % (path, b - a, n))


def main():
    f, rp, old_sha, new_sha = sys.argv[1:5]
    f = os.path.realpath(f)
    size = os.path.getsize(f)
    with open(f, "rb") as fh:
        head = fh.read(CH)
    hend, lo, hi, offs = header(head)
    hi = hi or size
    print("header end %d, MTP range %d..%d (%.3f GB), %d tensors" % (hend, lo, hi, (hi - lo) / 1e9, len(offs)))
    d = os.path.dirname(f)
    tmph = tempfile.NamedTemporaryFile(dir=d, delete=False, prefix=".graft_hdr_")
    tmpm = tempfile.NamedTemporaryFile(dir=d, delete=False, prefix=".graft_mtp_")
    try:
        fetch(rp, 0, hend, tmph.name)
        if open(tmph.name, "rb").read() != head[:hend]:
            sys.exit("header differs from Hugging Face, re-download this file")
        fetch(rp, lo, hi, tmpm.name)
        print("fetched header and MTP bytes")
        ho, hn = hashlib.sha256(), hashlib.sha256()
        with open(f, "rb") as fh, open(tmpm.name, "rb") as tm:
            for a, b, mtp in ((0, lo, 0), (lo, hi, 1), (hi, size, 0)):
                while a < b:
                    c = fh.read(min(CH, b - a))
                    d2 = tm.read(len(c)) if mtp else c
                    ho.update(c)
                    hn.update(d2)
                    a += len(c)
        print("old sha256", ho.hexdigest())
        if ho.hexdigest() == new_sha:
            print("already up to date")
            return
        if ho.hexdigest() != old_sha or hn.hexdigest() != new_sha:
            sys.exit("sha256 check failed (old match=%s new match=%s), file not modified" % (ho.hexdigest() == old_sha, hn.hexdigest() == new_sha))
        with open(f, "r+b") as fo, open(tmpm.name, "rb") as tm:
            fo.seek(lo)
            while True:
                c = tm.read(CH)
                if not c:
                    break
                fo.write(c)
            fo.flush()
            os.fsync(fo.fileno())
        print("patched, written %.3f GB" % ((hi - lo) / 1e9))
        h, hm = hashlib.sha256(), hashlib.sha256()
        with open(f, "rb") as fh, open(tmpm.name, "rb") as tm:
            fh.seek(lo)
            while fh.tell() < hi:
                c = fh.read(min(CH, hi - fh.tell()))
                h.update(c)
                hm.update(tm.read(len(c)))
        assert h.digest() == hm.digest(), "read-back check failed"
        print("read-back OK")
    finally:
        for p in (tmph.name, tmpm.name):
            try:
                os.unlink(p)
            except OSError:
                pass


main()
