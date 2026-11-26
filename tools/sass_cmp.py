#!/usr/bin/env python3
"""Compare the machine code (SASS) of every kernel in two sets of CUDA objects / executables.

    tools/sass_cmp.py OLD1.o[,OLD2.o,...] NEW1.o[,NEW2.o,...] [--show N]

Runs `cuobjdump -sass` on each file, splits it into functions and compares each function's instruction words
(the 64-bit hex encodings, which include register numbers, immediates, constant-bank offsets and branch targets) and
its text. Function names are matched after normalising nvcc's per-file anonymous-namespace tags
(<len>_GLOBAL__N__<hash>_<len>_<file>_<hash> -> A_GLOBAL__N_), the only part of a mangled name that a file move changes.
Prints counts and every difference; exit status 0 = every kernel identical.
"""
import re, subprocess, sys
from collections import Counter

ANON = re.compile(r'\d+_GLOBAL__N__[0-9a-f]{8}_\d+_\w+?_[0-9a-f]{8}')

def norm_name(n):
    return ANON.sub('A_GLOBAL__N_', n)

def functions(path):
    out = subprocess.run(['/usr/local/cuda/bin/cuobjdump', '-sass', path], capture_output=True, text=True, check=True).stdout
    funcs, cur, name = {}, None, None
    for line in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            name = norm_name(m.group(1)); cur = {'text': [], 'hex': []}
            if name in funcs:   # the same kernel in two objects of one set (template instantiated twice): keep both
                k = 2
                while f'{name}#{k}' in funcs: k += 1
                name = f'{name}#{k}'
            funcs[name] = cur
            continue
        if cur is None:
            continue
        m = re.match(r'\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\* (0x[0-9a-f]+) \*/', line)
        if m:
            cur['text'].append(m.group(1)); cur['hex'].append(m.group(2)); continue
        m = re.match(r'\s*/\* (0x[0-9a-f]+) \*/\s*$', line)
        if m:
            cur['hex'].append(m.group(1))
    return funcs

def load(arg):
    res = {}
    for p in arg.split(','):
        for k, v in functions(p).items():
            kk = k
            while kk in res: kk += '#dup'
            res[kk] = v
    return res

def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    show = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 6
    only_a = sorted(set(a) - set(b)); only_b = sorted(set(b) - set(a))
    same = diff = 0; diffs = []
    for k in sorted(set(a) & set(b)):
        if a[k]['hex'] == b[k]['hex']: same += 1
        else: diff += 1; diffs.append(k)
    print(f'functions: old {len(a)}, new {len(b)}, matched {same + diff}, identical {same}, different {diff}, '
          f'only old {len(only_a)}, only new {len(only_b)}')
    for k in only_a[:50]: print('  only old:', k)
    for k in only_b[:50]: print('  only new:', k)
    for k in diffs:
        ta, tb = a[k]['text'], b[k]['text']
        print(f'  DIFF {k}: {len(ta)} vs {len(tb)} instructions, text {"same" if ta == tb else "differs"}')
        n = 0
        for i, (x, y) in enumerate(zip(a[k]['hex'], b[k]['hex'])):
            if x != y and n < show:
                print(f'    word {i}: {x} vs {y}   [{ta[i // 2] if i // 2 < len(ta) else ""} | {tb[i // 2] if i // 2 < len(tb) else ""}]')
                n += 1
    sys.exit(0 if diff == 0 and not only_a and not only_b else 1)

if __name__ == '__main__':
    main()
