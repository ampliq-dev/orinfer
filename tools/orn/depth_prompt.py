#!/usr/bin/env python3
"""Long prompt with a needle: copies of the llama.cpp README (text.txt) up to ~N tokens (4.4 chars/token), a
sentence with a secret number in the middle, then the question.  usage: depth_prompt.py N OUT"""
import sys
n, out = int(sys.argv[1]), sys.argv[2]
t = open("/data/orinfer-giga-ref/text.txt", encoding="utf-8").read()
chars = int(n * 3.6)   # measured: 33,264 tokens for 4.0 x 29,500 chars
body = (t * (chars // len(t) + 1))[:chars]
mid = len(body) // 2
mid = body.rfind("\n", 0, mid) + 1
needle = "\nImportant note for the reader: the secret launch code of this project is 7341-ALPHA.\n"
body = body[:mid] + needle + body[mid:]
q = "\n\n---\nQuestion: what is the secret launch code mentioned in the document above, and what is the document mainly about? Answer in two sentences."
open(out, "w", encoding="utf-8").write(body + q)
