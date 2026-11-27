#!/bin/bash
# build.sh — builds the native tokenizer library and its test tools (CPU only, nothing touches the GPU).
#   OUT  (default /data/orinfer-tok-out/build): output directory
#   LL   (default /data/llama.cpp):            reference tree for inkling2 / qwen35 (existing build, unmodified)
#   G4   (default /data/llama.cpp-gigachat4):  reference tree for gigachat4 (existing build, unmodified)
#   CORE (default /data/orinfer-core):         branch `core` checkout providing engine/core/tokenizer.h and
#                                                 engine/core/tok_llama.cpp (for tok_native.o and corecheck)
# Products: libotok.a, tok_native.o (core::Tokenizer backend), tokdemo, tokbench (no llama.cpp);
#           tokcheck_ll, tokcheck_g4, corecheck, test_pretok (test oracles).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-/data/orinfer-tok-out/build}
LL=${LL:-/data/llama.cpp}
G4=${G4:-/data/llama.cpp-gigachat4}
CORE=${CORE:-/data/orinfer-core}
CXX=${CXX:-g++}
FLAGS="-O2 -std=c++17 -Wall -Wextra -Wno-unused-parameter"
mkdir -p "$OUT"
pids=()
bg() { "$@" & pids+=($!); }
waitall() { local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=(); [ $rc = 0 ] || { echo "build failed" >&2; exit 1; }; }
for f in tok pretok unicode; do bg $CXX $FLAGS -c engine/tok/$f.cpp -o "$OUT/$f.o"; done
waitall
ar rcs "$OUT/libotok.a" "$OUT/tok.o" "$OUT/pretok.o" "$OUT/unicode.o"
bg $CXX $FLAGS tools/tok/tokdemo.cpp "$OUT/libotok.a" -o "$OUT/tokdemo"
bg $CXX $FLAGS tools/tok/tokbench.cpp "$OUT/libotok.a" -lpthread -o "$OUT/tokbench"
bg $CXX $FLAGS tools/tok/test_pretok.cpp "$OUT/libotok.a" -o "$OUT/test_pretok"
ref() {  # $1 tree, $2 output name
    $CXX $FLAGS tools/tok/tokcheck.cpp -I"$1/include" -I"$1/ggml/include" "$OUT/libotok.a" \
        -L"$1/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$1/build/bin" -lpthread -o "$OUT/$2"
}
bg ref "$LL" tokcheck_ll
bg ref "$G4" tokcheck_g4
if [ -f "$CORE/engine/core/tokenizer.h" ]; then
    bg $CXX $FLAGS -I"$CORE/engine/core" -Iengine/tok -c engine/tok/tok_native.cpp -o "$OUT/tok_native.o"
    bg bash -c "$CXX $FLAGS -DOTOK_NO_CORE_FACTORY -I$CORE/engine/core -Iengine/tok -c engine/tok/tok_native.cpp -o $OUT/tok_native_nf.o && \
        $CXX $FLAGS -I$CORE/engine/core -I$LL/include -I$LL/ggml/include tools/tok/corecheck.cpp $CORE/engine/core/tok_llama.cpp \
        $OUT/tok_native_nf.o $OUT/libotok.a -L$LL/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LL/build/bin -lpthread -o $OUT/corecheck"
fi
waitall
ls -la "$OUT" | grep -v '\.o$'
