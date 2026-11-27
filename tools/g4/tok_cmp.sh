#!/bin/bash
# Native tokenizer in g4 vs the libllama build (OLD binary): ids for chat prompts, long texts, edge cases.
# Run under: GPU_RUN_GB=2 /data/locks/gpu-run mem bash tools/g4/tok_cmp.sh OLD NEW
set -u
OLD=$1; NEW=$2
R=/data/orinfer-giga-ref; P=/data/orinfer-g4a-out/pf; T=$(mktemp -d)
printf "%s" "Привет, мир! 123 4567 ｜GCML｜ <think></think> \t\t  emoji 👩‍👩‍👧 ŝ€ ﬁ\r\n end" > $T/edge.txt
printf "\xff\xfe broken \xc3 utf8 \xe2\x82" > $T/bad.txt
n=0; bad=0
for f in $R/chat/*.prompt.txt $R/text.txt /data/orinfer-gref-out/tok/s1.txt $P/long_en.txt $P/long_ru.txt $T/edge.txt $T/bad.txt; do
  for mode in "" "--chat" "--chat --think"; do
    a=$($OLD tok --file $f $mode 2>/dev/null | md5sum); b=$($NEW tok --file $f $mode 2>/dev/null | md5sum)
    n=$((n+1)); if [ "$a" != "$b" ]; then bad=$((bad+1)); echo "DIFF: $f $mode"; fi
  done
done
echo "tokenizations compared: $n, differing: $bad"
echo "s1 reference ids (FP64 reference tokens) vs native:"
$NEW tok --file /data/orinfer-gref-out/tok/s1.txt --out $T/s1.i32 > /dev/null 2>&1
cmp $T/s1.i32 /data/orinfer-gref-out/tok/s1.i32 && echo "  identical ($(stat -c %s $T/s1.i32) bytes)"
echo "dynamic libraries of $NEW:"; ldd $NEW | grep -i -E "llama|ggml" || echo "  no llama / ggml libraries"
rm -rf $T
