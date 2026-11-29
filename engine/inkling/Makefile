# Inkling-2-Mini module. From the repo root:
#   make -f engine/inkling/Makefile -j12          -> build/orinfer, build/mvbench
# Layout (docs/core-layout.md): engine/core = model-independent, engine/inkling = the Inkling-2-Mini module,
# engine/main.cu = the architecture seam. TOKENIZER selects the core::Tokenizer backend (engine/core/tokenizer.h):
# native = engine/tok (default, no llama.cpp), llama = libllama of /data/llama.cpp (tests, reference).
# libmtmd (and with it libllama) stays linked for Inkling's optional reference vision encoder (--vision-encoder mtmd).
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo
B = build
TOKENIZER ?= native
CORE_H = engine/core/*.h engine/core/*.cuh
INK_H = engine/inkling/*.h engine/inkling/*.cuh

all: $(B)/orinfer $(B)/mvbench

# ---------------------------------------------------------------- Inkling-2-Mini module (CUDA translation units)
$(B)/inkling/%.o: engine/inkling/%.cu $(INK_H) $(CORE_H) | $(B)/inkling
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/main.o: engine/main.cu engine/core/arch.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

LLAMA = /data/llama.cpp
LLINC = -I$(LLAMA)/include -I$(LLAMA)/ggml/include
LLLIB = -L$(LLAMA)/build/bin -lllama -lggml -lggml-base -Xlinker -rpath -Xlinker $(LLAMA)/build/bin

# ---------------------------------------------------------------- core host objects
$(B)/core/frontend.o: engine/core/frontend.cpp engine/core/frontend.h engine/core/tokenizer.h | $(B)/core
	g++ -O2 -std=c++17 -c $< -o $@

ifeq ($(TOKENIZER),llama)
TOK_O = $(B)/core/tok_llama.o
TOK_LIB = $(LLLIB)
$(B)/core/tok_llama.o: engine/core/tok_llama.cpp engine/core/tokenizer.h | $(B)/core
	g++ -O2 -std=c++17 $(LLINC) -c $< -o $@
else ifeq ($(TOKENIZER),native)
TOK_O = $(B)/tok/tok.o $(B)/tok/pretok.o $(B)/tok/unicode.o $(B)/tok/tok_native.o
TOK_LIB =
$(B)/tok/%.o: engine/tok/%.cpp engine/tok/tok.h engine/tok/pretok.h engine/tok/unicode.h engine/tok/unicode_tables.inc engine/core/tokenizer.h
	@mkdir -p $(B)/tok
	g++ -O2 -std=c++17 -Iengine/core -Iengine/tok -c $< -o $@
else
$(error TOKENIZER=$(TOKENIZER): "native" or "llama")
endif

# vision input (Inkling): native tower (vision_enc.cu) or libmtmd (llama.cpp tools/mtmd, unmodified; it reuses the
# llama tokenizer backend's vocab-only model); stb_image from llama.cpp/vendor
$(B)/inkling/vision.o: engine/inkling/vision.cpp engine/inkling/vision.h engine/inkling/vision_enc.h engine/inkling/mm.h engine/core/frontend.h | $(B)/inkling
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/tools/mtmd -I$(LLAMA)/vendor/stb -c $< -o $@

INK_O = $(B)/inkling/ink_engine.o $(B)/inkling/ink_model.o $(B)/inkling/vision.o $(B)/inkling/vision_enc.o
INK_LIB = $(LLLIB) -lmtmd

$(B)/orinfer: $(B)/main.o $(INK_O) $(B)/core/frontend.o $(TOK_O)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(TOK_LIB) $(INK_LIB)

# tokenizer check tool: the build's backend alone (build/tok_dump MODEL.gguf --file prompts.txt)
$(B)/tok_dump: tools/tok_dump.cpp $(TOK_O)
	g++ -O2 -std=c++17 -Iengine/core $^ -o $@ $(subst -Xlinker -rpath -Xlinker ,-Wl$(comma)-rpath$(comma),$(TOK_LIB)) -lpthread
comma := ,

# llama.cpp + libmtmd vision reference (tools/vision/verify.sh): make vref
vref: tools/vref/vref
tools/vref/vref: tools/vref/vref.cpp
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/tools/mtmd $< -o $@ -L$(LLAMA)/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin

# llama.cpp template/tokenizer reference for serve/tests/check_template.py: make lltmpl
lltmpl: $(B)/lltmpl
$(B)/lltmpl: serve/tools/lltmpl.cpp | $(B)
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/common -I$(LLAMA)/vendor $< -o $@ -L$(LLAMA)/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin

$(B)/mvbench: bench/mvbench.cu engine/core/mv.cuh | $(B)
	$(NVCC) $(NVFLAGS) -Iengine/core $< -o $@

$(B) $(B)/core $(B)/inkling:
	mkdir -p $@

clean:
	rm -rf $(B)

.PHONY: all clean vref lltmpl
