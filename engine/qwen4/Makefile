# Qwen4-35B-A3B module. From the repo root:  make -f engine/qwen4/Makefile -j6   (under gpu-run build)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177 -DMV_SIDE_EVICT_FIRST
CXXFLAGS = -O2 -std=c++17
B = build/q4
D = engine/qwen4
T = engine/tok
HDR = $(D)/*.h $(D)/*.cuh engine/core/mv.cuh $(D)/base/model.h $(D)/base/gguf.h engine/spec_sample.h
TOKO = $(B)/tok.o $(B)/pretok.o $(B)/unicode.o
# vision: stb_image of the llama.cpp tree the reference runs (the decoder of its mtmd helper)
STB ?= /data/ref-qwen4-llama/vendor/stb
VISO = $(B)/q4_vision.o $(B)/q4_vision_enc.o

all: $(B)/q4

$(B)/q4.o: $(D)/q4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/q4_model.o: $(D)/q4_model.cu $(D)/q4_model.h $(D)/q4_cfg.h $(D)/base/model.h $(D)/base/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/q4_vision.o: $(D)/q4_vision.cpp $(D)/q4_vision.h $(D)/q4_vision_enc.h | $(B)
	g++ $(CXXFLAGS) -I$(STB) -c $< -o $@
$(B)/q4_vision_enc.o: $(D)/q4_vision_enc.cu $(D)/q4_vision_enc.h $(D)/base/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/q4_front.o: $(D)/q4_front.cpp $(D)/q4_front.h engine/spec_sample.h $(T)/tok.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/tok.o: $(T)/tok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/pretok.o: $(T)/pretok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/unicode.o: $(T)/unicode.cpp $(T)/*.h $(T)/unicode_tables.inc | $(B)
	g++ $(CXXFLAGS) -c $< -o $@

$(B)/q4: $(B)/q4.o $(B)/q4_model.o $(B)/q4_front.o $(VISO) $(TOKO)
	$(NVCC) $(NVFLAGS) $^ -o $@

# token-frequency rank file for --dh-rank: make -f engine/qwen4/Makefile rank (CPU-only; rebuilds nothing else)
rank: $(B)/mkrank
$(B)/mkrank: tools/q4/mkrank.cpp $(D)/q4_front.h $(B)/q4_front.o $(TOKO) | $(B)
	g++ $(CXXFLAGS) -I. $< $(B)/q4_front.o $(TOKO) -o $@

# llama.cpp + libmtmd vision reference (encoder dumps): make -f engine/qwen4/Makefile vref
LLREF ?= /data/ref-qwen4-llama
vref: $(B)/vref
$(B)/vref: tools/vref/vref.cpp | $(B)
	g++ -O2 -std=c++17 -I$(LLREF)/include -I$(LLREF)/ggml/include -I$(LLREF)/tools/mtmd $< -o $@ -L$(LLREF)/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$(LLREF)/build/bin

# kernel micro-benchmark against the kernels of a committed revision: make -f engine/qwen4/Makefile kbench [OLDREV=rev]
OLDREV ?= cb6f4f1
kbench: $(B)/q4kbench
$(B)/old_kernels.cuh: | $(B)
	git show $(OLDREV):engine/qwen4/q4_kernels.cuh | sed -e '/#pragma once/d' -e 's/^namespace dec {/namespace dec_old {/' > $@
$(B)/q4kbench: $(D)/q4kbench.cu $(HDR) $(B)/old_kernels.cuh | $(B)
	$(NVCC) $(NVFLAGS) -I$(D) -I$(B) $< -o $@

$(B):
	mkdir -p $(B)

# CPU-only test of the GGUF reader's bounds checks; no GPU, no model
bounds: | $(B)
	g++ $(CXXFLAGS) -I$(D) $(D)/gguf_bounds_test.cpp -o $(B)/gguf_bounds_test
	$(B)/gguf_bounds_test $(B)

clean:
	rm -rf $(B)
