# GigaChat4 decode module (standalone until the shared core lands).
# From the repo root:  make -f engine/gigachat4/Makefile -j4     (under build)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177
B = build/g4
D = engine/gigachat4
HDR = $(D)/*.h $(D)/*.cuh engine/core/mv.cuh $(D)/base/model.h $(D)/base/gguf.h engine/spec_sample.h engine/gpu_sample.cuh
# GDN=real / MLA=real compile in gdn.cuh / mla.cuh; default: stubs that inject dumped block outputs
GDN ?= stub
MLA ?= stub
# tokenizer: the engine's own (engine/tok), no llama.cpp at build or run time
FRONT = $(B)/g4_front.o $(B)/tok/tok.o $(B)/tok/pretok.o $(B)/tok/unicode.o
ADEF = $(if $(filter real,$(GDN)),-DG4_GDN_REAL) $(if $(filter real,$(MLA)),-DG4_MLA_REAL)

all: $(B)/g4 $(B)/g4test $(B)/spectest $(B)/gstest

# variant with the real GDN block and the MLA stub (until mla.cuh is merged)
gdn: $(B)/g4_gdn
$(B)/g4_gdn.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -c $< -o $@
$(B)/g4_gdn: $(B)/g4_gdn.o $(B)/g4_model.o $(FRONT)
	$(NVCC) $(NVFLAGS) $^ -o $@

# both real blocks
full: $(B)/g4_full
$(B)/g4_full.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -DG4_MLA_REAL -c $< -o $@
$(B)/g4_full: $(B)/g4_full.o $(B)/g4_model.o $(FRONT)
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/g4_model.o: $(D)/g4_model.cu $(D)/g4_model.h $(D)/iface.h $(D)/base/model.h $(D)/base/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/g4.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) $(ADEF) -c $< -o $@


$(B)/g4_front.o: $(D)/g4_front.cpp $(D)/g4_front.h engine/spec_sample.h engine/tok/tok.h | $(B)
	g++ -O2 -std=c++17 -c $< -o $@

$(B)/tok/%.o: engine/tok/%.cpp engine/tok/tok.h engine/tok/pretok.h engine/tok/unicode.h
	@mkdir -p $(B)/tok
	g++ -O2 -std=c++17 -Iengine/tok -c $< -o $@

$(B)/g4: $(B)/g4.o $(B)/g4_model.o $(FRONT)
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/g4test.o: $(D)/g4test.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/g4test: $(B)/g4test.o $(B)/g4_model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

# FP8 / BF16 kernel unit tests and benchmarks (single tensors of the safetensors; no model slot)
fp8test: $(B)/fp8test
$(B)/fp8test: $(D)/fp8test.cu $(D)/fp8.cuh | $(B)
	$(NVCC) $(NVFLAGS) $< -o $@

# Q8_0 decode matvec candidates on tensors of llama.cpp's Q8_0 file (no model slot)
q8test: $(B)/q8test
$(B)/q8test: $(D)/q8test.cu $(D)/q8f.cuh $(D)/fp8.cuh engine/core/mv.cuh | $(B)
	$(NVCC) $(NVFLAGS) $< -o $@

# FFN decode kernels of the FP8 / Q8_0 pipeline on synthetic banks: timing + bitwise check of the variants (no model)
fxbench: $(B)/fxbench
$(B)/fxbench: $(D)/fxbench.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -DG4_MLA_REAL $< -o $@

# FP8 verify-row kernels (g4_vfx.cuh) on synthetic banks: bitwise check against decode + time per width (no model)
vfxbench: $(B)/vfxbench
$(B)/vfxbench: $(D)/vfxbench.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -DG4_MLA_REAL $< -o $@

$(B):
	mkdir -p $(B)

$(B)/spectest: engine/spectest.cpp engine/spec_sample.h | $(B)
	g++ -O2 -std=c++17 $< -o $@

$(B)/gstest: engine/gstest.cu engine/gpu_sample.cuh engine/spec_sample.h | $(B)
	$(NVCC) $(NVFLAGS) $< -o $@

clean:
	rm -rf $(B)
