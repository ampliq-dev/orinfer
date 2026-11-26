# GigaChat4 decode module (standalone until the shared core lands).
# From the repo root:  make -f engine/gigachat4/Makefile -j4     (under gpu-run build)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177
B = build/g4
D = engine/gigachat4
HDR = $(D)/*.h $(D)/*.cuh engine/mv.cuh engine/model.h engine/gguf.h
# GDN=real / MLA=real compile in gdn.cuh / mla.cuh; default: stubs that inject dumped block outputs
GDN ?= stub
MLA ?= stub
ADEF = $(if $(filter real,$(GDN)),-DG4_GDN_REAL) $(if $(filter real,$(MLA)),-DG4_MLA_REAL)

all: $(B)/g4 $(B)/g4test

# variant with the real GDN block and the MLA stub (until mla.cuh is merged)
gdn: $(B)/g4_gdn
$(B)/g4_gdn.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -c $< -o $@
$(B)/g4_gdn: $(B)/g4_gdn.o $(B)/g4_model.o $(B)/g4_front.o
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LLLIB)

# both real blocks
full: $(B)/g4_full
$(B)/g4_full.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -DG4_GDN_REAL -DG4_MLA_REAL -c $< -o $@
$(B)/g4_full: $(B)/g4_full.o $(B)/g4_model.o $(B)/g4_front.o
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LLLIB)

$(B)/g4_model.o: $(D)/g4_model.cu $(D)/g4_model.h $(D)/iface.h engine/model.h engine/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/g4.o: $(D)/g4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) $(ADEF) -c $< -o $@

LLAMA = /data/llama.cpp-gigachat4
LLINC = -I$(LLAMA)/include -I$(LLAMA)/ggml/include
LLLIB = -L$(LLAMA)/build/bin -lllama -lggml -lggml-base -Xlinker -rpath -Xlinker $(LLAMA)/build/bin

$(B)/g4_front.o: $(D)/g4_front.cpp $(D)/g4_front.h | $(B)
	g++ -O2 -std=c++17 $(LLINC) -c $< -o $@

$(B)/g4: $(B)/g4.o $(B)/g4_model.o $(B)/g4_front.o
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LLLIB)

$(B)/g4test.o: $(D)/g4test.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/g4test: $(B)/g4test.o $(B)/g4_model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B):
	mkdir -p $(B)
