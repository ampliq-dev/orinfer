# Muse Glimmer 1.5 30B module. From repo root:
#   make -f engine/muse/Makefile -j12            (ARCH=sm_87 default; PC: make ... ARCH=sm_89)
NVCC = /usr/local/cuda/bin/nvcc
ARCH ?= sm_87
ifeq ($(ARCH),sm_87)
NVARCH = -gencode arch=compute_87,code=sm_87 -gencode arch=compute_86,code=sm_86
else
NVARCH = -arch=$(ARCH)
endif
NVFLAGS = -O3 $(NVARCH) -std=c++17 -lineinfo -Xcudafe --diag_suppress=177
CXXFLAGS = -O2 -std=c++17
B = build/muse
D = engine/muse
T = engine/tok
HDR = $(D)/muse_cfg.h $(D)/muse_engine.h $(D)/muse_kernels.cuh
TOKO = $(B)/tok.o $(B)/pretok.o $(B)/unicode.o

all: $(B)/muse

$(B)/muse.o: $(D)/muse.cu $(HDR) $(T)/tok.h engine/spec_sample.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/muse_engine.o: $(D)/muse_engine.cu $(HDR) engine/core/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/muse_egpu.o: $(D)/muse_egpu.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/tok.o: $(T)/tok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/pretok.o: $(T)/pretok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/unicode.o: $(T)/unicode.cpp $(T)/*.h $(T)/unicode_tables.inc | $(B)
	g++ $(CXXFLAGS) -c $< -o $@

$(B)/muse: $(B)/muse.o $(B)/muse_engine.o $(B)/muse_egpu.o $(TOKO)
	$(NVCC) $(NVFLAGS) $^ -o $@

mbench: $(B)/mbench
$(B)/mbench.o: tools/muse/mbench.cpp $(HDR) | $(B)
	g++ $(CXXFLAGS) -I/usr/local/cuda/include -c $< -o $@
$(B)/mbench: $(B)/mbench.o $(B)/muse_engine.o
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
