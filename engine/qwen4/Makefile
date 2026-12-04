# Qwen4-35B-A3B module. From the repo root:  make -f engine/qwen4/Makefile -j6   (under gpu-run build)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177
CXXFLAGS = -O2 -std=c++17
B = build/q4
D = engine/qwen4
T = engine/tok
HDR = $(D)/*.h $(D)/*.cuh engine/core/mv.cuh $(D)/base/model.h $(D)/base/gguf.h engine/spec_sample.h
TOKO = $(B)/tok.o $(B)/pretok.o $(B)/unicode.o

all: $(B)/q4

$(B)/q4.o: $(D)/q4.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/q4_model.o: $(D)/q4_model.cu $(D)/q4_model.h $(D)/q4_cfg.h $(D)/base/model.h $(D)/base/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/q4_front.o: $(D)/q4_front.cpp $(D)/q4_front.h engine/spec_sample.h $(T)/tok.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/tok.o: $(T)/tok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/pretok.o: $(T)/pretok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/unicode.o: $(T)/unicode.cpp $(T)/*.h $(T)/unicode_tables.inc | $(B)
	g++ $(CXXFLAGS) -c $< -o $@

$(B)/q4: $(B)/q4.o $(B)/q4_model.o $(B)/q4_front.o $(TOKO)
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
