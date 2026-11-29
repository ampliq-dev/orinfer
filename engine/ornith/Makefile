# Ornith-1.5 decode module (standalone until the shared core lands).
# From the repo root:  make -f engine/ornith/Makefile -j3     (under build)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177
CXXFLAGS = -O2 -std=c++17
B = build/orn
D = engine/ornith
T = engine/tok
HDR = $(D)/*.h $(D)/*.cuh engine/core/mv.cuh $(D)/base/model.h $(D)/base/gguf.h engine/core/serve_json.h engine/spec_sample.h engine/gpu_sample.cuh
TOKO = $(B)/tok.o $(B)/pretok.o $(B)/unicode.o

all: $(B)/orn $(B)/orntest $(B)/orn_tok $(B)/ornpf $(B)/spectest $(B)/gstest

$(B)/orn.o: $(D)/orn.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/orn_model.o: $(D)/orn_model.cu $(D)/orn_model.h $(D)/orn_cfg.h $(D)/base/model.h $(D)/base/gguf.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/orn_front.o: $(D)/orn_front.cpp $(D)/orn_front.h engine/spec_sample.h $(T)/tok.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/tok.o: $(T)/tok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/pretok.o: $(T)/pretok.cpp $(T)/*.h | $(B)
	g++ $(CXXFLAGS) -c $< -o $@
$(B)/unicode.o: $(T)/unicode.cpp $(T)/*.h $(T)/unicode_tables.inc | $(B)
	g++ $(CXXFLAGS) -c $< -o $@

$(B)/orn: $(B)/orn.o $(B)/orn_model.o $(B)/orn_front.o $(TOKO)
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/orntest.o: $(D)/orntest.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/orntest: $(B)/orntest.o $(B)/orn_model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/ornpf.o: $(D)/ornpf.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/ornpf: $(B)/ornpf.o $(B)/orn_model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/orn_tok: $(D)/orn_tok.cpp $(B)/orn_front.o $(TOKO)
	g++ $(CXXFLAGS) $^ -o $@

$(B):
	mkdir -p $(B)

$(B)/spectest: engine/spectest.cpp engine/spec_sample.h | $(B)
	g++ $(CXXFLAGS) $< -o $@

$(B)/gstest: engine/gstest.cu engine/gpu_sample.cuh engine/spec_sample.h | $(B)
	$(NVCC) $(NVFLAGS) $< -o $@

clean:
	rm -rf $(B)
