# build on the Jetson: make -j6   (under: flock -s /data/locks/gpu.lock make -j6)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo
B = build

all: $(B)/orinfer $(B)/mvbench

$(B)/%.o: engine/%.cu engine/*.cuh engine/*.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

LLAMA = /data/llama.cpp
LLINC = -I$(LLAMA)/include -I$(LLAMA)/ggml/include
LLLIB = -L$(LLAMA)/build/bin -lmtmd -lllama -lggml -lggml-base -Xlinker -rpath -Xlinker $(LLAMA)/build/bin

$(B)/frontend.o: engine/frontend.cpp engine/frontend.h | $(B)
	g++ -O2 -std=c++17 $(LLINC) -c $< -o $@

# vision input: libmtmd (llama.cpp tools/mtmd, unmodified) runs the mmproj vision tower
$(B)/vision.o: engine/vision.cpp engine/vision.h engine/mm.h engine/frontend.h | $(B)
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/tools/mtmd -c $< -o $@

$(B)/orinfer: $(B)/orinfer.o $(B)/model.o $(B)/frontend.o $(B)/vision.o
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LLLIB)

$(B)/mvbench: bench/mvbench.cu engine/mv.cuh | $(B)
	$(NVCC) $(NVFLAGS) -Iengine $< -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
