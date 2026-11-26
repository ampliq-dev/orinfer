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

# vision input: native tower (vision_enc.cu) or libmtmd (llama.cpp tools/mtmd, unmodified); stb_image from llama.cpp/vendor
$(B)/vision.o: engine/vision.cpp engine/vision.h engine/vision_enc.h engine/mm.h engine/frontend.h | $(B)
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/tools/mtmd -I$(LLAMA)/vendor/stb -c $< -o $@

$(B)/orinfer: $(B)/orinfer.o $(B)/model.o $(B)/frontend.o $(B)/vision.o $(B)/vision_enc.o
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LLLIB)

# llama.cpp + libmtmd vision reference (tools/vision/verify.sh): make vref
vref: tools/vref/vref
tools/vref/vref: tools/vref/vref.cpp
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/tools/mtmd $< -o $@ -L$(LLAMA)/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin

# llama.cpp template/tokenizer reference for serve/tests/check_template.py: make lltmpl
lltmpl: $(B)/lltmpl
$(B)/lltmpl: serve/tools/lltmpl.cpp | $(B)
	g++ -O2 -std=c++17 $(LLINC) -I$(LLAMA)/common -I$(LLAMA)/vendor $< -o $@ -L$(LLAMA)/build/bin -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin

$(B)/mvbench: bench/mvbench.cu engine/mv.cuh | $(B)
	$(NVCC) $(NVFLAGS) -Iengine $< -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
