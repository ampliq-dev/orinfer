# build on the Jetson: make -j6   (under: flock -s /data/locks/gpu.lock make -j6)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -arch=sm_87 -std=c++17 -lineinfo
B = build

all: $(B)/orinfer $(B)/mvbench

$(B)/%.o: engine/%.cu engine/*.cuh engine/*.h | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(B)/orinfer: $(B)/orinfer.o $(B)/model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

$(B)/mvbench: bench/mvbench.cu engine/mv.cuh | $(B)
	$(NVCC) $(NVFLAGS) -Iengine $< -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
