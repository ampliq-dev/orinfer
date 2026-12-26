# Mistral 5 Nano module. From the repo root:  make -f engine/mistral5/Makefile -j6
# Targets: nc (engine binary build/nc/nc), convert (host packer build/nc/m5_convert), ref (CPU reference build/nc/m5_ref)
NVCC = /usr/local/cuda/bin/nvcc
NVFLAGS = -O3 -std=c++17 -lineinfo -Xcudafe --diag_suppress=177 \
          -gencode arch=compute_87,code=sm_87 -gencode arch=compute_86,code=sm_86
CXXFLAGS = -O2 -std=c++17 -I/usr/local/cuda/include
B = build/nc
D = engine/mistral5
HDR = $(D)/*.h $(D)/*.cuh

all: $(B)/nc

$(B)/m5.o: $(D)/m5.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/m5_model.o: $(D)/m5_model.cu $(HDR) | $(B)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(B)/m5_convert: $(D)/m5_convert.cpp $(HDR) | $(B)
	g++ $(CXXFLAGS) -I$(D) -fopenmp $< -o $@
$(B)/nc: $(B)/m5.o $(B)/m5_model.o
	$(NVCC) $(NVFLAGS) $^ -o $@

convert: $(B)/m5_convert
ref: $(B)/m5_ref
$(B)/m5_ref: $(D)/m5_ref.cpp $(HDR) | $(B)
	g++ $(CXXFLAGS) -I$(D) -fopenmp $< -o $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
