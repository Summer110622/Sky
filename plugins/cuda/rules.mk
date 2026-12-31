NVCC ?= nvcc
CUDA_FLAGS ?= -O3 -std=c++17 --fmad=false
CUDA_PACKAGE := $(OUT)/packages/cuda
.PHONY: cuda cuda-host-check
cuda: $(CUDA_PACKAGE)/cuda.so $(CUDA_PACKAGE)/plugin.manifest
$(CUDA_PACKAGE)/cuda.so: plugins/cuda/backend.cu plugins/cuda/dense.cuh sdk/apinfer_plugin.h
	mkdir -p $(@D)
	$(NVCC) $(CUDA_FLAGS) -I. -Xcompiler=-fPIC --shared $< -o $@
$(CUDA_PACKAGE)/plugin.manifest: plugins/cuda/plugin.manifest
	mkdir -p $(@D)
	cp $< $@
cuda-host-check: | $(OUT)
	$(CXX) $(CXXFLAGS) plugins/cuda/test_dense.cpp -o $(OUT)/cuda-host-check
	$(OUT)/cuda-host-check
.PHONY: cuda-check
CUDA_MODEL_DIR ?= examples/source-mlp
cuda-check: cuda-probe
	$(OUT)/cuda-check $(CUDA_PACKAGE)/cuda.so $(CUDA_MODEL_DIR)/model.txt $(CUDA_MODEL_DIR)/expected.txt
.PHONY: cuda-probe
cuda-probe: cuda
	$(CXX) $(CXXFLAGS) plugins/cuda/check.cpp -ldl -o $(OUT)/cuda-check
	$(OUT)/cuda-check $(CUDA_PACKAGE)/cuda.so
