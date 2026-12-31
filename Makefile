.DEFAULT_GOAL := core
OUT := build
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -I.
MODEL := examples/source-mlp

$(OUT):
	mkdir -p $@

include core/rules.mk
include plugins/cpu-ref/rules.mk
include plugins/cuda/rules.mk

.PHONY: check legacy-check test-cpu test-cuda
legacy-check:
	$(MAKE) -C tests/legacy check

check: legacy-check cpu-check test-cpu cuda-host-check
test-cpu: core cpu-ref
	sh core/e2e.sh $(OUT)/apinfer $(OUT)/packages/cpu-ref $(MODEL) $(MODEL)/expected.txt cpu-ref
test-cuda: core cuda-check
	sh core/e2e.sh $(OUT)/apinfer $(OUT)/packages/cuda $(MODEL) $(MODEL)/expected.txt cuda

.PHONY: test-both
test-both: core cpu-ref cuda
	sha256sum $(OUT)/apinfer > $(OUT)/host.sha256
	$(MAKE) test-cpu
	sha256sum -c $(OUT)/host.sha256
	$(MAKE) test-cuda
	sha256sum -c $(OUT)/host.sha256
