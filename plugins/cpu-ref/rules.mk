OUT ?= .plugin-build
CPU_PACKAGE := $(OUT)/packages/cpu-ref
CPU_FLAGS := -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I.
.PHONY: cpu-ref cpu-check
cpu-ref: $(CPU_PACKAGE)/cpu-ref.so $(CPU_PACKAGE)/plugin.manifest
$(CPU_PACKAGE)/cpu-ref.so: plugins/cpu-ref/backend.cpp sdk/apinfer_plugin.h
	mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(CPU_FLAGS) -fPIC -shared $< -o $@
$(CPU_PACKAGE)/plugin.manifest: plugins/cpu-ref/plugin.manifest
	mkdir -p $(@D)
	cp $< $@
$(OUT)/cpu-check: plugins/cpu-ref/check.cpp $(CPU_PACKAGE)/cpu-ref.so sdk/apinfer_plugin.h
	$(CXX) $(CXXFLAGS) $(CPU_FLAGS) $< -L$(CPU_PACKAGE) -l:cpu-ref.so -Wl,-rpath,'$$ORIGIN/packages/cpu-ref' -o $@
cpu-check: cpu-ref $(OUT)/cpu-check
	$(OUT)/cpu-check examples/source-mlp
