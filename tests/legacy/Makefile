CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -I.
OUT := .plugin-build
.PHONY: check
check: $(OUT)/smoke $(OUT)/cpu_ref.so $(OUT)/alternate.so $(OUT)/bad.so
	$(OUT)/smoke $(OUT)

$(OUT):
	mkdir -p $@
$(OUT)/smoke: smoke.cpp kernel_host.hpp plugin.h | $(OUT)
	$(CXX) $(CXXFLAGS) $< -ldl -o $@
$(OUT)/alternate.so: CXXFLAGS += -DALTERNATE
$(OUT)/bad.so: CXXFLAGS += -DBAD_VERSION
$(OUT)/%.so: plugins/cpu_ref.cpp plugin.h | $(OUT)
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@
