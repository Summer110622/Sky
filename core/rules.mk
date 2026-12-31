# Host library, CLI and their checks. Plugins only need sdk/apinfer_plugin.h.
CORE_HDR := core/apinfer.hpp sdk/apinfer_plugin.h
.PHONY: core core-check
core: $(OUT)/apinfer $(OUT)/libapinfer.a
$(OUT)/apinfer.o: core/apinfer.cpp $(CORE_HDR) | $(OUT)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(OUT)/libapinfer.a: $(OUT)/apinfer.o
	$(AR) rcs $@ $<
$(OUT)/apinfer: core/main.cpp $(OUT)/libapinfer.a $(CORE_HDR)
	$(CXX) $(CXXFLAGS) $< $(OUT)/libapinfer.a -ldl -o $@
$(OUT)/core-test-bin: core/test_core.cpp $(OUT)/libapinfer.a $(CORE_HDR)
	$(CXX) $(CXXFLAGS) $< $(OUT)/libapinfer.a -ldl -o $@
$(OUT)/test-%.so: core/test_plugin.cpp sdk/apinfer_plugin.h | $(OUT)
	$(CXX) $(CXXFLAGS) -DID='"$*"' -fPIC -shared $< -o $@
core-check: core $(OUT)/core-test-bin $(OUT)/test-alpha.so $(OUT)/test-beta.so
	$(OUT)/core-test-bin $(OUT)
check: core-check
