PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=ai_enrich
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# Include the Makefile from extension-ci-tools
include extension-ci-tools/makefiles/duckdb_extension.Makefile

# Helper unit tests need only a compiler. They also run as part of `make test`.
.PHONY: test_utils
test_utils:
	mkdir -p build
	$(CXX) -std=c++17 -Wall -Wextra -I$(PROJ_DIR)src/include $(PROJ_DIR)test/test_utils.cpp -o build/test_utils
	./build/test_utils

# Not hooked in on Windows, where these Unix-style commands may not work.
ifneq ($(OS),Windows_NT)
test_release test_debug: test_utils
endif
