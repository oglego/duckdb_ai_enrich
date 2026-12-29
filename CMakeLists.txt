cmake_minimum_required(VERSION 3.14)

# Set extension name here
set(TARGET_NAME ai_enrich)

set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

set(CMAKE_CXX_STANDARD "17" CACHE STRING "C++ standard to enforce")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(src/include)

# agent.cpp: local, llama.cpp-backed LLM agent runtime used by ai_enrich.
include(FetchContent)

# Skip agent.cpp's optional extras.
set(AGENT_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(AGENT_CPP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(AGENT_CPP_BUILD_MCP ON CACHE BOOL "" FORCE)
set(AGENT_CPP_BUILD_OAUTH OFF CACHE BOOL "" FORCE)
set(AGENT_CPP_BUNDLED_LLAMA ON CACHE BOOL "" FORCE)

FetchContent_Declare(
  agent_cpp
  GIT_REPOSITORY https://github.com/mozilla-ai/agent.cpp.git
  GIT_TAG        9d6a457ad618678c2611e170b40f01f36e1b8c91
  GIT_SUBMODULES_RECURSE TRUE
)
FetchContent_MakeAvailable(agent_cpp)

set(EXTENSION_SOURCES src/ai_enrich_extension.cpp src/ai_enrich_mcp.cpp)

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

target_link_libraries(${EXTENSION_NAME} agent-cpp::agent agent-cpp::mcp_client)
target_link_libraries(${LOADABLE_EXTENSION_NAME} agent-cpp::agent agent-cpp::mcp_client)
target_include_directories(${EXTENSION_NAME} PRIVATE duckdb/third_party/yyjson/include)
target_include_directories(${LOADABLE_EXTENSION_NAME} PRIVATE duckdb/third_party/yyjson/include)

install(
  TARGETS ${EXTENSION_NAME}
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
