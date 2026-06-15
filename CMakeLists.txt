cmake_minimum_required(VERSION 3.16)
project(TensorTrace CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O2")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories(include)

option(WITH_LLAMA_CPP "Link against llama.cpp" OFF)
option(WITH_CUDA      "Enable CUDA backend flags" OFF)

if(WITH_LLAMA_CPP)
    find_path(LLAMA_INC llama.h HINTS ${LLAMA_ROOT}/include)
    find_library(LLAMA_LIB llama HINTS ${LLAMA_ROOT}/lib)
    if(LLAMA_INC AND LLAMA_LIB)
        message(STATUS "llama.cpp found: ${LLAMA_LIB}")
        add_compile_definitions(LLAMA_CPP_AVAILABLE)
        include_directories(${LLAMA_INC})
    else()
        message(WARNING "llama.cpp not found — building without model bridge")
    endif()
endif()

if(WITH_CUDA)
    add_compile_definitions(GGML_USE_CUDA)
endif()

add_library(tensortrace_hook SHARED hook/hook.cpp)
target_include_directories(tensortrace_hook PRIVATE include)
target_link_libraries(tensortrace_hook PRIVATE rt)
set_target_properties(tensortrace_hook PROPERTIES
    OUTPUT_NAME "tensortrace_hook"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

if(WITH_LLAMA_CPP AND DEFINED LLAMA_LIB)
    add_library(ggml_bridge STATIC src/ggml_bridge.cpp)
    target_include_directories(ggml_bridge PRIVATE include ${LLAMA_INC})
    target_link_libraries(ggml_bridge PRIVATE ${LLAMA_LIB} tensortrace_hook)
endif()

find_package(ftxui QUIET)
if(NOT ftxui_FOUND)
    include(FetchContent)
    FetchContent_Declare(ftxui
        GIT_REPOSITORY https://github.com/ArthurSonzogni/FTXUI
        GIT_TAG        v5.0.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(ftxui)
endif()

add_executable(tensortrace src/tui_app.cpp)
target_include_directories(tensortrace PRIVATE include)
target_link_libraries(tensortrace PRIVATE
    ftxui::screen ftxui::dom ftxui::component rt pthread)
set_target_properties(tensortrace PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

add_executable(test_ring tests/test_ring.cpp)
target_include_directories(test_ring PRIVATE include)
target_link_libraries(test_ring PRIVATE tensortrace_hook rt)
set_target_properties(test_ring PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
