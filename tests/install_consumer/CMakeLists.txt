# A project outside the TensorTrace tree, built against an installed TensorTrace through its CMake
# package (cmake/test_install_consumer.cmake builds and runs it; P4.2).
cmake_minimum_required(VERSION 3.20)
project(tensortrace_install_consumer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(TensorTrace 2.0 REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE TensorTrace::tensortrace_hook TensorTrace::tensortrace_core
                                       TensorTrace::tensortrace_ggml)
target_compile_options(consumer PRIVATE -Wall -Wextra -Wpedantic -Werror)
