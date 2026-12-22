# ctest install_consumer (P4.2): installs this build tree into a private prefix inside it, builds
# tests/install_consumer against that prefix with find_package(TensorTrace), runs it, and runs the
# installed binaries (tensortrace_demo must load the installed libtensortrace_hook.so through its
# $ORIGIN/../lib RUNPATH).
#
#   cmake -DTT_BUILD_DIR=<build tree> -DTT_SOURCE_DIR=<source tree> -DTT_VERSION=<x.y.z>
#         [-DTT_SANITIZE=<-fsanitize= value of the build>] [-DTT_WITH_LLAMA=ON]
#         -P test_install_consumer.cmake
foreach(var TT_BUILD_DIR TT_SOURCE_DIR TT_VERSION)
  if(NOT ${var})
    message(FATAL_ERROR "${var} is required")
  endif()
endforeach()

set(root "${TT_BUILD_DIR}/install-test")
set(prefix "${root}/prefix")
set(consumer "${root}/consumer")
file(REMOVE_RECURSE "${root}")

function(run what)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${what} failed (${rc}):\n${out}${err}")
  endif()
  set(run_output "${out}${err}" PARENT_SCOPE)
endfunction()

run("cmake --install" "${CMAKE_COMMAND}" --install "${TT_BUILD_DIR}" --prefix "${prefix}")
foreach(f include/tensortrace/c_api.h include/tensortrace/reader.hpp lib/libtensortrace_hook.so
          lib/libtensortrace_core.a lib/libtensortrace_ggml.a bin/tensortrace bin/tensortrace_demo
          lib/cmake/TensorTrace/TensorTraceConfig.cmake lib/cmake/TensorTrace/TensorTraceConfigVersion.cmake
          lib/cmake/TensorTrace/TensorTraceTargets.cmake)
  if(NOT EXISTS "${prefix}/${f}")
    message(FATAL_ERROR "not installed: ${f}")
  endif()
endforeach()
foreach(f include/tensortrace/tui.hpp include/tensortrace/demo_sim.hpp)
  if(EXISTS "${prefix}/${f}")
    message(FATAL_ERROR "installed, but its library is not: ${f}")
  endif()
endforeach()

# The installed libraries carry the build's sanitizer instrumentation, so the consumer links the
# same runtime.
set(consumer_flags -DCMAKE_BUILD_TYPE=Release)
if(TT_SANITIZE)
  list(APPEND consumer_flags
       "-DCMAKE_CXX_FLAGS=-fsanitize=${TT_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all"
       "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=${TT_SANITIZE}")
endif()
run("configure the consumer" "${CMAKE_COMMAND}" -S "${TT_SOURCE_DIR}/tests/install_consumer" -B "${consumer}"
    "-DCMAKE_PREFIX_PATH=${prefix}" ${consumer_flags})
file(STRINGS "${consumer}/CMakeCache.txt" found REGEX "^TensorTrace_DIR:PATH=")
if(NOT found STREQUAL "TensorTrace_DIR:PATH=${prefix}/lib/cmake/TensorTrace")
  message(FATAL_ERROR "find_package(TensorTrace) did not use the installed package: '${found}'")
endif()
run("build the consumer" "${CMAKE_COMMAND}" --build "${consumer}")
run("run the consumer" "${consumer}/consumer")
message("${run_output}")
if(NOT run_output MATCHES "install consumer: TensorTrace ${TT_VERSION}, ABI [0-9]+, [0-9]+ packet\\(s\\) read back through /tt_install_consumer_[0-9]+: OK")
  message(FATAL_ERROR "unexpected consumer output: ${run_output}")
endif()
if(TT_WITH_LLAMA)
  set(bridge "llama.cpp")
else()
  set(bridge "stub")
endif()
if(NOT run_output MATCHES "install consumer: ggml bridge: ${bridge}\n")
  message(FATAL_ERROR "expected the ${bridge} ggml bridge: ${run_output}")
endif()

run("installed tensortrace --version" "${prefix}/bin/tensortrace" --version)
if(NOT run_output STREQUAL "tensortrace ${TT_VERSION}\n")
  message(FATAL_ERROR "unexpected version output: ${run_output}")
endif()
message("${run_output}")
run("installed tensortrace demo --headless" "${prefix}/bin/tensortrace" demo --headless --requests 1
    --decode-tokens 2 --tokens-per-s 0 --speed 0 --capacity 64)
if(NOT run_output MATCHES "stopped after 3 steps, [0-9]+ packets published \\(0 errors\\)")
  message(FATAL_ERROR "unexpected demo output: ${run_output}")
endif()
message("${run_output}")
run("installed tensortrace list --json" "${prefix}/bin/tensortrace" list --json)
if(run_output MATCHES "/tt_install_consumer_")
  message(FATAL_ERROR "the consumer's ring was left behind: ${run_output}")
endif()
file(REMOVE_RECURSE "${root}")
message("install_consumer: OK")
