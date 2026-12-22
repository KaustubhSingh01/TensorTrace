cmake_minimum_required(VERSION 3.20)
project(TensorTrace VERSION 2.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(TENSORTRACE_WERROR "Treat warnings in TensorTrace's own targets as errors" ON)
option(TENSORTRACE_WITH_LLAMA "Build the optional llama.cpp/ggml bridge" OFF)
set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp checkout/install prefix (used when TENSORTRACE_WITH_LLAMA=ON)")
set(TENSORTRACE_SANITIZE "" CACHE STRING "Sanitizers to enable: empty, 'address,undefined' or 'thread'")
set_property(CACHE TENSORTRACE_SANITIZE PROPERTY STRINGS "" "address,undefined" "thread")

# ---------------------------------------------------------------------------
# Sanitizers: applied to every target (FTXUI included) so instrumentation is complete.
# ---------------------------------------------------------------------------
if(TENSORTRACE_SANITIZE)
  if(NOT TENSORTRACE_SANITIZE MATCHES "^(address,undefined|address|undefined|thread)$")
    message(FATAL_ERROR "TENSORTRACE_SANITIZE must be empty, 'address,undefined', 'address', 'undefined' or 'thread' (got '${TENSORTRACE_SANITIZE}')")
  endif()
  add_compile_options(-fsanitize=${TENSORTRACE_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
  add_link_options(-fsanitize=${TENSORTRACE_SANITIZE})
  message(STATUS "TensorTrace: sanitizers enabled: ${TENSORTRACE_SANITIZE}")
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-Wtsan TENSORTRACE_HAS_WTSAN)
include(GNUInstallDirs)

# Strict warnings for TensorTrace-owned targets only (third-party code is consumed as SYSTEM).
function(tensortrace_set_warnings target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  if(TENSORTRACE_WERROR)
    target_compile_options(${target} PRIVATE -Werror)
  endif()
  if(TENSORTRACE_SANITIZE STREQUAL "thread" AND TENSORTRACE_HAS_WTSAN)
    # GCC >= 12 warns that ThreadSanitizer does not model std::atomic_thread_fence (-Wtsan).
    # All racing accesses in the seqlock are atomic word operations, so TSan still checks
    # them; the fence ordering itself is covered by the stress tests in every preset.
    target_compile_options(${target} PRIVATE -Wno-tsan)
  endif()
endfunction()

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# FTXUI v5.0.0, pinned by exact commit SHA.
# Set TENSORTRACE_FTXUI_SOURCE_DIR (cache or environment) to a pre-fetched checkout of that
# commit to share one source tree between build presets; each preset keeps its own binary dir.
# ---------------------------------------------------------------------------
include(FetchContent)
set(TENSORTRACE_FTXUI_SHA "cdf28903a7781f97ba94d30b79c3a4b0c97ccce7") # tag v5.0.0
set(TENSORTRACE_FTXUI_SOURCE_DIR "$ENV{TENSORTRACE_FTXUI_SOURCE_DIR}" CACHE PATH
    "Optional pre-fetched FTXUI checkout at commit ${TENSORTRACE_FTXUI_SHA}")
if(TENSORTRACE_FTXUI_SOURCE_DIR)
  find_package(Git REQUIRED)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${TENSORTRACE_FTXUI_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE _tt_ftxui_head
    RESULT_VARIABLE _tt_ftxui_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(NOT _tt_ftxui_rc EQUAL 0 OR NOT _tt_ftxui_head STREQUAL TENSORTRACE_FTXUI_SHA)
    message(FATAL_ERROR
      "TENSORTRACE_FTXUI_SOURCE_DIR='${TENSORTRACE_FTXUI_SOURCE_DIR}' is not a checkout of the "
      "pinned FTXUI commit ${TENSORTRACE_FTXUI_SHA} (HEAD='${_tt_ftxui_head}').")
  endif()
  set(FETCHCONTENT_SOURCE_DIR_FTXUI "${TENSORTRACE_FTXUI_SOURCE_DIR}")
  message(STATUS "FTXUI: using pre-fetched pinned checkout ${TENSORTRACE_FTXUI_SOURCE_DIR}")
endif()

set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FTXUI_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(FTXUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FTXUI_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(FTXUI_CLANG_TIDY OFF CACHE BOOL "" FORCE)   # keeps FTXUI's include dirs SYSTEM INTERFACE
set(FTXUI_QUIET ON CACHE BOOL "" FORCE)

FetchContent_Declare(ftxui
  GIT_REPOSITORY https://github.com/ArthurSonzogni/FTXUI.git
  GIT_TAG        ${TENSORTRACE_FTXUI_SHA}
  GIT_SHALLOW    FALSE   # a shallow clone cannot check out a bare commit SHA
)
FetchContent_MakeAvailable(ftxui)

# Belt and braces: consume FTXUI headers as SYSTEM so -Wpedantic -Werror never fires on them.
foreach(_tt_ftxui_target screen dom component)
  get_target_property(_tt_inc ${_tt_ftxui_target} INTERFACE_INCLUDE_DIRECTORIES)
  if(_tt_inc)
    set_property(TARGET ${_tt_ftxui_target} APPEND PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_tt_inc}")
  endif()
endforeach()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_library(tensortrace_hook SHARED hook/hook.cpp)
target_include_directories(tensortrace_hook PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tensortrace_hook PRIVATE rt Threads::Threads)
set_target_properties(tensortrace_hook PROPERTIES
  OUTPUT_NAME "tensortrace_hook"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  CXX_VISIBILITY_PRESET hidden          # only TTRC_API (c_api.h) symbols are exported
  VISIBILITY_INLINES_HIDDEN ON)
tensortrace_set_warnings(tensortrace_hook)

# Consumer-side core shared by the TUI, the CLI and the tests.
add_library(tensortrace_core STATIC
  src/core/ring_reader.cpp
  src/core/exporters.cpp
  src/core/anomaly.cpp
  src/core/session_state.cpp
  src/core/ttrc.cpp
  src/core/diff.cpp
  src/core/perfetto.cpp)
target_include_directories(tensortrace_core PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(tensortrace_core PRIVATE TENSORTRACE_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(tensortrace_core PUBLIC rt Threads::Threads)
tensortrace_set_warnings(tensortrace_core)

# Terminal UI: pure panel renderers (src/tui/panels.cpp) and the live loop (src/tui/tui_app.cpp).
add_library(tensortrace_tui STATIC
  src/tui/panels.cpp
  src/tui/tui_app.cpp)
target_link_libraries(tensortrace_tui PUBLIC tensortrace_core ftxui::screen ftxui::dom ftxui::component)
tensortrace_set_warnings(tensortrace_tui)

add_executable(tensortrace src/cli/main.cpp src/cli/list.cpp src/cli/record.cpp src/cli/diff.cpp
                           src/cli/export.cpp src/cli/demo.cpp)
target_link_libraries(tensortrace PRIVATE tensortrace_tui)
set_target_properties(tensortrace PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(tensortrace)

# Seeded, GPU-free model simulator publishing through the C ABI (demo + TUI tests).
add_library(tensortrace_demo_sim STATIC src/demo/demo_sim.cpp)
target_include_directories(tensortrace_demo_sim PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_link_libraries(tensortrace_demo_sim PUBLIC tensortrace_hook)
tensortrace_set_warnings(tensortrace_demo_sim)

add_executable(tensortrace_demo scripts/demo_runner.cpp)
target_link_libraries(tensortrace_demo PRIVATE tensortrace_demo_sim)
set_target_properties(tensortrace_demo PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}") # libtensortrace_hook.so once installed
tensortrace_set_warnings(tensortrace_demo)

# llama.cpp / ggml producer bridge (include/tensortrace/ggml_bridge.h). Always built: against
# the llama.cpp in LLAMA_CPP_DIR with TENSORTRACE_WITH_LLAMA=ON, else as a stub whose tracers
# cannot be created (ttrc_ggml_available() == 0).
add_library(tensortrace_ggml STATIC src/ggml_bridge.cpp)
target_include_directories(tensortrace_ggml PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(tensortrace_ggml PUBLIC tensortrace_hook)
tensortrace_set_warnings(tensortrace_ggml)

if(TENSORTRACE_WITH_LLAMA)
  # Only the llama.cpp named by LLAMA_CPP_DIR, never a system copy: a checkout with a CMake build
  # in build/ (headers in include/ and ggml/include/, libraries in build/bin) or an install
  # prefix (include/, lib/ or lib64/).
  set(_tt_llama_libdirs "${LLAMA_CPP_DIR}/build/bin" "${LLAMA_CPP_DIR}/lib" "${LLAMA_CPP_DIR}/lib64")
  # find_* results are cached: search again whenever LLAMA_CPP_DIR names another tree.
  if(NOT "${LLAMA_CPP_DIR}" STREQUAL "${_TENSORTRACE_LLAMA_CPP_DIR_SEARCHED}")
    foreach(_tt_var TENSORTRACE_LLAMA_INCLUDE_DIR TENSORTRACE_GGML_INCLUDE_DIR TENSORTRACE_LLAMA_LIBRARY
                    TENSORTRACE_GGML_LIBRARY TENSORTRACE_GGML_BASE_LIBRARY)
      unset(${_tt_var} CACHE)
    endforeach()
    set(_TENSORTRACE_LLAMA_CPP_DIR_SEARCHED "${LLAMA_CPP_DIR}" CACHE INTERNAL "LLAMA_CPP_DIR of the cached search")
  endif()
  find_path(TENSORTRACE_LLAMA_INCLUDE_DIR llama.h PATHS "${LLAMA_CPP_DIR}/include" NO_DEFAULT_PATH)
  find_path(TENSORTRACE_GGML_INCLUDE_DIR ggml.h
    PATHS "${LLAMA_CPP_DIR}/ggml/include" "${LLAMA_CPP_DIR}/include" NO_DEFAULT_PATH)
  find_library(TENSORTRACE_LLAMA_LIBRARY llama PATHS ${_tt_llama_libdirs} NO_DEFAULT_PATH)
  find_library(TENSORTRACE_GGML_LIBRARY ggml PATHS ${_tt_llama_libdirs} NO_DEFAULT_PATH)
  find_library(TENSORTRACE_GGML_BASE_LIBRARY ggml-base PATHS ${_tt_llama_libdirs} NO_DEFAULT_PATH)
  if(NOT LLAMA_CPP_DIR OR NOT TENSORTRACE_LLAMA_INCLUDE_DIR OR NOT TENSORTRACE_GGML_INCLUDE_DIR OR
     NOT TENSORTRACE_LLAMA_LIBRARY OR NOT TENSORTRACE_GGML_LIBRARY OR NOT TENSORTRACE_GGML_BASE_LIBRARY)
    message(FATAL_ERROR
      "TENSORTRACE_WITH_LLAMA=ON but LLAMA_CPP_DIR='${LLAMA_CPP_DIR}' is not a built llama.cpp: "
      "need llama.h, ggml.h, libllama, libggml and libggml-base (found: "
      "'${TENSORTRACE_LLAMA_INCLUDE_DIR}' '${TENSORTRACE_GGML_INCLUDE_DIR}' "
      "'${TENSORTRACE_LLAMA_LIBRARY}' '${TENSORTRACE_GGML_LIBRARY}' '${TENSORTRACE_GGML_BASE_LIBRARY}').")
  endif()
  message(STATUS "llama.cpp: ${TENSORTRACE_LLAMA_LIBRARY}")
  target_compile_definitions(tensortrace_ggml PUBLIC TTRC_WITH_GGML=1)
  target_include_directories(tensortrace_ggml SYSTEM PUBLIC
    "${TENSORTRACE_GGML_INCLUDE_DIR}" "${TENSORTRACE_LLAMA_INCLUDE_DIR}")
  # Every ggml symbol the bridge uses is defined in libggml-base.
  target_link_libraries(tensortrace_ggml PUBLIC "${TENSORTRACE_GGML_BASE_LIBRARY}")

  add_executable(llama_cli_example examples/llama_cli_example.cpp)
  target_link_libraries(llama_cli_example PRIVATE
    tensortrace_ggml "${TENSORTRACE_LLAMA_LIBRARY}" "${TENSORTRACE_GGML_LIBRARY}")
  set_target_properties(llama_cli_example PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
    INSTALL_RPATH_USE_LINK_PATH TRUE)
  tensortrace_set_warnings(llama_cli_example)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
enable_testing()

# GCC's ThreadSanitizer runtime aborts with "FATAL: ThreadSanitizer: unexpected memory mapping"
# on kernels whose ASLR entropy (vm.mmap_rnd_bits) exceeds what it supports, e.g. WSL2 6.6.
# Running TSan tests with ASLR disabled (setarch -R) avoids that without root.
set(TENSORTRACE_TEST_LAUNCHER "")
if(TENSORTRACE_SANITIZE STREQUAL "thread")
  find_program(TENSORTRACE_SETARCH_EXECUTABLE setarch)
  if(TENSORTRACE_SETARCH_EXECUTABLE)
    set(TENSORTRACE_TEST_LAUNCHER "${TENSORTRACE_SETARCH_EXECUTABLE}" -R)
  else()
    message(WARNING "setarch not found: TSan tests may abort on kernels with high ASLR entropy")
  endif()
endif()

function(tensortrace_add_test name target)
  add_test(NAME ${name} COMMAND ${TENSORTRACE_TEST_LAUNCHER} $<TARGET_FILE:${target}> ${ARGN})
endfunction()

add_executable(test_ring tests/test_ring.cpp)
target_include_directories(test_ring PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test_ring PRIVATE tensortrace_core tensortrace_hook rt Threads::Threads)
set_target_properties(test_ring PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_ring)
tensortrace_add_test(test_ring test_ring)

add_executable(test_protocol_layout tests/test_protocol_layout.cpp)
target_include_directories(test_protocol_layout PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test_protocol_layout PRIVATE tensortrace_hook rt Threads::Threads)
set_target_properties(test_protocol_layout PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_protocol_layout)
tensortrace_add_test(test_protocol_layout test_protocol_layout)

add_executable(test_session_and_export tests/test_session_and_export.cpp)
target_link_libraries(test_session_and_export PRIVATE tensortrace_core)
set_target_properties(test_session_and_export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_session_and_export)
tensortrace_add_test(test_session_and_export test_session_and_export)

# Adaptive anomaly detector: robust-baseline math, spikes, drift, zero false positives.
add_executable(test_anomaly tests/test_anomaly.cpp)
target_link_libraries(test_anomaly PRIVATE tensortrace_core)
set_target_properties(test_anomaly PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_anomaly)
tensortrace_add_test(test_anomaly test_anomaly)

# .ttrc record / replay files: CRC-32 vectors, round trips, every rejection, truncation and fuzzing.
add_executable(test_ttrc tests/test_ttrc.cpp)
target_link_libraries(test_ttrc PRIVATE tensortrace_core)
set_target_properties(test_ttrc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_ttrc)
tensortrace_add_test(test_ttrc test_ttrc)

# Cross-run diff: exact SNR / cosine / L2 math, alignment, gates and both report formats.
add_executable(test_diff tests/test_diff.cpp)
target_link_libraries(test_diff PRIVATE tensortrace_core)
set_target_properties(test_diff PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_diff)
tensortrace_add_test(test_diff test_diff)

# Perfetto / Chrome Trace Event export: layout, nesting, anomalies, metadata (P3.4).
add_executable(test_perfetto tests/test_perfetto.cpp)
target_link_libraries(test_perfetto PRIVATE tensortrace_core)
set_target_properties(test_perfetto PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_perfetto)
tensortrace_add_test(test_perfetto test_perfetto)

# Offscreen rendering of all six panels + key handling + the live binary in a pseudo-terminal.
add_executable(test_tui_headless tests/test_tui_headless.cpp)
target_link_libraries(test_tui_headless PRIVATE tensortrace_tui tensortrace_demo_sim util)
set_target_properties(test_tui_headless PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_dependencies(test_tui_headless tensortrace tensortrace_demo)
tensortrace_set_warnings(test_tui_headless)
# scripts/run_demo.sh finds its binaries in build/<preset>: test it when this tree is one of those.
get_filename_component(_tt_build_parent "${CMAKE_BINARY_DIR}" DIRECTORY)
get_filename_component(_tt_build_name "${CMAKE_BINARY_DIR}" NAME)
set(_tt_demo_script_args "")
if(_tt_build_parent STREQUAL "${PROJECT_SOURCE_DIR}/build")
  set(_tt_demo_script_args "${PROJECT_SOURCE_DIR}/scripts/run_demo.sh" "${_tt_build_name}")
endif()
tensortrace_add_test(test_tui_headless test_tui_headless $<TARGET_FILE:tensortrace> ${_tt_demo_script_args})

# The demo producer runs one seeded request end to end and exits cleanly.
tensortrace_add_test(demo_runner_smoke tensortrace_demo --requests 1 --speed 0 --tokens-per-s 0 --quiet)

# Lossless ring dump through the production ShmReader, used by the Python cross-language
# contract test (tests/python/test_cross_lang_contract.py).
add_executable(tt_ring_dump tests/tools/tt_ring_dump.cpp)
target_link_libraries(tt_ring_dump PRIVATE tensortrace_core)
set_target_properties(tt_ring_dump PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(tt_ring_dump)

# llama.cpp bridge: the stub's contract, or (TENSORTRACE_WITH_LLAMA=ON) real ggml tensors read
# back through the ShmReader.
add_executable(test_ggml_bridge tests/test_ggml_bridge.cpp)
target_link_libraries(test_ggml_bridge PRIVATE tensortrace_ggml tensortrace_core)
set_target_properties(test_ggml_bridge PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
tensortrace_set_warnings(test_ggml_bridge)
tensortrace_add_test(test_ggml_bridge test_ggml_bridge)

# ---------------------------------------------------------------------------
# Install: cmake --install <build dir> --prefix <dir>
# The binaries, the producer library, the static consumer core and bridge, the headers and a
# CMake package: find_package(TensorTrace) gives TensorTrace::tensortrace_hook,
# TensorTrace::tensortrace_core and TensorTrace::tensortrace_ggml
# (cmake/TensorTraceConfig.cmake.in).
# ---------------------------------------------------------------------------
include(CMakePackageConfigHelpers)
set(TENSORTRACE_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/TensorTrace")
install(TARGETS tensortrace tensortrace_demo RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS tensortrace_hook tensortrace_core tensortrace_ggml EXPORT TensorTraceTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# tui.hpp (FTXUI) and demo_sim.hpp belong to libraries that are not installed.
install(DIRECTORY include/tensortrace DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
  PATTERN "tui.hpp" EXCLUDE PATTERN "demo_sim.hpp" EXCLUDE)
install(EXPORT TensorTraceTargets NAMESPACE TensorTrace:: DESTINATION ${TENSORTRACE_CMAKE_INSTALL_DIR})
configure_package_config_file(cmake/TensorTraceConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/TensorTraceConfig.cmake"
  INSTALL_DESTINATION ${TENSORTRACE_CMAKE_INSTALL_DIR})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/TensorTraceConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/TensorTraceConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/TensorTraceConfigVersion.cmake"
  DESTINATION ${TENSORTRACE_CMAKE_INSTALL_DIR})
if(TARGET llama_cli_example)
  install(TARGETS llama_cli_example RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# The installed tree as a user gets it: cmake --install into <build dir>/install-test, a separate
# project (tests/install_consumer) built against it with find_package(TensorTrace) and run, and
# the installed binaries run (cmake/test_install_consumer.cmake). The consumer is compiled with
# this build's sanitizers, which the installed libraries carry.
add_test(NAME install_consumer
  COMMAND ${TENSORTRACE_TEST_LAUNCHER} "${CMAKE_COMMAND}"
          "-DTT_BUILD_DIR=${CMAKE_BINARY_DIR}" "-DTT_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
          "-DTT_VERSION=${PROJECT_VERSION}" "-DTT_SANITIZE=${TENSORTRACE_SANITIZE}"
          "-DTT_WITH_LLAMA=${TENSORTRACE_WITH_LLAMA}"
          -P "${PROJECT_SOURCE_DIR}/cmake/test_install_consumer.cmake")
