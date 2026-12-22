cmake_minimum_required(VERSION 3.18)
project(limba_godot VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Allow overriding godot-cpp path; defaults to ./godot-cpp
set(GODOT_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/godot-cpp" CACHE PATH "Path to godot-cpp checkout")
if(NOT EXISTS "${GODOT_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "godot-cpp not found at ${GODOT_CPP_DIR}.\n"
        "Clone it first:\n"
        "  git clone --branch 4.5 --depth 1 https://github.com/godotengine/godot-cpp.git ${GODOT_CPP_DIR}"
    )
endif()

if(EMSCRIPTEN)
    # Match Godot 4.8 single-threaded Web export template (web_dlink_nothreads_release) + 128-bit WASM SIMD
    set(LIMBA_ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
    set(LIMBA_ENABLE_NATIVE_SIMD OFF CACHE BOOL "" FORCE)
    set(GODOTCPP_THREADS OFF CACHE BOOL "" FORCE)
    set(GODOTCPP_TARGET "template_release" CACHE STRING "" FORCE)
endif()

# Include godot-cpp first so MSVC runtime library settings match across targets
add_subdirectory("${GODOT_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/godot-cpp")

# Include core Limba library (without tests/benchmarks)
set(LIMBA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIMBA_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}/limba_core")
if(EMSCRIPTEN)
    target_compile_options(limba PRIVATE -msimd128 -sSIDE_MODULE=1 -sSUPPORT_LONGJMP=wasm)
endif()

add_library(limba_godot SHARED
    src/register_types.cpp
    src/limba_optimizer_node.cpp
    src/limba_cloth_mesh.cpp
    src/limba_tube_man_mesh.cpp
    src/limba_tear_banner_mesh.cpp
    src/limba_jelly_pit_mesh.cpp
    src/limba_thermal_bar_mesh.cpp
    src/limba_saddle_canopy_mesh.cpp
    src/limba_torsion_towel_mesh.cpp
    src/limba_silk_ring_mesh.cpp
)

target_include_directories(limba_godot PRIVATE src)
target_link_libraries(limba_godot PRIVATE limba::limba godot::cpp)
if(EMSCRIPTEN)
    target_compile_options(limba_godot PRIVATE -msimd128)
endif()

# Match Godot's expected library naming under demo/bin/
# Linux: liblimba_godot.so, macOS: liblimba_godot.dylib, Windows: limba_godot.dll, Web: liblimba_godot.wasm
set(DEMO_BIN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/demo/bin")
set_target_properties(limba_godot PROPERTIES
    OUTPUT_NAME "limba_godot"
    LIBRARY_OUTPUT_DIRECTORY "${DEMO_BIN_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${DEMO_BIN_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${DEMO_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${DEMO_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${DEMO_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${DEMO_BIN_DIR}"
)
if(EMSCRIPTEN)
    set_target_properties(limba_godot PROPERTIES PREFIX "lib" SUFFIX ".wasm")
elseif(WIN32)
    set_target_properties(limba_godot PROPERTIES PREFIX "")
else()
    set_target_properties(limba_godot PROPERTIES PREFIX "lib")
endif()
