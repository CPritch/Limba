cmake_minimum_required(VERSION 3.18)
project(limba VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(LIMBA_ENABLE_OPENMP "Enable OpenMP multi-threading in CPU backend" ON)
option(LIMBA_ENABLE_NATIVE_SIMD "Enable -march=native SIMD auto-vectorization" ON)
option(LIMBA_BUILD_TESTS "Build C++ unit & convergence tests" ON)
option(LIMBA_BUILD_BENCHMARKS "Build Tier 1 standalone C++ benchmarks" ON)
option(LIMBA_BUILD_CUDA "Build standalone CUDA backend library" OFF)

add_library(limba STATIC src/limba_cpu.cpp)
add_library(limba::limba ALIAS limba)

target_include_directories(limba PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(limba PRIVATE /O2 /W4)
else()
    target_compile_options(limba PRIVATE -O3 -Wall -Wextra -Wpedantic)
    if(LIMBA_ENABLE_NATIVE_SIMD)
        target_compile_options(limba PRIVATE -march=native)
    endif()
endif()

if(LIMBA_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(limba PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(limba PRIVATE LIMBA_USE_OPENMP=1)
    endif()
endif()

if(LIMBA_BUILD_CUDA)
    enable_language(CUDA)
    add_library(limba_cuda STATIC backends/cuda/limba_cuda.cu)
    target_include_directories(limba_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda>
    )
    set_target_properties(limba_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(LIMBA_BUILD_TESTS)
        add_executable(test_limba_cuda tests/test_limba_cuda.cu)
        target_link_libraries(test_limba_cuda PRIVATE limba limba_cuda)
        set_target_properties(test_limba_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
        add_test(NAME test_limba_cuda COMMAND test_limba_cuda)
    endif()
endif()

if(LIMBA_BUILD_TESTS)
    enable_testing()
    add_executable(test_limba_cpu tests/test_limba_cpu.cpp)
    target_link_libraries(test_limba_cpu PRIVATE limba)
    add_test(NAME test_limba_cpu COMMAND test_limba_cpu)
endif()

if(LIMBA_BUILD_BENCHMARKS)
    add_executable(bench_cpu_standalone benchmarks/bench_cpu_standalone.cpp)
    target_link_libraries(bench_cpu_standalone PRIVATE limba)
endif()
