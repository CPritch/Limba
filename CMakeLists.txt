cmake_minimum_required(VERSION 3.18)
project(limba VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" LIMBA_IS_TOP_LEVEL)

option(LIMBA_ENABLE_OPENMP "Enable OpenMP multi-threading in CPU backend" ON)
option(LIMBA_ENABLE_NATIVE_SIMD "Enable -march=native SIMD auto-vectorization (opt-in for local builds)" OFF)
option(LIMBA_BUILD_TESTS "Build C/C++ unit & convergence tests" ${LIMBA_IS_TOP_LEVEL})
option(LIMBA_BUILD_BENCHMARKS "Build Tier 1 standalone C++ benchmarks" ${LIMBA_IS_TOP_LEVEL})
option(LIMBA_BUILD_CUDA "Build standalone CUDA backend library" OFF)
option(LIMBA_INSTALL "Generate CMake install rules" ${LIMBA_IS_TOP_LEVEL})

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

set(LIMBA_HAS_OPENMP OFF)
if(LIMBA_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(limba PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(limba PRIVATE LIMBA_USE_OPENMP=1)
        set(LIMBA_HAS_OPENMP ON)
    endif()
endif()

if(LIMBA_BUILD_CUDA)
    enable_language(CUDA)
    add_library(limba_cuda STATIC backends/cuda/limba_cuda.cu)
    add_library(limba::limba_cuda ALIAS limba_cuda)
    target_link_libraries(limba_cuda PUBLIC limba)
    target_include_directories(limba_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda>
        $<INSTALL_INTERFACE:include>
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

    # Strict C99 header compilation & C-ABI linkage test
    add_executable(test_limba_c99 tests/test_c99_header.c)
    target_link_libraries(test_limba_c99 PRIVATE limba)
    set_target_properties(test_limba_c99 PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        LINKER_LANGUAGE CXX
    )
    if(MSVC)
        target_compile_options(test_limba_c99 PRIVATE /W4 /WX)
    else()
        target_compile_options(test_limba_c99 PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME test_limba_c99 COMMAND test_limba_c99)
endif()

if(LIMBA_BUILD_BENCHMARKS)
    add_executable(bench_cpu_standalone benchmarks/bench_cpu_standalone.cpp)
    target_link_libraries(bench_cpu_standalone PRIVATE limba)
endif()

if(LIMBA_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    set(LIMBA_INSTALL_TARGETS limba)
    if(LIMBA_BUILD_CUDA)
        list(APPEND LIMBA_INSTALL_TARGETS limba_cuda)
    endif()

    install(TARGETS ${LIMBA_INSTALL_TARGETS}
        EXPORT limbaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    install(DIRECTORY include/limba
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    if(LIMBA_BUILD_CUDA)
        install(FILES backends/cuda/limba_cuda.cuh
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/limba
        )
    endif()

    install(EXPORT limbaTargets
        FILE limbaTargets.cmake
        NAMESPACE limba::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/limba
    )

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/limbaConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/limbaConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/limba
    )

    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/limbaConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )

    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/limbaConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/limbaConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/limba
    )
endif()
