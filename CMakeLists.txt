cmake_minimum_required(VERSION 3.22)

project(lithium LANGUAGES CXX)

option(LITHIUM_CUDA       "Build the CUDA backend"                              OFF)
option(LITHIUM_NATIVE     "Tune for the building machine (-march=native)"       OFF)
option(LITHIUM_ASAN       "Address + UB sanitizers, for the test build"         OFF)


option(LITHIUM_FAST_MATH  "Relax IEEE float semantics (-ffast-math)"            OFF)


option(LITHIUM_FP32       "Run the CUDA backend in FP32 instead of FP16"        OFF)
option(LITHIUM_INT8       "INT8 activations and weights with fixed junk scales (speed test)" OFF)
option(LITHIUM_GRAPHS     "Replay forward() as a CUDA graph on the CUDA backend" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# nvcc 12.x accepts no higher than C++20, so the .cu files build at 20 while the
# host sources stay at 23. This has to be set before add_library(), because a
# target captures the standard properties at creation; setting it later leaves
# CMake asking nvcc for "CUDA23" and the generate step fails. Harmless when
# LITHIUM_CUDA is off, since no CUDA source is in the build.
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(lithium_core STATIC
    src/parse_cfg.cpp
    src/parse_weights.cpp
    src/network.cpp
    src/yolo.cpp
    src/letterbox.cpp
    src/preprocess.cpp
    src/cpu_backend.cpp
    src/engine.cpp
)

target_include_directories(lithium_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(lithium_core PRIVATE -Wall -Wextra)

if(LITHIUM_NATIVE)
    target_compile_options(lithium_core PUBLIC -march=native)
endif()

if(LITHIUM_FAST_MATH)
    target_compile_options(lithium_core PUBLIC -ffast-math)
endif()

if(LITHIUM_ASAN)
    target_compile_options(lithium_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(lithium_core PUBLIC -fsanitize=address,undefined)
endif()

if(LITHIUM_CUDA)

    find_package(CUDAToolkit REQUIRED)

    target_sources(lithium_core PRIVATE src/allocator.cpp)
    if(LITHIUM_INT8)
        target_compile_definitions(lithium_core PUBLIC LITHIUM_INT8)
    elseif(NOT LITHIUM_FP32)
        target_compile_definitions(lithium_core PUBLIC LITHIUM_HALF)
    endif()
    target_compile_definitions(lithium_core PUBLIC LITHIUM_CUDA)
    if(LITHIUM_GRAPHS)
        target_compile_definitions(lithium_core PUBLIC LITHIUM_GRAPHS)
    endif()
    target_link_libraries(lithium_core PUBLIC CUDA::cudart CUDA::cublas)


    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_backend.cu)
        # nvcc has its own host compiler, which CMAKE_CXX_COMPILER does not set.
        # Left alone it picks the system g++ (11 on JetPack 6), whose libstdc++
        # lacks the C++20 polymorphic_allocator<> that layer.hpp uses. Point it
        # at the same compiler the C++ sources use.
        if(NOT CMAKE_CUDA_HOST_COMPILER)
            set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
        endif()

        enable_language(CUDA)
        target_sources(lithium_core PRIVATE src/gpu_backend.cu)

        # 87 is Orin. Drop it to let CMake probe the building machine instead.
        set_target_properties(lithium_core PROPERTIES CUDA_ARCHITECTURES 87)
    else()
        message(STATUS "LITHIUM_CUDA: src/gpu_backend.cu not present yet "
                       "- building the CUDA allocator only")
    endif()
endif()

add_executable(lithium app/main.cpp app/draw.cpp)
target_link_libraries(lithium PRIVATE lithium_core)

add_executable(test_reference test/test_reference.cpp)
target_link_libraries(test_reference PRIVATE lithium_core)

add_executable(bench test/bench.cpp)
target_link_libraries(bench PRIVATE lithium_core)

# forward() in a loop at an optional fps cap, reporting fps/ms/duty as JSON once
# a second; the power benchmark and live view in bench/ drive it
add_executable(fps_runner test/fps_runner.cpp)
target_link_libraries(fps_runner PRIVATE lithium_core)

# INT8 calibration statistics and YOLO head dumps for the accuracy evaluation (bench/int8)
add_executable(dump_outputs test/dump_outputs.cpp)
target_link_libraries(dump_outputs PRIVATE lithium_core)

enable_testing()
add_test(NAME reference COMMAND test_reference ${CMAKE_CURRENT_SOURCE_DIR}/reference)



option(LITHIUM_CUTLASS "Use CUTLASS implicit GEMM for convolutions" OFF)
set(CUTLASS_DIR "$ENV{HOME}/cutlass" CACHE PATH "CUTLASS checkout")
if(LITHIUM_INT8 AND NOT LITHIUM_CUTLASS)
    message(FATAL_ERROR "LITHIUM_INT8 runs every convolution on CUTLASS's INT8 kernels; it needs LITHIUM_CUTLASS.")
endif()
if(LITHIUM_CUTLASS AND LITHIUM_FP32)
    message(FATAL_ERROR "LITHIUM_CUTLASS runs the FP16 tensor-core kernels; it cannot be combined with LITHIUM_FP32.")
endif()
if(LITHIUM_CUTLASS)
    target_include_directories(lithium_core SYSTEM PRIVATE
        ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
    target_compile_definitions(lithium_core PUBLIC LITHIUM_CUTLASS)

    if(LITHIUM_CUDA)
        target_sources(lithium_core PRIVATE src/cutlass_conv.cu)
    endif()
endif()
