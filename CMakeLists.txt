cmake_minimum_required(VERSION 3.28)
project(atalla_cuda VERSION 0.1.0 LANGUAGES CXX)

option(ATALLA_REFERENCE_ONLY "Build only the host reference (no CUDA needed)" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(atalla_cpu_reference SHARED cpu_reference/reference.cpp)
target_include_directories(atalla_cpu_reference PRIVATE include)
target_compile_options(atalla_cpu_reference PRIVATE -Wall -Wextra -Werror)

if(NOT ATALLA_REFERENCE_ONLY)
  # Always explicit: never autodetect the GPU of the build machine.
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120-real)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_library(atalla_cuda SHARED
    src/runtime/runtime.cu
    src/kernels/row_fingerprint.cu
    src/kernels/numeric_quality_scan.cu)
  target_include_directories(atalla_cuda PUBLIC include)
  set_target_properties(atalla_cuda PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "")
endif()
