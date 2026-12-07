cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(BUNDLED_PNG_INCLUDE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libpng/include"
)
set(BUNDLED_ZLIB_INCLUDE_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zlib/include"
)
set(BUNDLED_PNG_LIBRARY
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/libpng/lib/libpng16.a"
)
set(BUNDLED_ZLIB_LIBRARY
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zlib/lib/libz.a"
)

add_executable(submission src/main.cu)

target_include_directories(
  submission
  PRIVATE
  "${BUNDLED_PNG_INCLUDE_DIR}"
  "${BUNDLED_ZLIB_INCLUDE_DIR}"
)

target_link_libraries(
  submission
  PRIVATE
  CUDA::cudart
  "${BUNDLED_PNG_LIBRARY}"
  "${BUNDLED_ZLIB_LIBRARY}"
  m
)

target_compile_features(submission PRIVATE cxx_std_17)

set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
)

target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
