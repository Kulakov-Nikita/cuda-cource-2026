cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(PNG REQUIRED)

add_executable(submission src/main.cu)

target_link_libraries(submission PRIVATE CUDA::cudart PNG::PNG)

target_compile_features(submission PRIVATE cxx_std_17)
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON
)

target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
