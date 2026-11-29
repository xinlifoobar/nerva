# Builds `llama_logits` against a llama.cpp checkout, passed as LLAMA_CPP.
# `reference_logits.py` configures and runs this; see that script.
cmake_minimum_required(VERSION 3.14)
project(llama_logits CXX)

set(CMAKE_CXX_STANDARD 17)

# On x86 the reference is llama.cpp's portable C code: no SIMD and no runtime
# weight repacking, so the logits don't depend on which CPU generated them.
# (On ARM, ggml still uses NEON, which the compiler enables by default.) Its
# SIMD builds differ from it only in the order of float additions, and the
# tests' tolerances cover that.
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
foreach(feature SSE42 AVX AVX2 BMI2 FMA F16C AVX512 CPU_REPACK OPENMP)
    set(GGML_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_CPP} llama.cpp EXCLUDE_FROM_ALL)

add_executable(llama_logits llama_logits.cpp)
target_link_libraries(llama_logits PRIVATE llama)
