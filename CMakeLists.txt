cmake_minimum_required(VERSION 3.18)
project(tmppca_cpp LANGUAGES CXX)

# C++ standard 
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point CMake at the active conda environment 
if(DEFINED ENV{CONDA_PREFIX})
    list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()

# pybind11
find_package(pybind11 CONFIG REQUIRED)

# Eigen
find_package(Eigen3 CONFIG REQUIRED)

# OpenMP
find_package(OpenMP)

pybind11_add_module(tmppca_cpp src/bindings.cpp)
target_include_directories(tmppca_cpp PRIVATE src) # core_tmppca.hpp, denoise_tmppca.hpp


install(TARGETS tmppca_cpp
        LIBRARY DESTINATION tmppca)

target_link_libraries(tmppca_cpp PRIVATE Eigen3::Eigen)

# Release-mode optimisations (scikit-build-core sets these automatically,
# but keep them explicit so a plain cmake build also gets them).
# NOTE: no -ffast-math / /fp:fast -- Eigen's BDCSVD loses accuracy under
# unsafe math optimisations, and fast-math removes the NaN/Inf checks.
target_compile_options(tmppca_cpp PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -march=native>
    $<$<CXX_COMPILER_ID:MSVC>:/O2>
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(tmppca_cpp PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(tmppca_cpp PRIVATE _OPENMP)
    message(STATUS "OpenMP found — multi-threading enabled")
else()
    message(STATUS "OpenMP not found — single-threaded build")
endif()
