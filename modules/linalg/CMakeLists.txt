# Module linalg (project 6): matrix formats and solvers. It needs Eigen and the three base headers of module 0 only
# (fe/reference/config.hpp, types.hpp and warning.hpp, with src/warning.cpp), so that it can be copied out of the
# framework with these four files and built alone.

if(NOT COMMAND fe_add_module)
  # Built alone: this folder, with the four base files of module 0 in FE_REFERENCE_DIR (by default the folder
  # `reference` next to this one, with the paths include/fe/reference/... and src/warning.cpp).
  cmake_minimum_required(VERSION 3.25)
  project(FELinalg VERSION 0.1.0 DESCRIPTION "Matrix formats and solvers" LANGUAGES CXX)
  set(FE_REFERENCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../reference" CACHE PATH "Folder of the base files of module 0")
  option(FE_PRECOMPILED "Precompile the float, double and complex instantiations" ON)
  find_package(Eigen3 5.0 REQUIRED NO_MODULE)
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/FELinalgDependencies.cmake")

  # The base of module 0, as a small library of its own.
  add_library(fe_reference STATIC "${FE_REFERENCE_DIR}/src/warning.cpp")
  add_library(fe::reference ALIAS fe_reference)
  target_compile_features(fe_reference PUBLIC cxx_std_17)
  target_include_directories(fe_reference PUBLIC "${FE_REFERENCE_DIR}/include")
  target_compile_definitions(fe_reference PUBLIC "FE_PRECOMPILED=$<BOOL:${FE_PRECOMPILED}>" ${FE_EIGEN_DEFINITIONS})
  target_include_directories(fe_reference SYSTEM PUBLIC ${FE_LAPACK_INCLUDE_DIRS})
  target_link_libraries(fe_reference PUBLIC Eigen3::Eigen ${FE_LAPACK_LIBRARIES})

  # The subset of cmake/FEModule.cmake that the module uses.
  function(fe_add_module name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "SOURCES;INSTANTIATIONS;DEPENDS")
    add_library(fe_${name} STATIC ${ARG_SOURCES})
    if(FE_PRECOMPILED)
      target_sources(fe_${name} PRIVATE ${ARG_INSTANTIATIONS})
    endif()
    add_library(fe::${name} ALIAS fe_${name})
    target_include_directories(fe_${name} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(fe_${name} PUBLIC ${ARG_DEPENDS})
    # The options of the framework (cmake/FEModule.cmake).
    if(MSVC)
      target_compile_options(fe_${name} PRIVATE /W4 /permissive- /utf-8 /bigobj /wd4702 /MP)
    else()
      target_compile_options(fe_${name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endfunction()
  set(FE_BUILD_TESTS OFF)
endif()

fe_add_module(linalg
  SOURCES
    src/disk.cpp
    src/files.cpp
    src/memory.cpp
    src/threads.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::reference)

# oneTBB runs the threads when FE_USE_TBB is ON; only src/threads.cpp uses it.
if(FE_USE_TBB)
  target_link_libraries(fe_linalg PRIVATE ${FE_TBB_TARGETS})
  set_source_files_properties(src/threads.cpp PROPERTIES COMPILE_DEFINITIONS FE_USE_TBB=1)
endif()

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
