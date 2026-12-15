# Module bem (project 6): boundary element methods. It depends on module 5 (the Operator enum and, through it, the
# spaces of module 3) and on module linalg (the storages it fills). The integration of singular and near-singular pairs
# of cells is in src/singular/, behind include/fe/bem/singular/rules.hpp.
fe_add_module(bem
  SOURCES
    src/bessel.cpp
    src/elastic_waves.cpp
    src/ffm.cpp
    src/loop_star.cpp
    src/singular/galerkin.cpp
    src/singular/point_rule.cpp
    src/singular/polytope.cpp
    src/singular/projection.cpp
    src/singular/quadrature.cpp
    src/singular/shapes.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::assembly
    fe::linalg)

# FE_USE_FFM: the Fast Free Memory method (openffm) for the evaluation of the potentials, on demand. Only src/ffm.cpp
# includes openffm, which is a library of headers, so the programs that use the framework do not need it. Without the
# option, nothing looks for it.
option(FE_USE_FFM "Add the Fast Free Memory method (openffm) to the evaluation of the potentials of module bem" OFF)
if(FE_USE_FFM)
  set(FE_FFM_DIR "" CACHE PATH "Folder of openffm, which contains include/openffm (FE_USE_FFM)")
  if(NOT EXISTS "${FE_FFM_DIR}/include/openffm/ffm.hpp")
    message(FATAL_ERROR "FE_USE_FFM needs openffm: set FE_FFM_DIR to its folder, which contains include/openffm")
  endif()
  set(fe_ffm_include "${FE_FFM_DIR}/include")
  if(MSVC)
    set(fe_ffm_options "/external:I${fe_ffm_include}" /external:W0)
  else()
    set(fe_ffm_options "-isystem${fe_ffm_include}")
  endif()
  # openffm runs its threads on OpenMP. The options of OpenMP go to this file alone.
  find_package(OpenMP COMPONENTS CXX)
  set(FE_FFM_OPENMP ${OpenMP_CXX_FOUND} CACHE INTERNAL "openffm runs on OpenMP")
  if(OpenMP_CXX_FOUND)
    separate_arguments(fe_openmp_options NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
    list(APPEND fe_ffm_options ${fe_openmp_options})
    target_link_libraries(fe_bem PRIVATE "$<LINK_ONLY:OpenMP::OpenMP_CXX>")
  else()
    message(WARNING "FE_USE_FFM: OpenMP was not found, openffm runs on one thread")
  endif()
  set_source_files_properties(src/ffm.cpp PROPERTIES
    COMPILE_DEFINITIONS FE_USE_FFM=1
    COMPILE_OPTIONS "${fe_ffm_options}")
  message(STATUS "FE: Fast Free Memory method from ${FE_FFM_DIR}")
endif()

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
