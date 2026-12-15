# Module bem (project 6): boundary element methods. It depends on module 5 (the Operator enum and, through it, the
# spaces of module 3) and on module linalg (the storages it fills). The integration of singular and near-singular pairs
# of cells is in src/singular/, behind include/fe/bem/singular/rules.hpp.
fe_add_module(bem
  SOURCES
    src/bessel.cpp
    src/elastic_waves.cpp
    src/loop_star.cpp
    src/singular/galerkin.cpp
    src/singular/point_rule.cpp
    src/singular/polar.cpp
    src/singular/polytope.cpp
    src/singular/projection.cpp
    src/singular/quadrature.cpp
    src/singular/shapes.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::assembly
    fe::linalg)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
