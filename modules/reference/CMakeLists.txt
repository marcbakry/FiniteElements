# Module 0: reference elements, orientation, polynomials and quadrature rules.
fe_add_module(reference
  SOURCES
    src/orientation.cpp
    src/polynomials.cpp
    src/topology.cpp
    src/warning.cpp
    src/tables/line_tables.cpp
    src/tables/tetrahedron_tables.cpp
    src/tables/triangle_tables.cpp
  INSTANTIATIONS
    src/instantiations.cpp)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
