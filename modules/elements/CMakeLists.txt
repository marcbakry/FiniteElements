# Module 1: finite elements on the reference elements.
fe_add_module(elements
  SOURCES
    src/family.cpp
    src/master.cpp
    src/point_sets.cpp
    src/scalar_builders.cpp
    src/vector_builders.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::reference)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
