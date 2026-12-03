# Module 4: affine constraints on linear systems.
fe_add_module(constraints
  SOURCES
    src/constraints.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::space)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
