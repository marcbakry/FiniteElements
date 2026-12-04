# Module 5: assembly of forms into matrices and right sides.
fe_add_module(assembly
  SOURCES
    src/assembly.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::constraints)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
