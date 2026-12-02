# Module 3: function spaces on meshes.
fe_add_module(space
  SOURCES
    src/space.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::mesh)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
