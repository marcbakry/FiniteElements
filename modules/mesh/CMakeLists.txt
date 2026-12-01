# Module 2: meshes.
fe_add_module(mesh
  SOURCES
    src/connectivity.cpp
    src/topology.cpp
    src/io/files.cpp
    src/io/gmsh.cpp
    src/io/medit.cpp
    src/io/orderings.cpp
    src/io/vtk.cpp
    src/io/vtk_cells.cpp
    src/io/vtu.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::elements)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
