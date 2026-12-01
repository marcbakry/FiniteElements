# One test file per tested unit of the mesh module; test_meshes.hpp builds the meshes they share.
file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_mesh_tests ${test_sources})
target_link_libraries(fe_mesh_tests PRIVATE fe::mesh fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_mesh_tests PRIVATE)
# Files written by gmsh, VTK and meshio (data/generate.py), read by the tests of the mesh files.
target_compile_definitions(fe_mesh_tests PRIVATE FE_MESH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
gtest_discover_tests(fe_mesh_tests DISCOVERY_MODE PRE_TEST)
