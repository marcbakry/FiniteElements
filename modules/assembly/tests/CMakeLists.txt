file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_assembly_tests ${test_sources})
# The meshes and checks of the tests of modules 2 to 4 (test_meshes.hpp, space_test_helpers.hpp,
# space_constraints_test_helpers.hpp) are reused.
target_include_directories(fe_assembly_tests PRIVATE "${PROJECT_SOURCE_DIR}/modules/mesh/tests"
                                                     "${PROJECT_SOURCE_DIR}/modules/space/tests"
                                                     "${PROJECT_SOURCE_DIR}/modules/constraints/tests")
target_link_libraries(fe_assembly_tests PRIVATE fe::assembly fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_assembly_tests PRIVATE)
gtest_discover_tests(fe_assembly_tests DISCOVERY_MODE PRE_TEST)
