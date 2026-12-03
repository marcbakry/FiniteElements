file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_constraints_tests ${test_sources})
# The meshes and checks of the tests of modules 2 and 3 (test_meshes.hpp, space_test_helpers.hpp) are reused.
target_include_directories(fe_constraints_tests PRIVATE "${PROJECT_SOURCE_DIR}/modules/mesh/tests"
                                                        "${PROJECT_SOURCE_DIR}/modules/space/tests")
target_link_libraries(fe_constraints_tests PRIVATE fe::constraints fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_constraints_tests PRIVATE)
gtest_discover_tests(fe_constraints_tests DISCOVERY_MODE PRE_TEST)
