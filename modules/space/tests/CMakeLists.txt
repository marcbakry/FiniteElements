file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_space_tests ${test_sources})
# The meshes of the tests of module 2 (test_meshes.hpp) are reused, not copied.
target_include_directories(fe_space_tests PRIVATE "${PROJECT_SOURCE_DIR}/modules/mesh/tests")
target_link_libraries(fe_space_tests PRIVATE fe::space fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_space_tests PRIVATE)
gtest_discover_tests(fe_space_tests DISCOVERY_MODE PRE_TEST)
