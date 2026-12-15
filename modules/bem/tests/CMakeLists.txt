file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_bem_tests ${test_sources})
# The meshes of the tests of module 2 (test_meshes.hpp) are reused.
target_include_directories(fe_bem_tests PRIVATE "${PROJECT_SOURCE_DIR}/modules/mesh/tests")
target_link_libraries(fe_bem_tests PRIVATE fe::bem fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_bem_tests PRIVATE)
gtest_discover_tests(fe_bem_tests DISCOVERY_MODE PRE_TEST)
