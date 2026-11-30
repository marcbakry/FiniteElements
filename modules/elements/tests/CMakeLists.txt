# One test file per family (and version) and reference element, plus cross-element tests.
file(GLOB test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp")
add_executable(fe_elements_tests ${test_sources})
target_link_libraries(fe_elements_tests PRIVATE fe::elements fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_elements_tests PRIVATE)
gtest_discover_tests(fe_elements_tests DISCOVERY_MODE PRE_TEST)
