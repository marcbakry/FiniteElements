add_executable(fe_reference_tests
  test_orientation.cpp
  test_polynomials.cpp
  test_quadrature.cpp
  test_reference_element.cpp
  test_types.cpp
  test_warning.cpp)
target_link_libraries(fe_reference_tests PRIVATE fe::reference fe_test_helpers GTest::gtest_main)
fe_set_warnings(fe_reference_tests PRIVATE)
gtest_discover_tests(fe_reference_tests DISCOVERY_MODE PRE_TEST)
