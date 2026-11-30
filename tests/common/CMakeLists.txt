# Helpers shared by the tests of all the modules.
add_library(fe_test_helpers INTERFACE)
target_include_directories(fe_test_helpers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(fe_test_helpers INTERFACE GTest::gtest Eigen3::Eigen)
