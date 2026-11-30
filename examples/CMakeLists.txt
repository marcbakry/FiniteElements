# Examples: the snippets of docs/user_guide.md, compiled and run.
add_executable(fe_user_guide_examples user_guide_examples.cpp)
target_link_libraries(fe_user_guide_examples PRIVATE fe::fe)
fe_set_warnings(fe_user_guide_examples PRIVATE)
if(FE_BUILD_TESTS)
  add_test(NAME UserGuideExamples COMMAND fe_user_guide_examples)
endif()
