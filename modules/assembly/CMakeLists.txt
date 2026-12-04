# Module 5: assembly of forms into matrices and right sides.
fe_add_module(assembly
  SOURCES
    src/assembly.cpp
  INSTANTIATIONS
    src/instantiations.cpp
  DEPENDS
    fe::constraints)

# A program that assembles several forms can put more sections in one object file than MSVC allows by default (error
# C1128), so the module passes /bigobj to the programs that link it, as the targets of the framework already have it.
target_compile_options(fe_assembly INTERFACE $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)

if(FE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
