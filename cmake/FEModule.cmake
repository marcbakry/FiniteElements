# Helpers shared by the modules of the framework.

# fe_set_warnings(<target> <PRIVATE|PUBLIC|INTERFACE>)
# Enables the compiler warnings and options used throughout the framework.
function(fe_set_warnings target scope)
  if(MSVC)
    # C4702 (unreachable code) is raised by the optimizer inside inlined Eigen code: false positives.
    # /MP compiles the files of a target in parallel (the Visual Studio generators compile them one by one otherwise).
    target_compile_options(${target} ${scope} /W4 /permissive- /utf-8 /bigobj /wd4702 /MP)
  else()
    target_compile_options(${target} ${scope} -Wall -Wextra -Wpedantic)
  endif()
endfunction()

# fe_add_module(<name> SOURCES <files...> [INSTANTIATIONS <files...>] [DEPENDS <targets...>])
#
# Creates the static library fe_<name> (alias fe::<name>) of a module whose public headers are in the
# include/ folder of the module. The INSTANTIATIONS files, which define the precompiled float and double
# instantiations, are compiled only when FE_PRECOMPILED is ON; the other SOURCES (non-template code and
# tables) are always compiled.
function(fe_add_module name)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "SOURCES;INSTANTIATIONS;DEPENDS")
  set(target fe_${name})
  add_library(${target} STATIC ${ARG_SOURCES})
  if(FE_PRECOMPILED)
    target_sources(${target} PRIVATE ${ARG_INSTANTIATIONS})
  endif()
  add_library(fe::${name} ALIAS ${target})
  set_target_properties(${target} PROPERTIES EXPORT_NAME ${name})
  target_compile_features(${target} PUBLIC cxx_std_17)
  target_include_directories(${target} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_compile_definitions(${target} PUBLIC "FE_PRECOMPILED=$<BOOL:${FE_PRECOMPILED}>")
  # FE_USE_LAPACK: Eigen's BLAS and LAPACK macros on every module, propagated to the programs that link them, so that
  # every translation unit sees the same Eigen (cmake/FEDependencies.cmake).
  if(FE_EIGEN_DEFINITIONS)
    target_compile_definitions(${target} PUBLIC ${FE_EIGEN_DEFINITIONS})
    target_include_directories(${target} SYSTEM PUBLIC ${FE_LAPACK_INCLUDE_DIRS})
  endif()
  target_link_libraries(${target} PUBLIC Eigen3::Eigen ${FE_LAPACK_LIBRARIES} ${ARG_DEPENDS})
  fe_set_warnings(${target} PRIVATE)
  install(TARGETS ${target} EXPORT FETargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endfunction()
