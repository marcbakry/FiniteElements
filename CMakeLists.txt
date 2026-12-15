cmake_minimum_required(VERSION 3.25)

project(FE
  VERSION 0.1.0
  DESCRIPTION "Finite element framework: reference elements, quadrature, finite elements, meshes, function spaces, constraints and assembly"
  LANGUAGES CXX)

option(FE_PRECOMPILED "Precompile the float and double instantiations in the module libraries" ON)
option(FE_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(FE_BUILD_EXAMPLES "Build the examples of the user guide (target fe_user_guide_examples)" ${PROJECT_IS_TOP_LEVEL})
option(FE_BUILD_DOCS "Build the Doxygen documentation (target fe_docs)" OFF)
option(FE_ENABLE_REFERENCE "Build module 0: reference elements, polynomials and quadrature" ON)
option(FE_ENABLE_ELEMENTS "Build module 1: finite elements on the reference elements" ON)
option(FE_ENABLE_MESH "Build module 2: meshes" ON)
option(FE_ENABLE_SPACE "Build module 3: function spaces on meshes" ON)
option(FE_ENABLE_CONSTRAINTS "Build module 4: affine constraints on linear systems" ON)
option(FE_ENABLE_ASSEMBLY "Build module 5: assembly of forms into matrices and right sides" ON)
option(FE_ENABLE_LINALG "Build module linalg (project 6): matrix formats and solvers" ON)
option(FE_ENABLE_BEM "Build module bem (project 6): boundary element methods" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(FEDependencies)
include(FEModule)

if(FE_BUILD_TESTS)
  enable_testing()
  include(GoogleTest)
  add_subdirectory(tests/common)
endif()

# Umbrella target: links every enabled module and provides <fe/fe.hpp>.
add_library(fe INTERFACE)
add_library(fe::fe ALIAS fe)
target_include_directories(fe INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

if(FE_ENABLE_REFERENCE)
  add_subdirectory(modules/reference)
  target_link_libraries(fe INTERFACE fe::reference)
endif()

if(FE_ENABLE_ELEMENTS)
  if(NOT FE_ENABLE_REFERENCE)
    message(FATAL_ERROR "FE_ENABLE_ELEMENTS needs FE_ENABLE_REFERENCE")
  endif()
  add_subdirectory(modules/elements)
  target_link_libraries(fe INTERFACE fe::elements)
endif()

if(FE_ENABLE_MESH)
  if(NOT FE_ENABLE_ELEMENTS)
    message(FATAL_ERROR "FE_ENABLE_MESH needs FE_ENABLE_ELEMENTS")
  endif()
  add_subdirectory(modules/mesh)
  target_link_libraries(fe INTERFACE fe::mesh)
endif()

if(FE_ENABLE_SPACE)
  if(NOT FE_ENABLE_MESH)
    message(FATAL_ERROR "FE_ENABLE_SPACE needs FE_ENABLE_MESH")
  endif()
  add_subdirectory(modules/space)
  target_link_libraries(fe INTERFACE fe::space)
endif()

if(FE_ENABLE_CONSTRAINTS)
  if(NOT FE_ENABLE_SPACE)
    message(FATAL_ERROR "FE_ENABLE_CONSTRAINTS needs FE_ENABLE_SPACE")
  endif()
  add_subdirectory(modules/constraints)
  target_link_libraries(fe INTERFACE fe::constraints)
endif()

if(FE_ENABLE_ASSEMBLY)
  if(NOT FE_ENABLE_CONSTRAINTS)
    message(FATAL_ERROR "FE_ENABLE_ASSEMBLY needs FE_ENABLE_CONSTRAINTS")
  endif()
  add_subdirectory(modules/assembly)
  target_link_libraries(fe INTERFACE fe::assembly)
endif()

if(FE_ENABLE_LINALG)
  if(NOT FE_ENABLE_REFERENCE)
    message(FATAL_ERROR "FE_ENABLE_LINALG needs FE_ENABLE_REFERENCE")
  endif()
  add_subdirectory(modules/linalg)
  target_link_libraries(fe INTERFACE fe::linalg)
endif()

if(FE_ENABLE_BEM)
  if(NOT FE_ENABLE_ASSEMBLY OR NOT FE_ENABLE_LINALG)
    message(FATAL_ERROR "FE_ENABLE_BEM needs FE_ENABLE_ASSEMBLY and FE_ENABLE_LINALG")
  endif()
  add_subdirectory(modules/bem)
  target_link_libraries(fe INTERFACE fe::bem)
endif()

# Examples (they use every module)
if(FE_BUILD_EXAMPLES AND FE_ENABLE_ELEMENTS)
  add_subdirectory(examples)
endif()

# Documentation
if(FE_BUILD_DOCS)
  find_package(Doxygen)
  if(DOXYGEN_FOUND)
    set(DOXYGEN_PROJECT_NAME "FE")
    set(DOXYGEN_EXTRACT_ALL YES)
    set(DOXYGEN_EXCLUDE_PATTERNS "*/detail/*" "*/src/*" "*/tests/*")
    set(DOXYGEN_EXCLUDE_SYMBOLS "fe::detail" "fe::detail::*")
    set(DOXYGEN_MACRO_EXPANSION YES)
    set(DOXYGEN_PREDEFINED "FE_PRECOMPILED=0")
    doxygen_add_docs(fe_docs
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/modules"
      COMMENT "Building the documentation")
  else()
    message(WARNING "FE_BUILD_DOCS is ON but Doxygen was not found: the target fe_docs is not created")
  endif()
endif()

# Installation, for find_package(FE COMPONENTS ...)
install(TARGETS fe EXPORT FETargets)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT FETargets NAMESPACE fe:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FE)
configure_package_config_file(cmake/FEConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/FEConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FE)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/FEConfigVersion.cmake"
  COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FEConfig.cmake" "${CMAKE_CURRENT_BINARY_DIR}/FEConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FE)
install(FILES THIRD_PARTY_NOTICES.md DESTINATION ${CMAKE_INSTALL_DATADIR}/fe)
