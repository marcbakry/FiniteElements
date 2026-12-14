# External dependencies: Eigen 5 (always) and GoogleTest (tests only).
include(FetchContent)

# Eigen 5.x.x: an installed Eigen 5 is used if found, otherwise Eigen 5.0.1 is downloaded. A downloaded
# Eigen is installed together with the framework, so that find_package(FE) finds it.
find_package(Eigen3 5.0 QUIET NO_MODULE)
if(TARGET Eigen3::Eigen)
  message(STATUS "FE: using Eigen ${Eigen3_VERSION} from ${Eigen3_DIR}")
else()
  message(STATUS "FE: downloading Eigen 5.0.1")
  set(EIGEN_BUILD_CMAKE_PACKAGE ON CACHE BOOL "Install the Eigen CMake package together with FE")
  FetchContent_Declare(Eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(Eigen3)
endif()

# The optional libraries of module linalg (oneTBB, BLAS and LAPACK): FE_USE_TBB and FE_USE_LAPACK.
include("${CMAKE_CURRENT_LIST_DIR}/../modules/linalg/cmake/FELinalgDependencies.cmake")

# GoogleTest 1.17.0
if(FE_BUILD_TESTS)
  set(gtest_force_shared_crt ON CACHE BOOL "Use the shared C runtime with MSVC")
  set(INSTALL_GTEST OFF CACHE BOOL "Do not install GoogleTest with FE")
  set(BUILD_GMOCK OFF CACHE BOOL "GoogleMock is not used")
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
endif()
