# The optional libraries of module linalg, shared by the framework (cmake/FEDependencies.cmake) and by a copy of the
# module built alone (modules/linalg/CMakeLists.txt). It defines:
# - FE_TBB_TARGETS: the oneTBB target when FE_USE_TBB is ON, which runs the threads of the module;
# - FE_EIGEN_DEFINITIONS, FE_LAPACK_LIBRARIES and FE_LAPACK_INCLUDE_DIRS when FE_USE_LAPACK is ON: Eigen's macros that
#   run its dense kernels on BLAS and LAPACK, and what they need. Every target that includes Eigen must get the same
#   definitions (one definition rule), so the framework puts them on every module (cmake/FEModule.cmake).

option(FE_USE_TBB "Run the threads of the matrix formats on oneTBB instead of the framework's own thread pool" OFF)
option(FE_USE_LAPACK "Run Eigen's dense kernels on BLAS and LAPACK (Intel MKL accepted when found, nothing forced)" OFF)

set(FE_TBB_TARGETS "")
if(FE_USE_TBB)
  find_package(TBB CONFIG REQUIRED)
  set(FE_TBB_TARGETS TBB::tbb)
  message(STATUS "FE: threads on oneTBB ${TBB_VERSION}")
endif()

set(FE_EIGEN_DEFINITIONS "")
set(FE_LAPACK_LIBRARIES "")
set(FE_LAPACK_INCLUDE_DIRS "")
if(FE_USE_LAPACK)
  # Any vendor: BLA_VENDOR chooses one explicitly. Intel MKL is accepted when FindBLAS finds it, and is never required.
  # BLAS is required; without LAPACK (an OpenBLAS built without it, for example), Eigen's products run on BLAS and its
  # decompositions stay Eigen's.
  find_package(BLAS REQUIRED)
  find_package(LAPACK QUIET)
  set(FE_LAPACK_LIBRARIES ${BLAS_LIBRARIES})
  if(LAPACK_FOUND)
    set(FE_LAPACK_LIBRARIES ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
    list(REMOVE_DUPLICATES FE_LAPACK_LIBRARIES)
  endif()
  if(BLA_VENDOR MATCHES "^Intel" OR FE_LAPACK_LIBRARIES MATCHES "mkl")
    # MKL: Eigen includes mkl.h and calls MKL's BLAS, LAPACKE and vector functions.
    find_path(FE_MKL_INCLUDE_DIR mkl.h HINTS ENV MKLROOT PATH_SUFFIXES include)
    if(NOT FE_MKL_INCLUDE_DIR)
      message(FATAL_ERROR "FE_USE_LAPACK: Intel MKL was found, but not its header mkl.h (set FE_MKL_INCLUDE_DIR)")
    endif()
    set(FE_EIGEN_DEFINITIONS EIGEN_USE_MKL_ALL)
    set(FE_LAPACK_INCLUDE_DIRS "${FE_MKL_INCLUDE_DIR}")
  elseif(FE_LAPACK_LIBRARIES MATCHES "Accelerate" OR NOT LAPACK_FOUND)
    # Apple Accelerate has no LAPACKE interface, and a BLAS without LAPACK has none either: Eigen's products run on the
    # BLAS, its decompositions stay Eigen's.
    set(FE_EIGEN_DEFINITIONS EIGEN_USE_BLAS)
  else()
    # OpenBLAS, the reference LAPACK and others: Eigen ships its own lapacke.h, whose functions the library provides.
    set(FE_EIGEN_DEFINITIONS EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
  endif()
  message(STATUS "FE: BLAS (and LAPACK when found) from ${FE_LAPACK_LIBRARIES}, Eigen definitions ${FE_EIGEN_DEFINITIONS}")
  if(FE_LAPACK_LIBRARIES MATCHES "openblas")
    # With MatrixOptions::threads above 1, the module calls the BLAS from several threads at once.
    message(STATUS "FE: OpenBLAS must be built with its threads (USE_THREAD=1, vcpkg's openblas[threads]) or with "
                   "USE_LOCKING=1 to be called from several threads at once; otherwise keep MatrixOptions::threads = 1")
  endif()
endif()
