# 39. Matrix formats and solvers

!!! abstract "Module `linalg`"

    The CMake target is `fe::linalg`, and the headers are `fe/linalg/*.hpp`, which `fe/linalg/linalg.hpp` and `fe/fe.hpp` include. The CMake option is `FE_ENABLE_LINALG`, and the module needs Eigen and three headers of module 0, [`reference`](../reference/index.md). The examples of these pages are in `examples/user_guide_linalg_examples.cpp`, which ctest runs as `UserGuideLinalgExamples`.

Module `linalg` stores dense matrices, hierarchical matrices (H-matrices), and block matrices whose blocks have different formats (dense, hierarchical, sparse), in RAM or on disk, of the four scalars `float`, `double`, `std::complex<float>` and `std::complex<double>`, and solves systems with them. The module `bem`, which implements the boundary element method, fills these formats. The module also serves any other matrix, since every format is built from a matrix defined by its entries. Its examples are in `examples/user_guide_linalg_examples.cpp`, which includes the module alone.

## 39.1 The module

```cpp
#include <fe/linalg/linalg.hpp>  // module linalg alone; fe/fe.hpp includes it too
```

```cmake
target_link_libraries(my_target PRIVATE fe::linalg)  # or fe::fe
```

The module needs Eigen and three headers of module 0 only: `fe/reference/config.hpp` (the macros of the precompiled instantiations and the error messages), `fe/reference/types.hpp` (`fe::Index` and `fe::Matrix`) and `fe/reference/warning.hpp` (the warnings of [section 13](../getting-started/warnings.md), with `src/warning.cpp`). It can therefore be used without the rest of the framework.

To copy it out, take the folder `modules/linalg` and these four files of `modules/reference` with their paths. Its `CMakeLists.txt` then builds alone: it finds Eigen, builds the four files as a small library, and looks for them in the folder `reference` next to `linalg`, or in the folder that the cache variable `FE_REFERENCE_DIR` gives.

The module has ten public headers. `memory.hpp` holds the memory rule of [section 39.2](memory.md), `options.hpp` the options of the builds, `generator.hpp` the matrices defined by their entries, and `dense_matrix.hpp` the dense matrices of [section 39.3](dense-matrices.md). `decomposition.hpp`, `files.hpp` and `gmres.hpp` hold the decompositions, the files and the iterative solver of sections [39.4](decompositions.md) and [39.7](h-matrix-decompositions.md), `block_matrix.hpp` the block matrices of [section 39.5](block-matrices.md), and `cluster_tree.hpp` and `hmatrix.hpp` the H-matrices of [section 39.6](h-matrices.md).

### Threads

Every function that works in parallel takes a number of threads: 1 by default, 0 for every hardware thread, as in module 5. The threads run on a pool of the module, created at the first parallel call, or on oneTBB when the framework is configured with the option `FE_USE_TBB`. The work is cut into pieces whose size does not depend on the number of threads, so the results do not depend on it either: the same bits on 1 thread or 16, with Eigen's own kernels. A task that itself calls a parallel function runs it on its own thread, and two threads of a program that call the module at the same time do not wait for each other.

### BLAS and LAPACK

The option `FE_USE_LAPACK` runs Eigen's matrix products and decompositions on a BLAS and LAPACK library, which is faster for large matrices. CMake looks for any library, and `BLA_VENDOR` chooses one.

Intel MKL is accepted when it is found, and it is never required. The options define Eigen's macros (`EIGEN_USE_BLAS` and `EIGEN_USE_LAPACKE`, or `EIGEN_USE_MKL_ALL` for MKL) on every module of the framework and on the programs that link them, since every file that includes Eigen must see the same definitions. A BLAS without LAPACK is enough: Eigen's products then run on it, and its decompositions stay Eigen's.

With libraries installed by vcpkg, give CMake their folder, for example `-DCMAKE_PREFIX_PATH=D:/Programmes/vcpkg/installed/x64-windows`.

Two cautions apply. A BLAS library may change the order of its operations with the number of threads that call it, so the results of different numbers of threads then agree within rounding rather than to the bit. Those of MKL may also change in their last bits from one run to the next, with the place of the matrices in memory, unless the environment variable `MKL_CBWR` asks for its reproducible mode, for example `MKL_CBWR=AVX2,STRICT`: the results are then the same bits again.

With more than one thread, the module calls the BLAS from several threads at once, which MKL allows, and OpenBLAS allows only when it is built with its own threads (`USE_THREAD=1`, vcpkg's `openblas[threads]`) or with `USE_LOCKING=1`. vcpkg's default OpenBLAS is built with neither, and with it the threads must stay at 1. CMake prints this reminder when it finds OpenBLAS.

### Errors

Invalid input throws `std::invalid_argument` with a message that starts with `fe: `, as everywhere in the framework. A matrix that does not fit in the memory budget when it is asked to stay in RAM, a disk that cannot hold an out-of-core file, a file that cannot be read or written, and a decomposition that meets a zero pivot throw `std::runtime_error`.
