# Installation

FE is written for Windows, Linux and macOS, and it is built with CMake.

## What the build needs

The build needs CMake 3.25 and a C++17 compiler. CMake downloads Eigen 5.0.1, unless an Eigen 5 is installed, and it downloads GoogleTest for the tests. Nothing else is needed. Three options add optional dependencies: oneTBB, a BLAS and LAPACK library, and openffm.

## Building and testing

Run the following commands in the folder of the project:

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

With a generator of one configuration, such as Makefiles or Ninja, the build is Release when no build type is given. Add `-DCMAKE_BUILD_TYPE=Debug` to the first command for a Debug build, which is much slower. If the C++ flags of a configuration are empty in the cache, which some IDEs do, the first command puts CMake's defaults back and says so; flags that were set to other values are kept.

## Options

The options are given to the first command, for example `-DFE_ENABLE_BEM=OFF`.

| Option | Default | Effect |
|---|---|---|
| `FE_PRECOMPILED` | `ON` | The module libraries contain the `float`, `double` and complex instantiations. With `OFF`, the templates are instantiated in your code, and the libraries only contain the non-template code and the quadrature tables. |
| `FE_BUILD_TESTS` | `ON` at top level | Builds the tests of each module. |
| `FE_BUILD_EXAMPLES` | `ON` at top level | Builds the programs of the folder `examples`, which hold the snippets of this guide. |
| `FE_BUILD_DOCS` | `OFF` | Adds the target `fe_docs`, the Doxygen documentation. |
| `FE_ENABLE_REFERENCE` | `ON` | Builds module 0, [`reference`](../reference/index.md). |
| `FE_ENABLE_ELEMENTS` | `ON` | Builds module 1, [`elements`](../elements/index.md), which needs module 0. |
| `FE_ENABLE_MESH` | `ON` | Builds module 2, [`mesh`](../mesh/index.md), which needs module 1. |
| `FE_ENABLE_SPACE` | `ON` | Builds module 3, [`space`](../space/index.md), which needs module 2. |
| `FE_ENABLE_CONSTRAINTS` | `ON` | Builds module 4, [`constraints`](../constraints/index.md), which needs module 3. |
| `FE_ENABLE_ASSEMBLY` | `ON` | Builds module 5, [`assembly`](../assembly/index.md), which needs module 4. |
| `FE_ENABLE_LINALG` | `ON` | Builds module [`linalg`](../linalg/index.md), which needs module 0. |
| `FE_ENABLE_BEM` | `ON` | Builds module [`bem`](../bem/index.md), which needs modules 5 and `linalg`. |
| `FE_USE_TBB` | `OFF` | Runs the threads of `linalg` and `bem` on oneTBB instead of the pool of the framework. |
| `FE_USE_LAPACK` | `OFF` | Runs the dense kernels of Eigen on a BLAS and LAPACK library, which `BLA_VENDOR` chooses ([The module `linalg`](../linalg/index.md#the-module)). |
| `FE_USE_FFM` | `OFF` | Adds the Fast Free Memory method to the evaluation of the fields of `bem`. It needs the folder of openffm in `FE_FFM_DIR` ([Fast evaluation with the FFM](../bem/ffm.md)). |

## Installing

The following command installs the framework in a folder of your choice, written `<prefix>` here:

```
cmake --install build --config Release --prefix <prefix>
```

Another project then finds it when `<prefix>` is in `CMAKE_PREFIX_PATH`. Ask for the modules that you use, and those they need come with them:

```cmake
find_package(FE REQUIRED COMPONENTS assembly bem)  # any of the modules; those they need come with them
target_link_libraries(app PRIVATE fe::assembly fe::bem)  # or fe::fe for every module
```

The section [Getting started](index.md) shows the header to include.

## The module `linalg` alone

The matrix formats and the solvers work without the rest of the framework. The first page of the module [`linalg`](../linalg/index.md#the-module) says which files to copy.
