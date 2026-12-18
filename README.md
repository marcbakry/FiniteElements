# FE: a finite element and boundary element framework

C++17 framework of modules (namespace `fe`), built with CMake and written for Windows, Linux and macOS. It is templated on the floating-point type, with precompiled `float` and `double` instantiations, and complex ones where matrices are complex. The specifications and the approved APIs are in `Instructions/`.

| Module | Folder | Target | Needs | Content |
|---|---|---|---|---|
| 0 | `modules/reference` | `fe::reference` | Eigen | reference elements (line, triangle, quadrangle, tetrahedron, hexahedron, prism, pyramid), orientation, orthogonal polynomials, quadrature rules |
| 1 | `modules/elements` | `fe::elements` | 0 | finite elements on the reference elements: Lagrange, Serendipity, DG, DG_points, RT, BDM, N1, N2 (integral and `_points` versions), traces, orientation transformations, interpolation, derivative matrices |
| 2 | `modules/mesh` | `fe::mesh` | 1 | meshes of any order and dimension (volumes, surfaces, curves), topology, colours, Gmsh, Medit, VTK and VTU files, extraction, extrusion, uniform and local refinement |
| 3 | `modules/space` | `fe::space` | 2 | function spaces on meshes, numbering, values on cells and facets, interpolation, derivative and trace matrices, hanging facets, product spaces |
| 4 | `modules/constraints` | `fe::constraints` | 3 | affine constraints on linear systems: Dirichlet, periodic, Floquet-Bloch and no-penetration conditions |
| 5 | `modules/assembly` | `fe::assembly` | 4 | forms and their assembly into matrices and right sides, in parallel, systems of several spaces, error norms, products without a matrix |
| `linalg` | `modules/linalg` | `fe::linalg` | base of 0 | dense, hierarchical (H-matrices), sparse and block matrices, in RAM or on disk; LU, Cholesky and LDL^T, dense and hierarchical; GMRES; files |
| `bem` | `modules/bem` | `fe::bem` | 5, `linalg` | boundary element methods in 2D and 3D: media, kernels (Laplace, Helmholtz, elasticity, Stokes, Maxwell and those of the user), operators, loop-star decompositions, ready-made acoustic and electromagnetic formulations, evaluation of the fields |

`fe::fe` links every module, and `<fe/fe.hpp>` includes everything. The user guide, in `docs/`, describes every public function with commented examples, and solves complete problems in its tutorials, some with finite elements only and the others with boundary elements only.

## Build and test

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

With a generator of one configuration, such as Makefiles or Ninja, the build is Release when no build type is given; add `-DCMAKE_BUILD_TYPE=Debug` to the first command for a Debug build, which is much slower.

The build needs CMake 3.25 and a C++17 compiler. CMake downloads GoogleTest, and Eigen 5.0.1 unless an Eigen 5 is installed. Nothing else is needed, and the options below add three optional dependencies.

| Option | Default | Effect |
|---|---|---|
| `FE_PRECOMPILED` | `ON` | the module libraries contain the `float`, `double` and complex instantiations, declared `extern template` in the headers; with `OFF` the templates are instantiated in the user's code, and the libraries only contain the non-template code and the quadrature tables |
| `FE_BUILD_TESTS` | `ON` at top level | builds the GoogleTest tests of each module |
| `FE_BUILD_EXAMPLES` | `ON` at top level | builds the programs of `examples/` (the snippets of the user guide), run by ctest as `UserGuide...Examples` |
| `FE_BUILD_DOCS` | `OFF` | target `fe_docs`, Doxygen documentation |
| `FE_ENABLE_REFERENCE` | `ON` | builds module 0 |
| `FE_ENABLE_ELEMENTS` | `ON` | builds module 1 (needs module 0) |
| `FE_ENABLE_MESH` | `ON` | builds module 2 (needs module 1) |
| `FE_ENABLE_SPACE` | `ON` | builds module 3 (needs module 2) |
| `FE_ENABLE_CONSTRAINTS` | `ON` | builds module 4 (needs module 3) |
| `FE_ENABLE_ASSEMBLY` | `ON` | builds module 5 (needs module 4) |
| `FE_ENABLE_LINALG` | `ON` | builds module `linalg` (needs module 0) |
| `FE_ENABLE_BEM` | `ON` | builds module `bem` (needs modules 5 and `linalg`) |
| `FE_USE_TBB` | `OFF` | runs the threads of `linalg` and `bem` on oneTBB instead of the framework's own pool |
| `FE_USE_LAPACK` | `OFF` | runs Eigen's dense kernels on a BLAS and LAPACK library; `BLA_VENDOR` chooses one, and MKL is accepted but never required (see `docs/linalg/index.md`) |
| `FE_USE_FFM` | `OFF` | adds the Fast Free Memory method to the evaluation of the fields of `bem`; needs the folder of openffm in `FE_FFM_DIR` (see `docs/bem/ffm.md`) |

In another project, after `cmake --install build --config Release --prefix <prefix>`, with `<prefix>` in `CMAKE_PREFIX_PATH`:

```cmake
find_package(FE REQUIRED COMPONENTS assembly bem)  # any of the modules; those they need come with them
target_link_libraries(app PRIVATE fe::assembly fe::bem)  # or fe::fe for every module
```

## Module `linalg` alone

The matrix formats and the solvers work without the rest of the framework. Copy the folder `modules/linalg`, and next to it a folder `reference` with four files of `modules/reference`, at the same places: `include/fe/reference/config.hpp`, `types.hpp` and `warning.hpp`, and `src/warning.cpp`. The folder `linalg` then builds alone, or with `add_subdirectory` in another project, with the target `fe::linalg`. It needs an installed Eigen 5.

## Quadrature tables

The tables in `modules/reference/src/tables/` are generated by `tools/quadrature/generate_tables.py` (Python standard library only), which checks every rule before writing it; building the C++ code does not need the script. Data sources and licences: `THIRD_PARTY_NOTICES.md`.
