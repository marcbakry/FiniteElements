# User guide

FE is a C++17 framework for finite elements and boundary elements. This guide describes the public functions of its modules. Each section says what a function does, what it returns, and how to use it, with commented code.

## Where to start

- [Installation](getting-started/installation.md) explains how to build the framework and how to use it in a program.
- [Section 26](tutorials/first-program.md) is a first complete program, which solves a Poisson problem.
- The [tutorials](tutorials/index.md) solve complete problems and compare the results with exact solutions.
- [Notations](getting-started/notations.md) defines the symbols and the words of the guide.

## The modules

Each module has its own tab at the top of the page. A module uses only the modules that it needs, and everything is in the namespace `fe`.

| Module | CMake target | Content |
|---|---|---|
| 0, [`reference`](reference/index.md) | `fe::reference` | reference elements, orientation, quadrature, polynomials |
| 1, [`elements`](elements/index.md) | `fe::elements` | finite elements |
| 2, [`mesh`](mesh/index.md) | `fe::mesh` | meshes |
| 3, [`space`](space/index.md) | `fe::space` | function spaces on meshes |
| 4, [`constraints`](constraints/index.md) | `fe::constraints` | affine constraints on linear systems |
| 5, [`assembly`](assembly/index.md) | `fe::assembly` | forms and their assembly into matrices and right sides |
| [`linalg`](linalg/index.md) | `fe::linalg` | matrix formats and solvers |
| [`bem`](bem/index.md) | `fe::bem` | boundary element methods |

## The examples

All the snippets are in the programs of the folder `examples`, which are built with the project (option `FE_BUILD_EXAMPLES`) and run by ctest. Each program also needs the option of its module.

| Sections | Program | Option | Name in ctest |
|---|---|---|---|
| [1](getting-started/index.md) to [13](getting-started/warnings.md) | `user_guide_examples.cpp` | | `UserGuideExamples` |
| [14](mesh/index.md) to [24](tutorials/using-the-pieces.md) | `user_guide_mesh_examples.cpp` | `FE_ENABLE_MESH` | `UserGuideMeshExamples` |
| [25](space/index.md) to [34](space/prisms-pyramids/index.md) | `user_guide_space_examples.cpp` | `FE_ENABLE_SPACE` | `UserGuideSpaceExamples` |
| [35.1](constraints/definition.md) to [35.10](constraints/complex.md) | `user_guide_constraints_examples.cpp` | `FE_ENABLE_CONSTRAINTS` | `UserGuideConstraintsExamples` |
| [35.11](constraints/products.md) and [36](space/products/index.md) | `user_guide_product_examples.cpp` | `FE_ENABLE_CONSTRAINTS` | `UserGuideProductExamples` |
| [37](assembly/index.md) | `user_guide_assembly_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuideAssemblyExamples` |
| [38](tutorials/finite-elements/index.md) | `user_guide_convergence_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuideConvergenceExamples` |
| [39](linalg/index.md) | `user_guide_linalg_examples.cpp` | `FE_ENABLE_LINALG` | `UserGuideLinalgExamples` |
| [40](bem/index.md) | `user_guide_bem_examples.cpp` | `FE_ENABLE_BEM` | `UserGuideBemExamples` |
| [41](tutorials/scattering/index.md) | `user_guide_scattering_examples.cpp` | `FE_ENABLE_BEM` | `UserGuideScatteringExamples` |

The last eight programs also check the results they print, so ctest fails if one changes. The values in the comments are the results the programs print. When you change a snippet here, change it there too.
