# User guide

FE is a C++17 framework for finite elements and boundary elements. This guide describes the public functions of its modules. Each section says what a function does, what it returns, and how to use it, with commented code.

## Where to start

- [Installation](getting-started/installation.md) explains how to build the framework and how to use it in a program.
- [Tutorial 1](tutorials/finite-elements/first-program.md) is a first complete program, which solves a Poisson problem.
- The [tutorials](tutorials/index.md) solve complete problems and compare the results with exact solutions. Some use [finite elements only](tutorials/finite-elements/index.md), and the others [boundary elements only](tutorials/boundary-elements/index.md).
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

| Pages | Program | Option | Name in ctest |
|---|---|---|---|
| [Getting started](getting-started/index.md), [`reference`](reference/index.md) and [`elements`](elements/index.md) | `user_guide_examples.cpp` | | `UserGuideExamples` |
| [`mesh`](mesh/index.md) and [tutorial 2](tutorials/finite-elements/using-the-pieces.md) | `user_guide_mesh_examples.cpp` | `FE_ENABLE_MESH` | `UserGuideMeshExamples` |
| [`space`](space/index.md) and [tutorial 1](tutorials/finite-elements/first-program.md) | `user_guide_space_examples.cpp` | `FE_ENABLE_SPACE` | `UserGuideSpaceExamples` |
| [`constraints`](constraints/index.md) | `user_guide_constraints_examples.cpp` | `FE_ENABLE_CONSTRAINTS` | `UserGuideConstraintsExamples` |
| [Product spaces](space/products/index.md) and [Constraints on the fields of a product](constraints/products.md) | `user_guide_product_examples.cpp` | `FE_ENABLE_CONSTRAINTS` | `UserGuideProductExamples` |
| [`assembly`](assembly/index.md) | `user_guide_assembly_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuideAssemblyExamples` |
| [Tutorials 3 to 8](tutorials/finite-elements/index.md) | `user_guide_convergence_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuideConvergenceExamples` |
| [Tutorial 9](tutorials/finite-elements/pml-lens.md) | `user_guide_pml_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuidePmlExamples` |
| [Tutorial 10](tutorials/finite-elements/pml-time-domain.md) | `user_guide_pml_time_examples.cpp` | `FE_ENABLE_ASSEMBLY` | `UserGuidePmlTimeExamples` |
| [`linalg`](linalg/index.md) | `user_guide_linalg_examples.cpp` | `FE_ENABLE_LINALG` | `UserGuideLinalgExamples` |
| [`bem`](bem/index.md) | `user_guide_bem_examples.cpp` | `FE_ENABLE_BEM` | `UserGuideBemExamples` |
| [Tutorials 11 to 14](tutorials/boundary-elements/index.md) | `user_guide_scattering_examples.cpp` | `FE_ENABLE_BEM` | `UserGuideScatteringExamples` |

The last ten programs also check the results they print, so ctest fails if one changes. The values in the comments are the results the programs print. When you change a snippet here, change it there too.
