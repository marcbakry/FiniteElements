# 40. Boundary element methods

!!! abstract "Module `bem`"

    The CMake target is `fe::bem`, and the headers are `fe/bem/*.hpp`, which `fe/bem/bem.hpp` and `fe/fe.hpp` include. The CMake option is `FE_ENABLE_BEM`, and the module needs module 5, [`assembly`](../assembly/index.md), and the module [`linalg`](../linalg/index.md). The examples of these pages are in `examples/user_guide_bem_examples.cpp`, which ctest runs as `UserGuideBemExamples`.

Module `bem` assembles boundary integral operators by the Galerkin method, in 2D (lines in the plane) and in 3D (surfaces in space), into the storages of module `linalg`. Its examples are in `examples/user_guide_bem_examples.cpp`. It works at three levels, which share the same classes:

- the hand-made operators, where you give a kernel, the spaces of the test and trial functions, the operators applied to them and the product between them (sections [40.2](media-models.md) to [40.5](more-kernels.md));
- the medium level, where you describe each block of a formulation on several interfaces, and the physical media give the kernels and the coefficients (sections [40.6](several-interfaces.md) and [40.7](loop-star.md));
- the ready-made formulations of acoustics and electromagnetism, with their sources ([section 40.8](formulations.md)).

Sections [40.9](post-processing.md) and [40.10](ffm.md) compute the fields everywhere once a problem is solved, [section 40.11](h-matrices.md) compresses the matrices, and [section 40.12](fem-coupling.md) couples boundary elements with finite elements. The systems are solved by the decompositions of module `linalg`, dense or hierarchical, or by GMRES. [Section 41](../tutorials/scattering/index.md) solves complete problems and compares them with exact solutions.

## 40.1 The module

```cpp
#include <fe/bem/bem.hpp>  // module bem; fe/fe.hpp includes it too
```

```cmake
target_link_libraries(my_target PRIVATE fe::bem)  # or fe::fe; it needs fe::assembly and fe::linalg
```

The module has ten public headers. `medium.hpp` and `model.hpp` hold the media and the models of [section 40.2](media-models.md), `kernels.hpp` the kernels of sections [40.3](kernels.md) and [40.5](more-kernels.md), `boundary_operator.hpp` and `assemble.hpp` the operators and their assembly of sections [40.4](boundary-operators.md), [40.6](several-interfaces.md) and [40.11](h-matrices.md), `loop_star.hpp` the decompositions of [section 40.7](loop-star.md), `sources.hpp`, `acoustic_formulation.hpp` and `maxwell_formulation.hpp` the ready-made formulations of [section 40.8](formulations.md), and `potential.hpp` the post-processing of sections [40.9](post-processing.md) and [40.10](ffm.md).

The option `FE_ENABLE_BEM` (ON) builds it, and needs `FE_ENABLE_ASSEMBLY` and `FE_ENABLE_LINALG`. The option `FE_USE_FFM` (OFF) adds the fast evaluation of [section 40.10](ffm.md), which needs the library openffm. Nothing else in the module uses this library.

### Conventions

The units are those of SI. The time convention is $e^{-i \omega t}$, so the outgoing Green function of the Helmholtz equation in 3D is $e^{i k r} / (4 \pi r)$, and a lossy medium has $\operatorname{Im} k > 0$. `T` (`float` or `double`) is the type of the geometry and of the spaces, which stay real; `Scalar` is `T` or `std::complex<T>`, the type of the matrices and of the kernels' values, as in module 5.

The operators, their assembly and the built-in kernels are precompiled for both values of `T`, both scalars, 2D and 3D, and the built-in media of real and complex coefficients.

### Errors

Invalid input throws `std::invalid_argument` with a message that starts with `fe: `, before anything is written. An Eigen matrix that does not fit in the memory budget throws `std::runtime_error` before it is allocated, as in module `linalg`.
