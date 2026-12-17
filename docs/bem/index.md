# Boundary element methods

!!! abstract "Module `bem`"

    The CMake target is `fe::bem`, and the headers are `fe/bem/*.hpp`, which `fe/bem/bem.hpp` and `fe/fe.hpp` include. The CMake option is `FE_ENABLE_BEM`, and the module needs module 5, [`assembly`](../assembly/index.md), and the module [`linalg`](../linalg/index.md). The examples of these pages are in `examples/user_guide_bem_examples.cpp`, which ctest runs as `UserGuideBemExamples`.

Module `bem` assembles boundary integral operators by the Galerkin method, in 2D (lines in the plane) and in 3D (surfaces in space), into the storages of module `linalg`. Its examples are in `examples/user_guide_bem_examples.cpp`. It works at three levels, which share the same classes:

- the hand-made operators, where you give a kernel, the spaces of the test and trial functions, the operators applied to them and the product between them (from [Media and models](media-models.md) to [More kernels](more-kernels.md));
- the medium level, where you describe each block of a formulation on several interfaces, and the physical media give the kernels and the coefficients ([Several interfaces](several-interfaces.md) and [Loop-star decompositions](loop-star.md));
- the ready-made formulations of acoustics and electromagnetism, with their sources ([Sources and ready-made formulations](formulations.md)).

The sections [Post-processing](post-processing.md) and [Fast evaluation with the FFM](ffm.md) compute the fields everywhere once a problem is solved, the section [H-matrices of operators](h-matrices.md) compresses the matrices, and the section [Coupling with finite elements](fem-coupling.md) couples boundary elements with finite elements. The systems are solved by the decompositions of module `linalg`, dense or hierarchical, or by GMRES. The [boundary element tutorials](../tutorials/boundary-elements/index.md) solve complete problems and compare them with exact solutions.

## The module

```cpp
#include <fe/bem/bem.hpp>  // module bem; fe/fe.hpp includes it too
```

```cmake
target_link_libraries(my_target PRIVATE fe::bem)  # or fe::fe; it needs fe::assembly and fe::linalg
```

The module has ten public headers. `medium.hpp` and `model.hpp` hold the [media and the models](media-models.md), `kernels.hpp` the [kernels](kernels.md) and the [other kernels](more-kernels.md), `boundary_operator.hpp` and `assemble.hpp` the [operators and their assembly](boundary-operators.md), also for [several interfaces](several-interfaces.md) and in [H-matrices](h-matrices.md), `loop_star.hpp` the [loop-star decompositions](loop-star.md), `sources.hpp`, `acoustic_formulation.hpp` and `maxwell_formulation.hpp` the [ready-made formulations](formulations.md), and `potential.hpp` the [post-processing](post-processing.md), with its [fast evaluation](ffm.md).

The option `FE_ENABLE_BEM` (ON) builds it, and needs `FE_ENABLE_ASSEMBLY` and `FE_ENABLE_LINALG`. The option `FE_USE_FFM` (OFF) adds the [fast evaluation with the FFM](ffm.md), which needs the library openffm. Nothing else in the module uses this library.

### Conventions

The units are those of SI. The time convention is $e^{-i \omega t}$, so the outgoing Green function of the Helmholtz equation in 3D is $e^{i k r} / (4 \pi r)$, and a lossy medium has $\operatorname{Im} k > 0$. `T` (`float` or `double`) is the type of the geometry and of the spaces, which stay real; `Scalar` is `T` or `std::complex<T>`, the type of the matrices and of the kernels' values, as in module 5.

The operators, their assembly and the built-in kernels are precompiled for both values of `T`, both scalars, 2D and 3D, and the built-in media of real and complex coefficients.

### Errors

Invalid input throws `std::invalid_argument` with a message that starts with `fe: `, before anything is written. An Eigen matrix that does not fit in the memory budget throws `std::runtime_error` before it is allocated, as in module `linalg`.
