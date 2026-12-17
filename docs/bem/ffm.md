# Fast evaluation with the FFM

The dense [evaluation of the fields](post-processing.md) costs (number of points) $\times$ (number of cells), which becomes long for a fine cut through a fine mesh. The Fast Free Memory method (FFM) groups the points and the cells in boxes, computes the interactions of the boxes that are far from each other with few operations, and stores almost nothing. Its cost is nearly proportional to the number of points plus the number of cells. The framework runs it with the library openffm.

## Configuration

The method is an option of the framework, OFF by default. It needs a folder of openffm, whose headers are in `include/openffm`:

```powershell
cmake -S . -B build -DFE_USE_FFM=ON -DFE_FFM_DIR=D:/path/to/openffm
```

Without the option, CMake does not look for openffm, and nothing of it is compiled or linked. With the option, one source file of module `bem` includes its headers, so the programs that use the framework do not need openffm, even with an installed copy of the framework. They need OpenMP, on which openffm runs its threads, and `find_package(FE)` looks for it. When OpenMP is missing, openffm runs on one thread, and CMake gives a warning.

## Use

The dense sums remain the default, also in a framework built with the option. The method is chosen in each call by the options of the evaluation:

```cpp
// The rigid sphere of the post-processing example. A cut of 201 x 201 points through the ball and the water around it.
fe::PointMatrix<T, 3> cut(3, 201 * 201);
for (fe::Index j = 0; j < cut.cols(); ++j) cut.col(j) << 0.02 * double(j % 201) - 2, 0, 0.02 * double(j / 201) - 2;
fe::Matrix<C> dense(cut.cols(), 1), fast(cut.cols(), 1);
acoustics.pressure(x, cut, dense, evaluation);
evaluation.method = fe::Evaluation::ffm;  // to a tolerance of 1e-4
acoustics.pressure(x, cut, fast, evaluation);
// difference between the dense and the fast pressure: 2e-06 of the largest one
```

`fe::evaluate`, `fe::locate_media`, and the functions `pressure`, `fields` and `far_field` of the formulations take the same options. In a framework built without `FE_USE_FFM`, they throw `std::invalid_argument` with a message that names the option. They throw it too for a tolerance that is not between 0 and 1.

## What it computes

The method replaces the sums over the cells that are far from a point. The near and close cells keep the rules of the [dense evaluation](post-processing.md), so the values next to the interfaces and on them have the same accuracy as with the dense method. It knows the kernels of Laplace, Helmholtz and modified Helmholtz: their values, their double layers and their gradients. These kernels make the fields of all the ready-made formulations, for any orientation of the interfaces, any product and any kind of finite element, in 2D and in 3D, and the winding numbers of `locate_media`. The following cases stay dense, without a message, and give exactly the values of the dense method:

- The other kernels stay dense, such as those of elasticity and of Stokes flow, the dyadic function of Maxwell, the kernels of the user, and those of the far field. A potential may mix both kinds of kernels.
- The waves stay dense when the points and the cells together extend over more than about 3 wavelengths, or 18 times the decay length of a lossy or screened medium. Over such distances, openffm would interpolate the kernel with so many nodes that the dense sums are faster.

The waves of a medium without losses in 3D are the exception: for a tolerance of $10^{-4}$ or more, openffm expands them in plane waves, and they are fast at any frequency.
- The potentials with a rule of the user (`BemQuadrature::degree_rule`) stay dense.

## Tolerance

`tolerance` is the relative accuracy of each sum over all the points, $10^{-4}$ by default. In the tests, the largest difference with the dense values, relative to the largest value, is usually 10 times below the tolerance. A field made of several sums that cancel in part can lose this margin: the difference reached $1.1 \times 10^{-4}$ for the magnetic field of a smooth current, for a tolerance of $10^{-4}$.

The default rules of the cells have an accuracy of about $10^{-4}$ (see the table of the section [Post-processing](post-processing.md)), so the default tolerance is enough with them. For waves, a tolerance of $10^{-6}$ is several times slower, and any tolerance below $10^{-4}$ leaves the waves over more than 3 wavelengths to the dense sums. The function `locate_media` does not use the tolerance of the user, since it only has to tell 0 from 1.

## Cost

The following table gives the times, in seconds, for a cut of 202,500 points through a sphere of 32,768 triangles of order 2, on the machine of the tests with 8 threads. The sphere has a radius of 1, and the cut a side of 4.

| | Dense | FFM, 1e-4 | FFM, 1e-6 |
|---|---|---|---|
| double layer, $k = 4$ | 103 | 4.9 | 15 |
| double layer, $k = 30$ (19 wavelengths) | 106 | 20 | dense |
| $E$ and $H$ of a current, $k = 4$ | 294 | 14 | |
| `locate_media` | 61 | 2.4 | |

The method first prepares its boxes and their interactions, which takes about 1 s for a wave at $10^{-4}$ and several seconds at $10^{-6}$, whatever the number of points. So the dense method is faster for a few thousand points or a few hundred cells. This preparation is done once for all the right sides of a call. The results do not have the same bits for different numbers of threads, but agree within rounding.
