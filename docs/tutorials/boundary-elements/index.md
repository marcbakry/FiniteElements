# Boundary element tutorials

These four tutorials use boundary elements only. They solve four scattering problems with the modules [`linalg`](../../linalg/index.md) and [`bem`](../../bem/index.md), each on a sequence of meshes, and compare the results with exact series. They are the following:

- [Tutorial 10](rigid-sphere.md) computes the sound around a rigid sphere in water.
- [Tutorial 11](coated-rod.md) computes the sound around a coated rod in 2D.
- [Tutorial 12](glass-sphere.md) computes the wave scattered by a sphere of glass.
- [Tutorial 13](coated-conductor.md) computes the wave scattered by a conductor with an absorbing coat, lit by 16 waves.

The spheres are those of the module [`bem`](../../bem/index.md), made of curved triangles of order 2, and the rod is made of curved lines of order 3. Each refinement divides the size $h$ of the cells by 2, so the order of convergence between two meshes is $\log_2$ of the ratio of their errors. The examples are in `examples/user_guide_scattering_examples.cpp`, run by ctest as `UserGuideScatteringExamples`, which checks the orders. The whole program takes about 20 seconds in Release on 8 threads.

The errors on the interfaces are norms in $L^2$, computed by `fe::error_norm` ([Error norms](../../assembly/error-norms.md)), which takes a space on a surface as it takes a space in a volume. The norms of the exact solutions are given next to the tables. The errors of the far fields are the largest ones over 37 directions, from that of the wave to the opposite one.

The exact solutions are series of Bessel functions and of spherical harmonics, the Mie series in electromagnetism. They are those of the tests of module `bem`, in the headers `layered_acoustics.hpp` and `layered_sphere.hpp` of `modules/bem/tests`. The objects `series` of the tutorials hold them. `max_threads` is the number of threads of the program, the number of hardware threads of the machine and at most 8.

## What to expect

The matrices of the Galerkin method give the traces on the interfaces with the accuracy of the best approximation in their spaces, up to a constant: the order is $p + 1$ for the pressure in $P_p$, $p$ for its normal derivative in DG of order $p - 1$, and $k + 1$ for the currents in $\mathrm{RT}_k$. The fields away from the interfaces, and the far fields, are integrals of these traces against smooth functions. They converge twice as fast as the error in the norm of the energy: the order is $2 p + 1$ for $P_p$ and $2 k + 3$ for $\mathrm{RT}_k$, as long as the cells follow the surface well enough. The measures of the tutorials give 3 for $P_1$ and for $\mathrm{RT}_0$, and 4 for $P_2$ and $\mathrm{RT}_1$, whose order is limited by the cells of order 2.

On cells of order 4, with finer rules, the last orders of $P_2$ and $\mathrm{RT}_1$ are 4.5 and 4.7, on their way to 5. A far field is therefore accurate on a mesh where the traces are still coarse.
