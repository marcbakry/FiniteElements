# Finite element tutorials

These ten tutorials use finite elements only.

The first two show how a program works. [Tutorial 1](first-program.md) writes a complete solver with function spaces, with the loops over the cells written by hand. [Tutorial 2](using-the-pieces.md) goes one level lower, and shows what the function spaces do for you.

The next six solve six problems with [affine constraints](../../constraints/index.md), [product spaces](../../space/products/index.md) and [forms](../../assembly/index.md), each on a sequence of meshes, and compare the discrete solutions with exact solutions. Only the second problem of tutorial 3 has no exact solution. They are the following:

- [Tutorial 3](poisson.md) solves the Poisson problem, and then a second problem with a variable matrix-valued coefficient.
- [Tutorial 4](helmholtz-floquet-bloch.md) solves the Helmholtz equation with a Floquet-Bloch condition.
- [Tutorial 5](stokes.md) solves the Stokes problem as one matrix and from its blocks.
- [Tutorial 6](anisotropic-elasticity.md) computes the displacement of an orthotropic elastic cube.
- [Tutorial 7](mixed-poisson.md) solves the mixed form of the Poisson problem.
- [Tutorial 8](boundary-multiplier.md) solves the Poisson problem with a multiplier on the boundary.

[Tutorial 9](pml-lens.md) focuses a wave with a lens, for the Helmholtz equation and then for the curl-curl equation, in a square surrounded by perfectly matched layers. It has its own mesh and its own complete program, `examples/user_guide_pml_examples.cpp`, run by ctest as `UserGuidePmlExamples`. [Tutorial 10](pml-time-domain.md) solves the same problem in the time domain, for a pulse, with an Euler scheme and the program `examples/user_guide_pml_time_examples.cpp`, run by ctest as `UserGuidePmlTimeExamples`. The rest of this page is about tutorials 3 to 8.

The meshes of tutorials 3 to 8 are those of the helper `square(k, shape)` of the section [Product spaces](../../space/products/index.md), the unit square cut into $k \times k$ squares and each square into two triangles, with $k = 4$, 8, 16 and 32, and its sides have the colours of the section [Constraints from a function space](../../constraints/function-space.md): 1 on $y = 0$, 2 on $x = 1$, 3 on $y = 1$ and 4 on $x = 0$. The elastic cube uses $k \times k \times k$ hexahedra.

Each program prints the error on each mesh and the order of convergence between a mesh and the one before, which is $\log_2$ of the ratio of the two errors since $h$ is halved. The orders are those that the theory predicts. The examples are in `examples/user_guide_convergence_examples.cpp`, run by ctest as `UserGuideConvergenceExamples`, which checks every order. The whole program takes about one second in Release.

## Errors

Each program of tutorials 3 to 8 measures the errors of its solution with `fe::error_norm` ([Error norms](../../assembly/error-norms.md)): the $L^2$ norm, and for the Poisson problem the $H^1$ seminorm, the same norm of the gradient:

$$
\|u_h - u\|_{L^2} = \left( \int_\Omega |u_h - u|^2 \right)^{1/2}, \qquad
|u_h - u|_{H^1} = \|\nabla u_h - \nabla u\|_{L^2}.
$$

Each error takes one call, on a space, on a field of a product or on a member of a system, and a complex solution is measured as a whole. The rules have a degree above that of the forms, so that they integrate the squared error, which is not a polynomial, with an error far below the one they measure. The functions integrate the squared difference itself, so they also measure the error of an exact solution, a rounding error, as [tutorial 6](anisotropic-elasticity.md) does.
