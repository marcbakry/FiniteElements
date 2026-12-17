# 38. Complete examples

This section solves six problems with the functions of sections [35](../../constraints/index.md) to [37](../../assembly/index.md), each on a sequence of meshes, and compares the discrete solutions with exact solutions.

The problems are the Poisson problem, the Helmholtz equation with a Floquet-Bloch condition, the Stokes problem solved as one matrix and from its blocks, an orthotropic elastic cube, the mixed form of the Poisson problem, and the Poisson problem with a multiplier on the boundary. The meshes are those of the helper `square(k, shape)` of [section 36](../../space/products/index.md), the unit square cut into $k \times k$ squares and each square into two triangles, with $k = 4$, 8, 16 and 32, and its sides have the colours of [section 35.8](../../constraints/function-space.md): 1 on $y = 0$, 2 on $x = 1$, 3 on $y = 1$ and 4 on $x = 0$. The elastic cube uses $k \times k \times k$ hexahedra.

Each program prints the error on each mesh and the order of convergence between a mesh and the one before, which is $\log_2$ of the ratio of the two errors since $h$ is halved. The orders are those that the theory predicts. The examples are in `examples/user_guide_convergence_examples.cpp`, run by ctest as `UserGuideConvergenceExamples`, which checks every order. The whole program takes about one second in Release.

## 38.1 Errors

Each program measures the errors of its solution with `fe::error_norm` ([section 37.11](../../assembly/error-norms.md)): the $L^2$ norm, and for the Poisson problem the $H^1$ seminorm, the same norm of the gradient:

$$
\|u_h - u\|_{L^2} = \left( \int_\Omega |u_h - u|^2 \right)^{1/2}, \qquad
|u_h - u|_{H^1} = \|\nabla u_h - \nabla u\|_{L^2}.
$$

Each error takes one call, on a space, on a field of a product or on a member of a system, and a complex solution is measured as a whole. The rules have a degree above that of the forms, so that they integrate the squared error, which is not a polynomial, with an error far below the one they measure. The functions integrate the squared difference itself, so they also measure the error of an exact solution, a rounding error, as [section 38.5](anisotropic-elasticity.md) does.
