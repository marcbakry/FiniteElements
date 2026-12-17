# A Poisson problem

The last example combines the constraints with a function space of module 3. It solves

$$
-\Delta u = 0 \quad \text{in } \Omega, \qquad u = x^2 - y^2 + 1 \quad \text{on } \partial\Omega,
$$

on the unit square $\Omega$, cut into $2 \times 2$ quadrangles, with $Q_2$ elements. The exact solution is in the space, so the discrete solution is exact. The stiffness matrix is assembled densely, as in [tutorial 1](../tutorials/finite-elements/first-program.md), and the Dirichlet condition is built from `interpolate_boundary` ([Interpolation](../space/operations/interpolation.md)) and `boundary_dofs` ([Numbering](../space/numbering.md)):

```cpp
const fe::FunctionSpace<double, 2> space(mesh, fe::Family::Lagrange, 2);  // mesh: the 2 x 2 quadrangles
const fe::Index n = space.num_dofs();                                     // 25
const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = (x.row(0).array().square() - x.row(1).array().square() + 1).matrix();
};
fe::Matrix<double> A = assemble_stiffness(space);  // n x n, dense: the cell loop of tutorial 1
const fe::Vector<double> b = fe::Vector<double>::Zero(n);

// The boundary DOFs take the values of the interpolant of u.
fe::Vector<double> g = fe::Vector<double>::Zero(n);
fe::interpolate_boundary(space, exact, g);  // writes the boundary entries of g only
fe::AffineConstraints<double> dirichlet(n);
for (const fe::Index dof : space.boundary_dofs()) dirichlet.constrain(dof, g(dof));
dirichlet.close();  // 16 constrained DOFs, 9 free

// The reduced matrix is symmetric positive definite, so a Cholesky factorization solves the system.
const fe::Matrix<double> Ar = fe::reduce(dirichlet, A);
const fe::Vector<double> u = fe::expand(dirichlet, Ar.llt().solve(fe::reduce_rhs(dirichlet, A, b)));
// u equals fe::interpolate(space, exact) up to rounding (largest difference below 1e-12)
```

The loop over `boundary_dofs` works for every family: for $H(\mathrm{div})$ and $H(\mathrm{curl})$ spaces, `interpolate_boundary` gives the normal and tangential DOFs of the boundary, and the same loop constrains them. The section [Constraints from a function space](function-space.md) replaces the loop with one call of `constrain_trace`, which also takes the flux of an $H(\mathrm{div})$ space as a scalar.
