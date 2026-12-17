# Tutorial 4: Helmholtz with Floquet-Bloch periodicity

The plane wave

$$
u = e^{i (k_x x + k_y y)}, \qquad k_x = \kappa \cos \frac{\pi}{3}, \qquad k_y = \kappa \sin \frac{\pi}{3}, \qquad \kappa = 6,
$$

solves the Helmholtz equation $-\Delta u - \kappa^2 u = 0$. On the unit square $\Omega$, it satisfies three conditions.

- The Floquet-Bloch condition $u(1, y) = e^{i k_x} \, u(0, y)$ ties the side $x = 1$ to the side $x = 0$.
- The impedance condition $\partial u / \partial n - i \kappa u = g$ holds on the side $y = 1$, with $g = i (k_y - \kappa) \, u$.
- The flux condition $\partial u / \partial n = h$ holds on the side $y = 0$, with $h = -i k_y u$.

The weak form is the following. The function $u$ satisfies the Floquet-Bloch condition, and

$$
\int_\Omega \nabla u \cdot \nabla v - \kappa^2 \int_\Omega u \, v - i \kappa \int_{y = 1} u \, v
= \int_{y = 1} g \, v + \int_{y = 0} h \, v
$$

for every $v$ such that $v(1, y) = e^{-i k_x} \, v(0, y)$, for which the terms of the two periodic sides cancel.

The impedance is a boundary term of the bilinear form, and the data $g$ and $h$ are boundary terms of the linear form. The periodic sides need no term, since the constraints tie them ([Constraints during assembly](../../assembly/constraints.md)). The functions `wave`, `impedance` and `incident` write $u$, $g$ and $h$ as complex values, and `shift` maps $x = 1$ onto $x = 0$:

```cpp
using C = std::complex<double>;
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);

// grad u . grad v - kappa^2 u v in the square, and - i kappa u v on y = 1
auto a = fe::bilinear_form<C>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh)
    .add(fe::Operator::value, fe::Operator::value, mesh, C(-kappa * kappa))
    .add(fe::Operator::value, fe::Operator::value, gamma, C(0, -kappa), {3});
auto l = fe::linear_form<C>(V, 6);
l.add(fe::Operator::value, gamma, impedance, {3}).add(fe::Operator::value, gamma, incident, {1});

// u(1, y) = exp(i kx) u(0, y)
fe::AffineConstraints<C> bloch(V.num_dofs());
fe::constrain_periodic(bloch, V, {2}, {4}, shift, std::polar(1.0, kx));
bloch.close();

Eigen::SparseMatrix<C> A;
fe::Matrix<C> B;
fe::assemble(a, l, bloch, fe::ConstraintMethod::elimination, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<C>> lu(A);  // complex symmetric, not Hermitian
fe::Matrix<C> X = lu.solve(B);
fe::distribute(bloch, X);  // the DOFs on x = 1 from their partners on x = 0

const double l2 = fe::error_norm(V, X.col(0), fe::Operator::value, mesh, wave, 8);  // the complex u_h, without copy
// orders 3.31, 3.19 and 3.06 in L2
```

The space is real and the coefficients are complex. The function `error_norm` reads the column of $X$ through a view and integrates the squared modulus of the complex difference, so the solution is measured as a whole. The orders tend to 3, the order of $P_2$ in $L^2$, from above. On the coarse meshes, the dispersion error, the lag of the phase of the discrete wave, still counts, and it decreases as $h^4$ in $P_2$. The error on the finest mesh is $5.76 \times 10^{-5}$. The elimination keeps the numbering of the space, and `distribute` gives the DOFs on $x = 1$ their values from their partners on $x = 0$.
