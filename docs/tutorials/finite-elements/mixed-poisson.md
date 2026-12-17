# Tutorial 7: Mixed Poisson

The mixed form of the problem of [tutorial 3](poisson.md) has the unknowns $\sigma = -\nabla u$ and $u$, with $u = u_D$ given on the whole boundary. The weak form is

$$
\begin{aligned}
\int_\Omega \sigma \cdot \tau - \int_\Omega u \operatorname{div} \tau &= -\int_{\partial\Omega} u_D \, \tau \cdot n && \text{for every } \tau, \\
\int_\Omega \operatorname{div} \sigma \, v &= \int_\Omega f \, v && \text{for every } v.
\end{aligned}
$$

The condition on $u$ is natural in this form: it is the term on the boundary, which belongs to the linear form on the boundary mesh. The product and the forms are those of the section [Integration meshes](../../assembly/integration-meshes.md), with the data of [tutorial 3](poisson.md). The functions `flux` and `minus_exact` write $\sigma$ and $-u$:

```cpp
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u

// (sigma, tau) - (u, div tau) = -<u_D, tau . n> and (div sigma, v) = (f, v)
auto a = fe::bilinear_form<double>(mixed, mixed, 6);
a.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
    .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
    .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
auto l = fe::linear_form<double>(mixed, 6);
l.add(1, fe::Operator::value, mesh, source).add(0, fe::Operator::normal_component, gamma, minus_exact);

Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, A, B);
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
const fe::Vector<double> x = lu.solve(B);

const double sigma_l2 = fe::error_norm(mixed, x, 0, fe::Operator::value, mesh, flux, 8);
const double u_l2 = fe::error_norm(mixed, x, 1, fe::Operator::value, mesh, exact, 8);
// orders 1.95, 1.98 and 1.99 for sigma, and 2.00, 2.00 and 2.00 for u, in L2
```

$\mathrm{RT}_1$ holds the vector fields of $P_1$, and $\mathrm{DG}_1$ the functions of $P_1$, so both orders are 2. On the finest mesh, the errors are $1.45 \times 10^{-3}$ for $\sigma$ and $3.82 \times 10^{-4}$ for $u$. No constraint is needed, since the boundary condition is in the forms.
