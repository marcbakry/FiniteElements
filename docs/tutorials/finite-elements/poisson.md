# Tutorial 3: Poisson

The problem is

$$
-\Delta u = f \quad \text{in } \Omega, \qquad
\frac{\partial u}{\partial n} = g \quad \text{on the side } x = 1, \qquad
u = u_D \quad \text{on the other sides},
$$

on the unit square $\Omega$. The exact solution is $u = e^x \sin(\pi y)$, with $f = (\pi^2 - 1) \, u$. On the side $x = 1$, the normal derivative of this $u$ is $u$ itself, so $g = u$, and $u_D$ is the trace of $u$.

The weak form is the following. The function $u$ takes the values $u_D$ on the three sides other than $x = 1$, and

$$
\int_\Omega \nabla u \cdot \nabla v = \int_\Omega f \, v + \int_{x = 1} g \, v
$$

for every $v$ that vanishes on these three sides.

The side $x = 1$ has the colour 2. Its Neumann condition is a term of the linear form on the boundary mesh ([Integration meshes](../../assembly/integration-meshes.md)). The three other sides have $u$ given, by constraints applied during assembly ([Constraints during assembly](../../assembly/constraints.md)). The functions `exact`, `gradient` and `source` write $u$, $\nabla u$ and $f$:

```cpp
const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);       // k = 4, 8, 16 and 32
const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, p);  // p = 1 and 2

auto a = fe::bilinear_form<double>(V, V, 2 * p + 2);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto l = fe::linear_form<double>(V, 2 * p + 2);
l.add(fe::Operator::value, mesh, source).add(fe::Operator::value, gamma, exact, {2});  // du/dn = u on x = 1

fe::AffineConstraints<double> constraints(V.num_dofs());
fe::constrain_trace(constraints, V, exact, {1, 3, 4});  // u on the other sides
constraints.close();
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
const fe::Vector<double> u = fe::expand(constraints, ldlt.solve(B));

const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 2 * p + 4);
const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 2 * p + 4);
// P1: orders 1.96, 1.99 and 2.00 in L2, and 0.98, 0.99 and 1.00 in H1
// P2: orders 2.97, 2.98 and 2.99 in L2, and 1.97, 1.98 and 1.99 in H1
```

The orders are $p + 1$ in $L^2$ and $p$ in $H^1$, as the theory predicts for a smooth solution. On the finest mesh, the errors are $1.42 \times 10^{-3}$ in $L^2$ and $1.34 \times 10^{-1}$ in $H^1$ for $P_1$, and $7.56 \times 10^{-6}$ and $1.71 \times 10^{-3}$ for $P_2$. The forms have the degree $2 p + 2$, which integrates the stiffness exactly and the data with an error far below that of the discretisation. The errors use the degree $2 p + 4$.
