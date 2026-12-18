# Tutorial 3: Poisson

This tutorial solves two problems on the unit square $\Omega$. The first one has a constant coefficient and an exact solution, which gives the errors. The second one has a coefficient that is a matrix and varies in the square, and no exact solution.

## A constant coefficient

The problem is

$$
-\Delta u = f \quad \text{in } \Omega, \qquad
\frac{\partial u}{\partial n} = g \quad \text{on the side } x = 1, \qquad
u = u_D \quad \text{on the other sides}.
$$

The exact solution is $u = e^x \sin(\pi y)$, with $f = (\pi^2 - 1) \, u$. On the side $x = 1$, the normal derivative of this $u$ is $u$ itself, so $g = u$, and $u_D$ is the trace of $u$.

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

## A variable matrix-valued coefficient

The second problem is the heat equation in a plate reinforced by fibres, which conducts heat better along the fibres than across them:

$$
-\operatorname{div}(K \nabla u) = 1 \quad \text{in } \Omega, \qquad
(K \nabla u) \cdot n = 0 \quad \text{on the side } x = 1, \qquad
u = 0 \quad \text{on the other sides}.
$$

The conductivity $K(x)$ is a symmetric $2 \times 2$ matrix, equal to 10 along the direction $t$ of the fibres and to 1 across it. The fibres turn with $x$, from horizontal on the side $x = 0$ to vertical on the side $x = 1$:

$$
K = 10 \, t \, t^T + (I - t \, t^T), \qquad
t = \begin{pmatrix} \cos \theta \\ \sin \theta \end{pmatrix}, \qquad
\theta = \frac{\pi}{2} x.
$$

The weak form is the following. The function $u$ vanishes on the three sides other than $x = 1$, and

$$
\int_\Omega (\nabla v)^T K \, \nabla u = \int_\Omega v
$$

for every $v$ that vanishes on these three sides. The side $x = 1$ is insulated, so it adds no term. A given flux $(K \nabla u) \cdot n = g$ would add the same term as in the first problem, the integral of $g \, v$ on this side.

The coefficient is a function that writes the matrix $K$ at each quadrature point, one column of `k` per point, with the four entries in column-major order ([Materials](../../assembly/materials.md)):

```cpp
const auto conductivity = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> k) {  // k: 4 rows, K column by column
  for (fe::Index q = 0; q < x.cols(); ++q) {
    const double theta = pi / 2 * x(0, q);
    const Eigen::Vector2d t(std::cos(theta), std::sin(theta));  // the direction of the fibres
    const Eigen::Matrix2d K = 10 * t * t.transpose() + (Eigen::Matrix2d::Identity() - t * t.transpose());
    k.col(q) = K.reshaped();
  }
};
```

The program is that of the first problem, and only the data change. The bilinear form receives the coefficient wrapped in `fe::tensor`, which says that the function writes a full matrix. Without it, a term between two gradients expects one row, a scalar coefficient. The function `constrain_trace` without data sets $u$ to 0:

```cpp
const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);  // k = 4, 8, 16 and 32
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);

auto a = fe::bilinear_form<double>(V, V, 6);
a.add(fe::Operator::grad, fe::Operator::grad, mesh, fe::tensor(conductivity));
auto l = fe::linear_form<double>(V, 6);
l.add(fe::Operator::value, mesh, 1.0);  // f = 1; nothing for K grad u . n = 0 on x = 1

fe::AffineConstraints<double> constraints(V.num_dofs());
fe::constrain_trace(constraints, V, {1, 3, 4});  // u = 0 on the other sides
constraints.close();
Eigen::SparseMatrix<double> A;
fe::Matrix<double> B;
fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
const fe::Vector<double> free = ldlt.solve(B);
const fe::Vector<double> u = fe::expand(constraints, free);

const double integral = B.col(0).dot(free);  // the integral of f u, here that of u
const fe::Matrix<double> at_nodes = fe::node_values(V, u);
fe::write_mesh(mesh, "guide_fibres_" + std::to_string(k) + ".vtu", {{"u", at_nodes}});
// k =  4: integral of u 0.00805386
// k =  8: integral of u 0.00808610, increase 3.22e-05
// k = 16: integral of u 0.00809177, increase 5.67e-06
// k = 32: integral of u 0.00809251, increase 7.38e-07
```

The matrix $K$ is symmetric and positive definite at each point, so the matrix $A$ is too, and the Cholesky factorization still applies. A coefficient that is not symmetric needs `Eigen::SparseLU` instead. The entries of $K$ are not polynomials, so the rule of degree 6 no longer integrates the stiffness exactly, but its error stays far below that of the discretisation.

This problem has no known exact solution, so the program follows the integral of $u$ from mesh to mesh. Since $f = 1$ and $u_h$ vanishes where $u$ is given, this integral is also the energy $\int_\Omega (\nabla u_h)^T K \, \nabla u_h$. The meshes are nested, so it increases towards its limit, up to the error of the quadrature, and the fall of the increases shows the convergence.

Each mesh also gives a file for ParaView, with the values of $u$ at the vertices ([Visualisation](../../space/operations/visualisation.md)). The fibres break the symmetry of the plate about the line $y = 1/2$: on the finest mesh, $u$ is 0.01355 at $(0.5, 0.25)$ and 0.00976 at $(0.5, 0.75)$. The two values would be equal with a scalar coefficient that depends on $x$ only.
