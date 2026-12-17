# Taylor-Hood

The Stokes problem

$$
-\Delta u + \nabla p = f, \qquad \operatorname{div} u = 0
$$

is solved with $P_2$ for the velocity and $P_1$ for the pressure on the unit square cut into 32 triangles. The exact solution $u = (y^2, x^2)$, $p = x + y$ lies in $P_2 \times P_1$, with $f = (-1, -1)$, so the discrete solution is exact. The weak form is

$$
\int_\Omega \Big( \sum_a \nabla u_a \cdot \nabla v_a - p \operatorname{div} v - q \operatorname{div} u \Big) = \int_\Omega f \cdot v
$$

for every $v$ and $q$, where the sum runs over the components $a$. For the test functions of copy $a$ of the velocity and the trial functions of the pressure, $\operatorname{div} v$ is column $a$ of the gradients, which gives the blocks of the cell matrix:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 25 DOFs
const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});      // 187 DOFs: u_x, u_y, p
const int velocity = 0, pressure = 1;

std::vector<Eigen::Triplet<double>> entries;
fe::Vector<double> b = fe::Vector<double>::Zero(product.num_dofs());
fe::ProductValues<double, 2> values(product);
fe::Matrix<double> K;
fe::Vector<double> F;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 4));
  const fe::CellValues<double, 2>& v = values.field(velocity);
  const fe::CellValues<double, 2>& p = values.field(pressure);
  const int n = v.size(), m = p.size(), rp = values.row(pressure);
  const auto G = v.grad_bf();
  const auto B = v.bf();
  const auto P = p.bf();
  K.setZero(values.size(), values.size());
  F.setZero(values.size());
  for (int q = 0; q < v.num_points(); ++q) {
    const double w = v.weights()(q);
    for (int a = 0; a < 2; ++a) {
      const int ra = values.row(velocity, a);
      K.block(ra, ra, n, n) += w * G[q] * G[q].transpose();          // grad(u_a) . grad(v_a)
      K.block(ra, rp, n, m) -= w * G[q].col(a) * P[q].transpose();   // -p div(v)
      K.block(rp, ra, m, n) -= w * P[q] * G[q].col(a).transpose();   // -q div(u)
      F.segment(ra, n) -= w * B[q].col(0);                           // f_a = -1
    }
  }
  scatter(K, values.dofs(), entries);
  for (int i = 0; i < values.size(); ++i) b(values.dofs()[i]) += F(i);
}
Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
A.setFromTriplets(entries.begin(), entries.end());
```

By component, copy $c$ of the velocity occupies the DOFs from `product.dof(velocity, c, 0)` to that DOF plus the number of DOFs of $P_2$, minus 1, in the order of $P_2$. The functions of the section [Constraints from a function space](../../constraints/function-space.md) take this first DOF as their last argument, so they set the Dirichlet conditions of each component. The pressure is defined up to a constant, which the value at the DOF at (0, 0) fixes:

```cpp
fe::AffineConstraints<double> constraints(product.num_dofs());
fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
}, {}, product.dof(velocity, 0, 0));
fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
  g = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
}, {}, product.dof(velocity, 1, 0));
const fe::PointMatrix<double, 2> points = p1.dof_points();
for (fe::Index j = 0; j < p1.num_dofs(); ++j)
  if (points.col(j).norm() == 0) constraints.constrain(product.dof(pressure, 0, j), 0.0);  // p(0, 0) = 0
constraints.close();  // 65 constrained DOFs: 32 per component, and the pressure

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // symmetric, indefinite
const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
const fe::Vector<double> x = fe::expand(constraints, lu.solve(fe::reduce_rhs(constraints, A, b)));
```

The largest difference with the exact solution interpolated into the product is $9.9 \times 10^{-15}$ on the velocity and $1.6 \times 10^{-12}$ on the pressure, which the indefinite system determines less accurately. Both are rounding errors.

This shortcut needs the numbering by component, where a copy is a contiguous range. The versions of the section [Constraints on the fields of a product](../../constraints/products.md) take the field and the copy instead, and work in any numbering: `fe::constrain_trace(constraints, product, velocity, fe::all_copies, f)`, with $f$ writing $u_x$ and $u_y$, replaces the two calls. The section [Elasticity](elasticity.md) also sets the conditions of a product in any numbering, through `dof`.
