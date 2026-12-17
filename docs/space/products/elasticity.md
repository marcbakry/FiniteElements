# Elasticity

Linear elasticity seeks the displacement $u$ with

$$
-\operatorname{div} \sigma(u) = f, \qquad \sigma(u) = \lambda \operatorname{div}(u) \, I + 2 \mu \, \varepsilon(u),
$$

where $\varepsilon(u)$ is the symmetric part of $\nabla u$. Its weak form is

$$
\int_\Omega \left( \lambda \operatorname{div} u \operatorname{div} v + 2 \mu \, \varepsilon(u) : \varepsilon(v) \right) = \int_\Omega f \cdot v.
$$

Let $G$ be the gradients of the space. For the test function $i$ of copy $a$ and the trial function $j$ of copy $d$, the entry is the integral of

$$
\lambda \, G_{i,a} G_{j,d} + \mu \, G_{i,d} G_{j,a} + \delta_{ad} \, \mu \, G_{i,:} \cdot G_{j,:},
$$

where $\delta_{ad}$ is 1 when $a = d$ and 0 otherwise. So the block $(a, d)$ of the cell matrix is:

```cpp
const fe::ProductSpace<double, 2> product({{&q2, 2}}, fe::Numbering::by_node);
// ... for each cell, each point q of weight w, and the copies a and d:
const int ra = values.row(0, a), rd = values.row(0, d);
K.block(ra, rd, n, n) += w * (lambda * G[q].col(a) * G[q].col(d).transpose() +
                              mu * G[q].col(d) * G[q].col(a).transpose());
if (a == d) K.block(ra, rd, n, n) += w * mu * G[q] * G[q].transpose();
```

The example takes $Q_2$ elements on $4 \times 4$ quadrangles, $\lambda = 2$ and $\mu = 1$, the exact solution $u = (x^2, x y)$ on the boundary, and $f = -\operatorname{div} \sigma(u) = (-(3 \lambda + 5 \mu), 0)$. The numbering is by node, so a copy is not a contiguous range. The boundary conditions go through `dof` instead, which works in any numbering. The exact solution is interpolated into the product, and each boundary DOF $j$ of $Q_2$ is constrained in each copy to its value:

```cpp
fe::Vector<double> exact(product.num_dofs());
fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = x.row(0).cwiseProduct(x.row(0));
  u.row(1) = x.row(0).cwiseProduct(x.row(1));
}, exact);
fe::AffineConstraints<double> constraints(product.num_dofs());
for (const fe::Index j : q2.boundary_dofs())
  for (int a = 0; a < 2; ++a) constraints.constrain(product.dof(0, a, j), exact(product.dof(0, a, j)));
constraints.close();

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // symmetric positive definite
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Vector<double> x = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
```

The loop is what `fe::constrain_trace(constraints, product, 0, fe::all_copies, f)` of the section [Constraints on the fields of a product](../../constraints/products.md) does in one call, with $f$ writing both components. The discrete solution is exact, since $u$ lies in the space: the largest difference with the interpolated solution is $1.4 \times 10^{-15}$. The same code with the numbering by component, which changes only the construction of the product, gives $1.3 \times 10^{-15}$, and the displacements of the two numberings at the nodes differ by $5.6 \times 10^{-16}$.
