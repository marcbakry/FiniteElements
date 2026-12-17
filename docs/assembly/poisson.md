# 37.1 A Poisson problem

The problem is the Poisson equation on the unit square $\Omega = (0, 1)^2$, with $u$ given on the boundary:

$$
-\Delta u = f \quad \text{in } \Omega, \qquad
u = x^3 + y^2 \quad \text{on } \partial\Omega, \qquad
\text{with } f = -6x - 2.
$$

The exact solution $u = x^3 + y^2$ is in $P_3$, so the discrete solution is exact. The weak form asks that

$$
\underbrace{\int_\Omega \nabla u \cdot \nabla v}_{a(u, v)} = \underbrace{\int_\Omega f \, v}_{l(v)}
$$

for every $v$ that vanishes on the boundary. The bilinear form $a$ has one term, between the gradients of the test and the trial functions. The linear form $l$ has one term, between the values of the test functions and the datum $f$:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);  // 169 DOFs

// a(u, v) = integral of grad u . grad v, l(v) = integral of f v, with f = -6 x - 2
auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh);
auto l = fe::linear_form<double>(V, 4);
l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -6 * x.row(0).array() - 2;
});

Eigen::SparseMatrix<double> A;  // empty: sized 169 x 169 and given the pattern of the forms
fe::Matrix<double> B;           // empty: sized 169 x 1
fe::assemble(a, l, A, B);       // 2569 entries in A

// u = x^3 + y^2 on the boundary, with the constraints of module 4
const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
  u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
};
fe::AffineConstraints<double> constraints(V.num_dofs());
fe::constrain_trace(constraints, V, exact);
constraints.close();
const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
const fe::Matrix<double> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, B)));
// the largest difference with the interpolated exact solution: 3.2e-15
```

The function `fe::bilinear_form<Scalar>(test, trial, degree)` returns a `fe::BilinearForm<Scalar, TestSpace, TrialSpace>`, the types of the spaces being deduced. The function `fe::linear_form<Scalar>(test, degree, columns = 1)` returns a `fe::LinearForm<Scalar, TestSpace>`. `Scalar` is the type of the entries of the matrices: `T`, the real type of the spaces, or `std::complex<T>` ([section 37.7](complex.md)). The degree is the degree of exactness of the quadrature rules of every term, on every shape of cell and of facet. Here, the degree 4 integrates exactly the products of the gradients of $P_3$ functions on straight cells.

The function `add(test_op, trial_op, mesh, k, colors)` adds to the bilinear form the integral over the cells of `mesh`

$$
\int_{\text{mesh}} (A_{\text{test}} \, v)^T \, K \, (A_{\text{trial}} \, u),
$$

where $A_{\text{test}}$ and $A_{\text{trial}}$ are the operators of [section 37.2](operators.md), and $K$ is the material of [section 37.3](materials.md), 1 by default. The linear version `add(test_op, mesh, f, colors, column)` adds to the right side `column`, 0 by default, the integral

$$
\int_{\text{mesh}} (A_{\text{test}} \, v)^T f.
$$

Both return the form, so the terms can be chained. The mesh is the mesh of the spaces, or a mesh derived from it by `boundary()` or `entities()` ([section 37.9](integration-meshes.md)). A mesh of another kind is refused at compile time, and another mesh throws `std::invalid_argument`.

The function `fe::assemble(a, l, A, B)` computes the matrix and the right sides in one pass over the cells, with the same values of the basis functions for both forms. The forms can also be assembled alone, with `fe::assemble(a, A)` and `fe::assemble(l, B)`. Every storage that is empty is first sized, and a sparse matrix is given the pattern of the forms: the couplings of the DOFs of every cell, and of the two cells of every interior facet that a kernel visits. A storage that is not empty is added to ([section 37.5](storages.md)). The difference with the interpolated exact solution is $3.2 \times 10^{-15}$, a rounding error.

A form refers to its spaces and copies nothing, so the spaces, and their mesh, must outlive it. A temporary space is refused at compile time. A form can be moved but not copied, and its functions are const once it is built, so it can be assembled several times and by several threads.

## Colours

The last argument of `add` selects the cells by their colour ([section 17](../mesh/colours.md)), all the cells when it is empty. Two materials are two terms with their colours. Here the left half of the square has the colour 10 and the right half the colour 11, with the coefficients 1 and 50:

```cpp
fe::Mesh<double, 2> layers = square(4, fe::Shape::triangle);
for (fe::Index c = 0; c < layers.num_cells(); ++c) {
  double x = 0;  // the largest abscissa of the vertices of the cell
  for (const fe::Index node : layers.cell_nodes(c)) x = std::max(x, layers.nodes()(0, node));
  layers.colors(2)(c) = x <= 0.5 ? 10 : 11;  // the left half has colour 10, the right half 11
}
const fe::FunctionSpace<double, 2> W(layers, fe::Family::Lagrange, 1);
auto layered = fe::bilinear_form<double>(W, W, 2);
layered.add(fe::Operator::grad, fe::Operator::grad, layers, 1.0, {10})
    .add(fe::Operator::grad, fe::Operator::grad, layers, 50.0, {11});
fe::Matrix<double> K;  // dense this time
fe::assemble(layered, K);
// with X the interpolation of u = x: X^T K X = 1 / 2 + 50 / 2 = 25.5
```
