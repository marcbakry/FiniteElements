# 10. Evaluating scalar elements

`ScalarElement<T, Dim>` is used for Lagrange, Serendipity, DG and DG_points. For $n$ points, its members give the following results:

- `bf(x)` gives the values, as a `size() x n` matrix.
- `grad_bf(x)` gives the gradients, as a `size() x (Dim * n)` matrix. Column `Dim * q + a` holds the derivative $\partial / \partial x_a$ at point $q$.
- `partial_bf(a, x)` gives the derivative $\partial / \partial x_a$, as a `size() x n` matrix. These are exactly the matching columns of `grad_bf`.
- `hessian_bf(x)` gives the second derivatives, as a `size() x (Dim^2 * n)` matrix. Column `Dim^2 * q + Dim * a + b` holds $\partial^2 / \partial x_a \, \partial x_b$ at point $q$.
- `laplacian_bf(x)` gives the Laplacians, as a `size() x n` matrix.

Each function has two forms. The form `Matrix<T> bf(x)` allocates and returns the result. The form `void bf(x, out)` writes into storage that you allocated with the right size, which can be a `Matrix`, some of its columns or a `Map`. Use the second form in loops over cells, so that nothing is allocated there. The input `x` is any `PointsIn`: a `PointMatrix`, a block of columns, or a `Map` over your own memory.

```cpp
const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);  // 6 functions
fe::PointMatrix<double, 2> x(2, 2);
x << 0.2, 0.5,
     0.3, 0.1;
const fe::Matrix<double> v   = p2.bf(x);            // 6 x 2
const fe::Matrix<double> g   = p2.grad_bf(x);       // 6 x 4: (d/dx, d/dy) at point 0, then at point 1
const fe::Matrix<double> dy  = p2.partial_bf(1, x); // 6 x 2
const fe::Matrix<double> h   = p2.hessian_bf(x);    // 6 x 8: (xx, xy, yx, yy) at point 0, then at point 1
const fe::Matrix<double> lap = p2.laplacian_bf(x);  // 6 x 2

v.colwise().sum();   // (1, 1): Lagrange bases sum to 1
g(3, 2 * 1 + 1);     // 2: d phi_3 / dy at point 1 ...
dy(3, 1);            // 2: ... the same value
h(3, 4 * 0 + 2 * 0 + 1);  // 4: d2 phi_3 / dx dy at point 0
lap(3, 0);           // 0 = h(3, 0) + h(3, 3)
```

The next example builds the reference mass and stiffness matrices, with storage allocated once:

```cpp
const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
fe::Matrix<double> values(p2.size(), q.size()), gradients(p2.size(), 2 * q.size());
p2.bf(q.points(), values);          // writes into the caller's storage
p2.grad_bf(q.points(), gradients);

fe::Matrix<double> mass = fe::Matrix<double>::Zero(p2.size(), p2.size());
fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(p2.size(), p2.size());
for (int k = 0; k < q.size(); ++k) {
  const double w = q.weights()(k);
  mass.noalias() += w * values.col(k) * values.col(k).transpose();
  const auto grad_k = gradients.middleCols(2 * k, 2);   // 6 x 2: the gradients at point k
  stiffness.noalias() += w * grad_k * grad_k.transpose();
}
mass.sum();                                 // 0.5 = area: the basis sums to 1
stiffness.rowwise().sum();                  // 0 (up to 4e-16): constants have no gradient
```

The points and the outputs can also live in your own memory, without copies:

```cpp
std::vector<double> coords = {0.2, 0.3, 0.5, 0.1};                    // x0 y0 x1 y1
Eigen::Map<const fe::PointMatrix<double, 2>> pts(coords.data(), 2, 2);
fe::Matrix<double> out(p2.size(), 2);
p2.bf(pts, out);                                                      // same values as p2.bf(x)

fe::Matrix<double> big = fe::Matrix<double>::Zero(p2.size(), 10);
p2.bf(x, big.middleCols(4, 2));                                       // writes columns 4 and 5 only
```
