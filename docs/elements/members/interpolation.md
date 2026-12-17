# 9.3 Interpolation: `interpolation_points`, `interpolation_matrix`

Every element computes the DOFs of a function `f` the same way, whatever its kind of DOFs:

$$
\mathtt{dofs} = I \, F, \qquad F = \text{the values of } f \text{ at the points } X.
$$

The two members involved are the following:

- `interpolation_points()` returns the points $X$ where `f` must be evaluated, as a `Dim x m` matrix. These are the DOF points for point DOFs, and quadrature points for moments.
- `interpolation_matrix()` returns the matrix $I$, of size `size() x (value_size() * m)`. The vector $F$ stores `value_size()` components per point, one point after the other.

The interpolant is $\sum_i \mathtt{dofs}_i \, \varphi_i$, and `interpolation_matrix() * bf(interpolation_points()).transpose()` is the identity.

```cpp
// Scalar: f(x, y) = sin(x) y with Lagrange P3.
const fe::ScalarElement<double, 2> p3(fe::Family::Lagrange, fe::Shape::triangle, 3);
const fe::PointMatrix<double, 2>& X = p3.interpolation_points();      // 10 points: the nodes
fe::Vector<double> f(X.cols());
for (Eigen::Index j = 0; j < X.cols(); ++j) f(j) = std::sin(X(0, j)) * X(1, j);
const fe::Vector<double> dofs = p3.interpolation_matrix() * f;        // here: the identity

// Value of the interpolant at (0.3, 0.4): sum of dofs_i phi_i.
const fe::PointMatrix<double, 2> at = Eigen::Vector2d(0.3, 0.4);
const double value = (p3.bf(at).transpose() * dofs)(0);               // 0.118438 (exact: 0.118208)

// Vector: u(x, y) = (x^2, x y) with RT_1 (moments, computed with quadrature points).
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 1);
const fe::PointMatrix<double, 2>& Y = rt.interpolation_points();      // 18 quadrature points
fe::Vector<double> u(2 * Y.cols());                                   // (u_x, u_y) point after point
for (Eigen::Index j = 0; j < Y.cols(); ++j) u.segment<2>(2 * j) = Eigen::Vector2d(Y(0, j) * Y(0, j), Y(0, j) * Y(1, j));
const fe::Vector<double> c = rt.interpolation_matrix() * u;           // 8 DOFs
rt.bf(at).transpose() * c;          // (0.09, 0.12): u is in RT_1, so it is reproduced
(rt.div_bf(at).transpose() * c)(0); // 0.9 = div u at (0.3, 0.4)
```
