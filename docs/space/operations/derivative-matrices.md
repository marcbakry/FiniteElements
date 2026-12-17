# 31.3 Derivative matrices

`derivative_matrix(from, to)` gives the matrix $D$ (`to.num_dofs() x from.num_dofs()`) such that the derivative of the function with coefficients $a$ in `from` is the function with coefficients $D a$ in `to`. The derivative is chosen from the families of the two spaces:

- From $H^1$ to $H(\mathrm{curl})$, in dimensions 2 and 3, the derivative is the gradient. On surfaces, it is the tangential gradient.
- From $H^1$ to $H(\mathrm{div})$, in dimension 2, the derivative is the rotated gradient $(\partial u / \partial y, \, -\partial u / \partial x)$. On surfaces, it is $\nabla u \times n$.
- From $H(\mathrm{curl})$ to $L^2$ with `l2_piola`, in dimension 2, the derivative is the scalar curl.
- From $H(\mathrm{curl})$ to $H(\mathrm{div})$, in dimension 3, the derivative is the curl.
- From $H(\mathrm{div})$ to $L^2$ with `l2_piola`, in dimensions 2 and 3, the derivative is the divergence.

The matrix $D$ is exact, also on curved cells, because it is built from the reference elements, without quadrature. The derivative of the functions of `from` must lie in `to`, which constrains the orders of the two spaces. Otherwise, `derivative_matrix` throws `std::invalid_argument` with the message of module 1. Both spaces must be built on the same mesh object.

```cpp
// The gradient of P2 lies in N1 1
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 1);
const Eigen::SparseMatrix<double> gradient = fe::derivative_matrix(p2, n1);   // 42 x 25, 171 entries
const fe::Vector<double> exact_gradient = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = 2 * x.row(0) + 3 * x.row(1);                            // d/dx of x^2 + 3xy - y
  f.row(1) = 3 * x.row(0) - fe::Matrix<double>::Ones(1, x.cols());   // d/dy
});
// gradient * u equals exact_gradient (to rounding)

// The divergence of RT1 lies in DG1 with l2_piola
const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1, piola);
const Eigen::SparseMatrix<double> divergence = fe::derivative_matrix(rt1, dg1);
// for v = (x^2, x y) in RT1: divergence * v = interpolate(dg1, 3x)
```
