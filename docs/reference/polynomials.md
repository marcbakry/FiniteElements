# Orthonormal polynomials and 1D tools

The following functions give orthonormal polynomials and 1D tools:

- `fe::orthonormal_size(shape, degrees, space)` returns the number of polynomials of the space.
- `fe::orthonormal_polynomials<T, Dim>(shape, degrees, space, x, out, derivative = 0)` writes the values (`derivative = 0`), the first derivatives (1) or the second derivatives (2) of the orthonormal basis at the points `x`, with the layouts of the section [Conventions](../getting-started/conventions.md).
- `fe::jacobi<T>(n, alpha, beta, x, out, derivative = 0)` writes the Jacobi polynomials $P_0$ to $P_n$ on $[-1, 1]$, which are the Legendre polynomials when $\alpha = \beta = 0$.
- `fe::gauss_jacobi<T>(n, alpha, beta, points, weights)` computes the $n$-point Gauss-Jacobi rule on $[-1, 1]$.
- `fe::gauss_lobatto_jacobi<T>(n, alpha, beta, points, weights)` computes the $n$-point Gauss-Lobatto-Jacobi rule on $[-1, 1]$.

The orthonormal polynomials are products of Legendre polynomials on the line, the quadrangle and the hexahedron, and [Dubiner](../getting-started/references.md#finite-elements) polynomials on simplices. On the prism, they are the products of the Dubiner polynomials of the triangle and of the Legendre polynomials in $z$. On the pyramid, they are the orthonormal basis of [Bergot, Cohen and Duruflé](../getting-started/references.md#finite-elements), whose functions are rational. They are normalised for the mean value over the element $K$:

$$
\frac{1}{|K|} \int_K \varphi_i \, \varphi_j = \delta_{ij},
$$

so $\varphi_0 = 1$.

The polynomial space `fe::PolynomialSpace` is either `total_degree` ($P_p$, on every shape) or `tensor`. On the line, the quadrangle and the hexahedron, `tensor` is $Q_p$, with one degree per direction. On the prism and the pyramid, `tensor` is the space of the Lagrange element of the shape ([Prisms and pyramids](../space/prisms-pyramids/index.md)), with one degree only.

```cpp
const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
const auto& q = fe::quadrature<double, 2>(fe::Shape::triangle, 4);
const int n = fe::orthonormal_size(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree);  // 6
fe::Matrix<double> phi(n, q.size());
fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), phi);
// Mean-value Gram matrix: the identity (up to 4e-16). phi(0, k) = 1 at every point.
const fe::Matrix<double> gram = phi * q.weights().asDiagonal() * phi.transpose() / tri.measure();

fe::Matrix<double> grad(n, 2 * q.size());  // first derivatives: Dim columns per point
fe::orthonormal_polynomials<double, 2>(fe::Shape::triangle, 2, fe::PolynomialSpace::total_degree, q.points(), grad, 1);

fe::Vector<double> s(3);
s << -1, 0, 1;
fe::Matrix<double> legendre(4, 3);
fe::jacobi<double>(3, 0.0, 0.0, s, legendre);  // rows P_0..P_3: [1 1 1; -1 0 1; 1 -0.5 1; -1 0 1]

fe::Vector<double> points, weights;
fe::gauss_jacobi<double>(3, 0.0, 0.0, points, weights);  // (-0.774597, 0, 0.774597), (0.555556, 0.888889, 0.555556)
```
