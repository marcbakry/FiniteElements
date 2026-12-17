# 12. Derivative matrices

```cpp
Matrix<T> derivative_matrix(const From& from, const To& to);
```

`derivative_matrix` returns the matrix $D$, of size `to.size() x from.size()`, such that

$$
\mathrm{d} \varphi_j = \sum_i D_{ij} \, \psi_i,
$$

where the $\varphi_j$ are the basis functions of `from` and the $\psi_i$ those of `to`. The matrix $D$ depends only on the reference element. It is exact: the function checks that the derivative is contained in `to`, and it throws otherwise, or if the shapes differ. The operator $\mathrm{d}$ depends on the classes of the two elements:

- From `ScalarElement` to `HcurlElement`, $\mathrm{d}$ is the gradient.
- From `ScalarElement<T, 2>` to `HdivElement<T, 2>`, $\mathrm{d}$ is the rotated gradient $(\partial \varphi / \partial y, \, -\partial \varphi / \partial x)$.
- From `HcurlElement<T, 2>` to `ScalarElement<T, 2>`, $\mathrm{d}$ is the scalar curl.
- From `HcurlElement<T, 3>` to `HdivElement<T, 3>`, $\mathrm{d}$ is the curl.
- From `HdivElement` to `ScalarElement`, $\mathrm{d}$ is the divergence.

The orders must be chosen so that the elements form exact sequences:

- The first family, on all shapes, gives the sequence Lagrange of order $p$, N1 of order $p - 1$, RT of order $p - 1$, and DG of order $p - 1$.
- The second family, on simplices, gives the sequence Lagrange of order $p$, N2 of order $p - 1$, BDM of order $p - 2$, and DG with $P_{p-3}$.
- The second family, on quadrangles and hexahedra, gives the sequence Serendipity of order $p$, N2 of order $p - 1$, BDM of order $p - 2$, and DG with $P_{p-3}$. In 2D, the sequence is Serendipity of order $p$, then N2 or BDM of order $p - 1$, then DG with $P_{p-2}$. Lagrange with $Q_p$ does not fit there, because its gradients are not in N2.

```cpp
const fe::ScalarElement<double, 2> p2(fe::Family::Lagrange, fe::Shape::triangle, 2);   // 6 functions
const fe::HcurlElement<double, 2> n1(fe::Family::N1, fe::Shape::triangle, 1);          // 8 functions
const fe::Matrix<double> G = fe::derivative_matrix(p2, n1);                             // 8 x 6

// u = sum_j c_j phi_j has gradient sum_i (G c)_i psi_i.
const fe::Vector<double> c = fe::Vector<double>::LinSpaced(p2.size(), 1.0, 2.0);
const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.3, 0.2);
p2.grad_bf(x).transpose() * c;        // (0.68, 0.4)
n1.bf(x).transpose() * (G * c);       // (0.68, 0.4): the same

const fe::ScalarElement<double, 2> dg(fe::Family::DG, fe::Shape::triangle, 1);
fe::derivative_matrix(n1, dg) * G;    // 0 (up to 1.5e-15): curl grad = 0

// Not contained: throws "fe: derivative_matrix: the derivative of Lagrange is not contained in N2 of this order".
// fe::derivative_matrix(fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::quadrangle, 2),
//                       fe::HcurlElement<double, 2>(fe::Family::N2, fe::Shape::quadrangle, 1));
const fe::ScalarElement<double, 2> s(fe::Family::Serendipity, fe::Shape::quadrangle, 2);
const fe::HcurlElement<double, 2> n2(fe::Family::N2, fe::Shape::quadrangle, 1);
fe::derivative_matrix(s, n2);         // 8 x 8: the serendipity element is the right H1 partner
```
