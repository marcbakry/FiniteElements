# 37.7 Complex scalars

With `Scalar` = `std::complex<T>`, the matrices, the right sides, the materials and the data are complex, while the spaces stay real. The forms are bilinear: nothing is conjugated, so a complex symmetric material gives a complex symmetric matrix, as time-harmonic problems need. A number or a matrix can be real or complex, and a material function writes a `MatrixOut<std::complex<T>>`. Here is the Helmholtz operator

$$
-\Delta u - k^2 (1 + i a) \, u,
$$

with the absorption $a = x$ in the right half of the square and $a = 0$ in the left half:

```cpp
using C = std::complex<double>;
const double k = 3;
auto a = fe::bilinear_form<C>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh)
    .add(fe::Operator::value, fe::Operator::value, mesh, [k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
      for (fe::Index q = 0; q < x.cols(); ++q) m(0, q) = -k * k * C(1, x(0, q) > 0.5 ? x(0, q) : 0.0);
    });
Eigen::SparseMatrix<C> A;
fe::assemble(a, A);
```

The matrix equals $S - k^2 M - i k^2 D$ within $1.4 \times 10^{-17}$, with $S$, $M$ and $D$ the real stiffness, mass and absorption matrices assembled from real forms. Complex kernels write a `MatrixOut<std::complex<T>>` from the real values of the spaces, and the constraints of [section 35.10](../constraints/complex.md) apply to the result.
