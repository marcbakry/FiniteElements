# Complex scalars

The class `AffineConstraints` and every function of `fe/constraints/linear_system.hpp` also accept the complex scalars `std::complex<float>` and `std::complex<double>`, which are precompiled like `float` and `double`. Complex matrices arise in time-harmonic problems, such as the Helmholtz equation, eddy currents and impedance conditions, and with Floquet-Bloch conditions, where a wave crosses a periodic cell with a change of phase. The spaces of module 3 stay real: their basis functions, their geometry and `CellValues` are real, and only the matrices, the right sides and the coefficients and values of the constraints are complex. A `fe::AffineConstraints<std::complex<double>>` therefore goes with a `fe::FunctionSpace<double, Dim, SpaceDim>`. The macro `FE_FOR_EACH_COMPLEX` of `fe/reference/config.hpp` lists the two complex types, as `FE_FOR_EACH_SCALAR` lists the real ones, for code that instantiates templates for each of them.

The matrices and right sides passed to the functions have the scalar of the constraints. A real matrix assembled for a complex problem is therefore stored as complex, or converted with `A.cast<std::complex<double>>()`.

With complex coefficients, the reduction builds $C^H A C$ and $C^H (B - A g)$, where $C^H$ is the conjugate transpose of $C$, and the elimination adds the row of a constrained unknown to the rows of its masters times the conjugates of the coefficients. For real scalars, $C^H$ is $C^T$, so the sections from [Solving by reduction](reduction.md) to [Sparse matrices](sparse-matrices.md) hold as they are written.

The conjugate comes from the variational form. The test functions of the constrained space are combined like the solution, and the Hermitian product of complex problems conjugates them. A sesquilinear form and the bilinear form give the same matrix with real basis functions, so the rule does not depend on which one you assembled.

Take the chain of $n$ elements $P_1$ on $[0, 1]$ with $x_n = e^{i \theta} x_0$. The reduction adds the equation of $x_n$ to that of $x_0$ times $e^{-i \theta}$, so the equation of $x_0$ couples $x_{n-1}$ through $e^{-i \theta}$. This is the value $x_{-1} = e^{-i \theta} x_{n-1}$ of a quasi-periodic function, and the reduced problem has the Bloch waves of the discrete chain. With $C^T$, the equation would couple $e^{i \theta} x_{n-1}$ instead, which describes no quasi-periodic function.

A Hermitian $A$ gives a Hermitian reduced matrix, which is positive definite when $A$ is positive definite on the constrained space, so a Cholesky or LDLT factorization applies. The eliminated matrix is Hermitian as well. A symmetric $A$ stays symmetric with real coefficients but not with complex ones: in the first example below, the stiffness matrix is real and symmetric, and the entries (0, 11) and (11, 0) of the reduced matrix are conjugate, not equal. Where $A_{ii}$ is zero, the elimination puts on the diagonal the mean of the moduli of the non-zero diagonal entries, a real number.

The space functions of the sections [Constraints from a function space](function-space.md) and [Periodic conditions](periodic.md) take complex constraints with a real space. The function $f$ of `constrain_trace` writes complex values: `f(x, values)` receives the real points $x$, `fe::PointsIn<double, SpaceDim>`, and writes into values, a `fe::MatrixOut<std::complex<double>>`. Its real part and its imaginary part are interpolated separately by the real interpolation of module 3, so $f$ is called twice at each set of points, and the result is the same as two real calls, one per part. This holds for every family, the scalar flux of an $H(\mathrm{div})$ space included.

The factor of `constrain_periodic` may be complex. When the colours lie at $x + L$, the target colours at $x$ and the transform subtracts $L$, the factor $e^{i k \cdot L}$ gives the Floquet-Bloch condition

$$
u(x + L) = e^{i k \cdot L} \, u(x).
$$

The transform stays real. A DOF that is its own image is set to zero unless the factor is exactly 1, since $x_j = \text{factor} \; x_j$ then has no other solution.

The first example computes the Bloch waves of the chain of 12 $P_1$ elements on $[0, 1]$ with $x_{12} = e^{0.7 i} x_0$. The reduced stiffness and mass matrices are Hermitian, so a generalized self-adjoint eigensolver applies:

```cpp
using Complex = std::complex<double>;
const int n = 12;
const double h = 1.0 / n, theta = 0.7;
fe::Matrix<Complex> K = fe::Matrix<Complex>::Zero(n + 1, n + 1), M = fe::Matrix<Complex>::Zero(n + 1, n + 1);
for (int e = 0; e < n; ++e) {  // the element matrices of P1, real, added as complex
  const Eigen::Matrix2d stiffness = (Eigen::Matrix2d() << 1, -1, -1, 1).finished() / h;
  const Eigen::Matrix2d mass = (Eigen::Matrix2d() << 2, 1, 1, 2).finished() * (h / 6);
  K.block(e, e, 2, 2) += stiffness.cast<Complex>();
  M.block(e, e, 2, 2) += mass.cast<Complex>();
}
fe::AffineConstraints<Complex> bloch(n + 1);
bloch.constrain(n, {{0, std::polar(1.0, theta)}});  // x_12 = exp(i theta) x_0
bloch.close();
const fe::Matrix<Complex> Kr = fe::reduce(bloch, K), Mr = fe::reduce(bloch, M);  // 12 x 12, Hermitian
// Kr(0, 11) = -12 exp(-0.7 i) = (-9.17811, 7.73061): x_11 enters the equation of x_0 as x_-1
const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kr, Mr);
// the two lowest eigenvalues: 0.490139 and 31.7382
```

The discrete Bloch waves $x_j = e^{i \phi j}$ satisfy $e^{i \phi n} = e^{i \theta}$, so

$$
\phi = \frac{\theta + 2 \pi m}{n}, \quad m = 0, \dots, n - 1, \qquad
\text{with the eigenvalues} \quad \frac{6}{h^2} \, \frac{1 - \cos \phi}{2 + \cos \phi}.
$$

The eigensolver gives these values to rounding. The two lowest, for $m = 0$ and $m = -1$, approach the eigenvalues $\theta^2 = 0.49$ and $(\theta - 2 \pi)^2 = 31.17$ of the continuous problem $-u'' = \lambda u$.

The second example solves

$$
-\Delta u + u = f
$$

on the unit square with $Q_2$ elements, for the exact solution $u = e^{i (2 x - 1.3 y)}$, so $f = (2^2 + 1.3^2 + 1) \, u = 6.69 \, u$. The solution is quasi-periodic in $x$, $u(1, y) = e^{2 i} u(0, y)$, and its values are given on $y = 0$ and $y = 1$. The sides have the colours of the section [Constraints from a function space](function-space.md), and the matrix $A$ of $-\Delta u + u$, real, is assembled as complex triplets, as in the section [Periodic conditions](periodic.md), with a complex load $b$:

```cpp
const double kx = 2.0, ky = -1.3;
const auto exact = [kx, ky](double x, double y) { return std::polar(1.0, kx * x + ky * y); };
const auto wave = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<Complex> u) {  // complex values
  for (Eigen::Index q = 0; q < x.cols(); ++q) u(0, q) = exact(x(0, q), x(1, q));
};
fe::AffineConstraints<Complex> constraints(space.num_dofs());
fe::constrain_periodic(constraints, space, {2}, {4}, shift_x, std::polar(1.0, kx));  // u(1, y) = exp(i kx) u(0, y)
fe::constrain_trace(constraints, space, wave, {1, 3});  // u on y = 0 and y = 1, last to win at the corners
constraints.close();
const Eigen::SparseMatrix<Complex> Ar = fe::reduce(constraints, A);  // Hermitian positive definite
const Eigen::SimplicialLDLT<Eigen::SparseMatrix<Complex>> ldlt(Ar);
const fe::Vector<Complex> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
```

`SimplicialLDLT` factorizes Hermitian matrices, conjugating where needed. The elimination solves the same problem with `fe::eliminate(constraints, A, b)`, a sparse LU factorization and `fe::distribute(constraints, u)`, and its solution agrees with that of the reduction to rounding. The error in $L^2$ decreases at order 3, the order of $Q_2$. With $k = 8$, the space has 289 DOFs, 49 of them constrained, and the error is $9.30 \times 10^{-5}$. With $k = 16$, the space has 1089 DOFs, 97 of them constrained, and the error is $1.16 \times 10^{-5}$. The reduced matrix is Hermitian to rounding ($2.2 \times 10^{-16}$), and the two methods agree within $7 \times 10^{-15}$.
