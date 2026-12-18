# Tutorial 11: A coated rod, in 2D

A rigid rod of radius 0.5 has a coat up to the radius 1, made of a fluid that is slower and denser than the water around. The wave comes along $x$ at 500 Hz. The model has two interfaces and three media, and the formulation has three unknowns: $p$ and $\partial p / \partial n$ on the outer interface, between the two fluids, and $p$ on the rod.

In each fluid $m$, let $p$ and $q = \partial p / \partial n$ be the traces of the pressure, with $n$ the normal out of this fluid. They satisfy the two equations

$$
\begin{aligned}
\frac{p}{2} + K_m \, p - V_m \, q &= p_{\text{inc}}, \\
\frac{q}{2} - K'_m \, q - W_m \, p &= \frac{\partial p_{\text{inc}}}{\partial n},
\end{aligned}
$$

where $V_m$, $K_m$, $K'_m$ and $W_m$ are the single layer, the double layer, its adjoint and the hypersingular operator of the Helmholtz kernel of this fluid, on all the interfaces that it touches. The incident wave is in the water, so the right sides are zero in the layer.

- On the outer interface, $p$ and $(1 / \rho) \, \partial p / \partial n$ are continuous. The formulation takes the difference of the first equations of the two fluids, and the sum of the second ones divided by their densities, so that the terms $p / 2$ and $q / 2$ cancel.
- On the rod, $q = 0$, and the two equations of the layer are combined as in [tutorial 10](rigid-sphere.md).

With $P_2$ for the pressures, $\partial p / \partial n$ is in $\mathrm{DG}_1$. The operator goes into a block matrix of $3 \times 3$ dense blocks:

```cpp
// Water (0) around a rigid rod (2) of radius 0.5, with a layer (1) of a slower fluid up to the radius 1.
const fe::Mesh<T, 1, 2> outer = circle(n), inner = circle(n, 0.5);  // curved lines of order 3
const fe::BemModel<T, 2> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000),
                                fe::Medium<C>::acoustic(1, 500, 900, 1300), fe::Medium<C>::rigid(2)},
                               {{&outer, 1, 0}, {&inner, 2, 1}});
const fe::AcousticPlaneWave<T, 2> wave(1, 0, {1, 0});
fe::AcousticOptions acoustic_options;
acoustic_options.order = 2;
const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

// Three unknowns: p and dp/dn on the outer interface, and p on the rod. The block matrix has 3 x 3 blocks.
fe::MatrixOptions options;
options.threads = max_threads;
fe::BlockMatrix<C> A;
fe::assemble(acoustics.op(), A, {fe::Format::dense}, options);
fe::Matrix<C> x;
acoustics.right_sides(x);
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

Each error is measured on the interface of its unknown, on the rows of this unknown in $x$:

```cpp
// The error of an unknown, whose exact values are trace(point), on its interface.
const auto error = [&](int unknown, const fe::Mesh<T, 1, 2>& mesh, auto&& trace) {
  const auto& op = acoustics.op();
  const auto exact = [&](const fe::PointsIn<T, 2>& y, fe::MatrixOut<C> values) {
    for (fe::Index q = 0; q < y.cols(); ++q) values(0, q) = trace(Eigen::Vector2d(y.col(q)));
  };
  return fe::error_norm(*op.trial(unknown).space,
                        x.col(0).segment(op.col_offset(unknown), op.col_size(unknown)), fe::Operator::value, mesh,
                        exact, 10);
};
```

The last error is that of the pressure at 961 points of a grid, some of them very close to the interfaces.

The points may lie in any medium: `pressure` finds the medium of each one, and gives 0 in the rod.

```cpp
// The pressure at the points, in the water and in the layer, and 0 in the rod.
fe::Matrix<C> p(points.cols(), 1);
fe::EvaluationOptions evaluation;
evaluation.threads = max_threads;
acoustics.pressure(x, points, p, evaluation);
```

| Lines per interface | $p$ | $\partial p / \partial n$ | $p$ on the rod | $p$ at the points |
|---|---|---|---|---|
| 8 | 5.69e-02 | 3.89e-01 | 3.74e-02 | 2.11e-02 |
| 16 | 9.39e-03 | 9.87e-02 | 5.72e-03 | 3.76e-03 |
| 32 | 1.31e-03 | 2.44e-02 | 7.68e-04 | 4.45e-04 |
| 64 | 1.70e-04 | 6.08e-03 | 9.80e-05 | 4.99e-05 |
| last order | 2.95 | 2.01 | 2.97 | 3.16 |

The orders are 3 for the pressures in $P_2$, and 2 for the normal derivative in $\mathrm{DG}_1$.
