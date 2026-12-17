# Tutorial 11: A sphere of glass

A plane wave of the vacuum with $k = 2$ meets a sphere of radius 1, of relative permittivity $2.25 + 0.1 i$. The formulation is PMCHWT, whose unknowns are the currents $J = n \times H$ and $M = E \times n$, with $n$ the normal out of the sphere. With the index 0 for the vacuum and 1 for the glass, the system is

$$
\begin{aligned}
(\eta_0 T_0 + \eta_1 T_1) \, J - (K_0 + K_1) \, M &= -E_{\text{inc}}, \\
(K_0 + K_1) \, J + \Big( \frac{1}{\eta_0} T_0 + \frac{1}{\eta_1} T_1 \Big) M &= -H_{\text{inc}},
\end{aligned}
$$

where $T_m$ and $K_m$ are the operators of the section [Several interfaces](../../bem/several-interfaces.md) with the wavenumber of medium $m$, and $\eta_m$ is its impedance. The sign of the right side is that of the vacuum, which is outside the sphere. The Galerkin method tests both equations with the functions of the space. The currents are in $\mathrm{RT}_0$ and then in $\mathrm{RT}_1$:

```cpp
const fe::BemModel<T, 3> model(
    {fe::Medium<C>::electromagnetic(0, frequency, 1), fe::Medium<C>::electromagnetic(1, frequency, glass)},
    {{&sphere, 1, 0}});
const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});
fe::MaxwellOptions maxwell_options;
maxwell_options.order = order;  // RT_0, then RT_1
const fe::MaxwellFormulation maxwell(model, {&wave}, maxwell_options);

fe::MatrixOptions options;
options.threads = max_threads;
fe::BlockMatrix<C> Z;
fe::assemble(maxwell.op(), Z, {fe::Format::dense}, options);
fe::Matrix<C> x;
maxwell.right_sides(x);
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
```

The errors of the two currents are those of vector fields on the sphere, in the space of the formulation. $J$ is multiplied by the impedance $\eta$ of the vacuum, so that the two errors have the same unit:

```cpp
// The currents on the sphere: eta J, with the impedance eta of the vacuum, has the unit of M.
const auto& op = maxwell.op();
const fe::FunctionSpace<T, 2, 3>& space = *op.trial(0).space;  // both currents are in this space
const fe::Vector<C> J = model.medium(0).impedance() * x.col(0).segment(op.col_offset(0), op.col_size(0));
electric.values.push_back(fe::error_norm(space, J, fe::Operator::value, sphere, exact_J, 2 * order + 6));
magnetic.values.push_back(fe::error_norm(space, x.col(0).segment(op.col_offset(1), op.col_size(1)),
                                         fe::Operator::value, sphere, exact_M, 2 * order + 6));

// The far field, 3 rows per direction.
fe::Matrix<C> far(3 * directions.cols(), 1);
maxwell.far_field(x, directions, far);
// RT_0: orders 0.95 and 1.01 for eta J, 0.99 and 1.02 for M, and 3.78 and 3.31 for the far field
// RT_1: orders 1.89 and 1.97 for eta J, 2.01 and 2.02 for M, and 3.41 and 3.85 for the far field
```

| Cells | $\mathrm{RT}_0$: $\eta J$, $M$, far field | $\mathrm{RT}_1$: $\eta J$, $M$, far field |
|---|---|---|
| 8 | | 1.06, 8.14e-01, 2.22e-01 |
| 32 | 1.34, 9.26e-01, 4.72e-02 | 2.86e-01, 2.03e-01, 2.09e-02 |
| 128 | 6.94e-01, 4.67e-01, 3.43e-03 | 7.29e-02, 4.99e-02, 1.45e-03 |
| 512 | 3.44e-01, 2.31e-01, 3.46e-04 | |

The norms of the exact $\eta J$ and $M$ are 3.54 and 2.79, and the largest exact far field is 1.46. The currents have the orders 1 and 2 of their spaces. The far field has an order of 3 at least, even in $\mathrm{RT}_0$: with 512 triangles, its error is 1000 times smaller than that of the currents.
