# Tutorial 11: A rigid sphere in water

A plane wave along $z$ meets a rigid sphere of radius 1 m in water. The frequency is 750 Hz, so $k = \pi$. At this frequency, the inside of the sphere resonates, and the equation without the combination of Burton and Miller has no unique solution. The formulation uses this combination by default ([Sources and ready-made formulations](../../bem/formulations.md)).

The unknown is the pressure $p$ on the sphere $\Gamma$. With $n$ the normal out of the water, the integral equation is

$$
\frac{p}{2} + K p - \frac{1}{i k} \, W p = p_{\text{inc}} + \frac{1}{i k} \frac{\partial p_{\text{inc}}}{\partial n},
$$

where $K$ is the double layer and $W$ the hypersingular operator of the Helmholtz kernel $G$ of the water ([Kernels](../../bem/kernels.md)). The Galerkin method tests it with every function $v$ of the space, and uses Maue's form of $W$:

$$
\begin{aligned}
\langle K p, v \rangle &= \int_\Gamma \int_\Gamma \frac{\partial G}{\partial n_y}(x, y) \, p(y) \, v(x) \, \mathrm{d}y \, \mathrm{d}x, \\
\langle W p, v \rangle &= \int_\Gamma \int_\Gamma G(x, y) \Big( \operatorname{curl}_S p(y) \cdot \operatorname{curl}_S v(x) - k^2 \, (n_x \cdot n_y) \, p(y) \, v(x) \Big) \mathrm{d}y \, \mathrm{d}x.
\end{aligned}
$$

The pressure is in $P_1$ and then in $P_2$:

```cpp
const fe::Mesh<T, 2, 3> sphere = unit_sphere(level);  // 32, 128, 512 and 2048 curved triangles

// Water at 750 Hz around the sphere, lit by a plane wave: k = pi.
const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 750, 1500, 1000), fe::Medium<C>::rigid(1)},
                               {{&sphere, 1, 0}});
const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});
fe::AcousticOptions acoustic_options;
acoustic_options.order = order;  // P1, then P2
const fe::AcousticFormulation acoustics(model, {&wave}, acoustic_options);

fe::MatrixOptions options;
options.threads = max_threads;
fe::DenseMatrix<C> A;
fe::assemble(acoustics.op(), A, options);
fe::Matrix<C> x;
acoustics.right_sides(x);
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);

// The pressure on the sphere, in the L2 norm, and the far field in 37 directions from z to -z.
const fe::FunctionSpace<T, 2, 3>& space = *acoustics.op().trial(0).space;
surface.values.push_back(
    fe::error_norm(space, x.col(0), fe::Operator::value, sphere, exact, 2 * order + 4));
fe::Matrix<C> far(directions.cols(), 1);
acoustics.far_field(x, directions, far);
// P1: orders 2.18, 2.26 and 2.11 for p in L2, and 3.20, 3.23 and 3.11 for the far field
// P2: orders 2.57 and 2.67 for p in L2, and 4.19 and 4.02 for the far field
```

| Cells | $P_1$: $p$, far field | $P_2$: $p$, far field |
|---|---|---|
| 32 | 1.95, 3.96e-01 | 3.08e-01, 3.78e-02 |
| 128 | 4.30e-01, 4.33e-02 | 5.19e-02, 2.07e-03 |
| 512 | 8.99e-02, 4.61e-03 | 8.14e-03, 1.28e-04 |
| 2048 | 2.08e-02, 5.34e-04 | |

`exact` writes the pressure of the series at the points of the sphere. The norm of the exact pressure is 4.47, and the largest exact far field is 1.01. The 32 triangles are too coarse for $P_1$ at this frequency: the wavelength is 2, and their sides are 0.8 to 1 long. The pressure in $P_2$ tends to the order 3, the order of $P_2$ and of the cells of order 2, and its far field has the order 4. With 1026 unknowns in both cases, $P_2$ on 512 triangles is 4 times more accurate on the far field than $P_1$ on 2048.
