# Tutorial 11: A rigid sphere in water

A plane wave along $z$ meets a rigid sphere of radius 1 m in water. The frequency is 750 Hz, so $k = \pi$. At this frequency, the inside of the sphere resonates, and the equation without the combination of Burton and Miller has no unique solution. The formulation uses this combination by default ([Sources and ready-made formulations](../../bem/formulations.md)).

## The problem

The time convention is $e^{-i \omega t}$. The total pressure $p$ satisfies the Helmholtz equation in the water, and the sphere $\Gamma$ is rigid:

$$
-\Delta p - k^2 p = 0 \ \text{ in the water}, \qquad
\frac{\partial p}{\partial n} = 0 \ \text{ on } \Gamma, \qquad
k = \frac{\omega}{c} = \frac{2 \pi \cdot 750}{1500} = \pi.
$$

The pressure is the sum of the incident wave $p_{\text{inc}} = e^{i k z}$ and of a scattered wave that only travels away from the sphere. On this page, $n$ is the unit normal of $\Gamma$ that points out of the water, hence into the sphere: $n_x = -x$ on the unit sphere.

## The kernel and the operators

### The Helmholtz kernel

The fundamental solution of the equation in 3D is the field at $x$ of a point source at $y$. With $r = |x - y|$,

$$
G(x, y) = \frac{e^{i k r}}{4 \pi r}, \qquad -\Delta_x G - k^2 G = \delta_y.
$$

Its gradient and its two normal derivatives are

$$
\begin{aligned}
\nabla_x G(x, y) &= -(1 - i k r) \, \frac{e^{i k r}}{4 \pi r^3} \, (x - y), \\
\frac{\partial G}{\partial n_y}(x, y) &= (1 - i k r) \, \frac{e^{i k r}}{4 \pi r^3} \, (x - y) \cdot n_y, \\
\frac{\partial G}{\partial n_x}(x, y) &= -(1 - i k r) \, \frac{e^{i k r}}{4 \pi r^3} \, (x - y) \cdot n_x.
\end{aligned}
$$

These are the parts `value`, `gradient_x`, `normal_y` and `normal_x` of the kernel `fe::Helmholtz` ([Kernels](../../bem/kernels.md)).

### The four operators

For a function $q$ or $p$ on $\Gamma$ and a point $x$ of $\Gamma$, the single layer $V$, the double layer $K$, the adjoint double layer $K'$ and the hypersingular operator $W$ are

$$
\begin{aligned}
(V q)(x) &= \int_\Gamma G(x, y) \, q(y) \, \mathrm{d}y, &
(K p)(x) &= \int_\Gamma \frac{\partial G}{\partial n_y}(x, y) \, p(y) \, \mathrm{d}y, \\
(K' q)(x) &= \int_\Gamma \frac{\partial G}{\partial n_x}(x, y) \, q(y) \, \mathrm{d}y, &
(W p)(x) &= -\frac{\partial}{\partial n_x} \int_\Gamma \frac{\partial G}{\partial n_y}(x, y) \, p(y) \, \mathrm{d}y.
\end{aligned}
$$

The kernel of $W$ behaves as $1 / r^3$, which is not integrable on a surface. The Galerkin method avoids it. Tested with a function $v$ and integrated by parts on $\Gamma$, the operator takes [Maue's form](../../getting-started/references.md#boundary-elements), which only needs $G$:

$$
\langle W p, v \rangle = \int_\Gamma \int_\Gamma G(x, y) \Big( \operatorname{curl}_S p(y) \cdot \operatorname{curl}_S v(x) - k^2 \, (n_x \cdot n_y) \, p(y) \, v(x) \Big) \mathrm{d}y \, \mathrm{d}x,
\qquad \operatorname{curl}_S p = \nabla p \times n.
$$

## The integral equation

### The representation formula

The formula of Green gives the pressure at each point $x$ of the water from its traces on the sphere, $p$ and $q = \partial p / \partial n$:

$$
p(x) = p_{\text{inc}}(x) + \int_\Gamma G(x, y) \, q(y) \, \mathrm{d}y - \int_\Gamma \frac{\partial G}{\partial n_y}(x, y) \, p(y) \, \mathrm{d}y.
$$

When $x$ tends to $\Gamma$ from the water, the second integral tends to $K p - p / 2$. The normal derivative of the first one tends to $K' q + q / 2$. The limits of the formula and of its normal derivative are therefore two equations between the same traces:

$$
\begin{aligned}
\frac{p}{2} + K p - V q &= p_{\text{inc}}, \\
\frac{q}{2} - K' q - W p &= \frac{\partial p_{\text{inc}}}{\partial n}.
\end{aligned}
$$

### The combination of Burton and Miller

The sphere is rigid, so $q = 0$, and $V$ and $K'$ disappear. The right solution satisfies each of the two equations that remain, but each one has other solutions at some resonances of the inside of the sphere. Their combination with a factor that is not real has a unique solution at every frequency. This is the method of [Burton and Miller](../../getting-started/references.md#boundary-elements). The formulation adds $1 / (i k)$ times the second equation to the first one:

$$
\frac{p}{2} + K p - \frac{1}{i k} \, W p = p_{\text{inc}} + \frac{1}{i k} \frac{\partial p_{\text{inc}}}{\partial n}.
$$

With this factor, the two terms of the right side have the same size. For the plane wave, $\partial p_{\text{inc}} / \partial n = i k \, n_z \, e^{i k z}$, so the right side is $(1 + n_z) \, e^{i k z}$. It is twice the incident wave at the point that the wave meets first, where $n_z = 1$, and zero at the opposite point.

### The final expression

The Galerkin method looks for $p$ in the space of the functions $P_1$ or $P_2$ on $\Gamma$, and tests the equation with every function $v$ of the same space. With the expressions of the kernels, the discrete problem is

$$
\begin{aligned}
\frac{1}{2} \int_\Gamma p(x) \, v(x) \, \mathrm{d}x
&+ \int_\Gamma \int_\Gamma (1 - i k r) \, \frac{e^{i k r}}{4 \pi r^3} \, \big( (x - y) \cdot n_y \big) \, p(y) \, v(x) \, \mathrm{d}y \, \mathrm{d}x \\
&- \frac{1}{i k} \int_\Gamma \int_\Gamma \frac{e^{i k r}}{4 \pi r} \Big( \operatorname{curl}_S p(y) \cdot \operatorname{curl}_S v(x) - k^2 \, (n_x \cdot n_y) \, p(y) \, v(x) \Big) \mathrm{d}y \, \mathrm{d}x \\
&= \int_\Gamma (1 + n_z) \, e^{i k z} \, v(x) \, \mathrm{d}x.
\end{aligned}
$$

With the basis functions $\varphi_j$ and the coefficients $p_j$ of $p = \sum_j p_j \varphi_j$, this is the linear system $\sum_j A_{ij} \, p_j = b_i$. The entry $A_{ij}$ is the left side for $p = \varphi_j$ and $v = \varphi_i$, and $b_i$ is the right side for $v = \varphi_i$. The matrix is dense, since the kernel connects every pair of cells. `acoustics.op()` is this left side, and `acoustics.right_sides` computes $b$.

### The far field

The representation formula also gives the pressure far from the sphere. In the direction of the unit vector $e$, $|R e - y| \approx R - e \cdot y$ when $R$ tends to infinity, so the scattered wave is $p_{\text{far}}(e) \, e^{i k R} / R$ with

$$
p_{\text{far}}(e) = \frac{i k}{4 \pi} \int_\Gamma (e \cdot n_y) \, e^{-i k \, e \cdot y} \, p(y) \, \mathrm{d}y.
$$

## The program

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

## The results

| Cells | $P_1$: $p$, far field | $P_2$: $p$, far field |
|---|---|---|
| 32 | 1.95, 3.96e-01 | 3.08e-01, 3.78e-02 |
| 128 | 4.30e-01, 4.33e-02 | 5.19e-02, 2.07e-03 |
| 512 | 8.99e-02, 4.61e-03 | 8.14e-03, 1.28e-04 |
| 2048 | 2.08e-02, 5.34e-04 | |

`exact` writes the pressure of the series at the points of the sphere. The norm of the exact pressure is 4.47, and the largest exact far field is 1.01. The 32 triangles are too coarse for $P_1$ at this frequency: the wavelength is 2, and their sides are 0.8 to 1 long. The pressure in $P_2$ tends to the order 3, the order of $P_2$ and of the cells of order 2, and its far field has the order 4. With 1026 unknowns in both cases, $P_2$ on 512 triangles is 4 times more accurate on the far field than $P_1$ on 2048.
