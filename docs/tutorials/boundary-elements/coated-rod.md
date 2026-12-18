# Tutorial 12: A coated rod, in 2D

A rigid rod of radius 0.5 has a coat up to the radius 1, made of a fluid that is slower and denser than the water around. The wave comes along $x$ at 500 Hz. The model has two interfaces and three media, and the formulation has three unknowns: $p$ and $\partial p / \partial n$ on the outer interface, between the two fluids, and $p$ on the rod.

## The problem

The index 0 is that of the water and 1 that of the coat. Their densities are $\rho_0 = 1000$ and $\rho_1 = 1300$, and their wavenumbers $k_m = \omega / c_m$ are $k_0 = 2.09$ and $k_1 = 3.49$, with the celerities 1500 and 900 m/s. The outer interface $\Gamma_1$ is the circle of radius 1, and the surface of the rod $\Gamma_2$ is the circle of radius 0.5. The pressure satisfies

$$
-\Delta p - k_m^2 \, p = 0 \ \text{ in each fluid } m, \qquad
p \text{ and } \frac{1}{\rho} \frac{\partial p}{\partial n} \text{ are continuous across } \Gamma_1, \qquad
\frac{\partial p}{\partial n} = 0 \ \text{ on } \Gamma_2.
$$

In the water, the pressure is the sum of the incident wave $p_{\text{inc}} = e^{i k_0 \, e_x \cdot x}$ and of a wave that only travels away from the rod. On this page, $n$ is the normal of the two meshes, which points away from the axis: out of the coat on $\Gamma_1$, and into the coat on $\Gamma_2$.

## The kernels and the operators

### The Helmholtz kernel in 2D

In 2D, the fundamental solution is a Hankel function. With $r = |x - y|$, the kernel of the fluid $m$ is

$$
G_m(x, y) = \frac{i}{4} \, H_0^{(1)}(k_m r).
$$

The derivative of $H_0^{(1)}$ is $-H_1^{(1)}$, so its normal derivatives are

$$
\begin{aligned}
\frac{\partial G_m}{\partial n_y}(x, y) &= \frac{i k_m}{4} \, H_1^{(1)}(k_m r) \, \frac{(x - y) \cdot n_y}{r}, \\
\frac{\partial G_m}{\partial n_x}(x, y) &= -\frac{i k_m}{4} \, H_1^{(1)}(k_m r) \, \frac{(x - y) \cdot n_x}{r}.
\end{aligned}
$$

### The operators between two interfaces

A fluid may touch several interfaces, and its operators connect all of them. For $x$ on the interface $\Gamma_a$ and a function $u$ on the interface $\Gamma_b$, the operators of the fluid $m$ are

$$
\begin{aligned}
(V_m^{ab} u)(x) &= \int_{\Gamma_b} G_m(x, y) \, u(y) \, \mathrm{d}y, &
(K_m^{ab} u)(x) &= \int_{\Gamma_b} \frac{\partial G_m}{\partial n_y}(x, y) \, u(y) \, \mathrm{d}y, \\
(K_m'^{\,ab} u)(x) &= \int_{\Gamma_b} \frac{\partial G_m}{\partial n_x}(x, y) \, u(y) \, \mathrm{d}y, &
(W_m^{ab} u)(x) &= -\frac{\partial}{\partial n_x} \int_{\Gamma_b} \frac{\partial G_m}{\partial n_y}(x, y) \, u(y) \, \mathrm{d}y.
\end{aligned}
$$

They are the single layer, the double layer, the adjoint double layer and the hypersingular operator. The last one is computed in Maue's form, where $\partial / \partial s$ is the derivative along each curve, in the direction of $n$ turned by a quarter of a turn:

$$
\langle W_m^{ab} u, v \rangle = \int_{\Gamma_a} \int_{\Gamma_b} G_m(x, y) \Big( \frac{\partial u}{\partial s}(y) \, \frac{\partial v}{\partial s}(x) - k_m^2 \, (n_x \cdot n_y) \, u(y) \, v(x) \Big) \mathrm{d}y \, \mathrm{d}x.
$$

## The integral equations

### In each fluid

In the fluid $m$, let $p$ and $q_m = \partial p / \partial n_m$ be the traces of the pressure, with $n_m$ the normal out of this fluid. The formula of Green gives the pressure in the fluid from the traces on all its interfaces,

$$
p(x) = p_{\text{inc}}(x) + \int G_m(x, y) \, q_m(y) \, \mathrm{d}y - \int \frac{\partial G_m}{\partial n_{m,y}}(x, y) \, p(y) \, \mathrm{d}y,
$$

with the incident wave in the water only. Its limit on the interfaces and that of its normal derivative are the two equations of [tutorial 11](rigid-sphere.md#the-integral-equation),

$$
\begin{aligned}
\frac{p}{2} + K_m \, p - V_m \, q_m &= p_{\text{inc}}, \\
\frac{q_m}{2} - K'_m \, q_m - W_m \, p &= \frac{\partial p_{\text{inc}}}{\partial n_m},
\end{aligned}
$$

where the operators are here those of the normal $n_m$, and cover all the interfaces of the fluid. The right sides are zero in the coat.

### The unknowns

The unknowns are $p_1$ and $q_1 = \partial p / \partial n$ on $\Gamma_1$, the second one seen from the water, and $p_2$ on $\Gamma_2$. The other traces follow from them. In the water, $n_0 = -n$, so $q_0 = -q_1$. In the coat, $n_1 = n$ on $\Gamma_1$, and the continuity of $(1 / \rho) \, \partial p / \partial n$ gives $q = (\rho_1 / \rho_0) \, q_1$. On the rod, $n_1 = -n$ and $q = 0$.

### The combinations

- On the outer interface, the formulation takes the sum of the second equations of the two fluids, each one multiplied by $\rho_0 / \rho_m$, and the difference of the first equations. The terms $q_m / 2$ cancel in the sum, since the normals of the two fluids are opposite, and the terms $p / 2$ cancel in the difference.
- On the rod, the two equations of the coat are combined as in [tutorial 11](rigid-sphere.md), with the factor $1 / (i k_1)$ of Burton and Miller on the second one.

### The final expression

With the normal $n$ of the meshes in every operator, the three equations are the following system. Its first line is the sum above with the opposite sign, and its second line is the equation of the coat minus that of the water. The signs of the blocks between $\Gamma_1$ and $\Gamma_2$ come from $n_1 = -n$ on the rod:

$$
\begin{pmatrix}
W_0^{11} + \dfrac{\rho_0}{\rho_1} W_1^{11} & K_0'^{\,11} + K_1'^{\,11} & -\dfrac{\rho_0}{\rho_1} W_1^{12} \\[2ex]
K_0^{11} + K_1^{11} & -V_0^{11} - \dfrac{\rho_1}{\rho_0} V_1^{11} & -K_1^{12} \\[2ex]
K_1^{21} + \dfrac{1}{i k_1} W_1^{21} & -\dfrac{\rho_1}{\rho_0} \Big( V_1^{21} - \dfrac{1}{i k_1} K_1'^{\,21} \Big) & \dfrac{1}{2} - K_1^{22} - \dfrac{1}{i k_1} W_1^{22}
\end{pmatrix}
\begin{pmatrix} p_1 \\[2ex] q_1 \\[2ex] p_2 \end{pmatrix}
=
\begin{pmatrix} \dfrac{\partial p_{\text{inc}}}{\partial n} \\[2ex] -p_{\text{inc}} \\[2ex] 0 \end{pmatrix}.
$$

The water appears in the four blocks of $\Gamma_1$ only, since it does not touch the rod. For the plane wave, $\partial p_{\text{inc}} / \partial n = i k_0 \, (e_x \cdot n) \, e^{i k_0 \, e_x \cdot x}$.

The Galerkin method tests the first equation with the functions $v$ of $P_2$ on $\Gamma_1$, the second one with the functions $w$ of $\mathrm{DG}_1$ on $\Gamma_1$, and the third one with the functions $v$ of $P_2$ on $\Gamma_2$. Each block is a double integral. For example, the first equation is

$$
\begin{aligned}
&\int_{\Gamma_1} \int_{\Gamma_1} \frac{i}{4} \Big( H_0^{(1)}(k_0 r) + \frac{\rho_0}{\rho_1} H_0^{(1)}(k_1 r) \Big) \frac{\partial p_1}{\partial s}(y) \, \frac{\partial v}{\partial s}(x) \, \mathrm{d}y \, \mathrm{d}x \\
&- \int_{\Gamma_1} \int_{\Gamma_1} \frac{i}{4} \Big( k_0^2 H_0^{(1)}(k_0 r) + \frac{\rho_0}{\rho_1} k_1^2 H_0^{(1)}(k_1 r) \Big) (n_x \cdot n_y) \, p_1(y) \, v(x) \, \mathrm{d}y \, \mathrm{d}x \\
&- \int_{\Gamma_1} \int_{\Gamma_1} \frac{i}{4} \Big( k_0 H_1^{(1)}(k_0 r) + k_1 H_1^{(1)}(k_1 r) \Big) \frac{(x - y) \cdot n_x}{r} \, q_1(y) \, v(x) \, \mathrm{d}y \, \mathrm{d}x \\
&- \frac{\rho_0}{\rho_1} \int_{\Gamma_1} \int_{\Gamma_2} \frac{i}{4} H_0^{(1)}(k_1 r) \Big( \frac{\partial p_2}{\partial s}(y) \, \frac{\partial v}{\partial s}(x) - k_1^2 \, (n_x \cdot n_y) \, p_2(y) \, v(x) \Big) \mathrm{d}y \, \mathrm{d}x
= \int_{\Gamma_1} \frac{\partial p_{\text{inc}}}{\partial n} \, v \, \mathrm{d}x.
\end{aligned}
$$

### The pressure at any point

Once the system is solved, the formula of Green gives the pressure in each fluid:

$$
\begin{aligned}
p(x) &= p_{\text{inc}}(x) + \int_{\Gamma_1} \frac{\partial G_0}{\partial n_y} \, p_1 - \int_{\Gamma_1} G_0 \, q_1 && \text{in the water}, \\
p(x) &= \frac{\rho_1}{\rho_0} \int_{\Gamma_1} G_1 \, q_1 - \int_{\Gamma_1} \frac{\partial G_1}{\partial n_y} \, p_1 + \int_{\Gamma_2} \frac{\partial G_1}{\partial n_y} \, p_2 && \text{in the coat}.
\end{aligned}
$$

## The program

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

## The results

| Lines per interface | $p$ | $\partial p / \partial n$ | $p$ on the rod | $p$ at the points |
|---|---|---|---|---|
| 8 | 5.69e-02 | 3.89e-01 | 3.74e-02 | 2.11e-02 |
| 16 | 9.39e-03 | 9.87e-02 | 5.72e-03 | 3.76e-03 |
| 32 | 1.31e-03 | 2.44e-02 | 7.68e-04 | 4.45e-04 |
| 64 | 1.70e-04 | 6.08e-03 | 9.80e-05 | 4.99e-05 |
| last order | 2.95 | 2.01 | 2.97 | 3.16 |

The orders are 3 for the pressures in $P_2$, and 2 for the normal derivative in $\mathrm{DG}_1$.
