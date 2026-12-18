# Tutorial 13: A sphere of glass

A plane wave of the vacuum with $k = 2$ meets a sphere of radius 1, of relative permittivity $2.25 + 0.1 i$. The formulation is PMCHWT, whose unknowns are two currents on the surface of the sphere.

## The problem

The index 0 is that of the vacuum and 1 that of the glass. With the time convention $e^{-i \omega t}$, the electric and magnetic fields satisfy Maxwell's equations in each medium $m$,

$$
\operatorname{curl} E = i k_m \eta_m \, H, \qquad
\operatorname{curl} H = -\frac{i k_m}{\eta_m} \, E,
$$

where $k_m = \omega \sqrt{\varepsilon_m \mu_m}$ is the wavenumber and $\eta_m = \sqrt{\mu_m / \varepsilon_m}$ the impedance. Here $k_0 = 2$, and the relative permittivity $\varepsilon_r$ of the glass gives

$$
k_1 = k_0 \sqrt{\varepsilon_r} = 3.0007 + 0.0667 \, i, \qquad
\eta_1 = \frac{\eta_0}{\sqrt{\varepsilon_r}} = (0.6662 - 0.0148 \, i) \, \eta_0.
$$

The tangential parts of $E$ and $H$ are continuous across the surface $\Gamma$. In the vacuum, the fields are the sum of the incident wave and of a wave that only travels away from the sphere. The incident wave travels along $z$:

$$
E_{\text{inc}} = e_x \, e^{i k_0 z}, \qquad
H_{\text{inc}} = \frac{1}{\eta_0} \, e_y \, e^{i k_0 z}.
$$

The unknowns are the currents

$$
J = n \times H, \qquad M = E \times n \qquad \text{on } \Gamma,
$$

with $n$ the normal out of the sphere. They are the same seen from both sides, since they only depend on the tangential parts of the fields.

## The kernels and the operators

### The kernel

Each component of the fields satisfies the Helmholtz equation, so the kernel of the medium $m$ is the one of [tutorial 11](rigid-sphere.md#the-helmholtz-kernel). With $r = |x - y|$,

$$
G_m(x, y) = \frac{e^{i k_m r}}{4 \pi r}, \qquad
\nabla_x G_m(x, y) = -(1 - i k_m r) \, \frac{e^{i k_m r}}{4 \pi r^3} \, (x - y).
$$

### The fields of a current

A tangential current $u$ on $\Gamma$ radiates two fields in the medium $m$. At a point $x$ out of $\Gamma$, they are

$$
\begin{aligned}
(T_m u)(x) &= i k_m \int_\Gamma G_m(x, y) \, u(y) \, \mathrm{d}y - \frac{1}{i k_m} \, \nabla_x \int_\Gamma G_m(x, y) \operatorname{div}_\Gamma u(y) \, \mathrm{d}y, \\
(K_m u)(x) &= \operatorname{curl}_x \int_\Gamma G_m(x, y) \, u(y) \, \mathrm{d}y = \int_\Gamma \nabla_x G_m(x, y) \times u(y) \, \mathrm{d}y,
\end{aligned}
$$

where $\operatorname{div}_\Gamma$ is the divergence on the surface. Each one is the curl of the other up to a factor: $\operatorname{curl} T_m u = i k_m K_m u$ and $\operatorname{curl} K_m u = -i k_m T_m u$. This is the structure of Maxwell's equations.

### The operators on the surface

On $\Gamma$, the Galerkin method tests the tangential parts of these fields with tangential functions $v$. An integration by parts moves the gradient of $T_m$ to $v$, so the two operators are

$$
\begin{aligned}
\langle T_m u, v \rangle &= i k_m \int_\Gamma \int_\Gamma G_m(x, y) \, u(y) \cdot v(x) \, \mathrm{d}y \, \mathrm{d}x
+ \frac{1}{i k_m} \int_\Gamma \int_\Gamma G_m(x, y) \operatorname{div}_\Gamma u(y) \operatorname{div}_\Gamma v(x) \, \mathrm{d}y \, \mathrm{d}x, \\
\langle K_m u, v \rangle &= \int_\Gamma \int_\Gamma v(x) \cdot \big( \nabla_x G_m(x, y) \times u(y) \big) \, \mathrm{d}y \, \mathrm{d}x.
\end{aligned}
$$

They are the operators $T$ and $K$ of the section [Several interfaces](../../bem/several-interfaces.md). The functions $u$ and $v$ need a divergence, which is why they are in the spaces $\mathrm{RT}_k$ of Raviart and Thomas.

## The integral equations

### The representation of the fields

The formulas of [Stratton and Chu](../../getting-started/references.md#boundary-elements) give the fields in each medium from the currents on its boundary. With the normal $n$ out of the sphere, the currents enter with the sign $+1$ in the glass, which is behind the normal, and $-1$ in the vacuum:

$$
\begin{aligned}
E &= E_{\text{inc}} + \eta_0 \, T_0 J - K_0 M, &
H &= H_{\text{inc}} + \frac{1}{\eta_0} \, T_0 M + K_0 J && \text{in the vacuum}, \\
E &= -\eta_1 \, T_1 J + K_1 M, &
H &= -\frac{1}{\eta_1} \, T_1 M - K_1 J && \text{in the glass}.
\end{aligned}
$$

When $x$ tends to $\Gamma$, the tangential part of $T_m u$ has the same limit from both sides. That of $K_m u$ is the operator on the surface plus a term in $\pm u \times n / 2$, whose sign depends on the side.

### The continuity of the fields

The formulation of [Poggio, Miller, Chang, Harrington, Wu and Tsai](../../getting-started/references.md#boundary-elements), called PMCHWT, writes that the tangential parts of the two expressions of $E$ are equal on $\Gamma$, and those of $H$ too. The terms in $u \times n / 2$ are the same in both media, so they cancel. The system is

$$
\begin{pmatrix}
\eta_0 T_0 + \eta_1 T_1 & -(K_0 + K_1) \\[1ex]
K_0 + K_1 & \dfrac{1}{\eta_0} T_0 + \dfrac{1}{\eta_1} T_1
\end{pmatrix}
\begin{pmatrix} J \\[1ex] M \end{pmatrix}
= -\begin{pmatrix} E_{\text{inc}} \\[1ex] H_{\text{inc}} \end{pmatrix}.
$$

The sign of the right side is that of the vacuum, which is outside the sphere.

### The final expression

The Galerkin method looks for $J$ and $M$ in $\mathrm{RT}_k$, and tests the first equation with every function $v$ of this space and the second one with every function $w$. With the expressions of the operators, the discrete problem is

$$
\begin{aligned}
&\int_\Gamma \int_\Gamma \big( i k_0 \eta_0 G_0 + i k_1 \eta_1 G_1 \big) \, J(y) \cdot v(x) \, \mathrm{d}y \, \mathrm{d}x
+ \int_\Gamma \int_\Gamma \Big( \frac{\eta_0}{i k_0} G_0 + \frac{\eta_1}{i k_1} G_1 \Big) \operatorname{div}_\Gamma J(y) \operatorname{div}_\Gamma v(x) \, \mathrm{d}y \, \mathrm{d}x \\
&\qquad - \int_\Gamma \int_\Gamma v(x) \cdot \big( \nabla_x (G_0 + G_1) \times M(y) \big) \, \mathrm{d}y \, \mathrm{d}x
= -\int_\Gamma E_{\text{inc}} \cdot v \, \mathrm{d}x, \\[1ex]
&\int_\Gamma \int_\Gamma \Big( \frac{i k_0}{\eta_0} G_0 + \frac{i k_1}{\eta_1} G_1 \Big) \, M(y) \cdot w(x) \, \mathrm{d}y \, \mathrm{d}x
+ \int_\Gamma \int_\Gamma \Big( \frac{1}{i k_0 \eta_0} G_0 + \frac{1}{i k_1 \eta_1} G_1 \Big) \operatorname{div}_\Gamma M(y) \operatorname{div}_\Gamma w(x) \, \mathrm{d}y \, \mathrm{d}x \\
&\qquad + \int_\Gamma \int_\Gamma w(x) \cdot \big( \nabla_x (G_0 + G_1) \times J(y) \big) \, \mathrm{d}y \, \mathrm{d}x
= -\int_\Gamma H_{\text{inc}} \cdot w \, \mathrm{d}x.
\end{aligned}
$$

This is a system of $2 \times 2$ blocks, whose unknowns are the coefficients of $J$ and then those of $M$. `maxwell.op()` is the left side, and `maxwell.right_sides` computes the right one.

### The far field

Far from the sphere, in the direction of the unit vector $e$, the scattered electric field is $E_{\text{far}}(e) \, e^{i k_0 R} / R$. The representation in the vacuum gives

$$
E_{\text{far}}(e) = \frac{i k_0}{4 \pi} \int_\Gamma e^{-i k_0 \, e \cdot y} \Big( \eta_0 \big( J(y) - (e \cdot J(y)) \, e \big) - e \times M(y) \Big) \mathrm{d}y.
$$

It is orthogonal to $e$, since a wave is transverse far from its source.

## The program

The currents are in $\mathrm{RT}_0$ and then in $\mathrm{RT}_1$:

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

## The results

| Cells | $\mathrm{RT}_0$: $\eta J$, $M$, far field | $\mathrm{RT}_1$: $\eta J$, $M$, far field |
|---|---|---|
| 8 | | 1.06, 8.14e-01, 2.22e-01 |
| 32 | 1.34, 9.26e-01, 4.72e-02 | 2.86e-01, 2.03e-01, 2.09e-02 |
| 128 | 6.94e-01, 4.67e-01, 3.43e-03 | 7.29e-02, 4.99e-02, 1.45e-03 |
| 512 | 3.44e-01, 2.31e-01, 3.46e-04 | |

The norms of the exact $\eta J$ and $M$ are 3.54 and 2.79, and the largest exact far field is 1.46. The currents have the orders 1 and 2 of their spaces. The far field has an order of 3 at least, even in $\mathrm{RT}_0$: with 512 triangles, its error is 1000 times smaller than that of the currents.
