# Tutorial 14: A conductor with an absorbing coat

A conducting sphere of radius 0.8 has a coat of relative permittivity and permeability $2 + i$ up to the radius 1, in a vacuum where $k = 3$. The quantity of interest is the monostatic radar cross-section, which measures the energy that the sphere sends back to the source:

$$
\sigma = 4 \pi \, |E_{\text{far}}|^2
$$

in the direction of the source, for a wave of amplitude 1. It is 0.1446 for this sphere, against 1.636 for a conducting sphere of radius 1 without coat. The program computes it for 8 directions with two polarizations each. A sphere has the same cross-section from every side, so the 16 values must all be the exact one, which checks the columns of the sources as well.

## The problem

The index 0 is that of the vacuum and 1 that of the coat. The fields satisfy Maxwell's equations in both media, as in [tutorial 13](glass-sphere.md#the-problem):

$$
\operatorname{curl} E = i k_m \eta_m \, H, \qquad
\operatorname{curl} H = -\frac{i k_m}{\eta_m} \, E, \qquad
k_1 = k_0 \sqrt{\varepsilon_r \mu_r}, \qquad
\eta_1 = \eta_0 \sqrt{\mu_r / \varepsilon_r}.
$$

The relative permittivity $\varepsilon_r$ and permeability $\mu_r$ are equal, so $k_1 = 3 \, (2 + i) = 6 + 3 i$ and $\eta_1 = \eta_0$. The imaginary part of $k_1$ absorbs the wave. The coat has the impedance of the vacuum, so a wave at normal incidence enters a flat coat without reflection.

The tangential parts of $E$ and $H$ are continuous across the outer interface $\Gamma_1$, and the tangential part of $E$ is zero on the surface $\Gamma_2$ of the conductor. For each direction $d$ and each polarization $a$ orthogonal to $d$, the incident wave is

$$
E_{\text{inc}} = a \, e^{i k_0 \, d \cdot x}, \qquad
H_{\text{inc}} = \frac{1}{\eta_0} \, (d \times a) \, e^{i k_0 \, d \cdot x}.
$$

The unknowns are the currents $J_1 = n \times H$ and $M_1 = E \times n$ on $\Gamma_1$, and $J_2 = n \times H$ on $\Gamma_2$, where $M = E \times n$ vanishes. The normal $n$ points away from the centre on both interfaces: out of the coat on $\Gamma_1$, and into the coat on $\Gamma_2$.

## The kernels and the operators

With $r = |x - y|$, the kernel of the medium $m$ and its gradient are

$$
G_m(x, y) = \frac{e^{i k_m r}}{4 \pi r}, \qquad
\nabla_x G_m(x, y) = -(1 - i k_m r) \, \frac{e^{i k_m r}}{4 \pi r^3} \, (x - y).
$$

In the coat, $|e^{i k_1 r}| = e^{-3 r}$: the kernel decays with the distance, as the wave does.

The two operators are those of [tutorial 13](glass-sphere.md#the-operators-on-the-surface), now between two interfaces. For a current $u$ on $\Gamma_b$ and a test function $v$ on $\Gamma_a$,

$$
\begin{aligned}
\langle T_m^{ab} u, v \rangle &= i k_m \int_{\Gamma_a} \int_{\Gamma_b} G_m(x, y) \, u(y) \cdot v(x) \, \mathrm{d}y \, \mathrm{d}x
+ \frac{1}{i k_m} \int_{\Gamma_a} \int_{\Gamma_b} G_m(x, y) \operatorname{div}_\Gamma u(y) \operatorname{div}_\Gamma v(x) \, \mathrm{d}y \, \mathrm{d}x, \\
\langle K_m^{ab} u, v \rangle &= \int_{\Gamma_a} \int_{\Gamma_b} v(x) \cdot \big( \nabla_x G_m(x, y) \times u(y) \big) \, \mathrm{d}y \, \mathrm{d}x.
\end{aligned}
$$

They are the tangential parts on $\Gamma_a$ of the fields that the current $u$ radiates,

$$
T_m u = i k_m \int_{\Gamma_b} G_m \, u \, \mathrm{d}y - \frac{1}{i k_m} \, \nabla_x \int_{\Gamma_b} G_m \operatorname{div}_\Gamma u \, \mathrm{d}y, \qquad
K_m u = \int_{\Gamma_b} \nabla_x G_m \times u \, \mathrm{d}y.
$$

## The integral equations

### The representation of the fields

A current enters the formulas with the sign $+1$ in the medium behind the normal of its interface, and $-1$ in the medium in front of it. The coat is inside $\Gamma_1$ and outside $\Gamma_2$, so $J_1$ and $M_1$ have the sign $+1$ there, and $J_2$ the sign $-1$. The vacuum is outside $\Gamma_1$ and does not touch $\Gamma_2$. The fields are then

$$
\begin{aligned}
E &= E_{\text{inc}} + \eta_0 \, T_0 J_1 - K_0 M_1, &
H &= H_{\text{inc}} + \frac{1}{\eta_0} \, T_0 M_1 + K_0 J_1 && \text{in the vacuum}, \\
E &= -\eta_1 \, T_1 (J_1 - J_2) + K_1 M_1, &
H &= -\frac{1}{\eta_1} \, T_1 M_1 - K_1 (J_1 - J_2) && \text{in the coat}.
\end{aligned}
$$

### The system

The first two equations are the continuity of $E$ and $H$ across $\Gamma_1$, which is the PMCHWT formulation. The last one says that the tangential part of $E$ is zero on the conductor. It is called the electric field integral equation, or EFIE. The system is

$$
\begin{pmatrix}
\eta_0 T_0^{11} + \eta_1 T_1^{11} & -(K_0^{11} + K_1^{11}) & -\eta_1 T_1^{12} \\[1ex]
K_0^{11} + K_1^{11} & \dfrac{1}{\eta_0} T_0^{11} + \dfrac{1}{\eta_1} T_1^{11} & -K_1^{12} \\[1ex]
-\eta_1 T_1^{21} & K_1^{21} & \eta_1 T_1^{22}
\end{pmatrix}
\begin{pmatrix} J_1 \\[1ex] M_1 \\[1ex] J_2 \end{pmatrix}
= -\begin{pmatrix} E_{\text{inc}} \\[1ex] H_{\text{inc}} \\[1ex] 0 \end{pmatrix}.
$$

The signs are those of the oriented fields of the section [Several interfaces](../../bem/several-interfaces.md).

### The final expression

The Galerkin method looks for the three currents in the spaces $\mathrm{RT}_0$ of the two interfaces. With the test functions $v_1$ and $w_1$ on $\Gamma_1$ and $v_2$ on $\Gamma_2$, and the expressions of the operators, the discrete problem is the following. The equation of $E$ on $\Gamma_1$ is

$$
\begin{aligned}
&\int_{\Gamma_1} \int_{\Gamma_1} \Big( \big( i k_0 \eta_0 G_0 + i k_1 \eta_1 G_1 \big) \, J_1 \cdot v_1
+ \Big( \frac{\eta_0}{i k_0} G_0 + \frac{\eta_1}{i k_1} G_1 \Big) \operatorname{div}_\Gamma J_1 \operatorname{div}_\Gamma v_1 \Big) \mathrm{d}y \, \mathrm{d}x \\
&- \int_{\Gamma_1} \int_{\Gamma_1} v_1 \cdot \big( \nabla_x (G_0 + G_1) \times M_1 \big) \, \mathrm{d}y \, \mathrm{d}x \\
&- \int_{\Gamma_1} \int_{\Gamma_2} \eta_1 G_1 \Big( i k_1 \, J_2 \cdot v_1 + \frac{1}{i k_1} \operatorname{div}_\Gamma J_2 \operatorname{div}_\Gamma v_1 \Big) \mathrm{d}y \, \mathrm{d}x
= -\int_{\Gamma_1} E_{\text{inc}} \cdot v_1 \, \mathrm{d}x,
\end{aligned}
$$

the equation of $H$ on $\Gamma_1$ is

$$
\begin{aligned}
&\int_{\Gamma_1} \int_{\Gamma_1} w_1 \cdot \big( \nabla_x (G_0 + G_1) \times J_1 \big) \, \mathrm{d}y \, \mathrm{d}x \\
&+ \int_{\Gamma_1} \int_{\Gamma_1} \Big( \Big( \frac{i k_0}{\eta_0} G_0 + \frac{i k_1}{\eta_1} G_1 \Big) \, M_1 \cdot w_1
+ \Big( \frac{1}{i k_0 \eta_0} G_0 + \frac{1}{i k_1 \eta_1} G_1 \Big) \operatorname{div}_\Gamma M_1 \operatorname{div}_\Gamma w_1 \Big) \mathrm{d}y \, \mathrm{d}x \\
&- \int_{\Gamma_1} \int_{\Gamma_2} w_1 \cdot \big( \nabla_x G_1 \times J_2 \big) \, \mathrm{d}y \, \mathrm{d}x
= -\int_{\Gamma_1} H_{\text{inc}} \cdot w_1 \, \mathrm{d}x,
\end{aligned}
$$

and the equation of $E$ on the conductor is

$$
\begin{aligned}
&- \int_{\Gamma_2} \int_{\Gamma_1} \eta_1 G_1 \Big( i k_1 \, J_1 \cdot v_2 + \frac{1}{i k_1} \operatorname{div}_\Gamma J_1 \operatorname{div}_\Gamma v_2 \Big) \mathrm{d}y \, \mathrm{d}x
+ \int_{\Gamma_2} \int_{\Gamma_1} v_2 \cdot \big( \nabla_x G_1 \times M_1 \big) \, \mathrm{d}y \, \mathrm{d}x \\
&+ \int_{\Gamma_2} \int_{\Gamma_2} \eta_1 G_1 \Big( i k_1 \, J_2 \cdot v_2 + \frac{1}{i k_1} \operatorname{div}_\Gamma J_2 \operatorname{div}_\Gamma v_2 \Big) \mathrm{d}y \, \mathrm{d}x = 0.
\end{aligned}
$$

In each double integral, the test function is taken at $x$, on the first interface, and the current at $y$, on the second one. The matrix does not depend on the incident wave, so the 16 sources are 16 right sides of one system.

### The far field and the cross-section

The vacuum only touches $\Gamma_1$, so the far field in the direction of the unit vector $e$ comes from $J_1$ and $M_1$:

$$
E_{\text{far}}(e) = \frac{i k_0}{4 \pi} \int_{\Gamma_1} e^{-i k_0 \, e \cdot y} \Big( \eta_0 \big( J_1(y) - (e \cdot J_1(y)) \, e \big) - e \times M_1(y) \Big) \mathrm{d}y.
$$

A wave of direction $d$ comes from the direction $-d$, so its monostatic cross-section is $\sigma = 4 \pi \, |E_{\text{far}}(-d)|^2$.

## The program

The program follows the path for large problems: the blocks are H-matrices, and GMRES solves for the 16 sources together, with an H-LU at $10^{-2}$ as its preconditioner.

```cpp
const fe::Mesh<T, 2, 3> outer = unit_sphere(level), inner = unit_sphere(level, radius);
const T frequency = k * light / (2 * pi);
const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                fe::Medium<C>::electromagnetic(1, frequency, epsilon, mu),
                                fe::Medium<C>::perfect_conductor(2)},
                               {{&outer, 1, 0}, {&inner, 2, 1}});

// Waves from 8 directions, each with two polarizations: 16 sources, whose ids are 0 to 15.
fe::PointMatrix<T, 3> back(3, 8);  // the directions towards the sources
std::vector<fe::ElectromagneticPlaneWave<T>> waves;
for (int j = 0; j < 8; ++j) {
  const Eigen::Vector3d d(std::sin(pi * j / 8), 0, std::cos(pi * j / 8)), y(0, 1, 0);
  back.col(j) = -d;
  waves.emplace_back(2 * j, 0, d, y.cast<C>());
  waves.emplace_back(2 * j + 1, 0, d, y.cross(d).cast<C>());
}
std::vector<const fe::ElectromagneticSource<T>*> sources;
for (const auto& wave : waves) sources.push_back(&wave);
const fe::MaxwellFormulation maxwell(model, sources);

// J and M on the outer interface and J on the conductor: 3 x 3 blocks, each an H-matrix.
fe::MatrixOptions options;
options.threads = max_threads;
options.hierarchical.tolerance = 1e-4;
fe::BlockMatrix<C> Z;
fe::assemble(maxwell.op(), Z, {fe::Format::hierarchical}, options);

// GMRES on the 16 sources together, with an H-LU at 1e-2 as its preconditioner.
fe::MatrixOptions coarse = options;
coarse.hierarchical.tolerance = 1e-2;
const fe::Decomposition<C> M(Z.copy(), fe::Factorization::lu, coarse);
fe::Matrix<C> b, x;
maxwell.right_sides(b);
x.setZero(b.rows(), b.cols());
fe::GmresOptions iterations;
iterations.tolerance = 1e-6;
iterations.threads = max_threads;
const std::vector<fe::GmresResult> results = fe::gmres(Z, b, x, &M, iterations);
```

The far field has one column per source and 3 rows per direction, so one call gives what every source sends in every direction. `column(id)` finds the column of a source:

```cpp
// The far field of every source in every direction, and the cross-section of each source in its own direction.
fe::Matrix<C> far(3 * back.cols(), x.cols());
maxwell.far_field(x, back, far);
double largest = 0;
int most = 0;
for (const auto& wave : waves) {
  const int column = maxwell.column(wave.id());
  const double sigma = cross_section(far.col(column).segment<3>(3 * (wave.id() / 2)));
  largest = std::max(largest, std::abs(sigma / exact - 1));
```

## The results

The largest error of the 16 cross-sections is 19 % with 128 triangles on each sphere, and 2.0 % with 512. At these sizes, the blocks have no low-rank part and the H-matrices store the dense ones, so GMRES needs one iteration only. The following table shows how the two formats behave when the problem grows, on 8 threads, for the 16 sources. The H-LU has a tolerance of $10^{-1}$ here, and the dense blocks are solved by their LU.

| Unknowns | Error | Dense: assembly, memory, LU and solve | H-matrices: assembly, memory, H-LU, GMRES |
|---|---|---|---|
| 2,304 | 2.0e-02 | 3.5 s, 0.08 GB, 1.6 s | 3.5 s, 0.08 GB, 0.6 s, 0.1 s |
| 9,216 | 2.6e-03 | 21 s, 1.4 GB, 57 s | 30 s, 0.9 GB, 13 s, 2.6 s (5 iterations) |
| 36,864 | 3.4e-04 | 22 GB, not computed | 170 s, 5.1 GB, 67 s, 15 s (6 iterations) |

Below a few thousand unknowns, the dense blocks are as good and simpler.

Around 10,000, the H-matrices take less time in total, because of the decomposition. Beyond, the dense LU grows 64 times at each refinement, and the H-matrices 5 to 6 times.
