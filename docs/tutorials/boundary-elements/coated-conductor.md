# Tutorial 14: A conductor with an absorbing coat

A conducting sphere of radius 0.8 has a coat of relative permittivity and permeability $2 + i$ up to the radius 1, in a vacuum where $k = 3$. The quantity of interest is the monostatic radar cross-section

$$
\sigma = 4 \pi \, |E_{\text{far}}|^2
$$

in the direction of the source, for a wave of amplitude 1. It is 0.1446 for this sphere, against 1.636 for a conducting sphere of radius 1 without coat. The program computes it for 8 directions with two polarizations each. A sphere has the same cross-section from every side, so the 16 values must all be the exact one, which checks the columns of the sources as well.

The unknowns are the currents $J_1$ and $M_1$ on the outer interface and $J_2$ on the conductor, where $M$ vanishes. With the index 0 for the vacuum and 1 for the coat, and the operators of [tutorial 13](glass-sphere.md), the system is

$$
\begin{aligned}
(\eta_0 T_0 + \eta_1 T_1) \, J_1 - (K_0 + K_1) \, M_1 - \eta_1 T_1 \, J_2 &= -E_{\text{inc}}, \\
(K_0 + K_1) \, J_1 + \Big( \frac{1}{\eta_0} T_0 + \frac{1}{\eta_1} T_1 \Big) M_1 - K_1 \, J_2 &= -H_{\text{inc}}, \\
-\eta_1 T_1 \, J_1 + K_1 \, M_1 + \eta_1 T_1 \, J_2 &= 0.
\end{aligned}
$$

The first two equations are the continuity of $E$ and $H$ across the outer interface. The last one says that the tangential part of $E$ is zero on the conductor. The signs are those of the oriented fields of the section [Several interfaces](../../bem/several-interfaces.md): the coat is inside the outer interface and outside the inner one.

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

The largest error of the 16 cross-sections is 19 % with 128 triangles on each sphere, and 2.0 % with 512. At these sizes, the blocks have no low-rank part and the H-matrices store the dense ones, so GMRES needs one iteration only. The following table shows how the two formats behave when the problem grows, on 8 threads, for the 16 sources. The H-LU has a tolerance of $10^{-1}$ here, and the dense blocks are solved by their LU.

| Unknowns | Error | Dense: assembly, memory, LU and solve | H-matrices: assembly, memory, H-LU, GMRES |
|---|---|---|---|
| 2,304 | 2.0e-02 | 3.5 s, 0.08 GB, 1.6 s | 3.5 s, 0.08 GB, 0.6 s, 0.1 s |
| 9,216 | 2.6e-03 | 21 s, 1.4 GB, 57 s | 30 s, 0.9 GB, 13 s, 2.6 s (5 iterations) |
| 36,864 | 3.4e-04 | 22 GB, not computed | 170 s, 5.1 GB, 67 s, 15 s (6 iterations) |

Below a few thousand unknowns, the dense blocks are as good and simpler.

Around 10,000, the H-matrices take less time in total, because of the decomposition. Beyond, the dense LU grows 64 times at each refinement, and the H-matrices 5 to 6 times.
