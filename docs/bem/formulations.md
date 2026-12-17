# 40.8 Sources and ready-made formulations

The high level chooses the equations from the media of the model. `fe::AcousticFormulation` treats fluids, rigid and soft bodies in 2D and 3D, and `fe::MaxwellFormulation` treats dielectric, lossy, magnetic and perfectly conducting media in 3D. A formulation is built on the medium level: it makes the spaces on the meshes of the model, fills a `BoundaryOperator`, which the user assembles into any storage, and computes the right sides of its sources.

## Sources

A source has an id, unique among the sources of a formulation, and the id of the medium it radiates in. The standard sources are the following.

- `AcousticPlaneWave<T, SpaceDim>(id, medium, direction, amplitude = 1)` is $p = \text{amplitude} \; e^{i k \, d \cdot x}$, where $d$ is the unit vector of the direction.
- `AcousticPointSource<T, SpaceDim>(id, medium, position, amplitude = 1)` is a monopole: $p$ is the amplitude times the fundamental solution, $e^{i k r} / (4 \pi r)$ in 3D and $(i / 4) \, H_0^{(1)}(k r)$ in 2D.
- `ElectromagneticPlaneWave<T>(id, medium, direction, polarization)` is $E = \text{polarization} \; e^{i k \, d \cdot x}$ with $H = d \times E / \eta$. The polarization is orthogonal to the direction, gives the amplitude, and may be complex.
- `ElectricDipole<T>(id, medium, position, moment)` is an electric dipole. Its moment is that of its current, in A m, which is $-i \omega$ times the dipole moment.

**A source of the user** derives from `AcousticSource` or `ElectromagneticSource` and writes one function, `incident`, which gives the incident fields at a batch of points. It receives the wavenumber of the medium, and also the impedance in electromagnetism. Its values are $p$ and $\nabla p$ in acoustics, $E$ and $H$ in electromagnetism. Here are two monopoles out of phase:

```cpp
/// Two monopoles out of phase: an acoustic dipole along z at x0, of spacing d.
class AcousticDipole final : public fe::AcousticSource<T, 3> {
 public:
  AcousticDipole(int id, int medium, const Eigen::Vector3d& x0, double d)
      : fe::AcousticSource<T, 3>(id, medium), x0_(x0), d_(d) {}
  void incident(C k, fe::PointsIn<T, 3> x, fe::MatrixOut<C> values) const override {
    values.setZero();
    for (const double sign : {1.0, -1.0}) {
      const Eigen::Vector3d s = x0_ + sign * d_ / 2 * Eigen::Vector3d::UnitZ();
      for (Eigen::Index j = 0; j < x.cols(); ++j) {
        const Eigen::Vector3d r = x.col(j) - s;
        const double n = r.norm();
        const C g = std::exp(C(0, 1) * k * n) / (4 * pi * n);
        values(0, j) += sign * g;                                                       // p
        values.col(j).tail<3>() += sign * g * (C(0, 1) * k - 1 / n) / n * r.cast<C>();  // grad p
      }
    }
  }

 private:
  Eigen::Vector3d x0_;
  double d_;
};
```

The formulations integrate the incident fields over the cells, with the degree `near_degree` of `BemQuadrature` plus twice that of the functions. A source closer to an interface than the size of its cells needs a larger `near_degree`.

## Acoustics

A rigid sphere in water receives three sources. The right sides have one column per source, in the order of the list, and `column(id)` finds the column of a source:

```cpp
// A rigid sphere in water at 500 Hz, lit by a plane wave, by a monopole and by the dipole of the user.
const fe::BemModel<T, 3> model({fe::Medium<C>::acoustic(0, 500, 1500, 1000), fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
const fe::AcousticPlaneWave<T, 3> wave(1, 0, {0, 0, 1});          // id, medium, direction, amplitude = 1
const fe::AcousticPointSource<T, 3> monopole(2, 0, {0, 0, 3});    // id, medium, position, amplitude = 1
const AcousticDipole dipole(3, 0, {0, 0, 3}, 0.05);               // the class of the user above
fe::AcousticOptions acoustic_options;
acoustic_options.order = 2;  // P2 for p, DG of order 1 for dp/dn
const fe::AcousticFormulation acoustics(model, {&wave, &monopole, &dipole}, acoustic_options);

fe::DenseMatrix<C> A;
fe::assemble(acoustics.op(), A, options);
fe::Matrix<C> x;
acoustics.right_sides(x);  // one column per source
const fe::Decomposition<C> lu(std::move(A), fe::Factorization::lu, options);
lu.solve(x, options.threads);
// 258 unknowns, |p| = 1.68261 where the wave meets the sphere, exact 1.68624
```

The unknowns of each interface depend on its two media. They follow the order of the interfaces in the model, and `op().trial(j)` gives the space and the basis of unknown $j$.

| Interface | Unknowns | Equations |
|---|---|---|
| between two fluids | p, then $\partial p / \partial n$ seen from the outside medium | the sums of the equations of the two media, a first-kind system of PMCHWT type |
| a fluid and a rigid medium | p | Burton-Miller, or the direct second-kind equation |
| a fluid and a soft medium | $\partial p / \partial n$ | Burton-Miller, or the single layer |
| an open interface with a rigid side | the jump of p | the hypersingular operator |
| an open interface with a soft side | the jump of $\partial p / \partial n$ | the single layer |

- $p$ and $(1 / \rho) \, \partial p / \partial n$ are continuous between two fluids, and $n$ is the normal of the mesh. $p$ is in the Lagrange space of order `AcousticOptions::order`, and $\partial p / \partial n$ in the DG space one order below.
- An open interface with a rigid or a soft side is a screen: the fluid is on both of its sides. The jump is the value on the side of the fluid that the model gives, minus the value on the other side. The jump of $p$ vanishes on the edge, so the functions of the edge are left out, through the basis of the field.
- The equations of [Burton and Miller](../getting-started/references.md#boundary-elements) (`burton_miller`, on by default) combine the equation of $p$ with that of its normal derivative. Without them, the exterior problem has no unique solution at the frequencies where the inside of the body resonates.

On a sphere of radius 1 at $k = \pi$, the first of these frequencies, the condition number is 15 900 without the combination and 9 with it for a rigid sphere, 11 900 and 3 for a soft one. The combination also stays well conditioned down to the frequency 0 in 3D, and its eigenvalues stay on the right of the origin, which helps the iterative solvers.
- When all the fluids share their outside medium, the operator between fluids is symmetric, and `Factorization::ldlt` applies.

Compared with the exact series for rigid, soft and fluid spheres and cylinders, alone or as the core of another fluid, the error of $p$ in the $L^2$ norm is within 10 % of that of its best approximation in its space, and that of $\partial p / \partial n$ within 20 % in most cases.

## The rules and the wavelength

The default rules of `BemQuadrature` suit cells shorter than about a third of the wavelength. With functions of order 3 and 4 on longer cells, they limit the accuracy: on a fluid cylinder of radius 1 cut into 8 lines, with $k = 3$ inside and 2 outside, $\partial p / \partial n$ has an error of $7.7 \times 10^{-3}$ with the default rules, and $2.1 \times 10^{-3}$ with 4 more in `singular_order` and 8 more in the two degrees, for a best approximation at $1.9 \times 10^{-3}$. The field `quadrature` of the options takes richer rules.

## Electromagnetism

`fe::MaxwellFormulation` is the PMCHWT formulation of [section 40.6](several-interfaces.md) on every interface. Its unknowns are the currents $J = n \times H$, then $M = E \times n$. By default they are the classical ones: both currents in the Raviart-Thomas space $\mathrm{RT}_k$ of order `MaxwellOptions::order`, 0 by default and any order on request.

```cpp
// A sphere of lossy glass, of radius 1, in the vacuum where k = 1, lit by a plane wave.
const T frequency = 299792458 / (2 * pi);
const fe::BemModel<T, 3> model({fe::Medium<C>::electromagnetic(0, frequency, 1),
                                fe::Medium<C>::electromagnetic(1, frequency, C(2.25, 0.3))},
                               {{&sphere, 1, 0}});
const fe::ElectromagneticPlaneWave<T> wave(1, 0, {0, 0, 1}, {1, 0, 0});  // id, medium, direction, polarization of E
// PMCHWT with the classical currents: J and M in RT_0.
const fe::MaxwellFormulation classical(model, {&wave});
fe::BlockMatrix<C> Z;
fe::assemble(classical.op(), Z, {fe::Format::dense}, options);
fe::Matrix<C> b;
classical.right_sides(b);
fe::Matrix<C> x = b;
const fe::Decomposition<C> lu(std::move(Z), fe::Factorization::lu, options);
lu.solve(x, options.threads);
const T eta0 = model.medium(0).impedance().real();
const double extinction = -eta0 * x.col(0).dot(b.col(0)).real();  // the extinction cross-section
// 2 unknowns of 192 functions, extinction 1.51508, exact 1.52206
```

On an interface with a perfect conductor, $M$ vanishes, and the equations reduce to that of $E$ on the other side, the EFIE. On an open interface, such as a conducting plate, the currents have no flux through the edge. Any medium with `wavenumber()` and `impedance()` is accepted, including a medium type of the user. Higher orders pay: on 24 quadrangles of order 4, $\mathrm{RT}_2$ currents give the extinction of a glass sphere and of a conducting sphere to $2 \times 10^{-5}$.

## The loop-star option

The classical currents suit the frequencies where the cells are not very small compared with the wavelength. For low frequencies, `MaxwellOptions::loop_star` splits each current into its loops, its stars and its global loops ([section 40.7](loop-star.md)), one unknown each, without the empty ones. It is off by default, and it needs $\mathrm{RT}_0$.

```cpp
// The same with the loop-star decomposition, for low frequencies.
fe::MaxwellOptions with_loops;
with_loops.loop_star = true;
const fe::MaxwellFormulation split(model, {&wave}, with_loops);
// 4 unknowns: 65 loops and 127 stars of J, then of M, extinction 1.51508
```

The rest of the program does not change. The functions of each part are scaled, so that nothing else is needed for the condition number to stay bounded: on a sphere and a torus, of glass or conducting, it is between 94 and 667 at $k = 10^{-3}$ and at $k = 10^{-5}$, while that of the classical currents goes from $10^{7}$ to $10^{11}$ on the conductors and exceeds $10^{11}$ on the glass.

The option also takes care of two losses of accuracy. The static field of a loop has no circulation along another loop, and the kernel of these blocks leaves it out. The right sides of the loops come from the theorem of Stokes,

$$
\langle E, \operatorname{curl}_S h \rangle = i k \eta \, \langle n \cdot H, h \rangle,
$$

so that a source with a large static field, such as an electric dipole, does not hide its magnetic part.

The dipoles induced in a small sphere have the same errors at $k = 10^{-3}$ and at $k = 10^{-8}$, 0.2 % to 0.3 % with 128 triangles.

The current in the RT functions is the sum of its parts, each the basis of its unknown times the solution. The first half of the unknowns of an interface are the parts of $J$, and the second half those of $M$:

```cpp
// The currents in the RT_0 functions: the parts of J are the first half of the unknowns of an interface.
fe::Vector<C> J = fe::Vector<C>::Zero(classical.op().col_size(0));
for (int j = 0; j < split.op().num_trials() / 2; ++j)
  J += *split.op().trial(j).basis * y.col(0).segment(split.op().col_offset(j), split.op().col_size(j));
// difference between the two J: 1.3e-05
```

The two solutions are the same up to the integration rules. The assembly takes 3.2 seconds with the option and 1.9 without it on one thread, and 0.6 and 0.35 on 8 threads, for 128 curved triangles.

## Limits

Two interfaces that meet along an edge (in 2D, at a vertex) throw `std::invalid_argument`: the junctions of three media are not handled, and an interface between two media must be one mesh.

Interfaces that touch at a vertex in 3D are accepted. An interface with the same medium on both sides, a medium of another kind, two sources with the same id, and a source in a medium without field throw too. An open interface between two fluids gives a warning. The formulations keep the addresses of the model and of the sources, which must outlive them.
