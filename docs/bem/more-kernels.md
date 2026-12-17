# More kernels, and kernels that decay

Besides Laplace and Helmholtz, the module has the fundamental solutions of five more equations, each with its family:

| Kernel | Equation | Values | Dimensions | Parts | Family, and what it reads from the medium |
|---|---|---|---|---|---|
| `ModifiedHelmholtz<T, SpaceDim>(kappa)` | $-\Delta u + \kappa^2 u = 0$ | real, scalar | 2, 3 | all five | `modified_helmholtz()`: `screening()` |
| `Lame<T, SpaceDim>(lambda, mu)` | elastostatics | real, $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ | 2, 3 | value, normal_y, normal_x | `lame()`: `lame_lambda()`, `lame_mu()` |
| `Stokes<T, SpaceDim>(mu)` | Stokes flow | real, $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ | 2, 3 | value, normal_y, normal_x | `stokes()`: `viscosity()` |
| `Navier<T, SpaceDim>(lambda, mu, rho, f)` | time-harmonic elastodynamics | complex, $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ | 2, 3 | value, normal_y, normal_x | `navier()`: `lame_lambda()`, `lame_mu()`, `density()`, `frequency()` |
| `Maxwell<T>(k)` | time-harmonic electromagnetism | complex, $3 \times 3$ | 3 | value, gradient_x | `maxwell()`: `wavenumber()` |

The families of the real kernels take the real part of a coefficient of the medium, and throw `std::invalid_argument` when its imaginary part is not zero, so a damped solid takes Navier and not Lamé.

## Modified Helmholtz

The kernel is

$$
G = \frac{K_0(\kappa r)}{2 \pi} \ \text{ (2D)}, \qquad G = \frac{e^{-\kappa r}}{4 \pi r} \ \text{ (3D)},
$$

with the five parts of the Laplace kernel. It is the Helmholtz kernel at $k = i \kappa$, real, and $\kappa = 0$ in 3D gives the Laplace kernel; $\kappa < 0$, and $\kappa = 0$ in 2D, throw `std::invalid_argument`. $K_0$ and $K_1$ come from the Hankel functions of the section [Kernels](kernels.md) on the imaginary axis, $K_\nu(x) = (i \pi / 2) \, i^\nu H_\nu^{(1)}(i x)$.

## Elastostatics and Stokes flow

The tensor kernels are $\mathrm{SpaceDim} \times \mathrm{SpaceDim}$ matrices, which a term uses with `Product::dot` between fields of SpaceDim copies (a displacement or a velocity, numbered copy after copy). Let $d = x - y$, $r = |d|$, $\hat d = d / r$, and let $\nu = \lambda / (2 (\lambda + \mu))$ be the Poisson ratio (plane strain in 2D). Their parts are:

- `value` is Kelvin's solution, the displacement at $x$ of a unit force at $y$, which is symmetric:

    $$
    U = \frac{(3 - 4 \nu) \, I + \hat d \, \hat d^T}{16 \pi \mu (1 - \nu) \, r} \ \text{ (3D)}, \qquad
    U = \frac{-(3 - 4 \nu) \log(r) \, I + \hat d \, \hat d^T}{8 \pi \mu (1 - \nu)} \ \text{ (2D)}.
    $$

- `normal_y` is $T$, whose entry $(i, j)$ is component $j$ of the traction at $y$, on the normal $n_y$, of the displacement $U(\cdot - x) \, e_i$ of a unit force at $x$. It is the double layer, as in Somigliana's identity

    $$
    u(x) = \int_\Gamma U \, t - \int_\Gamma T \, u
    $$

    in a medium whose normal points out of it, the same form as Green's representation of the section [Boundary operators and their assembly](boundary-operators.md).

- `normal_x` is $T'$, whose entry $(i, j)$ is component $i$ of the traction at $x$, on the normal $n_x$, of the displacement $U(\cdot - y) \, e_j$. It is the adjoint double layer.

Stokes flow of viscosity $\mu$ is the limit $\nu = 1/2$. The single layer is the Stokeslet

$$
\frac{I + \hat d \, \hat d^T}{8 \pi \mu \, r} \ \text{ (3D)}, \qquad
\frac{-\log(r) \, I + \hat d \, \hat d^T}{4 \pi \mu} \ \text{ (2D)},
$$

and the double layer is the stresslet, which includes the pressure:

$$
\frac{3 \, (\hat d \cdot n_y) \, \hat d \, \hat d^T}{4 \pi r^2} \ \text{ (3D)}, \qquad
\frac{(\hat d \cdot n_y) \, \hat d \, \hat d^T}{\pi r} \ \text{ (2D)}.
$$

`Lame` throws `std::invalid_argument` for $\mu \le 0$ and a bulk modulus $\lambda + 2 \mu / \mathrm{SpaceDim} \le 0$, `Stokes` for a viscosity $\le 0$, and both for the parts `gradient_x` and `normals`.

```cpp
// One pair of points at distance 1 along z, with the normal n_y = z at y.
fe::ModifiedHelmholtz<T, 3>{2.0}(p, g);                       // exp(-2) / (4 pi)
fe::Lame<T, 3>{121e9, 81e9}(p, u);                            // Kelvin's solution in steel, 3 x 3, column-major
fe::Lame<T, 3>{121e9, 81e9, fe::KernelPart::normal_y}(p, t);  // its traction at y on n_y
fe::Stokes<T, 3>{1e-3, fe::KernelPart::normal_y}(p, s);       // the stresslet: 3 / (4 pi) d^ d^T here
// modified Helmholtz 0.0107696, Kelvin U_zz 9.82438e-13 and U_xx 6.31815e-13, traction T_zz 0.193179, stresslet T_zz 0.238732
```

A rigid motion strains nothing, so it has no traction, and Somigliana's identity on the boundary gives $(\tfrac12 I + K) \, u = 0$ inside a body. On the steel ball, with the displacement as 3 copies of $P_1$:

```cpp
using RealModel = fe::BemModel<T, 3, fe::Medium<T>>;  // real media: the operators are real
const RealModel solid({fe::Medium<T>::elastic(0, 0, 121e9, 81e9, 7850), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
const fe::FunctionSpace<T, 2, 3> p1(sphere, fe::Family::Lagrange, 1);
auto A = fe::boundary_operator<T>(solid, {{&p1, 3}});
A.add_local(0, fe::Operator::value, 0, fe::Operator::value, 0.5)
    .add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::lame(fe::KernelPart::normal_y));
// ... assembled with the mass matrix M of the 3 copies, and applied to the translation u = (1, 0, 0):
// rigid translation of the steel ball: |(1/2 I + K) u| / |u / 2| = 5.6e-06
```

Like Gauss's lemma, this holds on any closed surface, and what is left is the error of the rules. The tests check the same for the rotations and for Stokes flow, on a cube and on spheres of order 2 to 4, and the identity $(\tfrac12 I + K) \, u = V t$ for the field of a force outside the ball, with Lamé, Stokes, Navier and modified Helmholtz in 2D and 3D: the residuals converge like the interpolation of the fields.

## Elastodynamics

`Navier<T, SpaceDim>(lambda, mu, rho, frequency, part)` is the Green tensor of time-harmonic elastodynamics,

$$
U = \frac{1}{\mu} \left( G_s \, I + \frac{1}{k_s^2} \nabla \nabla (G_s - G_p) \right),
$$

where $G_s$ and $G_p$ are the Helmholtz kernels of the shear and pressure wavenumbers

$$
k_s = \omega \sqrt{\frac{\rho}{\mu}}, \qquad k_p = \omega \sqrt{\frac{\rho}{\lambda + 2 \mu}},
$$

with the principal square roots, as in `Medium::elastic`. Its parts are those of Lamé, to which it tends at low frequency. The coefficients may be complex, for a damped solid, and the decay of the kernel is the smaller imaginary part of the two wavenumbers. It throws `std::invalid_argument` for a frequency $\le 0$ (Lamé is the static case), for $\mu$, $\lambda + 2 \mu$ or the density equal to 0, and for the parts `gradient_x` and `normals`.

Near $r = 0$ the terms of the two waves cancel down to Kelvin's solution, so below $|k_s r| = 1$ in 3D and 2 in 2D the kernel takes their difference from series in which the cancelling terms are removed exactly (the regular parts of the Hankel functions $H_1$ to $H_3$ in 2D): its values keep their accuracy at every distance, and agree across that bound to $10^{-11}$.

```cpp
fe::Navier<T, 3>{121e9, 81e9, 7850, 1e-3}(p, navier);  // 1 mHz
// Navier at 1 mHz against Lame: 1.4e-06
```

The difference is of the order of $k_s r$, $2 \times 10^{-6}$ for the shear waves of steel at 1 mHz.

## Maxwell

`Maxwell<T>(k, part)` is the dyadic Green function

$$
\left( I + \frac{1}{k^2} \nabla \nabla \right) G, \qquad G = \frac{e^{i k r}}{4 \pi r}.
$$

The electric field at $x$ of a unit current element at $y$ is $i \omega \mu$ times it. The part `gradient_x` gives its curl, the matrix of the cross product with $\nabla_x G$, which is the magnetic field of the current element. The dyadic function goes like $1 / r^3$, so its information declares it `Singularity::hyper`, and the boundary operators refuse it with `std::invalid_argument`: it serves the [potentials](post-processing.md), away from the interfaces. The operators of electromagnetism on the interfaces use the scalar Helmholtz kernel with surface divergences and curls instead.

```cpp
fe::Maxwell<T>{2.0, fe::KernelPart::gradient_x}(p, curl);
// curl of Maxwell (x, y) 0.111603 = -dG/dz 0.111603
E.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::outside, fe::maxwell());
// throws "fe: BoundaryOperator::add: a hypersingular kernel has no Galerkin integral on..."
```

## Kernels that decay

A kernel that declares a positive decay, `info().decay`, decays like $e^{-\delta r}$, where $\delta$ is the decay: the modified Helmholtz kernel ($\kappa$), the Helmholtz kernel in a lossy medium ($\operatorname{Im} k$), and Navier in a damped solid. When the decay is fast compared with the cells, such as a skin depth smaller than the cells, the rules of the touching pairs of the section [Boundary operators and their assembly](boundary-operators.md) cannot follow the kernel. The assembly then does two things, which use the declared decay and nothing else of the kernel:

- the pairs of cells where every kernel of the operator is below $10^{-12}$ of its value at contact are skipped, and so are the sub-pairs of the tree of the section [Boundary operators and their assembly](boundary-operators.md);
- the touching pairs get radial pieces along the rays of their relative coordinates, $1 + \lceil \log_2(\delta h) \rceil$ of them for cells of size $h$: the first, of length about $1 / (\delta h)$, keeps the singular rule, and the others, each twice as long as the one before up to $[1/2, 1]$, get Gauss-Legendre rules, so that the cost grows like the logarithm of $\delta h$.

The other pairs need nothing more. Their rules cannot follow the kernel across a cell, but a part of a cell at least half its size away from the other part, which the tree of sub-pairs ensures, is damped there by $e^{-\delta h / 2}$, with $h$ the size of the part. Requiring in addition parts of at most $2 / \delta$ changed the matrices below by at most $10^{-7}$, and made the assembly of the close spheres below 20 times slower.

```cpp
// A screened medium with kappa = 40 around cells of about 0.45: the kernel decays 18 times over a cell.
const RealModel screened({fe::Medium<T>::screened(0, 40), fe::Medium<T>::other(1)}, {{&sphere, 0, 1}});
auto V = fe::boundary_operator<T>(screened, {{&p1}});
V.add(0, fe::Operator::value, 0, fe::Operator::value, fe::Side::inside, fe::modified_helmholtz());
// modified Helmholtz, kappa = 40: <V 1, 1> / <1, 1> = 0.0125003, error 2.1e-05
```

On the unit sphere,

$$
V 1 = \frac{1 - e^{-2 \kappa}}{2 \kappa}.
$$

The table gives, on the sphere of 128 curved triangles of order 2 (about 0.45 across) and on 8 threads of the machine of the tests, the error of this quotient, and the distance of the whole matrix from the one assembled with finer rules (orders 7, `near_degree` 12), relative to its norm, with the path of decaying kernels and without it:

| $\kappa h$ | 0.5 | 4.5 | 18 | 45 |
|---|---|---|---|---|
| error of $\langle V 1, 1 \rangle / \langle 1, 1 \rangle$ | 8e-5 (the mesh) | 1.9e-5 | 2.1e-5 | 2.3e-5 |
| distance from the finer rules | 3e-6 | 9e-6 | 2e-5 | 2e-5 |
| the same without the path | 3e-6 | 6e-4 | 1e-2 | 0.4 |
| time of the assembly | 0.07 s | 0.30 s | 0.47 s | 0.56 s |
| the same without the path | 0.07 s | 0.08 s | 0.09 s | 0.08 s |

At $\kappa h = 0.5$ the path does not start, since the rules of the cells resolve the decay.

The Helmholtz kernel in a conductor, with $k = 30 (1 + i)$ on the same sphere, gives the eigenvalue $(e^{2 i k} - 1) / (2 i k)$ to $2 \times 10^{-5}$, and the modified Helmholtz kernel on a circle of 64 lines, at $\kappa h = 4$ and 40, gives $I_0(\kappa) \, K_0(\kappa)$ to $2 \times 10^{-8}$ and $4 \times 10^{-8}$.

Between two concentric spheres of radii 1 and 1.05 with $\kappa = 20$, a gap of $1 / \kappa$ and cells of 0.45, which interact through pairs that do not touch only, the single layer of the outer sphere on the inner one gives $(R / \kappa) \, e^{-\kappa R} \sinh \kappa$ to $4 \times 10^{-4}$ with 128 cells per sphere and $2 \times 10^{-5}$ with 512, the error of the geometry across the gap; finer rules change it in the fourth digit only.
