# 40.2 Media and models

A medium is a small value with a unique id. `fe::Medium<Scalar>` is the built-in medium: its factories take the physical constants and compute the derived ones, and its coefficients are real (`Medium<T>`) or complex (`Medium<std::complex<T>>`), so that a real problem stays real.

```cpp
const fe::Medium<C> water = fe::Medium<C>::acoustic(0, 1500, 1500, 1000);  // id, Hz, m/s, kg/m^3
const fe::Medium<C> glass = fe::Medium<C>::electromagnetic(2, 3e8, 2.25);   // id, Hz, relative permittivity
// water: k = 6.28319, impedance 1.5e+06; glass at 300 MHz: k = 9.4313, impedance 251.154
```

The factories are the following.

- `acoustic(id, frequency, celerity, density)` is a fluid, with $k = \omega / c$ and the impedance $\rho c$. A complex celerity makes a lossy fluid, and frequency 0 gives $k = 0$, the Laplace equation.
- `electromagnetic(id, frequency, relative_permittivity, relative_permeability = 1, conductivity = 0)` computes $\epsilon = \epsilon_0 \epsilon_r + i \sigma / \omega$, $\mu = \mu_0 \mu_r$, $k = \omega \sqrt{\mu \epsilon}$ and the impedance $\sqrt{\mu / \epsilon}$, with the principal square roots. A conductivity needs complex coefficients.
- `elastic(id, frequency, lambda, mu, density)` gives the Lamé coefficients, and also the pressure and shear wavenumbers when the frequency is positive. `viscous(id, viscosity)` is a Stokes flow, and `screened(id, kappa)` is the modified Helmholtz equation $-\Delta u + \kappa^2 u = 0$.
- `rigid(id)`, `soft(id)` and `perfect_conductor(id)` are media without field: the interfaces with them carry a boundary condition ($\partial p / \partial n = 0$, $p = 0$, $n \times E = 0$). `other(id)` is only an id, for the kernels and coefficients of the user.

The accessors `frequency()`, `wavenumber()`, `celerity()`, `impedance()`, `density()`, `permittivity()`, `permeability()`, `conductivity()`, `lame_lambda()`, `lame_mu()`, `pressure_wavenumber()`, `shear_wavenumber()`, `viscosity()` and `screening()` throw `std::invalid_argument` for a kind that has no such coefficient. `kind()`, `id()` and `has_field()` exist for every medium. The kinds are those of `fe::MediumKind`, with the names of the factories, and `fe::name(kind)` gives the name of a kind. The units are those of the SI, and the time convention is $e^{-i \omega t}$, so a medium with losses has $\operatorname{Im} k > 0$. `fe::constants::vacuum_permittivity` and `fe::constants::vacuum_permeability` are the constants of the vacuum that the factory uses.

## Models

`fe::BemModel<T, SpaceDim, M>` holds the media (by value) and the interfaces: each interface is a mesh of dimension SpaceDim - 1 (lines in 2D, surfaces in 3D), closed or open, with the id of its inside medium and the id of its outside medium. The normals of the mesh (`Mesh::normals`) point into the outside medium. The model keeps the addresses of the meshes, which must outlive it.

```cpp
// A rigid sphere in water: the normals of the mesh point out of the ball, into the water, the outside medium.
const fe::BemModel<T, 3> model({water, fe::Medium<C>::rigid(1)}, {{&sphere, 1, 0}});
// interfaces 1, outside medium 0, the ball has a field: false
```

The constructor throws `std::invalid_argument` for two media with the same id, built-in media with a field at different frequencies, an interface with a null mesh or an unknown id, a mesh given twice, and an interface between two media without field. An open mesh is valid: a screen, a plate or a crack. `medium(id)`, `interface(i)`, `num_interfaces()` and `media()` read the model, and `find(mesh)` gives the number of the interface of a mesh, or -1.

The type of the media, `M`, is `fe::Medium<std::complex<T>>` by default. Any other type works if it has `int id() const` and `bool has_field() const`; the kernels and coefficients then read what they need from it, such as `wavenumber()` for the Helmholtz kernel. A dispersive medium or a metamaterial is thus written as a class of the user.
