# Tutorials

Each tutorial solves one problem, from the mesh to the result, on its own page.

## First steps

- [Section 24](using-the-pieces.md) builds a mass matrix with the modules `reference`, `elements` and `mesh` only. It shows what the function spaces do for you.
- [Section 26](first-program.md) reads a mesh and solves a Poisson problem with the module `space`, with the loops over the cells written by hand.

## Finite elements

These tutorials use the modules `constraints` and `assembly`. [Section 38](finite-elements/index.md) introduces them.

- [Section 38.2](finite-elements/poisson.md) solves the Poisson problem with Dirichlet and Neumann conditions.
- [Section 38.3](finite-elements/helmholtz-floquet-bloch.md) solves the Helmholtz equation with a Floquet-Bloch condition and an impedance condition, in complex numbers.
- [Section 38.4](finite-elements/stokes.md) solves the Stokes problem as one matrix, and then from its blocks with the Schur complement of the pressure.
- [Section 38.5](finite-elements/anisotropic-elasticity.md) computes the displacement of an orthotropic elastic cube.
- [Section 38.6](finite-elements/mixed-poisson.md) solves the mixed form of the Poisson problem, with the flux as an unknown.
- [Section 38.7](finite-elements/boundary-multiplier.md) imposes a Dirichlet condition with a multiplier on the boundary.

## Scattering by boundary elements

These tutorials use the modules `linalg` and `bem`. [Section 41](scattering/index.md) introduces them.

- [Section 41.2](scattering/rigid-sphere.md) computes the pressure of a sound wave around a rigid sphere.
- [Section 41.3](scattering/coated-rod.md) computes the pressure around a rod with a fluid coat, in 2D.
- [Section 41.4](scattering/glass-sphere.md) computes the currents and the far field of a sphere of glass lit by an electromagnetic wave.
- [Section 41.5](scattering/coated-conductor.md) computes the radar cross-section of a coated conductor with H-matrices.
