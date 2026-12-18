# Tutorials

Each tutorial solves one problem, from the mesh to the result, on its own page. The tutorials are in two groups. Those of the first group use finite elements only, and those of the second group use boundary elements only.

## Finite elements only

These tutorials use the modules [`reference`](../reference/index.md) to [`assembly`](../assembly/index.md). The page [Finite element tutorials](finite-elements/index.md) introduces them and explains how they measure their errors.

- [Tutorial 1](finite-elements/first-program.md), *A first program*, reads a mesh and solves a Poisson problem with the module `space`, with the loops over the cells written by hand.
- [Tutorial 2](finite-elements/using-the-pieces.md), *Using the pieces together*, builds a mass matrix with the modules `reference`, `elements` and `mesh` only. It shows what the function spaces do for you.
- [Tutorial 3](finite-elements/poisson.md), *Poisson*, solves the Poisson problem with Dirichlet and Neumann conditions, and then with a variable matrix-valued coefficient.
- [Tutorial 4](finite-elements/helmholtz-floquet-bloch.md), *Helmholtz with Floquet-Bloch periodicity*, solves the Helmholtz equation with a Floquet-Bloch condition and an impedance condition, in complex numbers.
- [Tutorial 5](finite-elements/stokes.md), *Stokes, as one matrix and as blocks*, solves the Stokes problem as one matrix, and then from its blocks with the Schur complement of the pressure.
- [Tutorial 6](finite-elements/anisotropic-elasticity.md), *Anisotropic elasticity*, computes the displacement of an orthotropic elastic cube.
- [Tutorial 7](finite-elements/mixed-poisson.md), *Mixed Poisson*, solves the mixed form of the Poisson problem, with the flux as an unknown.
- [Tutorial 8](finite-elements/boundary-multiplier.md), *A multiplier on the boundary*, imposes a Dirichlet condition with a multiplier on the boundary.
- [Tutorial 9](finite-elements/pml-lens.md), *A lens and perfectly matched layers*, focuses a plane wave with a lens, for the Helmholtz equation and then for the curl-curl equation, and absorbs the outgoing waves with PMLs.
- [Tutorial 10](finite-elements/pml-time-domain.md), *Perfectly matched layers in the time domain*, sends a pulse through the same lens, for the wave equation and then for Maxwell's equations, with an Euler scheme.

## Boundary elements only

These tutorials use the modules [`linalg`](../linalg/index.md) and [`bem`](../bem/index.md), and solve scattering problems. The page [Boundary element tutorials](boundary-elements/index.md) introduces them and explains which accuracy to expect.

- [Tutorial 11](boundary-elements/rigid-sphere.md), *A rigid sphere in water*, computes the pressure of a sound wave around a rigid sphere.
- [Tutorial 12](boundary-elements/coated-rod.md), *A coated rod, in 2D*, computes the pressure around a rod with a fluid coat.
- [Tutorial 13](boundary-elements/glass-sphere.md), *A sphere of glass*, computes the currents and the far field of a sphere of glass lit by an electromagnetic wave.
- [Tutorial 14](boundary-elements/coated-conductor.md), *A conductor with an absorbing coat*, computes the radar cross-section of a coated conductor with H-matrices.
