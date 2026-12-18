# Notations

This page defines the symbols of the equations and the words of the guide.

## Meshes and cells

| Symbol | Meaning |
|---|---|
| $\Omega$, $\partial\Omega$ | the domain and its boundary |
| $\Gamma$ | a part of the boundary, or an interface between two media |
| $n$ | the unit normal; on a boundary, it points out of the domain |
| $x$ | a point of space, or its first coordinate in $(x, y, z)$ |
| $\xi$, $\hat x$ | a point of the reference element |
| $F$ | the map of a cell, from the reference element to the cell |
| $J$ | the Jacobian of this map |
| $\hat u$, $\hat\nabla$ | a function and a gradient on the reference element: the hat marks the reference quantities |
| $h$ | the size of the cells |

## Functions and spaces

| Symbol | Meaning |
|---|---|
| $\varphi_i$, $\psi_i$ | basis functions |
| $u_h$ | a discrete function |
| $P_p$ | the polynomials of total degree at most $p$ |
| $Q_p$ | the polynomials of degree at most $p$ in each direction |
| $\mathrm{RT}_k$, $\mathrm{DG}_k$ | the family `RT` or `DG` of order $k$ |
| $L^2$ | the functions whose square is integrable |
| $H^1$ | the functions of $L^2$ whose gradient is in $L^2$ |
| $H(\mathrm{div})$, $H(\mathrm{curl})$ | the vector fields of $L^2$ whose divergence, or whose curl, is in $L^2$ |
| $[u]$ | the jump of $u$ across a facet |
| $\operatorname{curl}_S \varphi$ | the surface curl $\nabla \varphi \times n$, the operator `curlS` of the code |
| $\varepsilon(u)$ | the symmetric gradient of a displacement $u$ |
| $(u, v)$ | the integral of $u \, v$ over the domain |
| $\langle u, v \rangle$ | the integral of $u \, v$ over the boundary or the interface |

## Linear systems

| Symbol | Meaning |
|---|---|
| $A^T$, $A^H$ | the transpose and the conjugate transpose of $A$ |
| $\delta_{ij}$ | 1 when $i = j$, and 0 otherwise |
| $C$, $g$ | the matrix and the values of the constraints, $x = C \, x_r + g$ ([What a constraint is](../constraints/definition.md)) |

## Waves and boundary operators

| Symbol | Meaning |
|---|---|
| $\omega$ | the angular frequency; the time convention is $e^{-i \omega t}$ |
| $k$ | the wavenumber |
| $\eta$ | the impedance |
| $\rho$ | the density |
| $\kappa$ | the wavenumber in [tutorial 4](../tutorials/finite-elements/helmholtz-floquet-bloch.md), and the decay rate of the modified Helmholtz equation in the section [More kernels, and kernels that decay](../bem/more-kernels.md) |
| $\nu$ | the refractive index in [tutorials 9](../tutorials/finite-elements/pml-lens.md) and [10](../tutorials/finite-elements/pml-time-domain.md) |
| $s(x)$, $\sigma(x)$ | the complex stretching of a coordinate in a perfectly matched layer, and its absorption ([tutorials 9](../tutorials/finite-elements/pml-lens.md) and [10](../tutorials/finite-elements/pml-time-domain.md)) |
| $G(x, y)$ | the fundamental solution of an equation, or kernel |
| $V$, $K$, $K'$, $W$ | the single layer, the double layer, the adjoint double layer and the hypersingular operator |
| $T$, $K$ | the two operators of electromagnetism ([Several interfaces](../bem/several-interfaces.md)) |
| $J$, $M$ | the currents $n \times H$ and $E \times n$ in electromagnetism |

## Words

**Broken space**
:   A space whose DOFs belong each to one cell, so that its functions are discontinuous.

**Cell**
:   An element of a mesh. Its dimension is that of the mesh.

**Cluster**
:   A group of unknowns whose points are close to each other, on which the H-matrices are built.

**Colour**
:   An integer given to a cell, a face, an edge or a node, such as the physical group of a mesh file.

**Conforming mesh**
:   A mesh in which two neighbouring cells share a whole facet, so that nothing hangs.

**Copy**
:   One component of a field that uses the same scalar space several times, such as the components of a velocity.

**DOF**
:   A degree of freedom. It is one unknown of a discrete function: a value at a point, or a moment.

**EFIE**
:   The electric field integral equation, which gives the current on a conductor.

**Facet**
:   A side of a cell: a vertex of a line, an edge of a plane or surface cell, a face of a volume cell.

**Field**
:   One unknown function of a problem with several, such as the pressure of the Stokes problem.

**Free unknown**
:   An unknown without constraint.

**Hanging facet**
:   A facet of a coarse cell that the facets of finer cells cover in part.

**H-matrix**
:   A hierarchical matrix, whose blocks between distant clusters are stored as products of two thin matrices.

**Junction**
:   A facet shared by three cells or more.

**Kernel**
:   In module `assembly`, a function that fills the local matrix of a cell or a facet. In module `bem`, the function $G(x, y)$ of an integral operator.

**Master**
:   An unknown on which a constrained unknown depends.

**Moment**
:   A degree of freedom that is a mean value of a function against a polynomial, and not a value at a point.

**PMCHWT**
:   The system of integral equations for the currents on the interface of two media. The name is made of the initials of its authors: Poggio, Miller, Chang, Harrington, Wu and Tsai.

**RWG**
:   The functions of Rao, Wilton and Glisson, which are those of $\mathrm{RT}_0$ on the triangles of a surface.

**Sub-entity**
:   A vertex, an edge or a face of an element, or the element itself.

**Trace**
:   The restriction of a function to a part of the boundary of a cell: its value for $H^1$, its normal component for $H(\mathrm{div})$, and its tangential components for $H(\mathrm{curl})$.

**Voigt notation**
:   The symmetric strain or stress tensor written as a vector, in the order $xx$, $yy$, $xy$ in 2D and $xx$, $yy$, $zz$, $yz$, $xz$, $xy$ in 3D.
