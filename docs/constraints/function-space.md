# 35.8 Constraints from a function space

The header `fe/constraints/space_constraints.hpp` builds the constraints of a Dirichlet condition from a function space of module 3. The call `fe::constrain_trace(constraints, space, f, colors, first)` constrains the DOFs of the trace of a function on the facets of the given colours, which are the DOFs of `space.boundary_dofs(colors)` ([section 31](../space/operations/index.md)), and gives each of them its value for the function $f$. Without colours, it takes every boundary facet. With colours, it takes every facet of these colours, on the boundary or inside the mesh, so a condition on an interior wall is the same call. The trace depends on the family of the space:

- For the $H^1$ families (Lagrange and Serendipity), the trace is the value of the function. The callable $f$ is the batch callable of `interpolate` ([section 31.1](../space/operations/interpolation.md)): it receives $\mathrm{SpaceDim} \times m$ physical points and writes $\mathtt{value\_size()} \times m$ values. The constraints then hold the DOFs that `interpolate_boundary` gives.
- For the $H(\mathrm{curl})$ families, the trace is the tangential component. The callable writes the vector field, $\mathrm{SpaceDim} \times m$ values, and the DOFs read its tangential components.
- For the $H(\mathrm{div})$ families, the trace is the normal flux, and the callable writes the scalar flux $g = \sigma \cdot n$, one value per point ($1 \times m$), as the essential condition $\sigma \cdot n = g$ of a mixed formulation states it.

The normal $n$ is the unit normal pointing out of the domain, and on a surface it is the conormal pointing out of the surface, in the tangent plane of the cell. The DOFs of the selected facets then hold $g$: moments of $g$ on the facets for RT and BDM, and values of $g$ at points for RT_points and BDM_points. The normals are those of the cells of the mesh, so on a curved mesh $g$ is the flux through the facets of the mesh, without the error that a vector field given with the exact normals would make on the normals of the mesh.

The DG families have no trace, because their boundary conditions are weak terms of the forms, so `constrain_trace` throws `std::invalid_argument` for DG and DG_points.

The homogeneous version, `fe::constrain_trace(constraints, space, colors, first)`, sets the same DOFs to zero. On an interior facet, the direction of the normal of a flux is not defined, because the mesh does not record which side of an interior facet is its front. A flux function on an interior facet of an $H(\mathrm{div})$ space therefore throws `std::invalid_argument`, before anything is constrained, while the homogeneous version is accepted there, since a zero flux has no direction.

The argument `first`, zero by default, places the space in a system of several blocks: DOF $j$ of the space is unknown `first + j`. The function throws if the block does not fit in the unknowns of the constraints.

It warns through `fe::warn` ([section 13](../getting-started/warnings.md)) for a colour that no facet has, which is usually a typing error, and it constrains the facets of the other colours.

Several conditions are several calls. A DOF reached by two calls, such as a corner shared by two sides, takes the value of the last call, as with `constrain`. The callable receives points only, not their facets, so a flux that depends on the side, such as the normal component of a given field, needs one call per side.

The Poisson problem of [section 35.6](poisson.md) needs a single call:

```cpp
fe::AffineConstraints<double> dirichlet(space.num_dofs());
fe::constrain_trace(dirichlet, space, exact);  // every boundary facet: the 16 DOFs of section 35.6, with the same values
dirichlet.close();
```

The second example solves a mixed Poisson problem,

$$
\sigma = -\nabla u, \qquad \operatorname{div} \sigma = f,
$$

on the unit square cut into $k \times k$ quadrangles. The exact solution is $u = \exp(x + y / 2)$, so $\sigma = -(u, u / 2)$ and $f = -1.25 \, u$. The sides have the colours 1 ($y = 0$), 2 ($x = 1$), 3 ($y = 1$) and 4 ($x = 0$), as a mesh file would give them. In the mixed form, the value of $u$ is a natural condition, which adds $-\langle u, \tau \cdot n \rangle$ to the right side on the sides 2 and 4, while the flux $\sigma \cdot n$ is an essential condition, which constrains the DOFs of $\sigma$ on the sides 1 and 3. The system

$$
\begin{pmatrix} M & -B^T \\ B & 0 \end{pmatrix}
$$

is not symmetric, so a sparse LU factorization solves it:

```cpp
const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);  // sigma
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1, piola);  // u: the divergence space of RT_1
const fe::Index n_rt = rt.num_dofs(), n = n_rt + dg.num_dofs();      // sigma from unknown 0, u from n_rt
const auto exact = [](double x, double y) { return std::exp(x + y / 2); };
// A: [M -B^T; B 0] as an Eigen::SparseMatrix, and b, assembled by the cell and edge loops of section 26.

fe::AffineConstraints<double> constraints(n);
// The flux of sigma = -(u, u / 2) out of y = 0, where n = (0, -1), is u / 2; out of y = 1 it is -u / 2.
fe::constrain_trace(
    constraints, rt,
    [&](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {  // x: 2 x m points, g: 1 x m fluxes
      for (fe::Index q = 0; q < x.cols(); ++q) g(0, q) = exact(x(0, q), x(1, q)) / 2;
    },
    {1});
fe::constrain_trace(
    constraints, rt,
    [&](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
      for (fe::Index q = 0; q < x.cols(); ++q) g(0, q) = -exact(x(0, q), x(1, q)) / 2;
    },
    {3});
constraints.close();  // k = 8: 800 DOFs, 32 constrained (two per edge of the sides 1 and 3)

const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // not symmetric
Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
const fe::Vector<double> free = lu.solve(fe::reduce_rhs(constraints, A, b));
const fe::Vector<double> solution = fe::expand(constraints, free);  // sigma_h: head(n_rt), u_h: tail(n - n_rt)
```

The errors in $L^2$ decrease at order 2, the order of $\mathrm{RT}_1 \times \mathrm{DG}_1$. With $k = 8$, the error of $\sigma$ is $7.62 \times 10^{-4}$ and the error of $u$ is $1.40 \times 10^{-3}$. With $k = 16$, they are $1.91 \times 10^{-4}$ and $3.51 \times 10^{-4}$.

The third example is the RWG basis of an integral equation on an open plate, cut into 18 triangles. No current leaves the plate, so the normal component of the current vanishes on its free edges, and the homogeneous version constrains them:

```cpp
// plate: an open surface (fe::Mesh<double, 2, 3>), 16 nodes and 18 triangles, consistently oriented
const fe::FunctionSpace<double, 2, 3> rwg(plate, fe::Family::RT, 0);  // one DOF per edge: 33, free edges included
fe::AffineConstraints<double> no_leak(rwg.num_dofs());
fe::constrain_trace(no_leak, rwg);  // homogeneous, on every boundary edge: the 12 free edges
no_leak.close();
const fe::Matrix<double> Zr = fe::reduce(no_leak, Z);  // 21 x 21: the classical RWG matrix, interior edges only
```

The last example shows the error of a flux on interior facets and the warning of an unknown colour, on the unit square cut into $2 \times 2$ quadrangles with the colours above and $\mathrm{RT}_0$. The interior edges have no colour, so the colour `fe::no_color` selects them:

```cpp
const auto flux = [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setConstant(1); };
fe::constrain_trace(constraints, rt, flux, {fe::no_color});
// throws "fe: constrain_trace: the facet 1 (colour -1) is inside the mesh, where the direction of the normal of a
//         flux is not defined", and constrains nothing
fe::constrain_trace(constraints, rt, {fe::no_color});  // a zero flux has no direction: the 4 interior edges
fe::constrain_trace(constraints, rt, flux, {2, 7});
// warns "constrain_trace: no facet has the colour 7" and constrains the 2 edges of the side x = 1
```
