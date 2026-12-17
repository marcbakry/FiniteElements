# Creating a space

```cpp
FunctionSpace(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders, const SpaceOptions& options = {});
```

The constructor builds one element of module 1 per shape of the mesh and numbers the DOFs. After that, the space does not change: every function is const.

## Families

The family (`fe::Family`, [Creating finite elements](../elements/creating/index.md)) chooses the kind of functions. The following families exist:

- `Lagrange` gives continuous functions ($H^1$) defined by their values at points, for an order $p \ge 1$ and on every shape. They are $Q_p$ on quadrangles and hexahedra, and $P_p$ on triangles and tetrahedra.
- `Serendipity` gives the serendipity elements ($H^1$, order $p \ge 1$) on quadrangles and hexahedra; for example, the quadrangle of order 2 has 8 functions. On the other shapes, it is the same as Lagrange.
- `DG` gives discontinuous functions ($L^2$, order $p \ge 0$) with an orthonormal basis. Its DOFs are therefore moments, and not values.
- `DG_points` gives the same discontinuous functions ($L^2$, order $p \ge 0$), but its DOFs are values at points.
- `RT` (from order $k = 0$) and `BDM` (from order $k = 1$) are $H(\mathrm{div})$ families, whose normal components are continuous across the facets. Their DOFs are moments of the normal component on the facets, and moments inside the cells.
- `N1` (from order $k = 0$) and `N2` (from order $k = 1$) are $H(\mathrm{curl})$ families, whose tangential components are continuous. Their DOFs are moments of the tangential components.
- `RT_points`, `BDM_points`, `N1_points` and `N2_points` are the same spaces as `RT`, `BDM`, `N1` and `N2`, but their DOFs are values at points: values of the normal or tangential components, or of the vector inside the cells.

## Orders

The order (`fe::Orders`) is either an `int`, which gives the same order in every direction, or one order per direction, written `{p0, p1}` or `{p0, p1, p2}`, on quadrangles and hexahedra. With orders per direction, the cells that share an edge or a face must give it the same orders, which in practice means that their axes must be aligned.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);      // H1: Q2 and P2
const fe::FunctionSpace<double, 2> s2(mesh, fe::Family::Serendipity, 2);   // H1: 8 nodes on the quadrangles
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG, 1);           // L2: discontinuous Q1 and P1
const fe::FunctionSpace<double, 2> rt0(mesh, fe::Family::RT, 0);           // H(div): one flux per edge
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);            // H(curl): one circulation per edge
const fe::FunctionSpace<double, 2> bdm1(mesh, fe::Family::BDM, 1);         // H(div): two fluxes per edge
const fe::FunctionSpace p3(mesh, fe::Family::Lagrange, 3);                 // the types deduced from the mesh
// DOFs: P2 25, serendipity 2 22, DG1 18, RT0 13, N1 0 13, BDM1 26, P3 49
```

## What a space is

The following functions describe a space:

```cpp
p2.mesh();                     // the mesh (a reference): p2.mesh().num_cells() = 5
p2.family();                   // fe::Family::Lagrange
p2.orders()[0];                // 2: the order in direction 0
p2.options();                  // the SpaceOptions given to the constructor
p2.map_type();                 // fe::MapType::identity
rt0.map_type();                // fe::MapType::contravariant_piola
p2.value_size();               // 1: a scalar family
rt0.value_size();              // 2 = SpaceDim: a vector family
p2.element(0).size();          // 9: the Q2 element of module 1, used by the quadrangles
p2.element(3).size();          // 6: the P2 element, used by the triangles
p2.num_dofs();                 // 25
```

`element(cell)` returns the element of module 1 that the cell uses ([Members common to all elements](../elements/members/index.md)), which every cell of its shape shares. `map_type()` says how the reference functions are mapped to the cells ([Values on cells](cell-values/index.md)). The map is `identity` for the scalar families, `contravariant_piola` for the $H(\mathrm{div})$ families, `covariant_piola` for the $H(\mathrm{curl})$ families, and `l2_piola` when the option of the same name, described below, is set.

## Options

The structure `fe::SpaceOptions` gathers the options of a space. Each of its fields has a default value, so you only set the ones you need.

The field `element` is an `fe::ElementOptions` ([Options](../elements/creating/options.md)), which is passed to the elements of module 1. Its member `element.nodes` chooses the points of Lagrange and of the `_points` families, among the values of `fe::NodeFamily`: `standard`, `equispaced`, `equispaced_open`, `gauss_lobatto`, `gauss` and `padua`. The points that are defined on tensor shapes (Gauss-Lobatto, Gauss and Padua) apply to the quadrangles and hexahedra, while the triangles and tetrahedra keep their standard points. Its member `element.space` chooses between `fe::PolynomialSpace::tensor` ($Q_p$) and `fe::PolynomialSpace::total_degree` ($P_p$) for DG and DG_points on quadrangles and hexahedra.

The field `conversion` is a `std::optional<fe::NodeFamily>`, which is empty by default. It is meant for meshes of triangles and quadrangles whose points differ on the shared edges. When it is set, it gives the points of the shared edges, and the cells whose own points differ are converted. In the default mode, called fixed mode, such meshes are refused.

The field `broken` is false by default. When it is true, every DOF belongs to its cell, and the DOFs are numbered cell after cell. This gives the discontinuous version of any family, for example a discontinuous RT space or broken Lagrange functions.

The field `l2_piola` is false by default, and it can only be set for DG and DG_points. When it is true, the functions are $u = \hat u / \det J$ instead of $u = \hat u$. This is the space of the divergences of an $H(\mathrm{div})$ space ([Derivative matrices](operations/derivative-matrices.md)).

```cpp
// Gauss-Lobatto points on the quadrangles: the triangles keep their equispaced points, so the edges they share with
// the quadrangles disagree. Fixed mode refuses the mesh:
fe::SpaceOptions lobatto;
lobatto.element.nodes = fe::NodeFamily::gauss_lobatto;
try {
  const fe::FunctionSpace<double, 2> refused(mesh, fe::Family::Lagrange, 4, lobatto);
} catch (const std::invalid_argument& error) {
  // error.what(): "fe: FunctionSpace: cells 1 and 3 give different traces (Lagrange on the line with other points or
  // orders: use the same points on every shape or SpaceOptions::conversion, and orders per direction that agree on the
  // shared entities) to their shared edge 5"
}
// Conversion mode accepts it: the shared edges carry Gauss-Lobatto points, and the triangles are converted
lobatto.conversion = fe::NodeFamily::gauss_lobatto;
const fe::FunctionSpace<double, 2> p4(mesh, fe::Family::Lagrange, 4, lobatto);  // 81 DOFs

// Broken: every DOF belongs to its cell
fe::SpaceOptions broken;
broken.broken = true;
const fe::FunctionSpace<double, 2> p2_broken(mesh, fe::Family::Lagrange, 2, broken);  // 39 DOFs = 3 x 9 + 2 x 6

// l2_piola: u = u_ref / det J
fe::SpaceOptions piola;
piola.l2_piola = true;
const fe::FunctionSpace<double, 2> dg0(mesh, fe::Family::DG, 0, piola);  // dg0.map_type() = fe::MapType::l2_piola

// Total degree for DG on the quadrangles: P1 (3 functions) instead of Q1 (4)
fe::SpaceOptions total;
total.element.space = fe::PolynomialSpace::total_degree;
const fe::FunctionSpace<double, 2> dg1_total(mesh, fe::Family::DG, 1, total);  // 15 DOFs = 5 x 3

// Orders per direction on the 3 steel quadrangles (submesh_of_colors): 2 along the first reference
// direction of each cell, 3 along the second. The submesh is a named object: the space keeps its address.
const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(mesh, {10});
const fe::FunctionSpace<double, 2> q23(steel.mesh, fe::Family::Lagrange, {2, 3});  // 29 DOFs, 12 functions per cell
```

## Errors

The constructor throws `std::invalid_argument` in the following cases:

- The family does not exist on a shape of the mesh, or in the dimension of the mesh.
- Two cells give a shared edge or face different traces, because their points or their orders differ, as in the example above.
- An $H(\mathrm{div})$ family meets a junction (a facet shared by three cells or more), or a surface whose cells are not consistently oriented. In the second case, call `mesh.orient()` first ([Orientation and transformations](../mesh/orientation.md)).
- The option `l2_piola` is set with a family other than DG and DG_points.
- Conversion mode is asked for a mesh that is not of dimension 2, for a family without points, or with a point family that the family does not have.
- On a mesh with hanging facets, a fine facet and its coarse facet give different traces ([Non-conforming meshes](non-conforming/index.md)).
