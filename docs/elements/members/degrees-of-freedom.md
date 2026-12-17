# Degrees of freedom: `entity_dofs`, `dof_points`, `lexicographic_order`

## Numbering

Every DOF is owned by exactly one sub-entity: a vertex, an edge, a face or the interior. The DOFs are numbered sub-entity after sub-entity: all the vertices, then all the edges, then all the faces, and then the interior, in the numbering of the section [Reference elements](../../reference/reference-elements.md). Inside a sub-entity, they follow the order of the element defined on the reference element of that sub-entity, for example along an edge from its first vertex to its second.

The following members describe the DOFs:

- `entity_dofs(d, i)` returns the DOFs owned by sub-entity `(d, i)`, as `Indices`. The list is empty when the sub-entity owns none, as for the vertices of vector elements, for the edges of 3D $H(\mathrm{div})$ elements, and for every sub-entity but the interior with DG. It throws for an invalid `(d, i)`.
- `dof_points()` returns a `Dim x size()` matrix whose column `i` is the location of DOF `i`. For point DOFs (Lagrange, Serendipity and the `_points` families), it is the point itself. For moments (DG, RT, BDM, N1, N2), it is the centroid of the sub-entity that owns the DOF. Several DOFs can share a point.
- `dof_directions()` exists for vector elements only, and returns a `Dim x size()` matrix with the direction of each DOF. It is the scaled facet normal for the DOFs of $H(\mathrm{div})$ facets, and the edge vector or the face tangents for $H(\mathrm{curl})$ elements. For the point versions inside the element, it is the direction of the component that the DOF measures. It is zero for the interior moments of BDM and N2, which are tested against vector fields.
- `lexicographic_order()` exists for the tensor-product elements on the line, the quadrangle and the hexahedron, which are Lagrange and DG_points with $Q_p$, RT_points and N1_points. Its entry `l` is the DOF of the $l$-th function in the lexicographic order of the points, with the first coordinate running fastest; vector elements list one component after the other. DG with $Q_p$ returns the identity, because its modal basis is already ordered. The list is empty for the other elements.

```cpp
const fe::ScalarElement<double, 2> q3(fe::Family::Lagrange, fe::Shape::quadrangle, 3);  // 16 DOFs
q3.entity_dofs(0, 2);   // {2}: vertex 2, at (1, 1)
q3.entity_dofs(1, 0);   // {4, 5}: the two inner nodes of edge 0, from vertex 0 to vertex 1
q3.entity_dofs(1, 2);   // {8, 9}: edge 2, from vertex 0 to vertex 3
q3.entity_dofs(2, 0);   // {12, 13, 14, 15}: the interior

for (int i : q3.entity_dofs(1, 0))
  std::cout << q3.dof_points().col(i).transpose() << '\n';  // (1/3, 0), then (2/3, 0)

// Lexicographic order of the nodes: row y = 0, then y = 1/3, ...
q3.lexicographic_order();  // {0, 4, 5, 1,  8, 12, 13, 10,  9, 14, 15, 11,  3, 6, 7, 2}

// q3.entity_dofs(1, 4) throws: "fe: no sub-entity 4 of dimension 1"
```

The next example is a vector element with point DOFs:

```cpp
const fe::HdivElement<double, 2> rt(fe::Family::RT_points, fe::Shape::triangle, 1);  // 8 DOFs
rt.entity_dofs(0, 0).size();   // 0: H(div) elements have no vertex DOFs
rt.entity_dofs(1, 0);          // {0, 1}
rt.entity_dofs(2, 0);          // {6, 7}
// DOF  point          direction
//  0   (2/3, 1/3)     (1, 1)    normal component on edge 0 (scaled normal)
//  1   (1/3, 2/3)     (1, 1)
//  2   (0, 1/3)       (1, 0)    edge 1: facet_normal(1)
//  3   (0, 2/3)       (1, 0)
//  4   (1/3, 0)       (0, -1)   edge 2
//  5   (2/3, 0)       (0, -1)
//  6   (1/3, 1/3)     (1, 2)    interior: two components at the same point
//  7   (1/3, 1/3)     (-1, 1)
rt.dof_points().col(6); rt.dof_directions().col(6);

const fe::HdivElement<double, 2> rti(fe::Family::RT, fe::Shape::triangle, 1);  // integral version
rti.dof_points().col(0);   // (0.5, 0.5): centroid of edge 0 (a moment has no single point)
rti.dof_points().col(6);   // (1/3, 1/3): centroid of the triangle
```
