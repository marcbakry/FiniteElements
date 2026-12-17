# 5. Orientation of shared sub-entities

Two cells that share an edge or a face usually list its vertices in different orders. The orientation index identifies the permutation between the local order of a cell and the order that every cell agrees on, which is the order of increasing global vertex numbers. It is what `dof_transformation` ([section 9.5](../elements/members/conformity.md)) needs. The following functions deal with orientations:

- `fe::num_orientations(shape)` returns the number of orientations of a shape: 1 for the point, 2 for the line, 6 for the triangle, 8 for the quadrangle, 24 for the tetrahedron and 48 for the hexahedron.
- `fe::orientation(shape, global_vertices)` returns the orientation index of a sub-entity, from the global numbers of its vertices, given in the local order of the cell. The index 0 means that both orders agree. This function exists for the point, the line, the triangle and the quadrangle.
- `fe::orientation_map<T, EDim>(shape, o)` returns an `AffineMap<T, EDim, EDim>`. It sends the reference coordinates of a point of the sub-entity, in the order of the cell, to its coordinates in the agreed order. It is the identity for `o = 0`.

```cpp
const auto& tri = fe::reference_element<double, 2>(fe::Shape::triangle);
const fe::Index cell[3] = {17, 5, 42};                    // global numbers of the triangle's vertices
const fe::Indices ev = tri.entity_vertices(1, 0);         // local vertices (1, 2) of edge 0
const fe::Index edge[2] = {cell[ev[0]], cell[ev[1]]};     // global numbers (5, 42)
fe::orientation(fe::Shape::line, edge);                   // 0: the edge runs in increasing global order

const fe::Index reversed[2] = {42, 5};
fe::orientation(fe::Shape::line, reversed);               // 1: reversed

const fe::Index face[3] = {8, 3, 5};
fe::orientation(fe::Shape::triangle, face);               // 3: one of the 6 permutations

const auto& flip = fe::orientation_map<double, 1>(fe::Shape::line, 1);
flip.origin(0); flip.jacobian(0, 0);                      // 1, -1: t -> 1 - t
```
