# 22. Meshes from meshes

The functions of `fe/mesh/operations.hpp` build a new mesh and, except `extrude`, a link to the source (`fe::DerivedMesh`). Its nodes are the source nodes its cells use, in increasing order (`link.node`). Every entity takes the colour of the source entity that it is, or that it is extruded from, and the names are kept.

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);  // 5 lines, oriented outwards
skin.link.cell[0]; skin.link.entity[0];   // line 0 is facet 0 of cell 0
skin.link.node;                           // {0, 1, 2, 3, 4}: the source node of each node
fe::entities<1>(mesh);                    // the 6 edges as lines, in their reference orientation
fe::entities<0>(mesh);                    // the 5 vertices as points (all_nodes = true: every node)

const fe::DerivedMesh<double, 2, 2> square = fe::submesh_of_colors(mesh, {1});
const fe::DerivedMesh<double, 2, 2> triangle = fe::submesh(mesh, {1});  // nodes from {1, 2, 4}, cell from {1}

fe::Mesh<double, 2> above = square.mesh.clone();
above.translate(Eigen::Vector2d(0, 1));
const fe::DerivedMesh<double, 2, 2> both = fe::concatenate({&square.mesh, &above});
// 2 cells and 6 nodes: the 2 nodes the squares share are merged; both.link.mesh = {0, 1}

const fe::MeshIntersection<double, 1, 2> interface =
    fe::intersect(fe::boundary(square.mesh).mesh, fe::boundary(triangle.mesh).mesh);
// 1 line: the edge between the cells; interface.a and interface.b link it to each boundary

const fe::Mesh<double, 3> slab = fe::extrude<3>(square.mesh, Eigen::Vector3d(0, 0, 1), 2);
// 2 hexahedra in 2 layers, 12 nodes, volume 1
```

`boundary` (for `Dim >= 1`) gives the facets that have no neighbour, with the geometry of the trace of their cell, oriented outwards. Hanging facets are not boundary facets. In 3D, where a hanging face meets the boundary, the fine edges that lie on a coarse edge become hanging edges of the result, so the boundary of a non-conforming volume mesh is a closed non-conforming surface mesh.

`concatenate({&a, &b}, tolerance)` merges the nodes that are closer than `tolerance` times the diagonal of the bounding box.

The tolerance is $10^{-10}$ by default, and a negative value means that no node is merged. In this way, subdomains that touch become one conforming mesh. A merged node keeps the place and the colour of the first one, and different colours give a warning.

`intersect(a, b, tolerance)` keeps the cells of `a` whose vertices are those of a cell of `b`, whatever their orientation. The nodes, orders and colours come from `a`.

`extrude<NewSpaceDim>(mesh, direction, layers, order)` sweeps points into lines, lines into quadrangles, triangles into prisms, and quadrangles into hexahedra. A prism has a single order, so the triangles must have the order `order`. The new cell made from source cell $c$ in layer $l$ has the number `l * mesh.num_cells() + c`.

`submesh`, `intersect` and `concatenate` keep the hanging facets and the marks of the tetrahedra ([section 23](refinement.md)) where they still apply.

## Points in the source cell

A cell made by `boundary` or `entities` lies on a cell of the source, with the same nodes there. `fe::source_points(source, derived, cell, eta, source_cell)` gives its reference points `eta` (an `EDim x n` matrix) in the reference coordinates of that cell (a `Dim x n` matrix), and `fe::source_map` gives the affine map itself $\xi = \mathtt{origin} + \mathtt{jacobian} \, \eta$. Both cells map these points to the same place, also for curved cells. The functions of the new cell and of the source cell can therefore be evaluated at the points of one rule: for example, surface functions and volume functions on a boundary face, or the functions of the two cells of an interior face. The source cell is `link.cell` by default, but any cell that contains the new cell can be given instead, such as the other side of an interior face, or the coarse cell across a hanging facet. Both functions read the current nodes of the two cells, so they still follow a new mesh that was reversed afterwards. For a part of the boundary made by `submesh`, go through its link first (`skin` and `part.link.cell[j]`).

```cpp
const fe::PointMatrix<double, 1> middle = fe::PointMatrix<double, 1>::Constant(1, 1, 0.5);
fe::source_points(mesh, skin, 0, middle);     // (0.5, 0): the middle of boundary line 0, in the square
fe::source_map(mesh, skin, 0);                // origin (0, 0), jacobian (1, 0)
const fe::DerivedMesh<double, 1, 2> edges = fe::entities<1>(mesh);
const fe::PointMatrix<double, 1> quarter = fe::PointMatrix<double, 1>::Constant(1, 1, 0.25);
for (const fe::CellEntity& side : mesh.entity_cells(1, 3))  // edge 3, between the cells, from both sides
  fe::source_points(mesh, edges, 3, quarter, side.cell);    // (1, 0.25) in the square, (0, 0.25) in the triangle
```
