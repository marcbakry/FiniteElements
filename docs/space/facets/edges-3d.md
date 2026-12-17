# 30.3 The edges of a 3D cell

The edges of a 3D cell are not facets: `neighbours` does not apply to them, and `reinit` has no edge version. The mesh gives their numbers (`cell_entities(c, 1)`), their colours (`colors(1)`), their vertices (`entity_vertices(1, e)`, node numbers) and the cells around them (`entity_cells(1, e)`). An edge is on the boundary when one of the cells around it has a boundary face that contains it:

```cpp
bool edge_on_boundary(const fe::Mesh<double, 3>& mesh, fe::Index edge) {
  const fe::Span<fe::Index> ends = mesh.entity_vertices(1, edge);  // node numbers of its two vertices
  for (const fe::CellEntity& around : mesh.entity_cells(1, edge)) {
    const fe::Span<fe::Index> faces = mesh.cell_entities(around.cell, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (mesh.neighbours(around.cell, f).size() != 0) continue;  // an interior face
      const fe::Span<fe::Index> corners = mesh.entity_vertices(2, faces[f]);
      int found = 0;
      for (const fe::Index corner : corners) found += corner == ends[0] || corner == ends[1];
      if (found == 2) return true;
    }
  }
  return false;
}
```

To integrate along an edge, place the points of a line rule on the edge of the reference cell (`entity_map<1>`), and use `reinit(cell, xi)` with these points. The length element is $|J t|$, where $t$ is the tangent of the edge in the reference cell (the column of the map) and $J$ the Jacobian of the cell:

```cpp
const fe::Span<fe::Index> cell_edges = volume.cell_entities(0, 1);   // the 12 edges of hexahedron 0
const fe::ReferenceElement<double, 3>& hexahedron = fe::reference_element<double, 3>(volume.cell_shape(0));
int boundary_edges = 0;
double total_length = 0;
for (int e = 0; e < static_cast<int>(cell_edges.size()); ++e) {
  boundary_edges += edge_on_boundary(volume, cell_edges[e]);
  const fe::AffineMap<double, 3, 1>& edge = hexahedron.entity_map<1>(e);  // xi = origin + jacobian * s
  const fe::PointMatrix<double, 3> xi = (edge.jacobian * line.points()).colwise() + edge.origin;
  values3.reinit(0, xi);   // weights() are not used: they are |det J|, the volume factor
  for (int q = 0; q < values3.num_points(); ++q)
    total_length += line.weights()(q) * (values3.jacobians()[static_cast<std::size_t>(q)] * edge.jacobian).norm();
}
// 12 edges, 10 on the boundary (the 2 others are inside the volume), total length 6 = 12 x 0.5;
// volume.colors(1)[cell_edges[0]] = -1: the extrusion gave the edges no colour
```

The values of the basis functions at these points (`values3.bf()`) are those of the cell on the edge.
