# The faces of a 3D cell

The volume of these examples is the L-shaped part of the square made of the three steel quadrangles, extruded along $z$ in two layers of 0.5 (6 hexahedra, [Meshes from meshes](../../mesh/derived-meshes.md)). The extrusion gives the side faces the colours of the edges they come from (1 to 4). The faces at $z = 0$ and $z = 1$, and the faces along the triangles that were left out, have no colour. The function below colours them by the height of their centre: it shows how to write colours, and how to find a point of a face.

```cpp
fe::Mesh<double, 3> l_shaped_volume(const fe::Mesh<double, 2>& square) {
  const fe::DerivedMesh<double, 2, 2> steel = fe::submesh_of_colors(square, {10});        // the 3 quadrangles
  fe::Mesh<double, 3> volume = fe::extrude<3>(steel.mesh, Eigen::Vector3d(0, 0, 1), 2);  // 6 hexahedra
  for (fe::Index c = 0; c < volume.num_cells(); ++c) {
    const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(c));
    const fe::Span<fe::Index> faces = volume.cell_entities(c, 2);
    for (int f = 0; f < static_cast<int>(faces.size()); ++f) {
      if (volume.neighbours(c, f).size() != 0) continue;         // an interior face
      if (volume.colors(2)[faces[f]] != fe::no_color) continue;  // a side, already coloured
      // The centre of the face: the centroid of its reference element, placed on face f of the reference cell, then
      // mapped by the cell
      const fe::AffineMap<double, 3, 2>& on_cell = reference.entity_map<2>(f);
      const fe::ReferenceElement<double, 2>& face = fe::reference_element<double, 2>(reference.entity_shape(2, f));
      const Eigen::Vector3d xi = on_cell.origin + on_cell.jacobian * face.centroid();
      const double z = volume.map(c, xi)(2, 0);
      volume.colors(2)[faces[f]] = z < 1e-12 ? 5 : z > 1 - 1e-12 ? 6 : 7;  // writable view of the face colours
    }
  }
  volume.color_names(2)[5] = "floor";
  volume.color_names(2)[6] = "ceiling";
  volume.color_names(2)[7] = "interface";
  return volume;
}
```

The loop over the faces is the loop over the edges in 2D, with a rule on the shape of each face:

```cpp
const fe::FunctionSpace<double, 3> q1(volume, fe::Family::Lagrange, 1);
fe::CellValues<double, 3> values3(q1);
const std::vector<int>& face_colors = volume.colors(2);
std::map<int, double> areas;
double volume_flux = 0;  // the flux of (x, y, z) out of the volume: 3 times the volume
for (fe::Index cell = 0; cell < volume.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(volume.cell_shape(cell));
  const fe::Span<fe::Index> faces = volume.cell_entities(cell, 2);
  for (int f = 0; f < reference.num_entities(2); ++f) {
    if (volume.neighbours(cell, f).size() != 0) continue;  // an interior face
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 2);
    values3.reinit(cell, f, rule);
    const auto x = values3.points();
    const auto n = values3.normals();
    const auto w = values3.weights();  // rule weight times the area element of the face
    areas[face_colors[static_cast<std::size_t>(faces[f])]] += w.sum();
    for (int q = 0; q < values3.num_points(); ++q) volume_flux += w(q) * x.col(q).dot(n.col(q));
  }
}
// areas: bottom 1, right 0.5, top 0.5, left 1, floor 0.75, ceiling 0.75, interface 1; flux 2.25
```
