# Meshes and files

A mesh takes prisms and pyramids with `add_cells`, like the other cells. Their nodes follow the vertices of the section [Reference elements](../../reference/reference-elements.md): the bottom triangle of a prism, then its top triangle, and the base of a pyramid, then its apex. The cells of higher orders have their other nodes in the order of the DOFs of their Lagrange element. The example below builds a small mesh with one cell of each shape. It is the unit cube, a prism against its face $x = 1$, a pyramid on its top face, and a tetrahedron on the top of the prism. Each pair of neighbours shares a whole face, so the mesh is conforming.

```cpp
fe::Mesh<double, 3> hybrid_mesh() {
  fe::PointMatrix<double, 3> nodes(3, 12);
  nodes << 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 0.5, 1.2,  // x
      0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0.5, 0.2,       // y
      0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1.5, 1.5;       // z
  fe::Mesh<double, 3> mesh(std::move(nodes));
  fe::IndexMatrix hexahedron(8, 1), prism(6, 1), pyramid(5, 1), tetrahedron(4, 1);
  hexahedron << 0, 1, 2, 3, 4, 5, 6, 7;
  prism << 1, 8, 2, 5, 9, 6;  // the bottom triangle, then the top one
  pyramid << 4, 5, 6, 7, 10;  // the base, then the apex
  tetrahedron << 5, 9, 6, 11;
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::hexahedron, 1, {}}, hexahedron);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::prism, 1, {}}, prism);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::pyramid, 1, {}}, pyramid);
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::tetrahedron, 1, {}}, tetrahedron);
  return mesh;
}
```

The functions of module 2 then work on such meshes, with the following particular cases:

- The topology reads the shape of each face from module 0, so the faces of a mixed mesh are triangles and quadrangles. The hybrid mesh has 24 edges and 17 faces, 14 of them on the boundary.
- `measure(cell)` is exact on prisms and on affine pyramids. The hybrid mesh has the volume 1.75, which is 1 for the cube, 0.5 for the prism, 1/6 for the pyramid and 1/12 for the tetrahedron.
- `quality(Quality::mean_ratio)` is the mean over the corner tetrahedra of a prism, and it throws for a pyramid ([Geometry of cells](../../mesh/geometry.md)).
- `extrude` turns triangles into prisms ([Meshes from meshes](../../mesh/derived-meshes.md)).
- `refine(mesh)` splits a prism into 8 prisms, and a pyramid into 6 pyramids and 4 tetrahedra ([Refinement](../../mesh/refinement.md)). Local refinement throws for a mesh that has prisms or pyramids, so these meshes never have hanging facets.
- The [files](../../mesh/files.md) store both shapes, except the pyramids of order 2 or more in VTK and VTU.

```cpp
const fe::Mesh<double, 3> hybrid = hybrid_mesh();   // 4 cells, 24 edges, 17 faces, volume 1.75
const fe::Mesh<double, 3> slab = fe::extrude<3>(square, Eigen::Vector3d(0, 0, 1), 2);
// the mesh of tutorial 1 in 2 layers: 6 hexahedra and 4 prisms, volume 1
const fe::Mesh<double, 3> fine = fe::refine(hybrid).mesh;  // 8 + 8 + 10 + 8 = 34 cells, volume 1.75
fe::write_mesh(hybrid, "guide_hybrid.msh");               // Gmsh types 5, 6, 7 and 4
const fe::Mesh<double, 3> back = fe::read_mesh<double, 3>("guide_hybrid.msh");  // 4 cells again
```
