# Function spaces

A `FunctionSpace` on a mesh with prisms and pyramids works as on any other 3D mesh, for the families that exist on these shapes. A Lagrange space is continuous across every face that two cells share, whatever their shapes, because the elements of the four shapes have the same traces on their triangles and on their quadrangles. The serendipity family is Lagrange on tetrahedra, prisms and pyramids. From the order 2, the faces of a serendipity hexahedron have fewer DOFs than those of its Lagrange neighbours, and the space throws. A vector family throws as soon as the mesh has a prism or a pyramid.

The loops of the section [Values on cells](../cell-values/index.md) do not change, because they take a rule on the shape of each cell. The loops over faces of the section [The faces of a 3D cell](../facets/faces-3d.md) do not change either, because they take a rule on the shape of each face: a triangle for the bottom and top faces of a prism and for the sides of a pyramid, and a quadrangle for the other faces. The example below assembles the mass matrix of Lagrange 2 with the function of the section [A space and a mass matrix](../non-conforming/mass-matrix.md), computes the flux of $(x, y, z)$ out of the hybrid mesh, which is 3 times its volume, and looks at a function of Lagrange 3 from both sides of each interior face.

```cpp
const fe::FunctionSpace<double, 3> p2(hybrid, fe::Family::Lagrange, 2);
p2.num_dofs();  // 45: 12 vertices, 24 edges, 8 quadrangle faces and the inside of the cube
const Eigen::SparseMatrix<double> M = mass_matrix(p2);
M.sum();        // 1.75: the volume

fe::CellValues<double, 3> values(p2);
double area = 0, flux = 0;
for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
  for (int f = 0; f < reference.num_entities(2); ++f) {
    if (hybrid.neighbours(cell, f).size() != 0) continue;  // an interior face
    values.reinit(cell, f, fe::quadrature<double, 2>(reference.entity_shape(2, f), 2));  // a triangle or quadrangle rule
    const auto w = values.weights();
    area += w.sum();
    for (int k = 0; k < values.num_points(); ++k) flux += w(k) * values.points().col(k).dot(values.normals().col(k));
  }
}
// area 9.33062, flux 5.25

const fe::FunctionSpace<double, 3> p3(hybrid, fe::Family::Lagrange, 3);
const fe::Vector<double> u = fe::interpolate(p3, [](fe::PointsIn<double, 3> y, fe::MatrixOut<double> f) {
  f.row(0) = (y.row(0) + 2 * y.row(1)).array().sin().matrix() + y.row(2).cwiseProduct(y.row(2));  // sin(x + 2y) + z^2
});
fe::CellValues<double, 3> here(p3), there(p3);
const auto trace = [&u](const fe::CellValues<double, 3>& side) {  // the values of u at the points of a side
  fe::Vector<double> local(side.size());
  for (int i = 0; i < side.size(); ++i) local(i) = u(side.dofs()[i]);
  return fe::Vector<double>(side.bf().matrix().transpose() * local);
};
double jump = 0;
for (fe::Index cell = 0; cell < hybrid.num_cells(); ++cell) {
  const fe::ReferenceElement<double, 3>& reference = fe::reference_element<double, 3>(hybrid.cell_shape(cell));
  for (int f = 0; f < reference.num_entities(2); ++f) {
    const fe::Span<fe::CellEntity> across = hybrid.neighbours(cell, f);
    if (across.size() != 1 || across[0].cell < cell) continue;  // each interior face once
    const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(reference.entity_shape(2, f), 4);
    here.reinit(cell, f, rule);
    there.reinit_across(cell, f, rule);  // the cell across, at the same points
    jump = std::max(jump, (trace(here) - trace(there)).cwiseAbs().maxCoeff());
  }
}
// 3 interior faces (cube and prism, cube and pyramid, prism and tetrahedron), largest jump 0

// fe::FunctionSpace<double, 3>(hybrid, fe::Family::RT, 0) throws:
// "fe: FunctionSpace: RT on the prism: vector families are not available on prisms and pyramids"
```

## Limits

The vector families, the Gauss-Lobatto and Gauss points, the orders per direction and the conversion mode are not available on prisms and pyramids. A Lagrange space with Gauss-Lobatto points uses them on the hexahedra only, so it agrees with the equispaced points of the other cells up to the order 2 and throws beyond. Local refinement throws for these meshes, so they have no hanging facets.
