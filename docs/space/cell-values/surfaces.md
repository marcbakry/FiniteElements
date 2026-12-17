# Surfaces

On a surface in space (`Mesh<T, 2, 3>`) or a line in the plane (`Mesh<T, 1, 2>`), the gradients are tangential, and `normals()` after a cell reinit gives the normal of the cell. `curlS_bf()` gives $\nabla \varphi \times n$, the surface curl of boundary element methods. Here the surface is the closed boundary of the L-shaped volume of the section [Facets and edges of a cell](../facets/index.md). The integral of the surface curl of a continuous function over a closed surface is zero:

```cpp
const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(volume);   // 22 quadrangles in space, oriented outwards
const fe::FunctionSpace<double, 2, 3> surface_p1(skin.mesh, fe::Family::Lagrange, 1);
fe::CellValues<double, 2, 3> on_surface(surface_p1);
const fe::Vector<double> s = fe::interpolate(surface_p1, [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(1)) + x.row(2);     // s = x y + z
});
Eigen::Vector3d integral = Eigen::Vector3d::Zero();
double area = 0;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  on_surface.reinit(c, fe::quadrature<double, 2>(skin.mesh.cell_shape(c), 2));
  local.resize(on_surface.size());
  for (int i = 0; i < on_surface.size(); ++i) local(i) = s(on_surface.dofs()[i]);
  const auto curls = on_surface.curlS_bf();  // curls[q]: size() x 3
  for (int q = 0; q < on_surface.num_points(); ++q) integral += on_surface.weights()(q) * curls[q].transpose() * local;
  area += on_surface.weights().sum();
}
// area = 5.5, integral = 0; on cell 0, on_surface.normals().col(0) = (-1, 0, 0): the outward normal of the face x = 0
```
