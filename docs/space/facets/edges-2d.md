# The edges of a 2D cell

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
fe::CellValues<double, 2> values(p2);
const std::vector<int>& edge_colors = mesh.colors(1);            // one colour per edge of the mesh
const std::map<int, std::string>& names = mesh.color_names(1);   // the names of the edge colours
const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 4);

// The edges of cell 1 (the quadrangle [0.5, 1] x [0, 0.5]), one by one
const fe::Index c = 1;
const fe::Span<fe::Index> edges = mesh.cell_entities(c, 1);  // global numbers of its edges, in local order
for (int f = 0; f < static_cast<int>(edges.size()); ++f) {
  const fe::Span<fe::CellEntity> across = mesh.neighbours(c, f);  // the cells on the other side
  const int colour = edge_colors[static_cast<std::size_t>(edges[f])];
  values.reinit(c, f, line);  // the points of the rule on edge f
  const bool on_boundary = across.size() == 0;
  const double length = values.weights().sum();
  const auto normal = values.normals().col(0);  // the outward normal at the first point
}
// edge 0 (number 4): boundary, colour 1 (bottom), length 0.5, outward normal (0, -1)
// edge 1 (number 5): interior, cell 3 across (its edge 2), length 0.5, outward normal (0, 1)
// edge 2 (number 3): interior, cell 0 across (its edge 3), length 0.5, outward normal (-1, 0)
// edge 3 (number 6): boundary, colour 2 (right), length 0.5, outward normal (1, 0)

// Arbitrary points of a facet: here the middle of edge 0 of cell 1, eta = 0.5 in the reference coordinate of the
// edge (reinit_across(c, f, eta) takes the same points)
values.reinit(1, 0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
values.points();   // (0.75, 0): the middle of the bottom edge of cell 1
```

The same loop over every cell sums the length of each coloured side, and the flux of $v = (x^2, y)$ out of the square $\Omega$. By the divergence theorem, this flux is

$$
\int_{\partial\Omega} v \cdot n = \int_\Omega \operatorname{div} v = \int_\Omega (2x + 1) = 2.
$$

```cpp
std::map<int, double> lengths;
double flux = 0;
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    if (mesh.neighbours(cell, f).size() != 0) continue;  // only the boundary
    values.reinit(cell, f, line);
    const auto x = values.points();
    const auto n = values.normals();
    const auto w = values.weights();
    lengths[edge_colors[static_cast<std::size_t>(sides[f])]] += w.sum();
    for (int q = 0; q < values.num_points(); ++q) flux += w(q) * (x(0, q) * x(0, q) * n(0, q) + x(1, q) * n(1, q));
  }
}
// lengths: bottom 1, right 1, top 1, left 1; flux 2
```

To integrate a basis function or a discrete function on the facet, use `values.bf()` and `values.dofs()` as on a cell: the Neumann term of [tutorial 1](../../tutorials/finite-elements/first-program.md) is an example.
