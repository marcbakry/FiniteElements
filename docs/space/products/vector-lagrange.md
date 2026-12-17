# A vector Lagrange field

A vector Lagrange field is a scalar Lagrange space with one copy per component. The function `fe::interpolate(product, field, f, u)` interpolates a function into one field of a vector $u$ of `num_dofs()` entries and leaves the other entries of $u$ unchanged.

The function $f$ receives the physical points, as for the interpolation of a space ([Interpolation](../operations/interpolation.md)), and writes `copies(f)` times `value_size` rows, `value_size` being 1 for a scalar space and SpaceDim for an $H(\mathrm{div})$ or $H(\mathrm{curl})$ space. Rows $c \, \mathtt{value\_size}$ to $(c + 1) \, \mathtt{value\_size} - 1$ are those of copy $c$.

Each copy is interpolated by the interpolation of module 3, so $f$ is called once per copy at each set of points. The function `fe::interpolate_boundary(product, field, f, u, colors)` does the same on the boundary DOFs of the field only, those of `space(field).boundary_dofs(colors)` in each copy.

The example interpolates $u = (x^2, x y)$ on the unit square cut into $4 \times 4$ quadrangles, with $Q_2$ elements, and computes both sides of the divergence theorem with `ProductValues`. The derivative along direction $a$ of copy $a$ is column $a$ of the gradients of the space, and the rows of copy $a$ start at `row(0, a)`:

```cpp
const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
const fe::ProductSpace<double, 2> product({{&q2, 2}});                // u = (u_x, u_y): 162 DOFs

fe::Vector<double> u(product.num_dofs());
fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> values) {
  values.row(0) = x.row(0).cwiseProduct(x.row(0));  // u_x = x^2
  values.row(1) = x.row(0).cwiseProduct(x.row(1));  // u_y = x y
}, u);

// The integral of div(u) over the square, and the flux of u through its boundary
fe::ProductValues<double, 2> values(product);
double divergence = 0, flux = 0;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 2));
  const fe::CellValues<double, 2>& v = values.field(0);  // the values of q2, shared by both copies
  const auto G = v.grad_bf();
  for (int q = 0; q < v.num_points(); ++q)
    for (int a = 0; a < 2; ++a)           // copy a: the component u_a
      for (int i = 0; i < v.size(); ++i)  // its rows are values.row(0, a) + i
        divergence += v.weights()(q) * G[q](i, a) * u(values.dofs()[values.row(0, a) + i]);
  for (int f = 0; f < 4; ++f) {
    if (mesh.neighbours(c, f).size() != 0) continue;  // the boundary facets only
    values.reinit(c, f, fe::quadrature<double, 1>(fe::Shape::line, 2));
    const auto B = v.bf();
    for (int q = 0; q < v.num_points(); ++q)
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i)
          flux += v.weights()(q) * v.normals()(a, q) * B[q](i, 0) * u(values.dofs()[values.row(0, a) + i]);
  }
}
// divergence = flux = 1.5, the integral of div(u) = 3 x
```

The reference `v` stays valid across the `reinit` calls, since `field(0)` is always the same object. Both sums give 1.5 to rounding, as $u$ lies in the space and the rules are exact.

The function `fe::node_values(product, field, u)` gives the values of a field at the nodes of the mesh, copy after copy: a matrix of `copies(f)` times `value_size` rows and one column per node. For a vector Lagrange field, this is a vector field that `write_mesh` writes as such, and ParaView shows it as arrows:

```cpp
const fe::Matrix<double> at_nodes = fe::node_values(product, 0, u);  // 2 x 25: the vector u at each node
fe::write_mesh(mesh, "guide_vector.vtu", {{"u", at_nodes}});          // at node 24, the corner (1, 1): (1, 1)
```

Module 3 is real. A complex solution of module 4 ([Complex scalars](../../constraints/complex.md)) is written as two fields, from its real part `u.real()` and its imaginary part `u.imag()`.
