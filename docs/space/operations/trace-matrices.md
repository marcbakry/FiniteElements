# Trace matrices

`trace_matrix(space, trace, derived)` gives the matrix $R$ (`trace.num_dofs() x space.num_dofs()`) such that the trace of the function with coefficients $a$ is the function with coefficients $R a$ in `trace`. Here `derived` is the boundary or the entities of the mesh (`fe::boundary`, `fe::entities`, [Meshes from meshes](../../mesh/derived-meshes.md)), and `trace` is a space on `derived.mesh`. Each cell of `derived` takes the trace from its source cell, `link.cell`. The trace is chosen from the families of the two spaces:

- When both spaces are $H^1$ spaces or $L^2$ spaces without `l2_piola`, the trace is made of the values, on entities of any dimension.
- From $H(\mathrm{div})$ into $L^2$ with `l2_piola`, on facets, the trace is the normal component, with the normal that points out of the source cell.
- From $H(\mathrm{curl})$ into $H(\mathrm{curl})$, from volumes onto faces, the trace is made of the tangential components.
- From $H(\mathrm{curl})$ into $L^2$ with `l2_piola`, onto edges, the trace is the tangential component.

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);                       // 8 lines, oriented outwards
const fe::FunctionSpace<double, 1, 2> p2_skin(skin.mesh, fe::Family::Lagrange, 2);   // P2 on the boundary
const Eigen::SparseMatrix<double> trace = fe::trace_matrix(p2, p2_skin, skin);       // 16 x 25
// trace * u equals interpolate(p2_skin, quadratic)

// The normal trace of RT1 into DG1 with l2_piola on the boundary: its integral is the flux of v, the integral of
// div v = 3x over the square, 1.5
const fe::FunctionSpace<double, 1, 2> dg1_skin(skin.mesh, fe::Family::DG, 1, piola);
const fe::Vector<double> normal_trace = fe::trace_matrix(rt1, dg1_skin, skin) * v;
fe::CellValues<double, 1, 2> on_line(dg1_skin);
double flux = 0;
for (fe::Index c = 0; c < skin.mesh.num_cells(); ++c) {
  on_line.reinit(c, fe::quadrature<double, 1>(fe::Shape::line, 2));
  for (int i = 0; i < on_line.size(); ++i)
    flux += normal_trace(on_line.dofs()[i]) * on_line.bf().matrix().row(i).dot(on_line.weights());
}
// flux = 1.5
```
