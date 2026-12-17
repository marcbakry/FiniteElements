# 32.3 A space and a mass matrix

```cpp
const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);   // 54 DOFs
p2.cell_dofs(1);   // {1, 4, 2, 20, 21, 19, 46, 6, 26}: 7 own DOFs, then the coarse DOFs 6 and 26
```

Cell 1 lies along a hanging edge. Its hanging vertex and fine edge own no DOF. Instead, two coarse functions reach it: the function of the far vertex of the coarse edge (DOF 6) and the function of the coarse edge (DOF 26). The function of the near vertex is already one of its own. Here the cell keeps 9 rows, as many as its element has functions. In general the numbers differ, so always use `values.size()` and `values.dofs()`. In this mesh, 10 cells have coarse rows. They are found by comparing `cell_dofs(c)` with the `entity_dofs` of the cell's own vertices, edges and interior.

The mass matrix is assembled by the same loop as on any mesh:

```cpp
template <int Dim, int SpaceDim>
Eigen::SparseMatrix<double> mass_matrix(const fe::FunctionSpace<double, Dim, SpaceDim>& space) {
  const fe::Mesh<double, Dim, SpaceDim>& mesh = space.mesh();
  fe::CellValues<double, Dim, SpaceDim> values(space);
  std::vector<Eigen::Triplet<double>> entries;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, Dim>(mesh.cell_shape(c), 2 * space.orders()[0]));
    const fe::MatrixView<double> B = values.bf().matrix();  // size() x num_points()
    const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
    const fe::Span<fe::Index> dofs = values.dofs();  // as many as rows of B, also along hanging facets
    for (int i = 0; i < values.size(); ++i)
      for (int j = 0; j < values.size(); ++j)
        entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), local(i, j));
  }
  Eigen::SparseMatrix<double> M(space.num_dofs(), space.num_dofs());
  M.setFromTriplets(entries.begin(), entries.end());
  return M;
}

const Eigen::SparseMatrix<double> M = mass_matrix(p2);   // 686 entries, symmetric
const fe::Vector<double> ones = fe::Vector<double>::Ones(p2.num_dofs());
const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0) + x.row(1);
});
ones.dot(M * ones);   // 1: the area (the Lagrange functions sum to 1, also along the hanging edges)
u.dot(M * u);         // 1.16667 = 7/6, the integral of (x + y)^2
```
