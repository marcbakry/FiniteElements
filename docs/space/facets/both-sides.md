# 30.4 Both sides of a facet

Terms on interior facets (jumps, averages, interior penalty and discontinuous Galerkin methods) need the functions of the two cells at the same points. `reinit_across(c, f, rule)` evaluates the cell on the other side of facet $f$ of cell $c$, at the points that `reinit(c, f, rule)` places, in the same order. The weights are those of the facet of $c$, and the normals point out of the cell across. It requires exactly one cell across. It therefore throws on the boundary, at a junction, and from the coarse side of a hanging facet, where the fine sides must be used instead.

To visit each interior facet once, take a conforming facet from its cell of smaller number, and a hanging facet from each of its fine sides. The example builds the matrix of the jumps of discontinuous $P_1$,

$$
\sum_e \int_e [u] \, [v],
$$

where the sum runs over the interior edges $e$, and $[u]$ is the value of $u$ on this side minus its value across:

```cpp
// DG_points has nodal DOFs, so a vector of ones is the constant 1 (DG has an orthonormal basis, whose DOFs are not
// values)
const fe::FunctionSpace<double, 2> dg1(mesh, fe::Family::DG_points, 1);
fe::CellValues<double, 2> here(dg1), there(dg1);
std::vector<Eigen::Triplet<double>> entries;
std::vector<fe::Index> both;  // the DOFs of the two cells
fe::Vector<double> jump;      // the jumps of their functions at one point
for (fe::Index cell = 0; cell < mesh.num_cells(); ++cell) {
  const fe::Span<fe::Index> sides = mesh.cell_entities(cell, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    const fe::Span<fe::CellEntity> across = mesh.neighbours(cell, f);
    if (across.size() != 1) continue;  // boundary (no cell), or the coarse side of a hanging edge (several)
    const fe::CellEntity other = across[0];
    const bool hanging = sides[f] != mesh.cell_entities(other.cell, 1)[other.entity];
    if (!hanging && other.cell < cell) continue;  // a conforming edge: from the cell of smaller number only
    here.reinit(cell, f, line);
    there.reinit_across(cell, f, line);  // the cell across, at the same physical points, in the same order
    both.assign(here.dofs().begin(), here.dofs().end());
    both.insert(both.end(), there.dofs().begin(), there.dofs().end());
    jump.resize(here.size() + there.size());
    for (int q = 0; q < here.num_points(); ++q) {
      jump << here.bf()[q].col(0), -there.bf()[q].col(0);
      const fe::Matrix<double> local = here.weights()(q) * jump * jump.transpose();
      for (std::size_t i = 0; i < both.size(); ++i)
        for (std::size_t j = 0; j < both.size(); ++j)
          entries.emplace_back(static_cast<int>(both[i]), static_cast<int>(both[j]),
                               local(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
    }
  }
}
Eigen::SparseMatrix<double> J(dg1.num_dofs(), dg1.num_dofs());
J.setFromTriplets(entries.begin(), entries.end());
// 5 interior edges. J times the constant 1 is 0; for u = x + 2y (continuous) u.J.u = 0; for the indicator of the
// copper cells, u.J.u = 1, the length of the interface between steel and copper
```
