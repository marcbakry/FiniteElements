# 32.2 Finding the hanging facets

From a fine side, `neighbours(c, f)` holds one cell, which does not share the facet (its facet has another global number). From the coarse side, it holds all the fine cells. `hanging_map(c, f)`, from a fine side, maps the reference coordinates of the facet (as `entity_map<Dim - 1>(f)` parametrizes it) into the reference coordinates of the coarse cell:

```cpp
int fine_sides = 0, coarse_sides = 0;
for (fe::Index c = 0; c < fine.num_cells(); ++c) {
  const fe::Span<fe::Index> sides = fine.cell_entities(c, 1);
  for (int f = 0; f < static_cast<int>(sides.size()); ++f) {
    const fe::Span<fe::CellEntity> across = fine.neighbours(c, f);
    if (across.size() > 1) ++coarse_sides;
    if (across.size() != 1 || sides[f] == fine.cell_entities(across[0].cell, 1)[across[0].entity]) continue;
    ++fine_sides;
    // The middle of the fine edge, seen from both cells, is the same physical point
    const fe::AffineMap<double, 2, 1> to_coarse = fine.hanging_map(c, f);
    const fe::AffineMap<double, 2, 1>& on_cell = fe::reference_element<double, 2>(fine.cell_shape(c)).entity_map<1>(f);
    const Eigen::Vector2d xi_fine = on_cell.origin + 0.5 * on_cell.jacobian.col(0);
    const Eigen::Vector2d xi_coarse = to_coarse.origin + 0.5 * to_coarse.jacobian.col(0);
    const fe::Matrix<double> x_fine = fine.map(c, xi_fine), x_coarse = fine.map(across[0].cell, xi_coarse);
    // x_fine == x_coarse; the first one: edge 3 of cell 1, coarse cell 4, at (0.25, 0.0625)
  }
}
// 12 fine sides of hanging edges, 6 coarse sides
```
