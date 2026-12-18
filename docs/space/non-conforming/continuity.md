# Continuity and the Poisson problem

The functions are continuous across the hanging edges. `reinit_across` from the fine sides shows it: a discrete function has the same values on both sides of every interior edge.

```cpp
const fe::Vector<double> smooth = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = (3 * x.row(0)).array().sin() * x.row(1).array().exp();
});
fe::CellValues<double, 2> here(p2), there(p2);
const fe::QuadratureRule<double, 1>& line = fe::quadrature<double, 1>(fe::Shape::line, 5);
double largest = 0;
for (fe::Index c = 0; c < fine.num_cells(); ++c)
  for (int f = 0; f < static_cast<int>(fine.cell_entities(c, 1).size()); ++f) {
    if (fine.neighbours(c, f).size() != 1) continue;   // boundary, or the coarse side of a hanging edge
    here.reinit(c, f, line);
    there.reinit_across(c, f, line);
    for (int q = 0; q < here.num_points(); ++q) {
      double a = 0, b = 0;
      for (int i = 0; i < here.size(); ++i) a += smooth(here.dofs()[i]) * here.bf()[q](i, 0);
      for (int i = 0; i < there.size(); ++i) b += smooth(there.dofs()[i]) * there.bf()[q](i, 0);
      largest = std::max(largest, std::abs(a - b));
    }
  }
// largest = 0 (to rounding)
```

The solver of [tutorial 1](../../tutorials/finite-elements/first-program.md) runs unchanged on the refined mesh: `solve_poisson(fine, 2)`. The $L^2$ error falls from 0.00340883 with 25 unknowns on the mesh that was read, to 0.00249407 with 54 unknowns.
