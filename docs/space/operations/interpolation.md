# 31.1 Interpolation

```cpp
template <class T, int Dim, int SpaceDim, class F>
Vector<T> interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f);
void interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, Eigen::Ref<Vector<T>> u);
void interpolate_boundary(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, Eigen::Ref<Vector<T>> u,
                          const std::vector<int>& colors = {});
```

The vectors are `Eigen::Ref`, so a `fe::Vector<T>` or a contiguous part of one can be passed. `interpolate` computes the DOFs of a function $f$, so entry $j$ of the result is DOF $j$ applied to $f$.

For a point DOF, this is the value of $f$ at its point; for the other DOFs, it is a moment of $f$, of its normal component or of its tangential components. The result reproduces every function of the space exactly. A DOF that several cells share reads the same values of $f$ in each of them.

The function $f$ is any callable `f(x, values)`. `x` (a `fe::PointsIn<T, SpaceDim>`) holds physical points, one per column. `values` (a `fe::MatrixOut<T>`, `value_size() x m`) receives the value of $f$ at each point, one column per point, and every entry must be written. $f$ is called once per cell, with all the points the cell needs, so it can work on whole rows at once.

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
const auto quadratic = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(0)) + 3 * x.row(0).cwiseProduct(x.row(1)) - x.row(1);  // x^2 + 3xy - y
};
const fe::Vector<double> u = fe::interpolate(p2, quadratic);   // allocating version: 25 entries
fe::Vector<double> blocks(p2.num_dofs() + 10);                  // writing version: into a part of a larger vector,
fe::interpolate(p2, quadratic, blocks.head(p2.num_dofs()));     // for example one block of a coupled problem

// Only the DOFs of the right side (colour 2); the other entries of g keep their values. f is evaluated only at
// points of these facets, so it may be defined there only (boundary data).
fe::Vector<double> g = fe::Vector<double>::Zero(p2.num_dofs());
fe::interpolate_boundary(p2, quadratic, g, {2});   // 5 DOFs set: those of p2.boundary_dofs({2})
```

For a vector family, `values` has SpaceDim rows: `f.row(0)` and `f.row(1)` are the two components ([section 29.3](../cell-values/vector-families.md)). For $H(\mathrm{div})$ spaces on a surface that folds at an edge, the two cells of the edge measure the flux of $f$ through different conormals; the DOF of the edge is their mean.
