# 29.3 Vector families

The values of $H(\mathrm{div})$ and $H(\mathrm{curl})$ functions have SpaceDim columns: `bf()[q]` is `size() x 2` in 2D.

```cpp
// v = (x^2, x y) is in RT1, and its divergence is 3x
const fe::FunctionSpace<double, 2> rt1(mesh, fe::Family::RT, 1);
const fe::Vector<double> v = fe::interpolate(rt1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.row(0).cwiseProduct(x.row(0));   // first component
  f.row(1) = x.row(0).cwiseProduct(x.row(1));   // second component
});
fe::CellValues<double, 2> flux(rt1);
flux.reinit(3, fe::quadrature<double, 2>(mesh.cell_shape(3), 2));  // cell 3: a triangle
local.resize(flux.size());
for (int i = 0; i < flux.size(); ++i) local(i) = v(flux.dofs()[i]);
const Eigen::Vector2d at0 = flux.bf()[0].transpose() * local;  // the vector v at point 0
const double div0 = flux.div_bf()[0].col(0).dot(local);        // its divergence
// at point 0 = (0.916667, 0.833333): v = (0.840278, 0.763889) and div v = 2.75 = 3x

// w = (-y, x) is in N1 0, and its curl (a scalar in 2D) is 2
const fe::FunctionSpace<double, 2> n1(mesh, fe::Family::N1, 0);
const fe::Vector<double> rotation = fe::interpolate(n1, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = -x.row(1);
  f.row(1) = x.row(0);
});
fe::CellValues<double, 2> circulation(n1);
circulation.reinit(0, rule);
local.resize(circulation.size());
for (int i = 0; i < circulation.size(); ++i) local(i) = rotation(circulation.dofs()[i]);
const fe::Vector<double> curl = circulation.curl_bf().matrix().transpose() * local;  // 2 at every point
```
