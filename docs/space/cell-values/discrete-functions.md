# 29.2 Discrete functions

A discrete function is a vector $u$ of `num_dofs()` coefficients. On a cell, its coefficients are `u(dofs()[i])`, and its value at point $q$ is

$$
u_h(x_q) = \sum_i u_{d(i)} \, \varphi_i(x_q), \qquad d(i) = \mathtt{dofs()[}i\mathtt{]},
$$

that is the sum over $i$ of `u(dofs()[i]) * phi[q](i, 0)`.

```cpp
// u = x^2 + y^2 is in P2 (interpolate: section 31); its Laplacian is 4 and its Hessian (2, 0, 0, 2)
const fe::Vector<double> u = fe::interpolate(p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
  f.row(0) = x.colwise().squaredNorm();
});
fe::Vector<double> local(values.size());
for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);  // the coefficients on the cell
const fe::Vector<double> laplacian = values.laplacian_bf().matrix().transpose() * local;  // one value per point: 4
const fe::Matrix<double> hessian = values.hessian_bf()[0].transpose() * local;           // at point 0: (2, 0, 0, 2)

// The value of u at a physical point: the cell that holds it, its reference point (projection, section 19), then
// the basis there
fe::PointMatrix<double, 2> target(2, 1);
target << 0.8, 0.9;
for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
  const fe::Projection<double> found = mesh.project(c, target);  // the closest point of the cell
  if ((found.points - target).norm() > 1e-12) continue;           // the point is not in this cell
  values.reinit(c, found.xi);                                     // arbitrary reference points: Dim x n
  local.resize(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
  const double value = values.bf()[0].col(0).dot(local);          // 1.45, in cell 4
  break;
}
```
