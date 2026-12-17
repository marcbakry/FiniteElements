# 29.1 Integrals on a cell

```cpp
const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
fe::CellValues<double, 2> values(p2);  // keeps the address of p2: p2 must outlive it

// The points of a rule on cell 0, the quadrangle [0, 0.5] x [0, 0.5]
const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(mesh.cell_shape(0), 4);
values.reinit(0, rule);
values.cell();          // 0
values.size();          // 9 functions
values.num_points();    // 9 points (Gauss rule of order 4 on the quadrangle: 3 x 3)
values.dofs();          // {0, 1, 2, 3, 9, 10, 11, 12, 22}
values.points();        // 2 x 9: the first point is (0.0563508, 0.0563508)
values.weights().sum(); // 0.25: the area of the cell
values.jacobians()[0];  // [0.5, 0; 0, 0.5]

// The values, point by point: phi[q] has one row per function and one column (a scalar family)
const fe::PointValues<double, Eigen::Dynamic> phi = values.bf();
phi.size();             // 9 points
phi.cols();             // 1 column
phi[0];                 // 9 x 1: the values of the 9 functions at point 0
double worst = 0;
for (const auto p : phi) worst = std::max(worst, std::abs(p.sum() - 1));  // range-for over the points
// worst = 0: the Lagrange functions sum to 1 at every point

// A local mass matrix, point by point
const auto w = values.weights();
fe::Matrix<double> mass = fe::Matrix<double>::Zero(values.size(), values.size());
for (int q = 0; q < values.num_points(); ++q) mass.noalias() += w(q) * phi[q] * phi[q].transpose();
// The same with every point at once: B is size() x num_points(), so mass = B W B^T
const fe::MatrixView<double> B = phi.matrix();
const fe::Matrix<double> fast = B * w.asDiagonal() * B.transpose();   // equal to mass; mass.sum() = 0.25

// A local stiffness matrix, point by point: grad[q] is size() x 2
const auto grad = values.grad_bf();
fe::Matrix<double> stiffness = fe::Matrix<double>::Zero(values.size(), values.size());
for (int q = 0; q < values.num_points(); ++q) stiffness.noalias() += w(q) * grad[q] * grad[q].transpose();
// The same with every point at once: grad_bf().matrix() is size() x (2 num_points()), point q in columns 2q and
// 2q + 1, so each weight is repeated twice
const fe::Vector<double> w2 = w.transpose().replicate(2, 1).reshaped();  // w0, w0, w1, w1, ...
const fe::MatrixView<double> G = grad.matrix();
const fe::Matrix<double> fast_stiffness = G * w2.asDiagonal() * G.transpose();  // equal to stiffness
```

The products over every point at once (`matrix()`) are the fastest way to build local matrices. The loops over `p[q]` are simpler to write, and fit terms with coefficients that change from point to point.
