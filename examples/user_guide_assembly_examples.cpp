// Every snippet of the pages docs/assembly/ on forms and assembly, compiled and run; the printed values
// are those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as
// the target fe_user_guide_assembly_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_ASSEMBLY) and run by ctest as
// UserGuideAssemblyExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::cout;

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Helpers of the examples
// ---------------------------------------------------------------------------------------------------------------------

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

std::string scientific(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.2e", value);
  return buffer;
}

/// The unit square cut into k x k squares, kept as quadrangles or each cut into two triangles along its diagonal from
/// (i, j) to (i + 1, j + 1).
fe::Mesh<double, 2> square(int k, fe::Shape shape) {
  fe::PointMatrix<double, 2> nodes(2, (k + 1) * (k + 1));
  for (int j = 0; j <= k; ++j)
    for (int i = 0; i <= k; ++i) nodes.col(i + (k + 1) * j) << double(i) / k, double(j) / k;
  fe::Mesh<double, 2> mesh(std::move(nodes));
  const bool quadrangles = shape == fe::Shape::quadrangle;
  fe::IndexMatrix cells(quadrangles ? 4 : 3, quadrangles ? k * k : 2 * k * k);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) {
      const fe::Index v = i + (k + 1) * j;
      if (quadrangles) {
        cells.col(i + k * j) << v, v + 1, v + k + 2, v + k + 1;
      } else {
        cells.col(2 * (i + k * j)) << v, v + 1, v + k + 2;
        cells.col(2 * (i + k * j) + 1) << v, v + k + 2, v + k + 1;
      }
    }
  mesh.add_cells({fe::Family::Lagrange, shape, 1, {}}, cells);
  return mesh;
}

/// The largest difference between two matrices of the same size.
template <class A, class B>
double difference(const A& a, const B& b) {
  return double((fe::Matrix<typename A::Scalar>(a) - fe::Matrix<typename A::Scalar>(b)).cwiseAbs().maxCoeff());
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/poisson.md: a Poisson problem
// ---------------------------------------------------------------------------------------------------------------------

void poisson() {
  cout << "\n--- 37.1 A Poisson problem ---\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);  // 169 DOFs

  // a(u, v) = integral of grad u . grad v, l(v) = integral of f v, with f = -6 x - 2
  auto a = fe::bilinear_form<double>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto l = fe::linear_form<double>(V, 4);
  l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = -6 * x.row(0).array() - 2;
  });

  Eigen::SparseMatrix<double> A;  // empty: sized 169 x 169 and given the pattern of the forms
  fe::Matrix<double> B;           // empty: sized 169 x 1
  fe::assemble(a, l, A, B);

  // u = x^3 + y^2 on the boundary, with the constraints of module 4
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
  };
  fe::AffineConstraints<double> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V, exact);
  constraints.close();
  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
  const fe::Matrix<double> u = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, B)));

  const double error = (u.col(0) - fe::interpolate(V, exact)).cwiseAbs().maxCoeff();
  cout << "DOFs " << V.num_dofs() << ", A " << A.rows() << " x " << A.cols() << " with " << A.nonZeros()
       << " entries, B " << B.rows() << " x " << B.cols() << ", error " << scientific(error) << "\n";
  check(A.rows() == 169 && B.rows() == 169 && B.cols() == 1, "Poisson sizes");
  check(error < 1e-12, "Poisson error");

  // Two materials: one term per colour of the cells
  fe::Mesh<double, 2> layers = square(4, fe::Shape::triangle);
  for (fe::Index c = 0; c < layers.num_cells(); ++c) {
    double x = 0;  // the largest abscissa of the vertices of the cell
    for (const fe::Index node : layers.cell_nodes(c)) x = std::max(x, layers.nodes()(0, node));
    layers.colors(2)(c) = x <= 0.5 ? 10 : 11;  // the left half has colour 10, the right half 11
  }
  const fe::FunctionSpace<double, 2> W(layers, fe::Family::Lagrange, 1);
  auto layered = fe::bilinear_form<double>(W, W, 2);
  layered.add(fe::Operator::grad, fe::Operator::grad, layers, 1.0, {10})
      .add(fe::Operator::grad, fe::Operator::grad, layers, 50.0, {11});
  fe::Matrix<double> K;
  fe::assemble(layered, K);
  const fe::Vector<double> x = fe::interpolate(W, [](fe::PointsIn<double, 2> p, fe::MatrixOut<double> v) {
    v = p.row(0);
  });
  const double energy = x.dot(K * x);  // the integral of the coefficient times |grad x|^2: 0.5 + 25
  cout << "layered energy " << energy << "\n";
  check(std::abs(energy - 25.5) < 1e-12, "layered energy");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/operators.md: operators on fields
// ---------------------------------------------------------------------------------------------------------------------

void elasticity() {
  cout << "\n--- 37.2 Operators on fields ---\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);
  const fe::ProductSpace<double, 2> product({{&q2, 2}}, fe::Numbering::by_node);  // the displacement
  const double lambda = 2, mu = 1;

  // sigma = C eps in Voigt notation (xx, yy, xy), with the engineering shear strain 2 eps_xy
  fe::Matrix<double> C(3, 3);
  C << lambda + 2 * mu, lambda, 0,  //
      lambda, lambda + 2 * mu, 0,   //
      0, 0, mu;
  auto a = fe::bilinear_form<double>(product, product, 4);
  a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, C);

  // The same with the divergence and the strain, as in docs/space/products/elasticity.md:
  // lambda div(u) div(v) + 2 mu eps(u) : eps(v)
  fe::Matrix<double> D = fe::Matrix<double>::Zero(3, 3);
  D.diagonal() << 2 * mu, 2 * mu, mu;
  auto b = fe::bilinear_form<double>(product, product, 4);
  b.add(0, fe::Operator::div, 0, fe::Operator::div, mesh, lambda)
      .add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, mesh, D);

  // And by hand, as in docs/space/products/elasticity.md
  fe::Matrix<double> hand = fe::Matrix<double>::Zero(product.num_dofs(), product.num_dofs());
  fe::ProductValues<double, 2> values(product);
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 4));
    const fe::CellValues<double, 2>& v = values.field(0);
    const int n = v.size();
    const auto G = v.grad_bf();
    fe::Matrix<double> K = fe::Matrix<double>::Zero(values.size(), values.size());
    for (int q = 0; q < v.num_points(); ++q)
      for (int ca = 0; ca < 2; ++ca)
        for (int cd = 0; cd < 2; ++cd) {
          const int ra = values.row(0, ca), rd = values.row(0, cd);
          const double w = v.weights()(q);
          K.block(ra, rd, n, n) += w * (lambda * G[q].col(ca) * G[q].col(cd).transpose() +
                                        mu * G[q].col(cd) * G[q].col(ca).transpose());
          if (ca == cd) K.block(ra, rd, n, n) += w * mu * G[q] * G[q].transpose();
        }
    for (int i = 0; i < values.size(); ++i)
      for (int j = 0; j < values.size(); ++j) hand(values.dofs()[i], values.dofs()[j]) += K(i, j);
  }
  fe::Matrix<double> A, B;
  fe::assemble(a, A);
  fe::assemble(b, B);
  const double scale = hand.cwiseAbs().maxCoeff();
  cout << "Voigt against hand " << scientific(difference(A, hand) / scale) << ", div and strain against hand "
       << scientific(difference(B, hand) / scale) << "\n";
  check(difference(A, hand) < 1e-13 * scale && difference(B, hand) < 1e-13 * scale, "elasticity");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/materials.md: materials
// ---------------------------------------------------------------------------------------------------------------------

void materials() {
  cout << "\n--- 37.3 Materials ---\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);
  const auto polynomial = [&V](double ax, double ay, double axx, double ayy) {
    return fe::interpolate(V, [=](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
      u.row(0) = ax * x.row(0).array() + ay * x.row(1).array() + axx * x.row(0).array().square() +
                 ayy * x.row(1).array().square();
    });
  };
  const fe::Vector<double> X = polynomial(1, 0, 0, 0), Y = polynomial(0, 1, 0, 0), R2 = polynomial(0, 0, 1, 1);
  const fe::Vector<double> one = fe::Vector<double>::Ones(V.num_dofs());

  // A coefficient: 1 row when both operators have the same components (here 2)
  auto heat = fe::bilinear_form<double>(V, V, 4);
  heat.add(fe::Operator::grad, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> k) {
    k.row(0) = 1 + x.row(0).array();
  });
  // A convection velocity b = (y, -x) between value (1 component) and grad (2): 1 x 2 = 2 rows
  auto convection = fe::bilinear_form<double>(V, V, 4);
  convection.add(fe::Operator::value, fe::Operator::grad, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> b) {
    b.row(0) = x.row(1);
    b.row(1) = -x.row(0);
  });
  // A full tensor: 2 x 2 = 4 rows, column-major, K = [2 0.5; 1 3]
  auto anisotropic = fe::bilinear_form<double>(V, V, 4);
  anisotropic.add(fe::Operator::grad, fe::Operator::grad, mesh,
                  fe::tensor([](fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
                    k.row(0).setConstant(2);    // K_xx
                    k.row(1).setConstant(1);    // K_yx
                    k.row(2).setConstant(0.5);  // K_xy
                    k.row(3).setConstant(3);    // K_yy
                  }));
  // The same tensor as a constant matrix
  fe::Matrix<double> K(2, 2);
  K << 2, 0.5, 1, 3;
  auto constant = fe::bilinear_form<double>(V, V, 4);
  constant.add(fe::Operator::grad, fe::Operator::grad, mesh, K);

  fe::Matrix<double> H, Cv, T, M;
  fe::assemble(heat, H);
  fe::assemble(convection, Cv);
  fe::assemble(anisotropic, T);
  fe::assemble(constant, M);
  const double heat_xx = X.dot(H * X);                 // the integral of 1 + x: 1.5
  const double transport = (Cv * R2).cwiseAbs().maxCoeff();  // b . grad(x^2 + y^2) = 0
  const double yx = Y.dot(T * X), xy = X.dot(T * Y);   // K_yx = 1 and K_xy = 0.5
  cout << "heat " << heat_xx << ", convection of x^2 + y^2 " << scientific(transport) << ", tensor " << yx << " and "
       << xy << ", tensor against matrix " << scientific(difference(T, M)) << "\n";
  check(std::abs(heat_xx - 1.5) < 1e-13, "heat");
  check(transport < 1e-13, "convection");
  check(std::abs(yx - 1) < 1e-13 && std::abs(xy - 0.5) < 1e-13, "tensor");
  check(difference(T, M) < 1e-13, "tensor against matrix");
  check(std::abs(one.dot(Cv * X) - 0.5) < 1e-13, "convection of x");  // the integral of y: 0.5

  // A function of the cell and the points: a coefficient per cell
  const fe::Vector<double> kappa = fe::Vector<double>::LinSpaced(mesh.num_cells(), 1, 16);  // kappa(c) = 1 + c
  auto per_cell = fe::bilinear_form<double>(V, V, 4);
  per_cell.add(fe::Operator::value, fe::Operator::value, mesh,
               [&kappa](fe::Index cell, fe::PointsIn<double, 2>, fe::MatrixOut<double> k) {
                 k.setConstant(kappa(cell));
               });
  fe::Matrix<double> P;
  fe::assemble(per_cell, P);
  const double total = one.dot(P * one);  // the sum of kappa times the area of each cell: (1 + ... + 16) / 16
  cout << "per cell " << total << "\n";
  check(std::abs(total - 8.5) < 1e-13, "per cell");

  // Errors
  try {
    auto wrong = fe::bilinear_form<double>(V, V, 4);
    wrong.add(fe::Operator::div, fe::Operator::div, mesh);
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
  }
  try {
    auto wrong = fe::bilinear_form<double>(V, V, 4);
    wrong.add(fe::Operator::value, fe::Operator::grad, mesh, 2.0);
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/kernels.md: kernels
// ---------------------------------------------------------------------------------------------------------------------

void kernels() {
  cout << "\n--- 37.4 Kernels ---\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
  const fe::FunctionSpace<double, 2> W(mesh, fe::Family::DG, 1);  // 96 DOFs, 3 per triangle
  const double sigma = 10;

  auto dg = fe::bilinear_form<double>(W, W, 2);
  dg.add_cells([](const auto& c, fe::MatrixOut<double> K) {  // the integral of grad u . grad v on the cell
    const auto grad = c.test.grad_bf();
    const auto w = c.test.weights();
    for (int q = 0; q < c.test.num_points(); ++q) K.noalias() += w(q) * grad[q] * grad[q].transpose();
  });
  dg.add_interior([sigma](const auto& c, fe::MatrixOut<double> K) {  // sigma times the integral of [u] [v]
    const auto& v1 = c.test;          // the first cell
    const auto& v2 = *c.test_across;  // the cell across, at the same points
    const auto phi1 = v1.bf();
    const auto phi2 = v2.bf();
    const auto w = v1.weights();
    fe::Vector<double> jump(v1.size() + v2.size());  // rows: the functions of the first cell, then those across
    for (int q = 0; q < v1.num_points(); ++q) {
      jump << phi1[q].col(0), -phi2[q].col(0);
      K.noalias() += sigma * w(q) * jump * jump.transpose();
    }
  });
  Eigen::SparseMatrix<double> K;  // the pattern includes the couplings across the interior facets
  fe::assemble(dg, K);

  // A Neumann datum h = x on the boundary, through a kernel of a linear form
  auto l = fe::linear_form<double>(W, 2);
  l.add_boundary([](const auto& c, fe::MatrixOut<double> b) {
    const auto phi = c.test.bf();
    const auto w = c.test.weights();
    for (int q = 0; q < c.test.num_points(); ++q) b.col(0) += w(q) * c.test.points()(0, q) * phi[q].col(0);
  });
  fe::Matrix<double> b;
  fe::assemble(l, b);

  const fe::Vector<double> u = fe::interpolate(W, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> v) {
    v = x.row(0) + 2 * x.row(1);
  });
  const fe::Vector<double> one = fe::interpolate(W, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> v) {
    v.setOnes();
  });
  const double energy = u.dot(K * u);       // |grad u|^2 = 5 over the square, no jump
  const double flux = one.dot(b.col(0));  // the integral of x over the boundary: 0 + 1 + 0.5 + 0.5
  cout << "nonzeros " << K.nonZeros() << " (" << 32 * 9 << " in the cells), energy " << energy << ", flux " << flux
       << "\n";
  check(K.nonZeros() == 32 * 9 + 2 * 40 * 9, "DG pattern");  // 40 interior edges, each coupling 3 x 3 both ways
  check(std::abs(energy - 5) < 1e-12, "DG energy");
  check(std::abs(flux - 2) < 1e-13, "Neumann flux");
  check(std::abs(one.dot(K * one)) < 1e-12, "DG constants");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/storages.md: storages and blocks
// ---------------------------------------------------------------------------------------------------------------------

void storages() {
  cout << "\n--- 37.5 Storages and blocks ---\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);       // 32 triangles
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 25 DOFs
  const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});      // 187 DOFs: u_x, u_y, p
  const int velocity = 0, pressure = 1;

  // grad(u_a) . grad(v_a) - p div(v) - q div(u) = f . v, with f = (-1, -1)
  auto a = fe::bilinear_form<double>(product, product, 4);
  a.add(velocity, fe::Operator::grad, velocity, fe::Operator::grad, mesh)
      .add(velocity, fe::Operator::div, pressure, fe::Operator::value, mesh, -1.0)
      .add(pressure, fe::Operator::value, velocity, fe::Operator::div, mesh, -1.0);
  auto l = fe::linear_form<double>(product, 4);
  l.add(velocity, fe::Operator::value, mesh, fe::Matrix<double>::Constant(2, 1, -1.0));

  Eigen::SparseMatrix<double> A;
  fe::Matrix<double> B;
  fe::assemble(a, l, A, B);

  // The constraints and the solution of docs/space/products/taylor-hood.md
  fe::AffineConstraints<double> constraints(product.num_dofs());
  fe::constrain_trace(constraints, product, velocity, fe::all_copies,
                      [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
                        g.row(0) = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
                        g.row(1) = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
                      });
  const fe::PointMatrix<double, 2> points = p1.dof_points();
  for (fe::Index j = 0; j < p1.num_dofs(); ++j)
    if (points.col(j).norm() == 0) constraints.constrain(product.dof(pressure, 0, j), 0.0);  // p(0, 0) = 0
  constraints.close();
  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
  const fe::Matrix<double> x = fe::expand(constraints, lu.solve(fe::reduce_rhs(constraints, A, B)));
  fe::Vector<double> exact(product.num_dofs());
  fe::interpolate(product, velocity, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> u) {
    u.row(0) = y.row(1).cwiseProduct(y.row(1));
    u.row(1) = y.row(0).cwiseProduct(y.row(0));
  }, exact);
  fe::interpolate(product, pressure, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> p) {
    p = y.row(0) + y.row(1);
  }, exact);
  const double error = (x.col(0) - exact).cwiseAbs().maxCoeff();
  cout << "Stokes: " << A.rows() << " unknowns, " << A.nonZeros() << " entries, error " << scientific(error) << "\n";
  check(error < 1e-11, "Stokes error");

  // Blocks: (r, s) at r S + s
  std::vector<Eigen::SparseMatrix<double>> blocks;
  fe::assemble(a, blocks);
  for (const auto& block : blocks) cout << block.rows() << " x " << block.cols() << " (" << block.nonZeros() << ") ";
  cout << "\n";
  check(blocks.size() == 4 && blocks[1].rows() == 162 && blocks[1].cols() == 25, "blocks");
  check(difference(blocks[1], fe::Matrix<double>(A).block(0, 162, 162, 25)) < 1e-14, "block (0, 1)");
  check(blocks[3].nonZeros() > 0 && blocks[3].coeffs().cwiseAbs().maxCoeff() == 0, "zero pressure block");

  // Triplets, then CSR arrays of the user that hold the pattern
  std::vector<Eigen::Triplet<double>> triplets;
  fe::assemble(a, triplets);
  Eigen::SparseMatrix<double, Eigen::RowMajor> csr;
  fe::assemble(a, csr);
  std::vector<int> outer(csr.outerIndexPtr(), csr.outerIndexPtr() + csr.rows() + 1);
  std::vector<int> inner(csr.innerIndexPtr(), csr.innerIndexPtr() + csr.nonZeros());
  std::vector<double> values(inner.size(), 0.0);
  fe::assemble(a, Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>>(csr.rows(), csr.cols(), csr.nonZeros(),
                                                                          outer.data(), inner.data(), values.data()));
  Eigen::SparseMatrix<double> from_triplets(A.rows(), A.cols());
  from_triplets.setFromTriplets(triplets.begin(), triplets.end());
  cout << "triplets " << triplets.size() << ", CSR " << csr.nonZeros() << "\n";
  check(difference(from_triplets, A) < 1e-14, "triplets");
  check(std::equal(values.begin(), values.end(), csr.valuePtr()), "Map");

  // A filled storage: added to, then refilled in place
  const double* data = A.valuePtr();
  fe::assemble(a, A);  // A now holds 2 a
  A.coeffs().setZero();
  fe::assemble(a, A);  // A holds a again, in the same arrays
  check(A.valuePtr() == data && difference(A, from_triplets) < 1e-14, "refill");

  // Errors
  Eigen::SparseMatrix<double> diagonal(187, 187);
  diagonal.setIdentity();
  try {
    fe::assemble(a, diagonal);
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/threads.md: threads
// ---------------------------------------------------------------------------------------------------------------------

void threads() {
  cout << "\n--- 37.6 Threads ---\n";
  const fe::Mesh<double, 2> mesh = square(64, fe::Shape::triangle);     // 8192 triangles
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 16641 DOFs
  auto a = fe::bilinear_form<double>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, mesh);

  Eigen::SparseMatrix<double> one, many;
  fe::assemble(a, one);
  fe::AssemblyOptions options;
  options.threads = 0;  // one per hardware thread
  fe::assemble(a, many, options);
  const bool same = one.nonZeros() == many.nonZeros() &&
                    std::equal(one.valuePtr(), one.valuePtr() + one.nonZeros(), many.valuePtr());
  cout << "identical " << same << "\n";
  check(same, "threads");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/complex.md: complex scalars
// ---------------------------------------------------------------------------------------------------------------------

void complex_forms() {
  cout << "\n--- 37.7 Complex scalars ---\n";
  using C = std::complex<double>;
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);
  const double k = 3;

  // -laplacian(u) - k^2 u with an absorbing layer: k^2 (1 + i x) in the cells of the right half
  auto a = fe::bilinear_form<C>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh)
      .add(fe::Operator::value, fe::Operator::value, mesh, [k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
        for (fe::Index q = 0; q < x.cols(); ++q) m(0, q) = -k * k * C(1, x(0, q) > 0.5 ? x(0, q) : 0.0);
      });
  Eigen::SparseMatrix<C> A;
  fe::assemble(a, A);

  // The same from real forms
  auto stiffness = fe::bilinear_form<double>(V, V, 4);
  stiffness.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto mass = fe::bilinear_form<double>(V, V, 4);
  mass.add(fe::Operator::value, fe::Operator::value, mesh);
  auto absorption = fe::bilinear_form<double>(V, V, 4);
  absorption.add(fe::Operator::value, fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> m) {
    m.row(0) = (x.row(0).array() > 0.5).select(x.row(0).array(), 0.0);
  });
  fe::Matrix<double> S, M, D;
  fe::assemble(stiffness, S);
  fe::assemble(mass, M);
  fe::assemble(absorption, D);
  const fe::Matrix<C> expected = (S - k * k * M).cast<C>() - C(0, k * k) * D.cast<C>();
  const double gap = difference(A, expected);
  cout << "complex against real " << scientific(gap) << "\n";
  check(gap < 1e-12, "complex");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/constraints.md: constraints during assembly
// ---------------------------------------------------------------------------------------------------------------------

/// Colours the sides of the unit square as docs/constraints/function-space.md does: 1 on y = 0, 2 on x = 1, 3 on y = 1
/// and 4 on x = 0.
void colour_sides(fe::Mesh<double, 2>& mesh) {
  for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
    const fe::Span<fe::Index> v = mesh.entity_vertices(1, e);
    const Eigen::Vector2d c = (mesh.nodes().col(v[0]) + mesh.nodes().col(v[1])) / 2;
    int color = fe::no_color;
    if (c.y() < 1e-12) color = 1;
    if (c.x() > 1 - 1e-12) color = 2;
    if (c.y() > 1 - 1e-12) color = 3;
    if (c.x() < 1e-12) color = 4;
    mesh.colors(1)(e) = color;
  }
}

void constrained() {
  cout << "\n--- 37.8 Constraints during assembly ---\n";
  // The Poisson problem of docs/assembly/poisson.md
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);
  auto a = fe::bilinear_form<double>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto l = fe::linear_form<double>(V, 4);
  l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = -6 * x.row(0).array() - 2;
  });
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
  };
  fe::AffineConstraints<double> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V, exact);
  constraints.close();

  // Reduction: the system of the free unknowns
  Eigen::SparseMatrix<double> Ar;
  fe::Matrix<double> Br;
  fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> reduced(Ar);
  const fe::Matrix<double> u = fe::expand(constraints, reduced.solve(Br));

  // Elimination: the size and the numbering of the space
  Eigen::SparseMatrix<double> Ae;
  fe::Matrix<double> Be;
  fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, Ae, Be);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> eliminated(Ae);
  fe::Matrix<double> v = eliminated.solve(Be);
  fe::distribute(constraints, v);  // the share of the masters: nothing here, since no constraint has one

  const fe::Vector<double> interpolated = fe::interpolate(V, exact);
  const double error_r = (u.col(0) - interpolated).cwiseAbs().maxCoeff();
  const double error_e = (v.col(0) - interpolated).cwiseAbs().maxCoeff();
  // Against module 4 applied after assembly
  Eigen::SparseMatrix<double> A;
  fe::Matrix<double> B;
  fe::assemble(a, l, A, B);
  const Eigen::SparseMatrix<double> after = fe::reduce(constraints, A);
  const double gap = std::max(difference(Ar, after), difference(Br, fe::reduce_rhs(constraints, A, B)));
  Eigen::SparseMatrix<double> Am = A;
  fe::Matrix<double> Bm = B;
  fe::eliminate(constraints, Am, Bm);
  const double gap_e = std::max(difference(Ae, Am), difference(Be, Bm));
  cout << "reduction " << Ar.rows() << " x " << Ar.cols() << " (" << Ar.nonZeros() << " entries), error "
       << scientific(error_r) << "; elimination " << Ae.rows() << " x " << Ae.cols() << " (" << Ae.nonZeros()
       << " entries, " << Am.nonZeros() << " from module 4), error " << scientific(error_e) << "; against module 4 "
       << scientific(gap) << " and " << scientific(gap_e) << "\n";
  check(Ar.rows() == 121 && Ae.rows() == 169, "constrained sizes");
  check(error_r < 1e-12 && error_e < 1e-12, "constrained errors");
  check(gap < 1e-13 && gap_e < 1e-13, "against module 4");
  check(Ar.nonZeros() == 1573 && Ae.nonZeros() == 1573 + 48 && Am.nonZeros() == A.nonZeros(), "constrained patterns");

  // Stokes (docs/assembly/storages.md): blocks of the free unknowns, and the elimination with a zero diagonal
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);
  const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});  // 187 DOFs: u_x, u_y, p
  const int velocity = 0, pressure = 1;
  auto stokes = fe::bilinear_form<double>(product, product, 4);
  stokes.add(velocity, fe::Operator::grad, velocity, fe::Operator::grad, mesh)
      .add(velocity, fe::Operator::div, pressure, fe::Operator::value, mesh, -1.0)
      .add(pressure, fe::Operator::value, velocity, fe::Operator::div, mesh, -1.0);
  auto load = fe::linear_form<double>(product, 4);
  load.add(velocity, fe::Operator::value, mesh, fe::Matrix<double>::Constant(2, 1, -1.0));
  fe::AffineConstraints<double> walls(product.num_dofs());
  fe::constrain_trace(walls, product, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    g.row(0) = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
    g.row(1) = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
  });
  const fe::PointMatrix<double, 2> points = p1.dof_points();
  fe::Index corner = -1;
  for (fe::Index j = 0; j < p1.num_dofs(); ++j)
    if (points.col(j).norm() == 0) corner = product.dof(pressure, 0, j);
  walls.constrain(corner, 0.0);  // p(0, 0) = 0
  walls.close();

  std::vector<Eigen::SparseMatrix<double>> blocks;  // (velocity, velocity), (velocity, pressure), ...
  fe::Matrix<double> F;
  fe::assemble(stokes, load, walls, fe::ConstraintMethod::reduction, blocks, F);
  for (const auto& block : blocks) cout << block.rows() << " x " << block.cols() << " (" << block.nonZeros() << ") ";
  cout << "\n";
  Eigen::SparseMatrix<double> S;
  fe::Matrix<double> G;
  fe::assemble(stokes, load, walls, fe::ConstraintMethod::reduction, S, G);
  const fe::Matrix<double> dense(S);
  const double block_gap = std::max({difference(blocks[0], dense.topLeftCorner(98, 98)),
                                     difference(blocks[1], dense.topRightCorner(98, 24)),
                                     difference(blocks[2], dense.bottomLeftCorner(24, 98)),
                                     difference(blocks[3], dense.bottomRightCorner(24, 24))});
  check(blocks.size() == 4 && blocks[1].rows() == 98 && blocks[1].cols() == 24 && F.rows() == 122, "Stokes blocks");
  check(block_gap == 0, "Stokes blocks against the matrix");

  Eigen::SparseMatrix<double> E;
  fe::Matrix<double> H;
  fe::assemble(stokes, load, walls, fe::ConstraintMethod::elimination, E, H);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(E);
  fe::Matrix<double> x = lu.solve(H);
  fe::distribute(walls, x);
  fe::Vector<double> stokes_exact(product.num_dofs());
  fe::interpolate(product, velocity, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> w) {
    w.row(0) = y.row(1).cwiseProduct(y.row(1));
    w.row(1) = y.row(0).cwiseProduct(y.row(0));
  }, stokes_exact);
  fe::interpolate(product, pressure, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> p) {
    p = y.row(0) + y.row(1);
  }, stokes_exact);
  const double stokes_error = (x.col(0) - stokes_exact).cwiseAbs().maxCoeff();
  cout << "Stokes by blocks: " << F.rows() << " free unknowns, blocks equal to the matrix: " << (block_gap == 0 ? "yes" : "no")
       << "; by elimination: diagonal of the pressure at the corner " << E.coeff(corner, corner) << ", error "
       << scientific(stokes_error) << "\n";
  check(E.coeff(corner, corner) > 0 && stokes_error < 1e-11, "Stokes by elimination");

  // Errors: the constraints of the product with the forms of V
  Eigen::SparseMatrix<double> wrong;
  fe::Matrix<double> none;
  try {
    fe::assemble(a, l, walls, fe::ConstraintMethod::reduction, wrong, none);
  } catch (const std::invalid_argument& e) {
    cout << e.what() << "\n";
  }
  check(wrong.size() == 0 && none.size() == 0, "nothing written");
}

void constrained_eigen() {
  cout << "\n--- 37.8 Constraints during assembly: eigenvalues ---\n";
  // The matrices alone, with homogeneous constraints
  fe::Mesh<double, 2> mesh = square(8, fe::Shape::triangle);
  colour_sides(mesh);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 289 DOFs
  auto stiffness = fe::bilinear_form<double>(V, V, 2);
  stiffness.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto mass = fe::bilinear_form<double>(V, V, 4);
  mass.add(fe::Operator::value, fe::Operator::value, mesh);
  fe::AffineConstraints<double> zero(V.num_dofs());
  fe::constrain_trace(zero, V, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) { g.setZero(); });
  zero.close();
  fe::Matrix<double> K, M;
  fe::assemble(stiffness, zero, fe::ConstraintMethod::reduction, K);  // 225 x 225
  fe::assemble(mass, zero, fe::ConstraintMethod::reduction, M);
  const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<double>> dirichlet(K, M);
  const double pi = 3.141592653589793;
  const double first = dirichlet.eigenvalues()(0), second = dirichlet.eigenvalues()(1);
  cout << "Dirichlet: " << K.rows() << " x " << K.cols() << ", eigenvalues " << first << " and " << second
       << ", relative errors " << scientific(first / (2 * pi * pi) - 1) << " and "
       << scientific(second / (5 * pi * pi) - 1) << "\n";
  check(K.rows() == 225, "Dirichlet size");
  check(std::abs(first / (2 * pi * pi) - 1) < 3e-4 && std::abs(second / (5 * pi * pi) - 1) < 1e-3, "Dirichlet");

  // Floquet-Bloch: u(x + 1, y) = exp(i theta_x) u(x, y) and u(x, y + 1) = exp(i theta_y) u(x, y)
  using Complex = std::complex<double>;
  const double theta_x = 0.7, theta_y = 0.4;
  fe::AffineConstraints<Complex> bloch(V.num_dofs());
  fe::constrain_periodic(bloch, V, {2}, {4}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
    y = x;
    y.row(0).array() -= 1;  // x = 1 onto x = 0
  }, std::polar(1.0, theta_x));
  fe::constrain_periodic(bloch, V, {3}, {1}, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
    y = x;
    y.row(1).array() -= 1;  // y = 1 onto y = 0
  }, std::polar(1.0, theta_y));
  bloch.close();
  auto complex_stiffness = fe::bilinear_form<Complex>(V, V, 2);
  complex_stiffness.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto complex_mass = fe::bilinear_form<Complex>(V, V, 4);
  complex_mass.add(fe::Operator::value, fe::Operator::value, mesh);
  fe::Matrix<Complex> Kb, Mb;
  fe::assemble(complex_stiffness, bloch, fe::ConstraintMethod::reduction, Kb);  // 256 x 256, Hermitian
  fe::assemble(complex_mass, bloch, fe::ConstraintMethod::reduction, Mb);
  const Eigen::GeneralizedSelfAdjointEigenSolver<fe::Matrix<Complex>> waves(Kb, Mb);
  const double lowest = waves.eigenvalues()(0), next = waves.eigenvalues()(1);
  const double exact_lowest = theta_x * theta_x + theta_y * theta_y;
  const double exact_next = (theta_x - 2 * pi) * (theta_x - 2 * pi) + theta_y * theta_y;
  const double hermitian = (Kb - Kb.adjoint()).cwiseAbs().maxCoeff();
  cout << "Bloch: " << Kb.rows() << " x " << Kb.cols() << ", K - K^H " << scientific(hermitian) << ", eigenvalues "
       << lowest << " and " << next << ", relative errors " << scientific(lowest / exact_lowest - 1) << " and "
       << scientific(next / exact_next - 1) << "\n";
  check(Kb.rows() == 256 && hermitian < 1e-13, "Bloch matrices");
  check(std::abs(lowest / exact_lowest - 1) < 1e-6 && std::abs(next / exact_next - 1) < 1e-3, "Bloch eigenvalues");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/integration-meshes.md: integration meshes
// ---------------------------------------------------------------------------------------------------------------------

void integration_meshes() {
  cout << "\n--- 37.9 Integration meshes ---\n";
  // The Poisson problem of docs/assembly/poisson.md with du/dn + u = g on the boundary
  fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
  colour_sides(mesh);                                              // 1 on y = 0, 2 on x = 1, 3 on y = 1, 4 on x = 0
  const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 16 segments, with the colours of the sides
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
  };
  auto a = fe::bilinear_form<double>(V, V, 6);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, gamma);
  auto l = fe::linear_form<double>(V, 6);
  l.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = -6 * x.row(0).array() - 2;
  });
  // g = du/dn + u, du/dn being 0 on y = 0 and x = 0, 3 x^2 = 3 on x = 1, and 2 y = 2 on y = 1
  const double flux[] = {0, 0, 3, 2, 0};  // by colour
  for (int side = 1; side <= 4; ++side)
    l.add(fe::Operator::value, gamma, [exact, dn = flux[side]](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
      exact(x, g);
      g.array() += dn;
    }, {side});
  Eigen::SparseMatrix<double> A;
  fe::Matrix<double> B;
  fe::assemble(a, l, A, B);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
  const fe::Vector<double> u = ldlt.solve(B).col(0);
  const double robin_error = (u - fe::interpolate(V, exact)).cwiseAbs().maxCoeff();
  cout << "Robin: boundary of " << gamma.mesh.num_cells() << " segments, A with " << A.nonZeros()
       << " entries, error " << scientific(robin_error) << "\n";
  check(gamma.mesh.num_cells() == 16 && robin_error < 1e-12, "Robin problem");

  // The flux of u through the boundary, and through each side: the integral of du/dn
  auto outflow = fe::linear_form<double>(V, 2, 5);
  outflow.add(fe::Operator::normal_derivative, gamma, 1.0);  // column 0: the whole boundary
  for (int side = 1; side <= 4; ++side) outflow.add(fe::Operator::normal_derivative, gamma, 1.0, {side}, side);
  fe::Matrix<double> F;
  fe::assemble(outflow, F);
  const fe::Vector<double> fluxes = F.transpose() * u;  // 5, then 0, 3, 2 and 0
  cout << "fluxes " << fluxes.transpose() << "\n";
  check(std::abs(fluxes(0) - 5) < 1e-12 && std::abs(fluxes(1)) < 1e-12 && std::abs(fluxes(2) - 3) < 1e-12 &&
            std::abs(fluxes(3) - 2) < 1e-12 && std::abs(fluxes(4)) < 1e-12,
        "fluxes");

  // Point values: the cells of entities<0>(mesh) are the vertices
  const fe::DerivedMesh<double, 0, 2> vertices = fe::entities<0>(mesh);
  auto at_vertices = fe::linear_form<double>(V, 0);
  at_vertices.add(fe::Operator::value, vertices, 1.0);
  fe::Matrix<double> P;
  fe::assemble(at_vertices, P);
  const double sum = P.col(0).dot(u);  // the sum of u over the 25 vertices: 17.1875
  cout << "points " << vertices.mesh.num_cells() << ", sum of u " << sum << "\n";
  check(vertices.mesh.num_cells() == 25 && std::abs(sum - 17.1875) < 1e-12, "point values");

  // The mixed Poisson problem: sigma = -grad u, div sigma = f, and u = u_D on the boundary, with u = x^2 + y^2
  fe::SpaceOptions piola;
  piola.l2_piola = true;
  const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
  const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u
  // (sigma, tau) - (u, div tau) = -<u_D, tau . n> and (div sigma, v) = (f, v)
  auto m = fe::bilinear_form<double>(mixed, mixed, 4);
  m.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
      .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
      .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
  auto r = fe::linear_form<double>(mixed, 4);
  r.add(1, fe::Operator::value, mesh, -4.0)
      .add(0, fe::Operator::normal_component, gamma, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
        g.row(0) = -x.colwise().squaredNorm();  // -u_D
      });
  Eigen::SparseMatrix<double> M;
  fe::Matrix<double> R;
  fe::assemble(m, r, M, R);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(M);
  const fe::Vector<double> x = lu.solve(R).col(0);
  const fe::Vector<double> sigma = fe::interpolate(rt, [](fe::PointsIn<double, 2> p, fe::MatrixOut<double> s) {
    s = -2 * p;
  });
  // u is not in DG1: the discrete u is its L2 projection, here computed apart
  auto mass = fe::bilinear_form<double>(dg, dg, 4);
  mass.add(fe::Operator::value, fe::Operator::value, mesh);
  auto moments = fe::linear_form<double>(dg, 4);
  moments.add(fe::Operator::value, mesh, [](fe::PointsIn<double, 2> p, fe::MatrixOut<double> v) {
    v.row(0) = p.colwise().squaredNorm();
  });
  fe::Matrix<double> D, U;
  fe::assemble(mass, moments, D, U);
  const fe::Vector<double> projection = D.ldlt().solve(U).col(0);
  const double sigma_error = (x.head(rt.num_dofs()) - sigma).cwiseAbs().maxCoeff();
  const double u_error = (x.tail(dg.num_dofs()) - projection).cwiseAbs().maxCoeff();
  cout << "mixed: " << mixed.num_dofs() << " unknowns, sigma error " << scientific(sigma_error)
       << ", u - projection " << scientific(u_error) << "\n";
  check(sigma_error < 1e-12 && u_error < 1e-12, "mixed Poisson");

  // A normal operator on points
  try {
    a.add(fe::Operator::normal_derivative, fe::Operator::value, vertices);
    check(false, "normal operator on points");
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/systems.md: systems
// ---------------------------------------------------------------------------------------------------------------------

void systems() {
  cout << "\n--- 37.10 Systems ---\n";
  // The Poisson problem of docs/assembly/poisson.md, with u = u_D on the boundary imposed by a multiplier
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
  const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);          // 169 DOFs
  const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 3);  // the multiplier: 48 DOFs
  fe::System<double, 2> system;
  system.add(V);  // member 0: unknowns 0 to 168
  system.add(M);  // member 1: unknowns 169 to 216

  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
  };
  auto a = fe::bilinear_form<double>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto b = fe::bilinear_form<double>(M, V, 6);  // rows in M, columns in V: the integral of mu u on the boundary
  b.add(fe::Operator::value, fe::Operator::value, gamma);
  auto bt = fe::bilinear_form<double>(V, M, 6);
  bt.add(fe::Operator::value, fe::Operator::value, gamma);
  const auto source = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> s) { s.row(0) = -6 * x.row(0).array() - 2; };
  auto f = fe::linear_form<double>(V, 4);
  f.add(fe::Operator::value, mesh, source);  // f = -6 x - 2
  auto g = fe::linear_form<double>(M, 6);
  g.add(fe::Operator::value, gamma, exact);  // u_D

  Eigen::SparseMatrix<double> A;  // [A B^T; B 0], with the pattern of the three forms
  fe::Matrix<double> B;
  fe::assemble(system, {a, b, bt}, {f, g}, A, B);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
  const fe::Matrix<double> x = lu.solve(B);
  const fe::Vector<double> u = x.col(0).head(V.num_dofs());  // the multiplier is x.col(0).tail(M.num_dofs())

  // The same problem with the constraints of module 4
  fe::AffineConstraints<double> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V, exact);
  constraints.close();
  Eigen::SparseMatrix<double> Ar;
  fe::Matrix<double> Br;
  fe::assemble(a, f, constraints, fe::ConstraintMethod::reduction, Ar, Br);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
  const fe::Matrix<double> ud = fe::expand(constraints, ldlt.solve(Br));
  const double to_dirichlet = (u - ud.col(0)).cwiseAbs().maxCoeff();
  const double error = (u - fe::interpolate(V, exact)).cwiseAbs().maxCoeff();
  cout << "system: " << system.num_members() << " members, " << system.num_dofs() << " unknowns, A with "
       << A.nonZeros() << " entries; u - Dirichlet " << scientific(to_dirichlet) << ", error " << scientific(error)
       << "\n";
  check(system.num_dofs() == 217 && system.offset(1) == 169 && to_dirichlet < 1e-12 && error < 1e-12,
        "multiplier");

  // Blocks: one per field of every member
  std::vector<Eigen::SparseMatrix<double>> blocks;
  fe::Matrix<double> B2;
  fe::assemble(system, {a, b, bt}, {f, g}, blocks, B2);
  cout << "blocks:";
  for (const auto& block : blocks) cout << " " << block.rows() << " x " << block.cols() << " (" << block.nonZeros()
                                        << ")";
  cout << "\n";
  check(blocks.size() == 4 && blocks[3].rows() == 48 && blocks[3].nonZeros() == 0 &&
            blocks[0].nonZeros() + blocks[1].nonZeros() + blocks[2].nonZeros() == A.nonZeros(),
        "system blocks");

  // A form on a space that is not a member
  const fe::FunctionSpace<double, 2> W(mesh, fe::Family::Lagrange, 1);
  auto w = fe::bilinear_form<double>(W, W, 2);
  w.add(fe::Operator::grad, fe::Operator::grad, mesh);
  Eigen::SparseMatrix<double> wrong;
  fe::Matrix<double> none;
  try {
    fe::assemble(system, {a, w}, {f}, wrong, none);
    check(false, "not a member");
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "; A has " << wrong.rows() << " rows\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/error-norms.md: errors
// ---------------------------------------------------------------------------------------------------------------------

void errors() {
  cout << "\n--- 37.11 Errors ---\n";
  static constexpr double pi = 3.141592653589793;
  using Row = Eigen::Array<double, 1, Eigen::Dynamic>;
  // u = cos(pi x) cos(pi y), whose normal derivative vanishes on the boundary, and its interpolant in P2
  fe::Mesh<double, 2> mesh = square(8, fe::Shape::triangle);
  colour_sides(mesh);
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 289 DOFs
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = (pi * x.row(0).array()).cos() * (pi * x.row(1).array()).cos();
  };
  const auto gradient = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {  // grad u: 2 rows
    const Row cx = (pi * x.row(0).array()).cos(), cy = (pi * x.row(1).array()).cos();
    const Row sx = (pi * x.row(0).array()).sin(), sy = (pi * x.row(1).array()).sin();
    g.row(0) = -pi * sx * cy;
    g.row(1) = -pi * cx * sy;
  };
  const fe::Vector<double> u = fe::interpolate(V, exact);

  // The L2 error, the H1 seminorm and the H1 norm
  const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 8);
  const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8);
  const double full = std::hypot(l2, h1);
  // A relative error: the norm of u is the error of the zero function
  const double norm = fe::error_norm(V, fe::Vector<double>::Zero(V.num_dofs()), fe::Operator::value, mesh, exact, 8);
  const double relative = l2 / norm;
  // The norms of u_h and of its gradient: the datum 0, or a zero matrix for an operator of 2 components
  const double size = fe::error_norm(V, u, fe::Operator::value, mesh, 0.0, 8);
  const double energy = fe::error_norm(V, u, fe::Operator::grad, mesh, fe::Matrix<double>::Zero(2, 1), 8);
  cout << "L2 " << scientific(l2) << ", H1 seminorm " << scientific(h1) << ", H1 norm " << scientific(full)
       << ", relative L2 " << scientific(relative) << "; norm of u " << norm << ", of u_h " << size
       << ", of grad u_h " << energy << "\n";
  check(std::abs(norm - 0.5) < 1e-14, "norm of u");
  check(std::abs(l2 / 5.47e-4 - 1) < 1e-2 && std::abs(h1 / 3.36e-2 - 1) < 1e-2, "interpolation errors");
  check(std::abs(size - 0.5) < 1e-4 && std::abs(energy - pi / std::sqrt(2.0)) < 1e-2, "norms of u_h");

  // Complex coefficients: w = exp(i pi x) cos(pi y), whose real part is u, from the interpolants of its two parts
  using Complex = std::complex<double>;
  const auto wave = [](fe::PointsIn<double, 2> x, fe::MatrixOut<Complex> w) {
    for (fe::Index q = 0; q < x.cols(); ++q) w(0, q) = std::exp(Complex(0, pi * x(0, q))) * std::cos(pi * x(1, q));
  };
  const auto imaginary = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> s) {
    s.row(0) = (pi * x.row(0).array()).sin() * (pi * x.row(1).array()).cos();
  };
  const fe::Vector<double> s = fe::interpolate(V, imaginary);
  fe::Vector<Complex> w(V.num_dofs());
  w.real() = u;
  w.imag() = s;
  const double complex_l2 = fe::error_norm(V, w, fe::Operator::value, mesh, wave, 8);
  const double imaginary_l2 = fe::error_norm(V, s, fe::Operator::value, mesh, imaginary, 8);
  cout << "complex: L2 " << scientific(complex_l2) << ", against the hypot of the errors of the two parts "
       << scientific(complex_l2 / std::hypot(l2, imaginary_l2) - 1) << "\n";
  check(std::abs(complex_l2 / std::hypot(l2, imaginary_l2) - 1) < 1e-12, "complex error");

  // The fields of a product: the velocity (du/dy, -du/dx), with no divergence, in P2 x P2, and the pressure u in P1
  const auto velocity = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> v) {
    v.row(0) = -pi * (pi * x.row(0).array()).cos() * (pi * x.row(1).array()).sin();
    v.row(1) = pi * (pi * x.row(0).array()).sin() * (pi * x.row(1).array()).cos();
  };
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);
  const fe::ProductSpace<double, 2> th({{&V, 2}, {&p1, 1}});  // 659 DOFs
  fe::Vector<double> x(th.num_dofs());
  fe::interpolate(th, 0, velocity, x);
  fe::interpolate(th, 1, exact, x);
  const double velocity_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);  // 2 rows
  const double pressure_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, exact, 8);
  const double divergence = fe::error_norm(th, x, 0, fe::Operator::div, mesh, 0.0, 8);  // the norm of div v_h
  cout << "product: velocity " << scientific(velocity_l2) << ", pressure " << scientific(pressure_l2)
       << ", divergence " << scientific(divergence) << "\n";
  check(std::abs(velocity_l2 / 2.43e-3 - 1) < 1e-2 && std::abs(pressure_l2 / 1.56e-2 - 1) < 1e-2 &&
            std::abs(divergence / 1.09e-1 - 1) < 1e-2,
        "product errors");

  // The H(div) norm of the interpolation error of grad u in RT1, from its two parts, with div grad u = -2 pi^2 u
  const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
  const fe::Vector<double> sigma = fe::interpolate(rt, gradient);
  const auto laplacian = [exact](fe::PointsIn<double, 2> y, fe::MatrixOut<double> d) {
    exact(y, d);
    d *= -2 * pi * pi;
  };
  const double sigma_l2 = fe::error_norm(rt, sigma, fe::Operator::value, mesh, gradient, 8);
  const double sigma_div = fe::error_norm(rt, sigma, fe::Operator::div, mesh, laplacian, 8);
  const double hdiv = std::hypot(sigma_l2, sigma_div);
  cout << "RT1: L2 " << scientific(sigma_l2) << ", divergence " << scientific(sigma_div) << ", H(div) "
       << scientific(hdiv) << "\n";
  check(std::abs(sigma_l2 / 1.41e-2 - 1) < 1e-2 && std::abs(sigma_div / 9.84e-2 - 1) < 1e-2, "RT errors");

  // The trace of u_h on the boundary and on the side x = 1 (colour 2), and its normal derivative, 0 as that of u
  const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);  // 32 segments, with the colours of the sides
  const double trace = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8);
  const double side = fe::error_norm(V, u, fe::Operator::value, gamma, exact, 8, {2});
  const double flux = fe::error_norm(V, u, fe::Operator::normal_derivative, gamma, 0.0, 8);
  // The same trace as a function of P2 on the boundary mesh
  const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // 64 DOFs
  const double on_gamma = fe::error_norm(M, fe::interpolate(M, exact), fe::Operator::value, gamma.mesh, exact, 8);
  cout << "boundary: trace " << scientific(trace) << ", side x = 1 " << scientific(side) << ", normal derivative "
       << scientific(flux) << ", P2 on the boundary mesh " << scientific(on_gamma) << "\n";
  check(side < trace && std::abs(on_gamma / trace - 1) < 1e-12, "trace errors");
  check(std::abs(trace / 4.91e-4 - 1) < 1e-2 && std::abs(flux / 9.81e-2 - 1) < 1e-2, "boundary errors");

  // Adaptive refinement (docs/mesh/refinement.md): refine the cells whose squares exceed a tenth of the largest one
  fe::Vector<double> squares(mesh.num_cells());
  fe::cell_errors(V, u, fe::Operator::grad, mesh, gradient, 8, squares);
  std::vector<fe::Index> marked;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c)
    if (squares(c) > 0.1 * squares.maxCoeff()) marked.push_back(c);
  const fe::Refinement<double, 2, 2> finer = fe::refine(mesh, marked, fe::Conformity::conforming);
  cout << "cells: sum of the squares against h1^2 " << scientific(squares.sum() / (h1 * h1) - 1) << ", "
       << marked.size() << " of " << mesh.num_cells() << " marked, " << finer.mesh.num_cells() << " cells after\n";
  check(std::abs(squares.sum() / (h1 * h1) - 1) < 1e-13, "sum of the squares");
  check(marked.size() == 112 && finer.mesh.num_cells() == 492, "refinement");

  // Threads: the same bits for any number
  fe::AssemblyOptions parallel;
  parallel.threads = 0;  // every hardware thread
  const double h1_parallel = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 8, {}, parallel);
  cout << "every thread: the same H1 seminorm " << (h1_parallel == h1 ? "to the bit" : "with other bits") << "\n";
  check(h1_parallel == h1, "threads");

  // Errors: the coefficients of the product with the space V
  try {
    fe::error_norm(V, x, fe::Operator::value, mesh, exact, 8);
    check(false, "size of x");
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/assembly/matrix-free.md: products without a matrix
// ---------------------------------------------------------------------------------------------------------------------

void matrix_free() {
  cout << "\n--- 37.12 Products without a matrix ---\n";
  // The Poisson problem of docs/assembly/poisson.md, on the square cut into 16 x 16 pairs of triangles
  const fe::Mesh<double, 2> mesh = square(16, fe::Shape::triangle);       // 512 triangles
  const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 3);  // 2401 DOFs
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().cube() + x.row(1).array().square();
  };
  const auto source = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> s) { s.row(0) = -6 * x.row(0).array() - 2; };
  auto a = fe::bilinear_form<double>(V, V, 4);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh);
  auto l = fe::linear_form<double>(V, 4);
  l.add(fe::Operator::value, mesh, source);
  fe::AffineConstraints<double> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V, exact);
  constraints.close();
  const fe::Index n = static_cast<fe::Index>(constraints.free_dofs().size());  // 2209 free unknowns

  // The conjugate gradient with a Jacobi preconditioner, without the matrix
  fe::Matrix<double> rhs;  // C^T (L - A g), n x 1: the right side of the free unknowns
  fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, rhs);
  fe::Vector<double> d = fe::Vector<double>::Zero(n);
  fe::diagonal(a, constraints, d);  // the diagonal of C^T A C
  fe::Vector<double> x = fe::Vector<double>::Zero(n), r = rhs.col(0), z = r.cwiseQuotient(d), p = z, q(n);
  double rz = r.dot(z);
  int steps = 0;
  while (r.norm() > 1e-12 * rhs.norm()) {
    q.setZero();
    fe::apply(a, constraints, p, q);  // q = C^T A C p
    const double alpha = rz / p.dot(q);
    x += alpha * p;
    r -= alpha * q;
    z = r.cwiseQuotient(d);
    const double next = r.dot(z);
    p = z + (next / rz) * p;
    rz = next;
    ++steps;
  }
  const fe::Vector<double> u = fe::expand(constraints, x);  // every unknown, the values g included
  const double error = (u - fe::interpolate(V, exact)).cwiseAbs().maxCoeff();

  // The same with the matrix, as in docs/assembly/constraints.md: the right side and the diagonal have the same bits
  Eigen::SparseMatrix<double> Ar;
  fe::Matrix<double> Br;
  fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, Ar, Br);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
  const fe::Vector<double> direct = ldlt.solve(Br.col(0));
  const bool same_rhs = rhs == Br;
  const bool same_diagonal = d == fe::Vector<double>(Ar.diagonal());
  cout << "conjugate gradient: " << n << " free unknowns, " << steps << " iterations, error "
       << scientific(error) << ", against the direct solve " << scientific((x - direct).cwiseAbs().maxCoeff())
       << "; right side and diagonal of the assembly " << (same_rhs && same_diagonal ? "to the bit" : "with other bits")
       << "\n";
  check(n == 2209 && error < 1e-10 && (x - direct).cwiseAbs().maxCoeff() < 1e-10, "conjugate gradient");
  check(same_rhs && same_diagonal, "right side and diagonal");

  // A product needed once: the energy of u, and the residual of x
  fe::Vector<double> Au = fe::Vector<double>::Zero(V.num_dofs());
  fe::apply(a, u, Au);
  const double energy = u.dot(Au);  // the integral of |grad u|^2: 9 / 5 + 4 / 3 = 47 / 15
  fe::Vector<double> Ax = fe::Vector<double>::Zero(n);
  fe::apply(a, constraints, x, Ax);
  const double residual = (rhs.col(0) - Ax).norm() / rhs.norm();
  cout << "energy " << energy << ", against 47 / 15 " << scientific(energy - 47.0 / 15) << "; residual "
       << scientific(residual) << "\n";
  check(std::abs(energy - 47.0 / 15) < 1e-10 && residual < 1e-11, "energy and residual");

  // Several columns at once: the values of the cells are computed once for all of them
  fe::Matrix<double> X(V.num_dofs(), 3);
  X.col(0).setOnes();  // the constant 1, whose gradient is 0
  X.col(1) = fe::interpolate(V, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> v) { v = y.row(0); });  // x
  X.col(2) = u;
  fe::Matrix<double> Y = fe::Matrix<double>::Zero(V.num_dofs(), 3);
  fe::apply(a, X, Y);
  Eigen::SparseMatrix<double> A;
  fe::assemble(a, A);
  const fe::Matrix<double> AX = A * X;
  const double columns_gap = difference(Y, AX) / fe::Matrix<double>(A.cwiseAbs() * X.cwiseAbs()).maxCoeff();
  cout << "three columns: against the sparse product " << scientific(columns_gap) << ", A 1 "
       << scientific(Y.col(0).cwiseAbs().maxCoeff()) << "\n";
  check(columns_gap < 1e-14 && Y.col(0).cwiseAbs().maxCoeff() < 1e-12, "several columns");

  // The system of docs/assembly/systems.md by blocks: [A B^T; B 0] times its solution, form by form
  const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
  const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 3);  // the multiplier: 192 DOFs
  fe::System<double, 2> system;
  system.add(V);
  system.add(M);
  auto b = fe::bilinear_form<double>(M, V, 6);
  b.add(fe::Operator::value, fe::Operator::value, gamma);
  auto bt = fe::bilinear_form<double>(V, M, 6);
  bt.add(fe::Operator::value, fe::Operator::value, gamma);
  auto g = fe::linear_form<double>(M, 6);
  g.add(fe::Operator::value, gamma, exact);
  Eigen::SparseMatrix<double> S;
  fe::Matrix<double> F;
  fe::assemble(system, {a, b, bt}, {l, g}, S, F);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(S);
  const fe::Vector<double> s = lu.solve(F.col(0));
  fe::Vector<double> y = fe::Vector<double>::Zero(system.num_dofs());
  fe::apply(a, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(0), system.size(0)));   // A u
  fe::apply(bt, s.segment(system.offset(1), system.size(1)), y.segment(system.offset(0), system.size(0)));  // B^T lambda
  fe::apply(b, s.segment(system.offset(0), system.size(0)), y.segment(system.offset(1), system.size(1)));   // B u
  const fe::Vector<double> Ss = S * s;
  const double system_gap = difference(y, Ss) / fe::Vector<double>(S.cwiseAbs() * s.cwiseAbs()).maxCoeff();
  const double to_load = difference(y, F) / F.cwiseAbs().maxCoeff();
  cout << "system by blocks: " << system.num_dofs() << " unknowns, against the sparse product "
       << scientific(system_gap) << ", against its right side " << scientific(to_load) << "\n";
  check(system_gap < 1e-14 && to_load < 1e-10, "system by blocks");

  // A complex form: the Helmholtz operator of docs/assembly/complex.md, on a complex vector
  using C = std::complex<double>;
  const double k = 3;
  auto helmholtz = fe::bilinear_form<C>(V, V, 4);
  helmholtz.add(fe::Operator::grad, fe::Operator::grad, mesh)
      .add(fe::Operator::value, fe::Operator::value, mesh, [k](fe::PointsIn<double, 2> p, fe::MatrixOut<C> m) {
        for (fe::Index i = 0; i < p.cols(); ++i) m(0, i) = -k * k * C(1, p(0, i) > 0.5 ? p(0, i) : 0.0);
      });
  fe::Vector<C> w(V.num_dofs());
  w.real() = u;
  w.imag() = X.col(1);
  fe::Vector<C> W = fe::Vector<C>::Zero(V.num_dofs());
  fe::apply(helmholtz, w, W);
  Eigen::SparseMatrix<C> H;
  fe::assemble(helmholtz, H);
  const fe::Vector<C> Hw = H * w;
  const double complex_gap = difference(W, Hw) / fe::Vector<double>(H.cwiseAbs() * w.cwiseAbs()).maxCoeff();
  cout << "complex: against the sparse product " << scientific(complex_gap) << "\n";
  check(complex_gap < 1e-14, "complex product");

  // Every hardware thread: the same bits as one thread
  fe::AssemblyOptions parallel;
  parallel.threads = 0;
  fe::Vector<double> Au_parallel = fe::Vector<double>::Zero(V.num_dofs());
  fe::apply(a, u, Au_parallel, parallel);
  cout << "every thread: " << (Au_parallel == Au ? "the same bits" : "other bits") << "\n";
  check(Au_parallel == Au, "threads");

  // Errors: the vector of every DOF given with the constraints
  try {
    fe::apply(a, constraints, u, Au);
    check(false, "rows of X");
  } catch (const std::invalid_argument& e) {
    cout << "error: " << e.what() << "\n";
  }
}

}  // namespace

int main() {
  try {
    poisson();
    elasticity();
    materials();
    kernels();
    storages();
    threads();
    complex_forms();
    constrained();
    constrained_eigen();
    integration_meshes();
    systems();
    errors();
    matrix_free();
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  cout << "\nAll the examples of the assembly sections ran and their results are as quoted.\n";
  return 0;
}
