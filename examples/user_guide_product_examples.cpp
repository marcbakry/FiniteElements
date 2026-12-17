// Every snippet of docs/space/products/ and docs/constraints/products.md, compiled and run; the printed values
// are those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as
// the target fe_user_guide_product_examples (options FE_BUILD_EXAMPLES, FE_ENABLE_SPACE and FE_ENABLE_CONSTRAINTS) and
// run by ctest as UserGuideProductExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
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

std::string list(fe::Span<fe::Index> values) {
  std::string s = "{";
  for (fe::Index k = 0; k < values.size(); ++k) s += (k ? ", " : "") + std::to_string(values[k]);
  return s + "}";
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

/// A sparse matrix from the cell matrices: each local matrix scattered into triplets with the DOFs of the rows.
void scatter(const fe::Matrix<double>& local, fe::Span<fe::Index> dofs, std::vector<Eigen::Triplet<double>>& entries) {
  for (Eigen::Index i = 0; i < local.rows(); ++i)
    for (Eigen::Index j = 0; j < local.cols(); ++j)
      if (local(i, j) != 0) entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]), local(i, j));
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/fields.md and values.md: fields, numberings, values on a cell
// ---------------------------------------------------------------------------------------------------------------------

void numberings() {
  cout << "--- 36.1 fields and numberings\n";
  const fe::Mesh<double, 2> mesh = square(1, fe::Shape::triangle);       // 4 vertices, 2 triangles
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 4 DOFs
  const fe::FunctionSpace<double, 2> p0(mesh, fe::Family::DG, 0);        // 2 DOFs
  const fe::ProductSpace<double, 2> by_component({{&p1, 2}, {&p0, 1}});  // the velocity (2 copies), the pressure
  const fe::ProductSpace<double, 2> by_node({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);
  cout << "num_dofs " << by_component.num_dofs() << ", offset(1) " << by_component.offset(1) << ", size(0) "
       << by_component.size(0) << ", size(1) " << by_component.size(1) << "\n";
  check(by_component.num_dofs() == 10 && by_component.offset(1) == 8 && by_component.size(0) == 8 &&
            by_component.size(1) == 2,
        "the sizes");
  for (const fe::ProductSpace<double, 2>* product : {&by_component, &by_node}) {
    std::string ux, uy, p;
    for (fe::Index j = 0; j < 4; ++j) {
      ux += " " + std::to_string(product->dof(0, 0, j));
      uy += " " + std::to_string(product->dof(0, 1, j));
    }
    for (fe::Index j = 0; j < 2; ++j) p += " " + std::to_string(product->dof(1, 0, j));
    cout << (product == &by_component ? "by component" : "by node") << ": u_x" << ux << ", u_y" << uy << ", p" << p
         << "\n";
  }
  check(by_component.dof(0, 1, 2) == 6 && by_node.dof(0, 1, 2) == 5 && by_node.dof(0, 0, 3) == 6 &&
            by_node.dof(1, 0, 1) == 9,
        "the DOFs of both numberings");

  cout << "--- 36.2 values of every field on a cell\n";
  fe::ProductValues<double, 2> values(by_node);
  values.reinit(1, fe::quadrature<double, 2>(fe::Shape::triangle, 2));
  cout << "cell_dofs(1) of p1 " << list(p1.cell_dofs(1)) << ", of p0 " << list(p0.cell_dofs(1)) << "\n";
  cout << "size " << values.size() << ", row(0, 1) " << values.row(0, 1) << ", row(1) " << values.row(1)
       << ", dofs " << list(values.dofs()) << "\n";
  check(values.size() == 7 && values.row(0, 1) == 3 && values.row(1) == 6, "the rows");
  check(list(p1.cell_dofs(1)) == "{0, 2, 3}" && list(values.dofs()) == "{0, 4, 6, 1, 5, 7, 9}", "the DOFs of cell 1");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/vector-lagrange.md: a vector Lagrange field
// ---------------------------------------------------------------------------------------------------------------------

void vector_field() {
  cout << "--- 36.3 a vector Lagrange field\n";
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
  const fe::ProductSpace<double, 2> product({{&q2, 2}});                // u = (u_x, u_y): 162 DOFs

  fe::Vector<double> u(product.num_dofs());
  fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> values) {
    values.row(0) = x.row(0).cwiseProduct(x.row(0));  // u_x = x^2
    values.row(1) = x.row(0).cwiseProduct(x.row(1));  // u_y = x y
  }, u);

  // The integral of div(u) over the square, and the flux of u through its boundary: both are 3/2.
  fe::ProductValues<double, 2> values(product);
  double divergence = 0, flux = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 2));
    const fe::CellValues<double, 2>& v = values.field(0);  // the values of q2, shared by both copies
    const auto G = v.grad_bf();
    for (int q = 0; q < v.num_points(); ++q)
      for (int a = 0; a < 2; ++a)      // copy a: the component u_a
        for (int i = 0; i < v.size(); ++i)  // its rows are values.row(0, a) + i
          divergence += v.weights()(q) * G[q](i, a) * u(values.dofs()[values.row(0, a) + i]);
    for (int f = 0; f < 4; ++f) {
      if (mesh.neighbours(c, f).size() != 0) continue;  // the boundary facets only
      values.reinit(c, f, fe::quadrature<double, 1>(fe::Shape::line, 2));
      const auto B = v.bf();
      for (int q = 0; q < v.num_points(); ++q)
        for (int a = 0; a < 2; ++a)
          for (int i = 0; i < v.size(); ++i)
            flux += v.weights()(q) * v.normals()(a, q) * B[q](i, 0) * u(values.dofs()[values.row(0, a) + i]);
    }
  }
  cout << "integral of div(u) " << divergence << ", flux " << flux << "\n";
  check(std::abs(divergence - 1.5) < 1e-13 && std::abs(flux - 1.5) < 1e-13, "the divergence theorem");

  const fe::Matrix<double> at_nodes = fe::node_values(product, 0, u);  // 2 x 25: the vector u at each node
  fe::write_mesh(mesh, "guide_vector.vtu", {{"u", at_nodes}});          // a vector array, shown as arrows in ParaView
  cout << "node values " << at_nodes.rows() << " x " << at_nodes.cols() << ", at node 24: " << at_nodes(0, 24) << ", "
       << at_nodes(1, 24) << "\n";
  check(at_nodes.rows() == 2 && at_nodes.cols() == 25 && std::abs(at_nodes(0, 24) - 1) < 1e-14 &&
            std::abs(at_nodes(1, 24) - 1) < 1e-14,
        "the node values");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/taylor-hood.md: Taylor-Hood
// ---------------------------------------------------------------------------------------------------------------------

void taylor_hood() {
  cout << "--- 36.4 Taylor-Hood\n";
  // Stokes: -laplacian(u) + grad(p) = f, div(u) = 0 on the unit square, with u = (y^2, x^2) and p = x + y, so that
  // f = (-1, -1). The exact solution lies in P2 x P1, so the discrete solution is exact.
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::triangle);
  const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2);  // 81 DOFs
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);  // 25 DOFs
  const fe::ProductSpace<double, 2> product({{&p2, 2}, {&p1, 1}});      // 187 DOFs: u_x, u_y, p
  const int velocity = 0, pressure = 1;

  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(product.num_dofs());
  fe::ProductValues<double, 2> values(product);
  fe::Matrix<double> K;
  fe::Vector<double> F;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 4));
    const fe::CellValues<double, 2>& v = values.field(velocity);
    const fe::CellValues<double, 2>& p = values.field(pressure);
    const int n = v.size(), m = p.size(), rp = values.row(pressure);
    const auto G = v.grad_bf();
    const auto B = v.bf();
    const auto P = p.bf();
    K.setZero(values.size(), values.size());
    F.setZero(values.size());
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = v.weights()(q);
      for (int a = 0; a < 2; ++a) {
        const int ra = values.row(velocity, a);
        K.block(ra, ra, n, n) += w * G[q] * G[q].transpose();                 // grad(u_a) . grad(v_a)
        K.block(ra, rp, n, m) -= w * G[q].col(a) * P[q].transpose();          // -p div(v)
        K.block(rp, ra, m, n) -= w * P[q] * G[q].col(a).transpose();          // -q div(u)
        F.segment(ra, n) -= w * B[q].col(0);                                  // f_a = -1
      }
    }
    scatter(K, values.dofs(), entries);
    for (int i = 0; i < values.size(); ++i) b(values.dofs()[i]) += F(i);
  }
  Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());

  // By component, copy c of the velocity is the range of product.dof(velocity, c, 0) onwards: the functions of
  // docs/constraints/function-space.md apply to it with that first DOF. The pressure is fixed at the DOF at (0, 0),
  // where p = 0.
  fe::AffineConstraints<double> constraints(product.num_dofs());
  fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    g = x.row(1).cwiseProduct(x.row(1));  // u_x = y^2
  }, {}, product.dof(velocity, 0, 0));
  fe::constrain_trace(constraints, p2, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    g = x.row(0).cwiseProduct(x.row(0));  // u_y = x^2
  }, {}, product.dof(velocity, 1, 0));
  const fe::PointMatrix<double, 2> points = p1.dof_points();
  for (fe::Index j = 0; j < p1.num_dofs(); ++j)
    if (points.col(j).norm() == 0) constraints.constrain(product.dof(pressure, 0, j), 0.0);
  constraints.close();

  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
  const fe::Vector<double> x = fe::expand(constraints, lu.solve(fe::reduce_rhs(constraints, A, b)));

  // The error at every DOF, against the exact solution interpolated into the product.
  fe::Vector<double> exact(product.num_dofs());
  fe::interpolate(product, velocity, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> u) {
    u.row(0) = y.row(1).cwiseProduct(y.row(1));
    u.row(1) = y.row(0).cwiseProduct(y.row(0));
  }, exact);
  fe::interpolate(product, pressure, [](fe::PointsIn<double, 2> y, fe::MatrixOut<double> p) {
    p = y.row(0) + y.row(1);
  }, exact);
  const fe::Vector<double> difference = x - exact;
  const double velocity_error = difference.head(product.size(velocity)).cwiseAbs().maxCoeff();
  const double pressure_error =
      difference.segment(product.offset(pressure), product.size(pressure)).cwiseAbs().maxCoeff();
  cout << "DOFs " << product.num_dofs() << ", constrained " << constraints.num_constrained() << ", error "
       << scientific(velocity_error) << " for the velocity, " << scientific(pressure_error) << " for the pressure\n";
  check(product.num_dofs() == 187 && constraints.num_constrained() == 65 && velocity_error < 1e-10 &&
            pressure_error < 1e-10,
        "Taylor-Hood");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/mixed-poisson.md: the mixed Poisson problem
// ---------------------------------------------------------------------------------------------------------------------

/// The L2 error of u for -laplacian(u) = f on the unit square cut into 2 k^2 triangles, u = 0 on the boundary, solved
/// as sigma = -grad(u), div(sigma) = f with RT_1 x DG_1.
double mixed_poisson(int k) {
  const double pi = 3.14159265358979323846;
  const auto exact = [pi](double x, double y) { return std::sin(pi * x) * std::sin(pi * y); };
  const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);
  const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1);
  const fe::FunctionSpace<double, 2> dg(mesh, fe::Family::DG, 1);
  const fe::ProductSpace<double, 2> product({{&rt, 1}, {&dg, 1}});  // sigma, then u
  const int sigma = 0, u = 1;

  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(product.num_dofs());
  fe::ProductValues<double, 2> values(product);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 6));
    const fe::CellValues<double, 2>& s = values.field(sigma);
    const fe::CellValues<double, 2>& v = values.field(u);
    const int n = s.size(), m = v.size(), ru = values.row(u);
    const auto S = s.bf();      // n x 2 at each point: the vector functions
    const auto D = s.div_bf();  // n x 1: their divergence
    const auto V = v.bf();      // m x 1
    K.setZero(values.size(), values.size());
    for (int q = 0; q < s.num_points(); ++q) {
      const double w = s.weights()(q);
      const double f = 2 * pi * pi * exact(s.points()(0, q), s.points()(1, q));
      K.topLeftCorner(n, n) += w * S[q] * S[q].transpose();  // sigma . tau
      K.block(0, ru, n, m) -= w * D[q] * V[q].transpose();    // -u div(tau)
      K.block(ru, 0, m, n) -= w * V[q] * D[q].transpose();    // -v div(sigma)
      for (int i = 0; i < m; ++i) b(values.dofs()[ru + i]) -= w * f * V[q](i, 0);
    }
    scatter(K, values.dofs(), entries);
  }
  Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
  const fe::Vector<double> x = lu.solve(b);

  double error = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::triangle, 8));
    const fe::CellValues<double, 2>& v = values.field(u);
    for (int q = 0; q < v.num_points(); ++q) {
      double uh = 0;
      for (int i = 0; i < v.size(); ++i) uh += v.bf()[q](i, 0) * x(values.dofs()[values.row(u) + i]);
      error += v.weights()(q) * std::pow(uh - exact(v.points()(0, q), v.points()(1, q)), 2);
    }
  }
  return std::sqrt(error);
}

void mixed() {
  cout << "--- 36.5 the mixed Poisson problem\n";
  const double e8 = mixed_poisson(8), e16 = mixed_poisson(16);
  const double rate = std::log2(e8 / e16);
  cout << "error " << scientific(e8) << " for k = 8, " << scientific(e16) << " for k = 16, rate " << rate << "\n";
  check(std::abs(rate - 2) < 0.1, "the rate of RT_1 x DG_1");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/elasticity.md: elasticity
// ---------------------------------------------------------------------------------------------------------------------

/// The displacement at the nodes for -div(sigma(u)) = f on the unit square with Q2 elements, sigma(u) = lambda div(u) I
/// + 2 mu eps(u), u = (x^2, x y) on the boundary and f = -(3 lambda + 5 mu, 0): the exact solution is u.
fe::Matrix<double> elasticity(fe::Numbering numbering, double& error) {
  const double lambda = 2, mu = 1;
  const fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);
  const fe::ProductSpace<double, 2> product({{&q2, 2}}, numbering);

  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(product.num_dofs());
  fe::ProductValues<double, 2> values(product);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 4));
    const fe::CellValues<double, 2>& v = values.field(0);
    const int n = v.size();
    const auto G = v.grad_bf();
    K.setZero(values.size(), values.size());
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = v.weights()(q);
      for (int a = 0; a < 2; ++a) {
        const int ra = values.row(0, a);
        for (int d = 0; d < 2; ++d) {  // block (a, d): test functions of copy a, trial functions of copy d
          const int rd = values.row(0, d);
          K.block(ra, rd, n, n) += w * (lambda * G[q].col(a) * G[q].col(d).transpose() +
                                        mu * G[q].col(d) * G[q].col(a).transpose());
          if (a == d) K.block(ra, rd, n, n) += w * mu * G[q] * G[q].transpose();
        }
      }
      for (int i = 0; i < n; ++i) b(values.dofs()[values.row(0, 0) + i]) -= w * (3 * lambda + 5 * mu) * v.bf()[q](i, 0);
    }
    scatter(K, values.dofs(), entries);
  }
  Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());

  // The boundary values in any numbering: the exact solution interpolated into the product, read through dof().
  fe::Vector<double> exact(product.num_dofs());
  fe::interpolate(product, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).cwiseProduct(x.row(0));
    u.row(1) = x.row(0).cwiseProduct(x.row(1));
  }, exact);
  fe::AffineConstraints<double> constraints(product.num_dofs());
  for (const fe::Index j : q2.boundary_dofs())
    for (int a = 0; a < 2; ++a) constraints.constrain(product.dof(0, a, j), exact(product.dof(0, a, j)));
  constraints.close();

  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);  // symmetric positive definite
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(Ar);
  const fe::Vector<double> x = fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
  error = (x - exact).cwiseAbs().maxCoeff();
  return fe::node_values(product, 0, x);
}

void elasticity() {
  cout << "--- 36.6 elasticity\n";
  double error_by_node = 0, error_by_component = 0;
  const fe::Matrix<double> by_node = elasticity(fe::Numbering::by_node, error_by_node);
  const fe::Matrix<double> by_component = elasticity(fe::Numbering::by_component, error_by_component);
  const double difference = (by_node - by_component).cwiseAbs().maxCoeff();
  cout << "error " << scientific(error_by_node) << " by node, " << scientific(error_by_component)
       << " by component; the two displacements differ by " << scientific(difference) << "\n";
  check(error_by_node < 1e-12 && error_by_component < 1e-12 && difference < 1e-12, "elasticity");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/space/products/views.md: views of the components
// ---------------------------------------------------------------------------------------------------------------------

void views() {
  cout << "--- 36.7 views of the components\n";
  const fe::Mesh<double, 2> mesh = square(1, fe::Shape::triangle);
  const fe::FunctionSpace<double, 2> p1(mesh, fe::Family::Lagrange, 1);
  const fe::FunctionSpace<double, 2> p0(mesh, fe::Family::DG, 0);
  const fe::ProductSpace<double, 2> product({{&p1, 2}, {&p0, 1}}, fe::Numbering::by_node);

  fe::Vector<double> u = fe::Vector<double>::LinSpaced(10, 0, 9);  // u_i = i
  auto uy = product.component(u, 0, 1);  // entries 1, 3, 5, 7: an Eigen::Map with an inner stride of 2
  cout << "u_y " << uy.transpose() << ", stride " << uy.innerStride() << "\n";
  check(uy == fe::Vector<double>((fe::Vector<double>(4) << 1, 3, 5, 7).finished()) && uy.innerStride() == 2, "u_y");
  uy *= 10;                                     // writes into u: 10, 30, 50, 70
  const double mean = product.component(u, 1, 0).mean();  // the pressure: (8 + 9) / 2
  cout << "u after u_y *= 10: " << u.transpose() << ", mean pressure " << mean << "\n";
  check(u(3) == 30 && u(2) == 2 && mean == 8.5, "the view writes into u");

  // A product placed after 3 other unknowns of a larger system: a segment of it.
  fe::Vector<double> system = fe::Vector<double>::Zero(13);
  product.component(system.segment(3, product.num_dofs()), 0, 0).setOnes();  // u_x: entries 3, 5, 7, 9
  cout << "system " << system.transpose() << "\n";
  check(system.sum() == 4 && system(3) == 1 && system(9) == 1 && system(4) == 0, "the segment");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/constraints/products.md: constraints on the fields of a product
// ---------------------------------------------------------------------------------------------------------------------

constexpr double pi = 3.14159265358979323846;
using Complex = std::complex<double>;

/// Colours the sides of the unit square, as docs/constraints/function-space.md does: 1 on y = 0, 2 on x = 1, 3 on y = 1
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

/// (x, y) -> (x - 1, y): the side x = 1 onto the side x = 0.
void shift_x(fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
  y = x;
  y.row(0).array() -= 1;
}

/// The matrix of the vector Laplace problem -laplacian(u) = f on field 0 of a product (a vector Lagrange field), and
/// its load for a function f(x, y) that returns the vector f as two complex numbers (their real parts for a real
/// Scalar).
template <class Scalar, class F>
std::pair<Eigen::SparseMatrix<double>, fe::Vector<Scalar>> vector_laplace(const fe::ProductSpace<double, 2>& product,
                                                                          const F& f) {
  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<Scalar> b = fe::Vector<Scalar>::Zero(product.num_dofs());
  fe::ProductValues<double, 2> values(product);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < product.mesh().num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(product.mesh().cell_shape(c), 8));
    const fe::CellValues<double, 2>& v = values.field(0);
    const int n = v.size();
    const auto G = v.grad_bf();
    const auto B = v.bf();
    K.setZero(values.size(), values.size());
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = v.weights()(q);
      const Eigen::Matrix<Complex, 2, 1> load = f(v.points()(0, q), v.points()(1, q));
      for (int a = 0; a < 2; ++a) {
        const int ra = values.row(0, a);
        K.block(ra, ra, n, n) += w * G[q] * G[q].transpose();
        for (int i = 0; i < n; ++i) {
          if constexpr (std::is_same_v<Scalar, double>)
            b(values.dofs()[ra + i]) += w * load(a).real() * B[q](i, 0);
          else
            b(values.dofs()[ra + i]) += w * load(a) * B[q](i, 0);
        }
      }
    }
    scatter(K, values.dofs(), entries);
  }
  Eigen::SparseMatrix<double> A(product.num_dofs(), product.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());
  return {std::move(A), std::move(b)};
}

/// Solves the reduced system of a Hermitian positive definite matrix by LDLT, and expands the solution.
template <class Scalar>
fe::Vector<Scalar> solve_hermitian(const fe::AffineConstraints<Scalar>& constraints,
                                   const Eigen::SparseMatrix<Scalar>& A, const fe::Vector<Scalar>& b) {
  const Eigen::SparseMatrix<Scalar> Ar = fe::reduce(constraints, A);
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<Scalar>> ldlt(Ar);
  return fe::expand(constraints, ldlt.solve(fe::reduce_rhs(constraints, A, b)));
}

void field_overloads() {
  cout << "--- 35.11 constraints on the fields of a product\n";
  fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  colour_sides(mesh);
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);                // 81 DOFs
  const fe::ProductSpace<double, 2> velocity({{&q2, 2}}, fe::Numbering::by_node);  // 162 DOFs

  // A channel periodic in x between a fixed wall (y = 0) and a wall moving at u = (1, 0) (y = 1): Couette flow.
  fe::AffineConstraints<double> constraints(velocity.num_dofs());
  fe::constrain_periodic(constraints, velocity, 0, fe::all_copies, {2}, {4}, shift_x);  // u(1, y) = u(0, y)
  fe::constrain_trace(constraints, velocity, 0, fe::all_copies, {1});                    // u = 0 on y = 0
  fe::constrain_trace(constraints, velocity, 0, fe::all_copies, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> u) {
    u.row(0).setOnes();  // u_x = 1 on y = 1
    u.row(1).setZero();  // u_y = 0
  }, {3});
  constraints.close();

  // The same constraints from the functions on a space, copy by copy, in the numbering by component.
  const fe::ProductSpace<double, 2> by_component({{&q2, 2}});
  fe::AffineConstraints<double> reference(by_component.num_dofs());
  for (int c = 0; c < 2; ++c) {
    const fe::Index first = by_component.dof(0, c, 0);
    fe::constrain_periodic(reference, q2, {2}, {4}, shift_x, 1.0, first);
    fe::constrain_trace(reference, q2, {1}, first);
    fe::constrain_trace(reference, q2, [c](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) {
      g.setConstant(c == 0 ? 1.0 : 0.0);
    }, {3}, first);
  }
  reference.close();
  bool same = constraints.num_constrained() == reference.num_constrained();
  const fe::Vector<double> free = fe::Vector<double>::LinSpaced(fe::Index(reference.free_dofs().size()), 1, 2);
  const fe::Vector<double> x_reference = fe::expand(reference, free);
  fe::Vector<double> free_by_node(fe::Index(constraints.free_dofs().size()));
  std::vector<fe::Index> owner(static_cast<std::size_t>(velocity.num_dofs()));  // by node -> by component
  for (int c = 0; c < 2; ++c)
    for (fe::Index j = 0; j < q2.num_dofs(); ++j) owner[std::size_t(velocity.dof(0, c, j))] = by_component.dof(0, c, j);
  for (std::size_t k = 0; k < constraints.free_dofs().size(); ++k)
    free_by_node(fe::Index(k)) = x_reference(owner[std::size_t(constraints.free_dofs()[k])]);
  const fe::Vector<double> x_by_node = fe::expand(constraints, free_by_node);
  for (fe::Index i = 0; i < velocity.num_dofs(); ++i)
    same = same && std::abs(x_by_node(i) - x_reference(owner[std::size_t(i)])) < 1e-15;

  const auto no_load = [](double, double) { return Eigen::Matrix<Complex, 2, 1>::Zero().eval(); };
  const auto [A, b] = vector_laplace<double>(velocity, no_load);  // -laplacian(u) = 0
  const fe::Vector<double> u = solve_hermitian(constraints, A, b);
  fe::Vector<double> exact(velocity.num_dofs());
  fe::interpolate(velocity, 0, [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> v) {
    v.row(0) = x.row(1);  // u = (y, 0)
    v.row(1).setZero();
  }, exact);
  const double error = (u - exact).cwiseAbs().maxCoeff();
  cout << "constrained " << constraints.num_constrained() << " of " << velocity.num_dofs()
       << ", same as the functions on a space: " << same << ", error of the Couette flow " << scientific(error)
       << "\n";
  check(constraints.num_constrained() == 50 && same && error < 1e-13, "the field overloads");

  // Errors: a copy out of range, and an RT field for a periodic condition.
  const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 0);
  const fe::ProductSpace<double, 2> mixed({{&q2, 2}, {&rt, 1}});
  fe::AffineConstraints<double> wrong(mixed.num_dofs());
  std::string messages[2];
  try {
    fe::constrain_trace(wrong, mixed, 0, 2, {1});
  } catch (const std::invalid_argument& e) {
    messages[0] = e.what();
  }
  try {
    fe::constrain_periodic(wrong, mixed, 1, 0, {2}, {4}, shift_x);
  } catch (const std::invalid_argument& e) {
    messages[1] = e.what();
  }
  cout << messages[0] << "\n" << messages[1] << "\n";
  check(messages[0] == "fe: constrain_trace: copy 2 of field 0 out of range (2 copies; all_copies for every copy)" &&
            messages[1] == "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)" &&
            wrong.num_constrained() == 0,
        "the errors of the field overloads");
}

/// The quarter of the annulus 1 < r < 2 in the quadrant x, y >= 0, cut into n x n quadrangles of order 2 whose nodes
/// lie on the circles and the radii: node (a, b) of the lattice of 2 n + 1 by 2 n + 1 nodes is at the radius
/// 1 + a / (2 n) and the angle (pi / 2) b / (2 n). Colours: 1 on r = 1, 2 on r = 2, 3 on y = 0 and 4 on x = 0.
fe::Mesh<double, 2> bend(int n) {
  const int m = 2 * n + 1;
  fe::PointMatrix<double, 2> nodes(2, m * m);
  for (int b = 0; b < m; ++b)
    for (int a = 0; a < m; ++a) {
      const double r = 1 + double(a) / (2 * n), t = (pi / 2) * b / (2 * n);
      nodes.col(a + m * b) << r * std::cos(t), r * std::sin(t);
    }
  fe::Mesh<double, 2> mesh(std::move(nodes));
  const fe::ScalarElement<double, 2> element(fe::Family::Lagrange, fe::Shape::quadrangle, 2);
  const fe::PointMatrix<double, 2>& xi = element.dof_points();  // the nodes of a cell, in the order of Q2
  fe::IndexMatrix cells(element.size(), n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < element.size(); ++k)
        cells(k, i + n * j) = (2 * i + std::lround(2 * xi(0, k))) + m * (2 * j + std::lround(2 * xi(1, k)));
  mesh.add_cells({fe::Family::Lagrange, fe::Shape::quadrangle, 2, {}}, cells);
  for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
    if (mesh.entity_cells(1, e).size() != 1) continue;
    const fe::Span<fe::Index> v = mesh.entity_vertices(1, e);
    const Eigen::Vector2d p = mesh.nodes().col(v[0]), q = mesh.nodes().col(v[1]);
    int color = fe::no_color;
    if (std::abs(p.norm() - 1) < 1e-12 && std::abs(q.norm() - 1) < 1e-12) color = 1;
    if (std::abs(p.norm() - 2) < 1e-12 && std::abs(q.norm() - 2) < 1e-12) color = 2;
    if (std::abs(p.y()) < 1e-12 && std::abs(q.y()) < 1e-12) color = 3;
    if (std::abs(p.x()) < 1e-12 && std::abs(q.x()) < 1e-12) color = 4;
    mesh.colors(1)(e) = color;
  }
  return mesh;
}

/// The exact flow between the two circles: u = (-y, x) (1 + 1 / r^2), a rigid rotation plus a free vortex, with p = 0.
Eigen::Vector2d vortex(double x, double y) {
  const double s = 1 + 1 / (x * x + y * y);
  return {-y * s, x * s};
}

/// The gradient of the vortex, G(a, b) = d u_a / d x_b.
Eigen::Matrix2d vortex_gradient(double x, double y) {
  const double q = x * x + y * y, s = 1 + 1 / q, ds = -1 / (q * q);
  Eigen::Matrix2d G;
  G << -2 * x * y * ds, -s - 2 * y * y * ds, s + 2 * x * x * ds, 2 * x * y * ds;
  return G;
}

/// The Stokes flow in the bend with Q2 x Q1, slip on both arcs and the exact velocity on the radial sides: the L2
/// error of the velocity, and the flux through the arcs.
std::pair<double, double> slip_bend(int n) {
  const fe::Mesh<double, 2> mesh = bend(n);
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2), q1(mesh, fe::Family::Lagrange, 1);
  const fe::ProductSpace<double, 2> flow({{&q2, 2}, {&q1, 1}});
  const int velocity = 0, pressure = 1;

  // The Stokes matrix of docs/space/products/taylor-hood.md, on curved quadrangles.
  std::vector<Eigen::Triplet<double>> entries;
  fe::ProductValues<double, 2> values(flow);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 8));
    const fe::CellValues<double, 2>& v = values.field(velocity);
    const fe::CellValues<double, 2>& p = values.field(pressure);
    const int n_v = v.size(), m = p.size(), rp = values.row(pressure);
    const auto G = v.grad_bf();
    const auto P = p.bf();
    K.setZero(values.size(), values.size());
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = v.weights()(q);
      for (int a = 0; a < 2; ++a) {
        const int ra = values.row(velocity, a);
        K.block(ra, ra, n_v, n_v) += w * G[q] * G[q].transpose();
        K.block(ra, rp, n_v, m) -= w * G[q].col(a) * P[q].transpose();
        K.block(rp, ra, m, n_v) -= w * P[q] * G[q].col(a).transpose();
      }
    }
    scatter(K, values.dofs(), entries);
  }
  Eigen::SparseMatrix<double> A(flow.num_dofs(), flow.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());

  // The tangential traction of the exact flow on the slip walls: the integral of ((grad u) n) . v on the arcs.
  fe::Vector<double> b = fe::Vector<double>::Zero(flow.num_dofs());
  const auto wall_integral = [&](auto&& integrand) {  // integrand(v, q, i, a, dof) on each wall facet
    for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
      const int color = mesh.colors(1)[std::size_t(e)];
      if (color != 1 && color != 2) continue;
      const fe::CellEntity side = mesh.entity_cells(1, e)[0];
      values.reinit(side.cell, side.entity, fe::quadrature<double, 1>(fe::Shape::line, 10));
      const fe::CellValues<double, 2>& v = values.field(velocity);
      for (int q = 0; q < v.num_points(); ++q)
        for (int a = 0; a < 2; ++a)
          for (int i = 0; i < v.size(); ++i) integrand(v, q, i, a, values.dofs()[values.row(velocity, a) + i]);
    }
  };
  wall_integral([&](const fe::CellValues<double, 2>& v, int q, int i, int a, fe::Index dof) {
    const Eigen::Vector2d h = vortex_gradient(v.points()(0, q), v.points()(1, q)) * v.normals().col(q);
    b(dof) += v.weights()(q) * h(a) * v.bf()[q](i, 0);
  });

  fe::AffineConstraints<double> constraints(flow.num_dofs());
  fe::constrain_normal_component(constraints, flow, velocity, {1, 2});  // slip: u . n = 0 on both arcs
  fe::constrain_trace(constraints, flow, velocity, fe::all_copies, [](fe::PointsIn<double, 2> x,
                                                                      fe::MatrixOut<double> u) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) u.col(q) = vortex(x(0, q), x(1, q));
  }, {3, 4});                                              // the inflow and the outflow, last to win at the corners
  constraints.constrain(flow.dof(pressure, 0, 0), 0.0);  // p is defined up to a constant
  constraints.close();
  const Eigen::SparseMatrix<double> Ar = fe::reduce(constraints, A);
  const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(Ar);
  const fe::Vector<double> x = fe::expand(constraints, lu.solve(fe::reduce_rhs(constraints, A, b)));

  double error = 0, flux = 0;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 8));
    const fe::CellValues<double, 2>& v = values.field(velocity);
    for (int q = 0; q < v.num_points(); ++q) {
      Eigen::Vector2d u = -vortex(v.points()(0, q), v.points()(1, q));
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i) u(a) += v.bf()[q](i, 0) * x(values.dofs()[values.row(velocity, a) + i]);
      error += v.weights()(q) * u.squaredNorm();
    }
  }
  wall_integral([&](const fe::CellValues<double, 2>& v, int q, int i, int a, fe::Index dof) {
    flux += v.weights()(q) * v.normals()(a, q) * v.bf()[q](i, 0) * x(dof);
  });
  return {std::sqrt(error), flux};
}

void slip_walls() {
  cout << "--- 35.11 slip walls\n";
  const auto [e4, flux4] = slip_bend(4);
  const auto [e8, flux8] = slip_bend(8);
  const double rate = std::log2(e4 / e8);
  cout << "error " << scientific(e4) << " for n = 4, " << scientific(e8) << " for n = 8, rate " << rate
       << "; flux through the walls " << scientific(std::abs(flux4)) << " and " << scientific(std::abs(flux8)) << "\n";
  check(std::abs(rate - 3) < 0.1 && std::abs(flux4) < 1e-13 && std::abs(flux8) < 1e-13, "the slip walls");

  // A baffle: the interior facets on x = 1/2 have the colour 7.
  fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  colour_sides(mesh);
  for (fe::Index e = 0; e < mesh.num_entities(1); ++e) {
    const fe::Span<fe::Index> v = mesh.entity_vertices(1, e);
    if (std::abs(mesh.nodes()(0, v[0]) - 0.5) < 1e-12 && std::abs(mesh.nodes()(0, v[1]) - 0.5) < 1e-12)
      mesh.colors(1)(e) = 7;
  }
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);
  const fe::ProductSpace<double, 2> velocity({{&q2, 2}});
  fe::AffineConstraints<double> constraints(velocity.num_dofs());
  fe::constrain_normal_component(constraints, velocity, 0, {7});  // nothing crosses the baffle
  constraints.close();
  bool tangential_free = true;
  for (const fe::Index j : q2.boundary_dofs({7}))
    tangential_free = tangential_free && constraints.is_constrained(velocity.dof(0, 0, j)) &&
                      !constraints.is_constrained(velocity.dof(0, 1, j));
  std::string message;
  try {
    fe::constrain_normal_component(constraints, velocity, 0, [](fe::PointsIn<double, 2>, fe::MatrixOut<double> g) {
      g.setOnes();
    }, {7});
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  cout << "baffle: constrained " << constraints.num_constrained() << ", u_x constrained and u_y free: "
       << tangential_free << "\n" << message << "\n";
  check(constraints.num_constrained() == 9 && tangential_free &&
            message.find("is inside the mesh, where the direction of the normal is not defined") != std::string::npos,
        "the baffle");
}

/// The rotation of the plane by the angle t.
Eigen::Matrix2d rotation(double t) {
  Eigen::Matrix2d R;
  R << std::cos(t), -std::sin(t), std::sin(t), std::cos(t);
  return R;
}

void roller() {
  cout << "--- 35.11 rollers\n";
  // An elastic block in a channel with rollers on its bottom and its sides, under its own weight, in a frame turned
  // by 30 degrees: no wall is along an axis. In the frame of the block, u = (0, -(y - y^2 / 2) / (lambda + 2 mu)).
  const double lambda = 2, mu = 1;
  const Eigen::Matrix2d R = rotation(pi / 6);
  fe::Mesh<double, 2> mesh = square(4, fe::Shape::quadrangle);
  colour_sides(mesh);
  mesh.nodes() = R * mesh.nodes();
  const fe::FunctionSpace<double, 2> q2(mesh, fe::Family::Lagrange, 2);
  const fe::ProductSpace<double, 2> u({{&q2, 2}}, fe::Numbering::by_node);
  const Eigen::Vector2d gravity = R * Eigen::Vector2d(0, -1);

  // The elasticity matrix of docs/space/products/elasticity.md, and the weight.
  std::vector<Eigen::Triplet<double>> entries;
  fe::Vector<double> b = fe::Vector<double>::Zero(u.num_dofs());
  fe::ProductValues<double, 2> values(u);
  fe::Matrix<double> K;
  for (fe::Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, fe::quadrature<double, 2>(fe::Shape::quadrangle, 4));
    const fe::CellValues<double, 2>& v = values.field(0);
    const int n = v.size();
    const auto G = v.grad_bf();
    K.setZero(values.size(), values.size());
    for (int q = 0; q < v.num_points(); ++q) {
      const double w = v.weights()(q);
      for (int a = 0; a < 2; ++a) {
        const int ra = values.row(0, a);
        for (int d = 0; d < 2; ++d) {
          const int rd = values.row(0, d);
          K.block(ra, rd, n, n) += w * (lambda * G[q].col(a) * G[q].col(d).transpose() +
                                        mu * G[q].col(d) * G[q].col(a).transpose());
          if (a == d) K.block(ra, rd, n, n) += w * mu * G[q] * G[q].transpose();
        }
        for (int i = 0; i < n; ++i) b(values.dofs()[ra + i]) += w * gravity(a) * v.bf()[q](i, 0);
      }
    }
    scatter(K, values.dofs(), entries);
  }
  Eigen::SparseMatrix<double> A(u.num_dofs(), u.num_dofs());
  A.setFromTriplets(entries.begin(), entries.end());

  fe::AffineConstraints<double> support(u.num_dofs());
  fe::constrain_normal_component(support, u, 0, {1, 2, 4});  // rollers: the block slides along the walls
  support.close();
  const fe::Vector<double> x = solve_hermitian(support, A, b);

  fe::Vector<double> exact(u.num_dofs());
  fe::interpolate(u, 0, [&R, lambda, mu](fe::PointsIn<double, 2> p, fe::MatrixOut<double> values) {
    for (Eigen::Index q = 0; q < p.cols(); ++q) {
      const double y = (R.transpose() * p.col(q))(1);  // the height in the frame of the block
      values.col(q) = R * Eigen::Vector2d(0, -(y - y * y / 2) / (lambda + 2 * mu));
    }
  }, exact);
  const double error = (x - exact).cwiseAbs().maxCoeff();
  int fixed_corners = 0;  // the two bottom corners, where two rollers meet: u = 0
  for (const fe::Index j : q2.boundary_dofs({1}))
    fixed_corners += support.is_constrained(u.dof(0, 0, j)) && support.is_constrained(u.dof(0, 1, j));
  cout << "constrained " << support.num_constrained() << ", corners fixed " << fixed_corners << ", error "
       << scientific(error) << "\n";
  check(support.num_constrained() == 27 && fixed_corners == 2 && error < 1e-13, "the rollers");
}

/// The load z + i z + conj(z)^3 of the plane (x, y) = z, as a vector: it turns with the quarter turn.
Eigen::Matrix<Complex, 2, 1> turning_load(double x, double y) {
  const Complex z(x, y), f = z + Complex(0, 1) * z + std::conj(z) * std::conj(z) * std::conj(z);
  return {f.real(), f.imag()};
}

/// The load conj(z) ((x, y) + (-y, x)), complex: f(R x) = exp(-i pi / 2) R f(x) for the quarter turn R.
Eigen::Matrix<Complex, 2, 1> mode_load(double x, double y) {
  const Complex s = std::conj(Complex(x, y));
  return {s * (x - y), s * (x + y)};
}

/// The largest difference between field 0 of two products (a vector field) at the DOFs of the first one, matched by
/// their points.
template <class Scalar>
double difference(const fe::ProductSpace<double, 2>& a, const fe::Vector<Scalar>& ua,
                  const fe::ProductSpace<double, 2>& b, const fe::Vector<Scalar>& ub) {
  const fe::PointMatrix<double, 2> pa = a.space(0).dof_points(), pb = b.space(0).dof_points();
  double largest = 0;
  for (fe::Index j = 0; j < pa.cols(); ++j)
    for (fe::Index k = 0; k < pb.cols(); ++k)
      if ((pa.col(j) - pb.col(k)).norm() < 1e-12)
        for (int c = 0; c < 2; ++c) largest = std::max(largest, std::abs(ua(a.dof(0, c, j)) - ub(b.dof(0, c, k))));
  return largest;
}

void rotating_sector() {
  cout << "--- 35.11 a sector that repeats by rotation\n";
  // The square [-1, 1]^2 and its quarter [0, 1]^2, with Q2 elements on 8 x 8 and 4 x 4 quadrangles.
  fe::Mesh<double, 2> whole = square(8, fe::Shape::quadrangle);
  whole.nodes() = (2 * whole.nodes().array() - 1).matrix();
  fe::Mesh<double, 2> quarter = square(4, fe::Shape::quadrangle);
  colour_sides(quarter);
  const fe::FunctionSpace<double, 2> w2(whole, fe::Family::Lagrange, 2), s2(quarter, fe::Family::Lagrange, 2);
  const fe::ProductSpace<double, 2> on_whole({{&w2, 2}}), w({{&s2, 2}});

  fe::Matrix<double> R(2, 2);
  R << 0, -1, 1, 0;  // the quarter turn, which takes the side y = 0 (colour 1) onto the side x = 0 (colour 4)
  const auto turn = [&R](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) { y = R * x; };
  fe::AffineConstraints<double> symmetric(w.num_dofs());
  fe::constrain_periodic(symmetric, w, 0, {1}, {4}, turn, R);  // u_j = R^T u_k: u(R x) = R u(x)
  fe::constrain_trace(symmetric, w, 0, fe::all_copies, {2, 3});  // u = 0 on the outer sides
  symmetric.close();
  fe::AffineConstraints<double> clamped(on_whole.num_dofs());
  fe::constrain_trace(clamped, on_whole, 0, fe::all_copies);
  clamped.close();

  const auto [A, b] = vector_laplace<double>(w, turning_load);
  const auto [A_whole, b_whole] = vector_laplace<double>(on_whole, turning_load);
  const fe::Vector<double> u = solve_hermitian(symmetric, A, b);
  const fe::Vector<double> u_whole = solve_hermitian(clamped, A_whole, b_whole);
  const double real_difference = difference(w, u, on_whole, u_whole);
  fe::Index centre = 0;  // the DOF at the centre (0, 0)
  while (s2.dof_points().col(centre).norm() != 0) ++centre;
  cout << "constrained " << symmetric.num_constrained() << " of " << w.num_dofs() << ", centre "
       << u(w.dof(0, 0, centre)) << " " << u(w.dof(0, 1, centre)) << ", difference with the whole square "
       << scientific(real_difference) << "\n";

  // The mode m = 1 of the four quarters: u(R x) = exp(-i pi / 2) R u(x), so the factor is exp(i pi / 2) = i.
  fe::AffineConstraints<Complex> mode(w.num_dofs());
  fe::constrain_periodic(mode, w, 0, {1}, {4}, turn, R, Complex(0, 1));
  fe::constrain_trace(mode, w, 0, fe::all_copies, {2, 3});
  mode.close();
  fe::AffineConstraints<Complex> clamped_mode(on_whole.num_dofs());
  fe::constrain_trace(clamped_mode, on_whole, 0, fe::all_copies);
  clamped_mode.close();
  const auto [Am, bm] = vector_laplace<Complex>(w, mode_load);
  const auto [Am_whole, bm_whole] = vector_laplace<Complex>(on_whole, mode_load);
  const fe::Vector<Complex> v = solve_hermitian<Complex>(mode, Am.cast<Complex>(), bm);
  const fe::Vector<Complex> v_whole = solve_hermitian<Complex>(clamped_mode, Am_whole.cast<Complex>(), bm_whole);
  const double complex_difference = difference(w, v, on_whole, v_whole);
  const int centre_constrained =
      int(mode.is_constrained(w.dof(0, 0, centre))) + int(mode.is_constrained(w.dof(0, 1, centre)));
  cout << "mode 1: constrained " << mode.num_constrained() << ", " << centre_constrained
       << " at the centre, difference with the whole square " << scientific(complex_difference) << "\n";
  check(symmetric.num_constrained() == 2 * 25 &&
            u(w.dof(0, 0, centre)) == 0 && u(w.dof(0, 1, centre)) == 0 && real_difference < 1e-13 &&
            mode.num_constrained() == 2 * 25 - 1 && centre_constrained == 1 && complex_difference < 1e-13,
        "the rotating sector");
}

}  // namespace

int main() {
  cout << std::boolalpha;
  try {
    field_overloads();
    slip_walls();
    roller();
    rotating_sector();
    numberings();
    vector_field();
    taylor_hood();
    mixed();
    elasticity();
    views();
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
