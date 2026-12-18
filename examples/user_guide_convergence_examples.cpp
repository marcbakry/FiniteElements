// Every example of tutorials 3 to 8 of the guide (docs/tutorials/finite-elements/), compiled and run. Each problem is
// solved on a sequence of meshes, and the errors and the orders of convergence printed are those quoted in the guide.
// Each order is also checked, so that the ctest run fails if one changes. Built as the target
// fe_user_guide_convergence_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_ASSEMBLY) and run by ctest as
// UserGuideConvergenceExamples. When a snippet of the guide changes, change it here too.
#include <fe/fe.hpp>

#include <Eigen/LU>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::cout;

namespace {

const double pi = 3.14159265358979323846;
using Row = Eigen::Array<double, 1, Eigen::Dynamic>;  // one value per point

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

std::string fixed(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.2f", value);
  return buffer;
}

/// The unit square cut into k x k squares, kept as quadrangles or each cut into two triangles along its diagonal from
/// (i, j) to (i + 1, j + 1). Its sides have the colours 1 on y = 0, 2 on x = 1, 3 on y = 1 and 4 on
/// x = 0.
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
  return mesh;
}

/// The unit cube cut into k x k x k hexahedra, square(k, quadrangle) extruded along z. Its faces have the colours 1 on
/// x = 0, 2 on x = 1, 3 on y = 0, 4 on y = 1, 5 on z = 0 and 6 on z = 1.
fe::Mesh<double, 3> cube(int k) {
  fe::Mesh<double, 3> mesh = fe::extrude<3>(square(k, fe::Shape::quadrangle), Eigen::Vector3d(0, 0, 1), k);
  for (fe::Index f = 0; f < mesh.num_entities(2); ++f) {
    Eigen::Vector3d c = Eigen::Vector3d::Zero();  // the centre of the face
    const fe::Span<fe::Index> v = mesh.entity_vertices(2, f);
    for (const fe::Index vertex : v) c += mesh.nodes().col(vertex) / double(v.size());
    int color = fe::no_color;
    for (int axis = 0; axis < 3; ++axis) {
      if (c(axis) < 1e-12) color = 2 * axis + 1;
      if (c(axis) > 1 - 1e-12) color = 2 * axis + 2;
    }
    mesh.colors(2)(f) = color;
  }
  return mesh;
}

/// The errors of one kind, one per mesh.
struct Errors {
  std::string name;
  std::vector<double> values;
};

/// Prints the errors on each mesh with the order of convergence between a mesh and the one before, log2 of the ratio
/// of the errors since h is halved, and returns the orders on the two finest meshes, one per kind of error.
std::vector<double> report(const std::vector<int>& sizes, const std::vector<Errors>& errors) {
  std::vector<double> orders(errors.size(), 0.0);
  for (std::size_t m = 0; m < sizes.size(); ++m) {
    cout << "  k = " << sizes[m] << ":";
    for (std::size_t e = 0; e < errors.size(); ++e) {
      cout << (e ? "," : "") << " " << errors[e].name << " " << scientific(errors[e].values[m]);
      if (m > 0) {
        orders[e] = std::log2(errors[e].values[m - 1] / errors[e].values[m]);
        cout << " (order " << fixed(orders[e]) << ")";
      }
    }
    cout << "\n";
  }
  return orders;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 3, docs/tutorials/finite-elements/poisson.md: Poisson
// ---------------------------------------------------------------------------------------------------------------------

void poisson() {
  cout << "\n--- 38.2 Poisson ---\n";
  // u = exp(x) sin(pi y), f = -laplacian(u) = (pi^2 - 1) u, and du/dn = u on the side x = 1
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().exp() * (pi * x.row(1).array()).sin();
  };
  const auto gradient = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    g.row(0) = x.row(0).array().exp() * (pi * x.row(1).array()).sin();
    g.row(1) = pi * x.row(0).array().exp() * (pi * x.row(1).array()).cos();
  };
  const auto source = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    exact(x, f);
    f *= pi * pi - 1;
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  for (const int p : {1, 2}) {
    Errors l2_errors{"L2", {}}, h1_errors{"H1", {}};
    for (const int k : sizes) {
      const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);       // k = 4, 8, 16 and 32
      const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
      const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, p);  // p = 1 and 2

      auto a = fe::bilinear_form<double>(V, V, 2 * p + 2);
      a.add(fe::Operator::grad, fe::Operator::grad, mesh);
      auto l = fe::linear_form<double>(V, 2 * p + 2);
      l.add(fe::Operator::value, mesh, source).add(fe::Operator::value, gamma, exact, {2});  // du/dn = u on x = 1

      fe::AffineConstraints<double> constraints(V.num_dofs());
      fe::constrain_trace(constraints, V, exact, {1, 3, 4});  // u on the other sides
      constraints.close();
      Eigen::SparseMatrix<double> A;
      fe::Matrix<double> B;
      fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
      const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
      const fe::Vector<double> u = fe::expand(constraints, ldlt.solve(B));

      const double l2 = fe::error_norm(V, u, fe::Operator::value, mesh, exact, 2 * p + 4);
      const double h1 = fe::error_norm(V, u, fe::Operator::grad, mesh, gradient, 2 * p + 4);
      l2_errors.values.push_back(l2);
      h1_errors.values.push_back(h1);
    }
    cout << "P" << p << ":\n";
    const std::vector<double> orders = report(sizes, {l2_errors, h1_errors});
    check(std::abs(orders[0] - (p + 1)) < 0.05 && std::abs(orders[1] - p) < 0.05, "Poisson orders");
  }
}

/// The second part of tutorial 3: -div(K grad u) = 1 with a matrix K that varies in the square, and no exact solution.
void variable_conductivity() {
  cout << "\n--- 38.2 Poisson, with a variable matrix-valued coefficient ---\n";
  // K = 10 along the fibres and 1 across them; the fibres turn from horizontal on x = 0 to vertical on x = 1
  const auto conductivity = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> k) {  // k: 4 rows, K column by column
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const double theta = pi / 2 * x(0, q);
      const Eigen::Vector2d t(std::cos(theta), std::sin(theta));  // the direction of the fibres
      const Eigen::Matrix2d K = 10 * t * t.transpose() + (Eigen::Matrix2d::Identity() - t * t.transpose());
      k.col(q) = K.reshaped();
    }
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  std::vector<double> integrals;
  for (const int k : sizes) {
    const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);  // k = 4, 8, 16 and 32
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);

    auto a = fe::bilinear_form<double>(V, V, 6);
    a.add(fe::Operator::grad, fe::Operator::grad, mesh, fe::tensor(conductivity));
    auto l = fe::linear_form<double>(V, 6);
    l.add(fe::Operator::value, mesh, 1.0);  // f = 1; nothing for K grad u . n = 0 on x = 1

    fe::AffineConstraints<double> constraints(V.num_dofs());
    fe::constrain_trace(constraints, V, {1, 3, 4});  // u = 0 on the other sides
    constraints.close();
    Eigen::SparseMatrix<double> A;
    fe::Matrix<double> B;
    fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
    const fe::Vector<double> free = ldlt.solve(B);
    const fe::Vector<double> u = fe::expand(constraints, free);

    const double integral = B.col(0).dot(free);  // the integral of f u, here that of u
    const fe::Matrix<double> at_nodes = fe::node_values(V, u);
    fe::write_mesh(mesh, "guide_fibres_" + std::to_string(k) + ".vtu", {{"u", at_nodes}});

    check(ldlt.info() == Eigen::Success, "the matrix of the variable conductivity is positive definite");
    // The values at (0.5, 0.25) and (0.5, 0.75): node i + (k + 1) j is (i / k, j / k)
    const double below = at_nodes(0, k / 2 + (k + 1) * (k / 4)), above = at_nodes(0, k / 2 + (k + 1) * (3 * k / 4));
    char line[128];
    std::snprintf(line, sizeof line, "  k = %d: integral of u %.8f", k, integral);
    cout << line;
    if (!integrals.empty()) cout << ", increase " << scientific(integral - integrals.back());
    cout << "; u(0.5, 0.25) = " << below << ", u(0.5, 0.75) = " << above << "\n";
    check(below > 1.3 * above, "the fibres break the symmetry about y = 1/2");
    integrals.push_back(integral);
  }
  // The meshes are nested, so the integral increases with k. The increases fall by 5.7 then 7.7 here, and by 10.1 and
  // 12.6 up to k = 128, towards 2^4 = 16.
  for (std::size_t m = 1; m < integrals.size(); ++m) {
    check(integrals[m] > integrals[m - 1], "the integral of u increases");
    if (m > 1)
      check(integrals[m - 1] - integrals[m - 2] > 5 * (integrals[m] - integrals[m - 1]), "the integral of u converges");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 4, docs/tutorials/finite-elements/helmholtz-floquet-bloch.md: Helmholtz with Floquet-Bloch periodicity
// ---------------------------------------------------------------------------------------------------------------------

void helmholtz() {
  cout << "\n--- 38.3 Helmholtz with Floquet-Bloch periodicity ---\n";
  using C = std::complex<double>;
  const double kappa = 6, kx = kappa * std::cos(pi / 3), ky = kappa * std::sin(pi / 3);
  // The plane wave u = exp(i (kx x + ky y)), with kx^2 + ky^2 = kappa^2
  const auto wave = [kx, ky](fe::PointsIn<double, 2> x, fe::MatrixOut<C> u) {
    for (fe::Index q = 0; q < x.cols(); ++q) u(0, q) = std::polar(1.0, kx * x(0, q) + ky * x(1, q));
  };
  // The impedance condition du/dn - i kappa u = g on y = 1, where du/dn = i ky u
  const auto impedance = [wave, kappa, ky](fe::PointsIn<double, 2> x, fe::MatrixOut<C> g) {
    wave(x, g);
    g *= C(0, ky - kappa);
  };
  // The flux du/dn = h on y = 0, where du/dn = -i ky u
  const auto incident = [wave, ky](fe::PointsIn<double, 2> x, fe::MatrixOut<C> h) {
    wave(x, h);
    h *= C(0, -ky);
  };
  const auto shift = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> y) {
    y = x;
    y.row(0).array() -= 1;  // x = 1 onto x = 0
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  Errors l2_errors{"L2", {}};
  for (const int k : sizes) {
    const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);
    const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);

    // grad u . grad v - kappa^2 u v in the cell, and - i kappa u v on y = 1
    auto a = fe::bilinear_form<C>(V, V, 6);
    a.add(fe::Operator::grad, fe::Operator::grad, mesh)
        .add(fe::Operator::value, fe::Operator::value, mesh, C(-kappa * kappa))
        .add(fe::Operator::value, fe::Operator::value, gamma, C(0, -kappa), {3});
    auto l = fe::linear_form<C>(V, 6);
    l.add(fe::Operator::value, gamma, impedance, {3}).add(fe::Operator::value, gamma, incident, {1});

    // u(1, y) = exp(i kx) u(0, y)
    fe::AffineConstraints<C> bloch(V.num_dofs());
    fe::constrain_periodic(bloch, V, {2}, {4}, shift, std::polar(1.0, kx));
    bloch.close();

    Eigen::SparseMatrix<C> A;
    fe::Matrix<C> B;
    fe::assemble(a, l, bloch, fe::ConstraintMethod::elimination, A, B);
    const Eigen::SparseLU<Eigen::SparseMatrix<C>> lu(A);  // complex symmetric, not Hermitian
    fe::Matrix<C> X = lu.solve(B);
    fe::distribute(bloch, X);  // the DOFs on x = 1 from their partners on x = 0

    const double l2 = fe::error_norm(V, X.col(0), fe::Operator::value, mesh, wave, 8);  // the complex u_h, without copy
    l2_errors.values.push_back(l2);
  }
  cout << "P2, kappa = 6:\n";
  const std::vector<double> orders = report(sizes, {l2_errors});
  check(std::abs(orders[0] - 3) < 0.1, "Helmholtz order");  // still above 3: the error of the phase
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 5, docs/tutorials/finite-elements/stokes.md: Stokes, as one matrix and as blocks
// ---------------------------------------------------------------------------------------------------------------------

void stokes() {
  cout << "\n--- 38.4 Stokes ---\n";
  // u = (pi sin^2(pi x) sin(2 pi y), -pi sin(2 pi x) sin^2(pi y)), zero on the boundary and divergence-free, and
  // p = cos(pi x) cos(pi y); f = -laplacian(u) + grad p
  const auto velocity = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    const Row sx = (pi * x.row(0).array()).sin(), sy = (pi * x.row(1).array()).sin();
    u.row(0) = pi * sx.square() * (2 * pi * x.row(1).array()).sin();
    u.row(1) = -pi * (2 * pi * x.row(0).array()).sin() * sy.square();
  };
  const auto pressure = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> p) {
    p.row(0) = (pi * x.row(0).array()).cos() * (pi * x.row(1).array()).cos();
  };
  const auto force = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    const Row s2x = (2 * pi * x.row(0).array()).sin(), s2y = (2 * pi * x.row(1).array()).sin();
    const Row c2x = (2 * pi * x.row(0).array()).cos(), c2y = (2 * pi * x.row(1).array()).cos();
    const Row sx = (pi * x.row(0).array()).sin(), sy = (pi * x.row(1).array()).sin();
    const Row cx = (pi * x.row(0).array()).cos(), cy = (pi * x.row(1).array()).cos();
    f.row(0) = -2 * pi * pi * pi * s2y * (2 * c2x - 1) - pi * sx * cy;
    f.row(1) = 2 * pi * pi * pi * s2x * (2 * c2y - 1) - pi * cx * sy;
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  Errors u_errors{"u", {}}, p_errors{"p", {}};
  std::vector<int> iterations;
  double gap = 0;  // the largest difference between the two solutions
  for (const int k : sizes) {
    const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);
    const fe::FunctionSpace<double, 2> p2(mesh, fe::Family::Lagrange, 2), p1(mesh, fe::Family::Lagrange, 1);
    const fe::ProductSpace<double, 2> th({{&p2, 2}, {&p1, 1}});  // field 0: the velocity; field 1: the pressure

    // grad u : grad v - p div v - q div u = f . v
    auto a = fe::bilinear_form<double>(th, th, 6);
    a.add(0, fe::Operator::grad, 0, fe::Operator::grad, mesh)
        .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
        .add(1, fe::Operator::value, 0, fe::Operator::div, mesh, -1.0);
    auto l = fe::linear_form<double>(th, 6);
    l.add(0, fe::Operator::value, mesh, force);

    // u = 0 on the boundary, and p exact at its first DOF, the corner (0, 0)
    fe::AffineConstraints<double> constraints(th.num_dofs());
    fe::constrain_trace(constraints, th, 0, fe::all_copies);
    const Eigen::Vector2d corner = p1.dof_points().col(0);
    constraints.constrain(th.dof(1, 0, 0), std::cos(pi * corner.x()) * std::cos(pi * corner.y()));
    constraints.close();

    // One matrix, for a direct solver
    Eigen::SparseMatrix<double> A;
    fe::Matrix<double> B;
    fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
    const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
    const fe::Vector<double> x = fe::expand(constraints, lu.solve(B));

    // The blocks, for the conjugate gradient on the Schur complement S = D K^-1 G of the pressure, where K is the block
    // of the velocity, G that of the gradient (velocity rows, pressure columns) and D that of the divergence. The
    // mass matrix Q of the pressure, block (1, 1) of a second form, is the preconditioner.
    std::vector<Eigen::SparseMatrix<double>> blocks;
    fe::Matrix<double> F;
    fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, blocks, F);
    auto mass = fe::bilinear_form<double>(th, th, 2);
    mass.add(1, fe::Operator::value, 1, fe::Operator::value, mesh);
    std::vector<Eigen::SparseMatrix<double>> mass_blocks;
    fe::assemble(mass, constraints, fe::ConstraintMethod::reduction, mass_blocks);
    const Eigen::SparseMatrix<double>&K = blocks[0], &G = blocks[1], &D = blocks[2];
    const fe::Index nu = K.rows(), np = D.rows();
    const fe::Vector<double> f = F.col(0).head(nu), g = F.col(0).tail(np);
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> velocity_solver(K), Q(mass_blocks[3]);
    fe::Vector<double> p = fe::Vector<double>::Zero(np);
    fe::Vector<double> r = D * velocity_solver.solve(f) - g;  // S p = D K^-1 f - g, with p = 0 first
    fe::Vector<double> z = Q.solve(r), d = z;
    double rz = r.dot(z);
    const double stop = 1e-24 * r.squaredNorm();
    int steps = 0;
    while (r.squaredNorm() > stop) {
      const fe::Vector<double> Sd = D * velocity_solver.solve(G * d);
      const double alpha = rz / d.dot(Sd);
      p += alpha * d;
      r -= alpha * Sd;
      z = Q.solve(r);
      const double next = r.dot(z);
      d = z + (next / rz) * d;
      rz = next;
      ++steps;
    }
    fe::Vector<double> free(nu + np);
    free << velocity_solver.solve(f - G * p), p;  // the velocity from the first equation
    const fe::Vector<double> y = fe::expand(constraints, free);

    iterations.push_back(steps);
    gap = std::max(gap, (x - y).cwiseAbs().maxCoeff());
    const double u_l2 = fe::error_norm(th, x, 0, fe::Operator::value, mesh, velocity, 8);
    const double p_l2 = fe::error_norm(th, x, 1, fe::Operator::value, mesh, pressure, 8);
    u_errors.values.push_back(u_l2);
    p_errors.values.push_back(p_l2);
  }
  cout << "Taylor-Hood P2-P1, L2 errors:\n";
  const std::vector<double> orders = report(sizes, {u_errors, p_errors});
  cout << "blocks: conjugate gradient in";
  for (const int steps : iterations) cout << " " << steps;
  cout << " iterations, largest difference with the matrix " << scientific(gap) << "\n";
  check(std::abs(orders[0] - 3) < 0.05 && std::abs(orders[1] - 2) < 0.1, "Stokes orders");
  check(gap < 1e-8, "Stokes blocks");
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 6, docs/tutorials/finite-elements/anisotropic-elasticity.md: anisotropic elasticity
// ---------------------------------------------------------------------------------------------------------------------

/// The stiffness in Voigt notation (xx, yy, zz, yz, xz, xy, with the engineering shear strains) of an orthotropic
/// material whose axes are x, y and z: the inverse of its compliance, from the Young moduli E = (E_x, E_y, E_z), the
/// Poisson ratios nu = (nu_yz, nu_xz, nu_xy) and the shear moduli G = (G_yz, G_xz, G_xy).
fe::Matrix<double> orthotropic(const Eigen::Vector3d& E, const Eigen::Vector3d& nu, const Eigen::Vector3d& G) {
  fe::Matrix<double> S = fe::Matrix<double>::Zero(6, 6);  // the compliance
  for (int i = 0; i < 3; ++i) {
    S(i, i) = 1 / E(i);
    S(i + 3, i + 3) = 1 / G(i);
  }
  S(1, 2) = S(2, 1) = -nu(0) / E(1);
  S(0, 2) = S(2, 0) = -nu(1) / E(0);
  S(0, 1) = S(1, 0) = -nu(2) / E(0);
  return S.inverse();
}

void elasticity() {
  cout << "\n--- 38.5 Anisotropic elasticity ---\n";
  const fe::Matrix<double> C = orthotropic({10, 5, 2}, {0.25, 0.3, 0.2}, {1.5, 2, 3});
  // u = (x^2 + y^2, y^2 + z^2, z^2 + x^2), whose strain in Voigt notation is eps = E x with E below, so the stress
  // sigma = C E x is linear and f = -div(sigma) is constant
  const auto exact = [](fe::PointsIn<double, 3> x, fe::MatrixOut<double> u) {
    const Row x2 = x.row(0).array().square(), y2 = x.row(1).array().square(), z2 = x.row(2).array().square();
    u.row(0) = x2 + y2;
    u.row(1) = y2 + z2;
    u.row(2) = z2 + x2;
  };
  fe::Matrix<double> E(6, 3);
  E << 2, 0, 0,  // xx
      0, 2, 0,   // yy
      0, 0, 2,   // zz
      0, 0, 2,   // yz
      2, 0, 0,   // xz
      0, 2, 0;   // xy
  const fe::Matrix<double> CE = C * E;  // the derivatives of the stress: d sigma_I / d x_j = CE(I, j)
  fe::Matrix<double> f(3, 1);           // -div(sigma), with the rows of sigma in the order of Voigt
  f << -(CE(0, 0) + CE(5, 1) + CE(4, 2)), -(CE(5, 0) + CE(1, 1) + CE(3, 2)), -(CE(4, 0) + CE(3, 1) + CE(2, 2));
  // The traction sigma n on a face of normal n
  const auto traction = [CE](const Eigen::Vector3d& n) {
    return [CE, n](fe::PointsIn<double, 3> x, fe::MatrixOut<double> t) {
      for (fe::Index q = 0; q < x.cols(); ++q) {
        const Eigen::Matrix<double, 6, 1> s = CE * x.col(q);
        Eigen::Matrix3d sigma;
        sigma << s(0), s(5), s(4), s(5), s(1), s(3), s(4), s(3), s(2);
        t.col(q) = sigma * n;
      }
    };
  };

  fe::AssemblyOptions parallel;
  parallel.threads = 0;  // every hardware thread
  const std::vector<int> sizes = {2, 4, 8};
  Errors l2{"L2", {}};
  double q2_error = 0;
  // Q1 on k x k x k hexahedra, then Q2 on 2 x 2 x 2 hexahedra, in which the solution is exact
  const std::vector<std::pair<int, int>> runs = {{1, 2}, {1, 4}, {1, 8}, {2, 2}};
  for (const auto& [order, k] : runs) {
    const fe::Mesh<double, 3> solid = cube(k);  // k = 2, 4 and 8
    const fe::DerivedMesh<double, 2, 3> skin = fe::boundary(solid);
    const fe::FunctionSpace<double, 3> q(solid, fe::Family::Lagrange, order);  // Q1, then Q2
    const fe::ProductSpace<double, 3> u({{&q, 3}}, fe::Numbering::by_node);

    auto a = fe::bilinear_form<double>(u, u, 2 * order);
    a.add(0, fe::Operator::symmetric_gradient, 0, fe::Operator::symmetric_gradient, solid, C);
    auto l = fe::linear_form<double>(u, 2 * order);
    l.add(0, fe::Operator::value, solid, f)  // f: a constant matrix of 3 rows
        .add(0, fe::Operator::value, skin, traction({1, 0, 0}), {2})
        .add(0, fe::Operator::value, skin, traction({0, -1, 0}), {3})
        .add(0, fe::Operator::value, skin, traction({0, 1, 0}), {4})
        .add(0, fe::Operator::value, skin, traction({0, 0, -1}), {5})
        .add(0, fe::Operator::value, skin, traction({0, 0, 1}), {6});

    fe::AffineConstraints<double> constraints(u.num_dofs());
    fe::constrain_trace(constraints, u, 0, fe::all_copies, exact, {1});  // u given on x = 0
    constraints.close();
    Eigen::SparseMatrix<double> A;
    fe::Matrix<double> B;
    fe::assemble(a, l, constraints, fe::ConstraintMethod::elimination, A, B, parallel);
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(A);
    fe::Matrix<double> X = ldlt.solve(B);
    fe::distribute(constraints, X);

    const double error = fe::error_norm(u, X.col(0), 0, fe::Operator::value, solid, exact, 2 * order + 2);
    if (order == 1)
      l2.values.push_back(error);
    else
      q2_error = error;
  }
  cout << "Q1, L2 errors:\n";
  const std::vector<double> orders = report(sizes, {l2});
  cout << "Q2 on 2 x 2 x 2 hexahedra: L2 error " << scientific(q2_error) << "\n";
  check(std::abs(orders[0] - 2) < 0.05, "elasticity order");
  check(q2_error < 1e-12, "elasticity in Q2");
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 7, docs/tutorials/finite-elements/mixed-poisson.md: mixed Poisson
// ---------------------------------------------------------------------------------------------------------------------

void mixed_poisson() {
  cout << "\n--- 38.6 Mixed Poisson ---\n";
  // u = exp(x) sin(pi y) as in tutorial 3, sigma = -grad u and div sigma = f = (pi^2 - 1) u, with u given on the
  // whole boundary
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().exp() * (pi * x.row(1).array()).sin();
  };
  const auto flux = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> s) {
    s.row(0) = -x.row(0).array().exp() * (pi * x.row(1).array()).sin();
    s.row(1) = -pi * x.row(0).array().exp() * (pi * x.row(1).array()).cos();
  };
  const auto source = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    exact(x, f);
    f *= pi * pi - 1;
  };
  const auto minus_exact = [exact](fe::PointsIn<double, 2> x, fe::MatrixOut<double> g) {
    exact(x, g);
    g = -g;
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  Errors sigma_errors{"sigma", {}}, u_errors{"u", {}};
  fe::SpaceOptions piola;
  piola.l2_piola = true;
  for (const int k : sizes) {
    const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);
    const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
    const fe::FunctionSpace<double, 2> rt(mesh, fe::Family::RT, 1), dg(mesh, fe::Family::DG, 1, piola);
    const fe::ProductSpace<double, 2> mixed({{&rt}, {&dg}});  // field 0: sigma; field 1: u

    // (sigma, tau) - (u, div tau) = -<u_D, tau . n> and (div sigma, v) = (f, v)
    auto a = fe::bilinear_form<double>(mixed, mixed, 6);
    a.add(0, fe::Operator::value, 0, fe::Operator::value, mesh)
        .add(0, fe::Operator::div, 1, fe::Operator::value, mesh, -1.0)
        .add(1, fe::Operator::value, 0, fe::Operator::div, mesh);
    auto l = fe::linear_form<double>(mixed, 6);
    l.add(1, fe::Operator::value, mesh, source).add(0, fe::Operator::normal_component, gamma, minus_exact);

    Eigen::SparseMatrix<double> A;
    fe::Matrix<double> B;
    fe::assemble(a, l, A, B);
    const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
    const fe::Vector<double> x = lu.solve(B);

    const double sigma_l2 = fe::error_norm(mixed, x, 0, fe::Operator::value, mesh, flux, 8);
    const double u_l2 = fe::error_norm(mixed, x, 1, fe::Operator::value, mesh, exact, 8);
    sigma_errors.values.push_back(sigma_l2);
    u_errors.values.push_back(u_l2);
  }
  cout << "RT1 x DG1, L2 errors:\n";
  const std::vector<double> orders = report(sizes, {sigma_errors, u_errors});
  check(std::abs(orders[0] - 2) < 0.05 && std::abs(orders[1] - 2) < 0.05, "mixed Poisson orders");
}

// ---------------------------------------------------------------------------------------------------------------------
// Tutorial 8, docs/tutorials/finite-elements/boundary-multiplier.md: a multiplier on the boundary
// ---------------------------------------------------------------------------------------------------------------------

void multiplier() {
  cout << "\n--- 38.7 A multiplier on the boundary ---\n";
  // u = x^2 y^2 + sin(pi x) sin(pi y), whose normal derivative is continuous at the corners, and lambda = -du/dn
  const auto exact = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> u) {
    u.row(0) = x.row(0).array().square() * x.row(1).array().square() +
               (pi * x.row(0).array()).sin() * (pi * x.row(1).array()).sin();
  };
  const auto source = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> f) {
    f.row(0) = 2 * pi * pi * (pi * x.row(0).array()).sin() * (pi * x.row(1).array()).sin() -
               2 * (x.row(0).array().square() + x.row(1).array().square());
  };
  const auto lambda = [](fe::PointsIn<double, 2> x, fe::MatrixOut<double> m) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const double a = x(0, q), b = x(1, q);
      const Eigen::Vector2d grad(2 * a * b * b + pi * std::cos(pi * a) * std::sin(pi * b),
                                 2 * a * a * b + pi * std::sin(pi * a) * std::cos(pi * b));
      Eigen::Vector2d n = Eigen::Vector2d::Zero();  // the outward normal of the side of the point
      if (a < 1e-12) n.x() = -1;
      if (a > 1 - 1e-12) n.x() = 1;
      if (b < 1e-12) n.y() = -1;
      if (b > 1 - 1e-12) n.y() = 1;
      m(0, q) = -grad.dot(n);
    }
  };

  const std::vector<int> sizes = {4, 8, 16, 32};
  Errors u_errors{"u", {}}, lambda_errors{"lambda", {}};
  for (const int k : sizes) {
    const fe::Mesh<double, 2> mesh = square(k, fe::Shape::triangle);
    const fe::DerivedMesh<double, 1, 2> gamma = fe::boundary(mesh);
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);
    const fe::FunctionSpace<double, 1, 2> M(gamma.mesh, fe::Family::Lagrange, 2);  // the trace of V
    fe::System<double, 2> system;
    system.add(V);
    system.add(M);

    // grad u . grad v + <lambda, v> = (f, v) and <mu, u> = <mu, u_D>
    auto a = fe::bilinear_form<double>(V, V, 6);
    a.add(fe::Operator::grad, fe::Operator::grad, mesh);
    auto b = fe::bilinear_form<double>(M, V, 4);
    b.add(fe::Operator::value, fe::Operator::value, gamma);
    auto bt = fe::bilinear_form<double>(V, M, 4);
    bt.add(fe::Operator::value, fe::Operator::value, gamma);
    auto f = fe::linear_form<double>(V, 6);
    f.add(fe::Operator::value, mesh, source);
    auto g = fe::linear_form<double>(M, 6);
    g.add(fe::Operator::value, gamma, exact);

    Eigen::SparseMatrix<double> A;
    fe::Matrix<double> B;
    fe::assemble(system, {a, b, bt}, {f, g}, A, B);
    const Eigen::SparseLU<Eigen::SparseMatrix<double>> lu(A);
    const fe::Vector<double> x = lu.solve(B);

    const double u_l2 = fe::error_norm(V, x.segment(system.offset(0), system.size(0)), fe::Operator::value, mesh,
                                       exact, 8);
    const double lambda_l2 = fe::error_norm(M, x.segment(system.offset(1), system.size(1)), fe::Operator::value,
                                            gamma.mesh, lambda, 8);  // on the mesh where M lives
    u_errors.values.push_back(u_l2);
    lambda_errors.values.push_back(lambda_l2);
  }
  cout << "P2 and its trace, L2 errors:\n";
  const std::vector<double> orders = report(sizes, {u_errors, lambda_errors});
  check(std::abs(orders[0] - 3) < 0.05 && std::abs(orders[1] - 2) < 0.05, "multiplier orders");
}

}  // namespace

int main() {
  try {
    poisson();
    variable_conductivity();
    helmholtz();
    stokes();
    elasticity();
    mixed_poisson();
    multiplier();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  cout << "\nall convergence examples passed\n";
  return 0;
}
