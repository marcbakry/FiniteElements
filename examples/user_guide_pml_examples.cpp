// Tutorial 9 of the guide (docs/tutorials/finite-elements/pml-lens.md), compiled and run: a plane wave through a lens,
// with perfectly matched layers (PMLs), for the Helmholtz equation and then for the curl-curl equation. The printed
// values are those quoted in the guide, and they are also checked, so that the ctest run fails if one changes. Built as
// the target fe_user_guide_pml_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_ASSEMBLY) and run by ctest as
// UserGuidePmlExamples. The blocks of the page, put together, are this program without its checks, with the header
// lens_mesh.hpp: when one changes, change the other too. The script pml_lens.geo makes a mesh of the same lens with
// Gmsh: the program takes the name of the mesh file as an optional argument. ctest runs it without argument, so that it
// does not need Gmsh.
#include <fe/fe.hpp>

#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "lens_mesh.hpp"

using C = std::complex<double>;
const double pi = 3.14159265358979323846;

/// The stretching of the layers of the given width around the unit square.
struct Pml {
  double k;       // the wavenumber
  double width;   // the width of the layers
  double sigma0;  // the absorption at the outer boundary

  /// s(x) = 1 + i sigma(x) / k, with sigma = 0 for 0 <= x <= 1 and a parabola in the layers.
  C stretch(double x) const {
    const double depth = std::max({0.0, -x, x - 1}) / width;  // from 0 to 1 across a layer
    return C(1, sigma0 * depth * depth / k);
  }
};

/// Assembles and solves a(u, v) = l(v) with u = 0, or u x n = 0 in H(curl), on the outer boundary.
template <class BilinearForm, class LinearForm>
fe::Vector<C> solve(const fe::FunctionSpace<double, 2>& V, const BilinearForm& a, const LinearForm& l) {
  fe::AffineConstraints<C> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V);
  constraints.close();
  Eigen::SparseMatrix<C> A;
  fe::Matrix<C> B;
  fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
  const Eigen::SparseLU<Eigen::SparseMatrix<C>> lu(A);  // complex symmetric, not Hermitian
  return fe::expand(constraints, lu.solve(B));
}

/// The scalar problem: the scattered field in Q_order.
fe::Vector<C> solve_helmholtz(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pml& pml) {
  const fe::Mesh<double, 2>& mesh = V.mesh();
  const double k = pml.k, contrast = k * k * (lens.index * lens.index - 1);  // k^2 (nu^2 - 1)
  // The matrix D = diag(s_y / s_x, s_x / s_y), column by column
  const auto stiffness = [pml](fe::PointsIn<double, 2> x, fe::MatrixOut<C> d) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const C sx = pml.stretch(x(0, q)), sy = pml.stretch(x(1, q));
      d(0, q) = sy / sx;
      d(3, q) = sx / sy;
    }
  };
  const auto mass = [pml, k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
    for (fe::Index q = 0; q < x.cols(); ++q) m(0, q) = -k * k * pml.stretch(x(0, q)) * pml.stretch(x(1, q));
  };
  const auto source = [k, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<C> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(0, q) = contrast * std::polar(1.0, k * x(0, q));
  };

  const int degree = 2 * V.orders()[0] + 2;
  auto a = fe::bilinear_form<C>(V, V, degree);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh, fe::tensor(stiffness))
      .add(fe::Operator::value, fe::Operator::value, mesh, mass)
      .add(fe::Operator::value, fe::Operator::value, mesh, C(-contrast), {glass});
  auto l = fe::linear_form<C>(V, degree);
  l.add(fe::Operator::value, mesh, source, {glass});
  return solve(V, a, l);
}

/// The vector problem: the scattered field in N1.
fe::Vector<C> solve_curl_curl(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pml& pml) {
  const fe::Mesh<double, 2>& mesh = V.mesh();
  const double k = pml.k, contrast = k * k * (lens.index * lens.index - 1);  // k^2 (nu^2 - 1)
  const auto stiffness = [pml](fe::PointsIn<double, 2> x, fe::MatrixOut<C> d) {
    for (fe::Index q = 0; q < x.cols(); ++q) d(0, q) = 1.0 / (pml.stretch(x(0, q)) * pml.stretch(x(1, q)));
  };
  // -k^2 D, with the matrix D = diag(s_y / s_x, s_x / s_y) of the scalar problem
  const auto mass = [pml, k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const C sx = pml.stretch(x(0, q)), sy = pml.stretch(x(1, q));
      m(0, q) = -k * k * sy / sx;
      m(3, q) = -k * k * sx / sy;
    }
  };
  const auto source = [k, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<C> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(1, q) = contrast * std::polar(1.0, k * x(0, q));  // along e_y
  };

  const int degree = 2 * V.orders()[0] + 4;
  auto a = fe::bilinear_form<C>(V, V, degree);
  a.add(fe::Operator::curl, fe::Operator::curl, mesh, stiffness)
      .add(fe::Operator::value, fe::Operator::value, mesh, fe::tensor(mass))
      .add(fe::Operator::value, fe::Operator::value, mesh, C(-contrast), {glass});
  auto l = fe::linear_form<C>(V, degree);
  l.add(fe::Operator::value, mesh, source, {glass});
  return solve(V, a, l);
}

/// The total field at the nodes of the mesh, one column per node: the scattered field x plus the incident wave.
fe::Matrix<C> total_field(const fe::FunctionSpace<double, 2>& V, const fe::Vector<C>& x, double k) {
  const fe::PointMatrix<double, 2>& nodes = V.mesh().nodes();
  fe::Matrix<C> u(V.value_size(), nodes.cols());
  u.real() = fe::node_values(V, x.real());
  u.imag() = fe::node_values(V, x.imag());
  for (fe::Index j = 0; j < nodes.cols(); ++j) u(u.rows() - 1, j) += std::polar(1.0, k * nodes(0, j));
  return u;
}

/// What the lens does: the modulus of the field at the point aimed at, and its largest value behind the lens.
struct Focus {
  double aimed = 0, peak = 0;
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
};

Focus find_focus(const fe::Mesh<double, 2>& mesh, const Lens& lens, const fe::Matrix<C>& u) {
  Focus result;
  for (fe::Index j = 0; j < u.cols(); ++j) {
    const Eigen::Vector2d x = mesh.nodes().col(j);
    const double modulus = u.col(j).norm();
    if ((x - Eigen::Vector2d(lens.focus, 0.5)).norm() < 1e-9) result.aimed = modulus;  // a node of the mesh
    if (x.x() > 0.5 && x.x() < 1 && x.y() > 0 && x.y() < 1 && modulus > result.peak) {
      result.peak = modulus;
      result.position = x;
    }
  }
  return result;
}

void write(const fe::Mesh<double, 2>& mesh, const std::string& file, const fe::Matrix<C>& u) {
  const fe::Matrix<double> real = u.real(), modulus = u.colwise().norm();
  fe::write_mesh(mesh, file, {{"real part", real}, {"modulus", modulus}});
}

/// Stops the program if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (ok) return;
  std::cerr << "user guide example failed: " << what << "\n";
  std::exit(1);
}

int main(int argc, char** argv) {
  const double wavelength = 0.1, k = 2 * pi / wavelength;
  const Lens lens;
  const int n = 20, order = 4;  // 20 x 20 cells of order 4 in the square

  // `rows` rows of cells in the layers, with the absorption that gives the reflection R at normal incidence
  const auto make_pml = [&](int rows, double R) {
    const double width = double(rows) / n;
    return Pml{k, width, -3 * std::log(R) / (2 * width)};
  };
  // The mesh of the function above, or that of a file given on the command line, such as the mesh made by Gmsh. Both
  // have layers of one wavelength, made of 2 rows of cells.
  const fe::Mesh<double, 2> mesh = argc > 1 ? fe::read_mesh<double, 2>(argv[1]) : lens_mesh(lens, n, 2, order);
  const Pml pml = make_pml(2, 1e-4);

  std::printf("Helmholtz\n");
  for (const int p : {4, 6, 8}) {
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, p);
    const fe::Matrix<C> u = total_field(V, solve_helmholtz(V, lens, pml), k);
    const Focus focus = find_focus(mesh, lens, u);
    std::printf("order %d, %lld DOFs: |u| = %.3f at (0.75, 0.5), largest %.3f at (%.3f, %.3f)\n", p,
                static_cast<long long>(V.num_dofs()), focus.aimed, focus.peak, focus.position.x(), focus.position.y());
    if (p == 8) write(mesh, "guide_lens_helmholtz.vtu", u);
    check(p == 4 || (std::abs(focus.aimed - 2.84) < 0.01 && std::abs(focus.position.x() - 0.75) < 0.03), "Helmholtz");
  }

  std::printf("Helmholtz at order 6, with other layers\n");
  for (const auto& [rows, R] : {std::pair(2, 1.0), std::pair(1, 1e-4), std::pair(2, 1e-4), std::pair(4, 1e-4)}) {
    const fe::Mesh<double, 2> other = lens_mesh(lens, n, rows, order);
    const fe::FunctionSpace<double, 2> V(other, fe::Family::Lagrange, 6);
    const Focus focus = find_focus(other, lens, total_field(V, solve_helmholtz(V, lens, make_pml(rows, R)), k));
    std::printf("rows of cells: %d, R = %g: |u| = %.4f at (0.75, 0.5)\n", rows, R, focus.aimed);
    check((std::abs(focus.aimed - 2.8325) < 0.002) == (R < 1), "the layers");
  }

  std::printf("curl-curl\n");
  for (const int p : {3, 5, 6}) {
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::N1, p);
    const fe::Matrix<C> E = total_field(V, solve_curl_curl(V, lens, pml), k);
    const Focus focus = find_focus(mesh, lens, E);
    std::printf("order %d, %lld DOFs: |E| = %.3f at (0.75, 0.5), largest %.3f at (%.3f, %.3f)\n", p,
                static_cast<long long>(V.num_dofs()), focus.aimed, focus.peak, focus.position.x(), focus.position.y());
    if (p == 6) write(mesh, "guide_lens_curl_curl.vtu", E);
    check(p == 3 || (std::abs(focus.aimed - 2.69) < 0.01 && std::abs(focus.position.x() - 0.75) < 0.03), "curl-curl");
  }
  return 0;
}
