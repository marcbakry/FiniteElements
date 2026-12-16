// Tests of the operators on meshes of high order with few cells, and on surfaces with edges: cubes, spheres of 8 and 32
// triangles and of 6 quadrangles, circles of 4 and 8 lines, of order 1 to 4, with spaces of matching orders. The large
// cells exercise the rules of the touching pairs, the differences x - y through the shared edges and vertices and the
// Jacobians far more than the small ones of refined meshes.
// - On any closed surface, Gauss's lemma (1/2 I + K) 1 = 0 holds exactly, and so does (1/2 I + K) u = 0 for the rigid
//   motions u of elastostatics and of Stokes flow: what is left is the error of the rules alone.
// - The eigenvalues of the operators on the sphere and the circle converge with the order on a fixed mesh.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

/// Finer rules, for the accuracy that the high orders reach.
BemQuadrature fine_rules() {
  BemQuadrature q;
  q.degree = 10;
  q.near_degree = 14;
  q.singular_order = {8, 8, 8};
  return q;
}

/// The worst error of the eigenvalues of V, K and W of Laplace on the unit sphere for Y_0 = 1 and Y_1 = z, by the
/// Rayleigh quotients of their interpolants in the Lagrange space of order `order` on `mesh`.
template <class T>
double sphere_error(const Mesh<T, 2, 3>& mesh, int order, const BemQuadrature& quadrature) {
  const BemModel<T, 3, Medium<T>> model({Medium<T>::other(0), Medium<T>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<T, 2, 3> space(mesh, Family::Lagrange, order);
  constexpr auto val = Operator::value, curl = Operator::curlS;
  auto V = boundary_operator<T>(model, {{&space}}, quadrature), K = boundary_operator<T>(model, {{&space}}, quadrature),
       W = boundary_operator<T>(model, {{&space}}, quadrature), M = boundary_operator<T>(model, {{&space}});
  V.add(0, val, 0, val, Side::inside, laplace());
  K.add(0, val, 0, val, Side::inside, laplace(KernelPart::normal_y));
  W.add(0, curl, 0, curl, Side::inside, laplace());
  M.add_local(0, val, 0, val);
  MatrixOptions options;
  options.threads = 8;
  Matrix<T> v, k, w, m;
  assemble(V, v, options);
  assemble(K, k, options);
  assemble(W, w, options);
  assemble(M, m);
  const auto quotient = [&](const Matrix<T>& a, const Vector<T>& u) { return double(u.dot(a * u) / u.dot(m * u)); };
  const Vector<T> one = Vector<T>::Ones(space.num_dofs());
  const Vector<T> z = test::interpolate(space, [](const Eigen::Matrix<T, 3, 1>& x) { return x(2); });
  double worst = 0;
  for (const double e : {quotient(v, one) - 1, quotient(v, z) - 1.0 / 3, quotient(k, one) + 0.5, quotient(k, z) + 1.0 / 6,
                         quotient(w, one), quotient(w, z) - 2.0 / 3})
    worst = std::max(worst, std::abs(e));
  return worst;
}

/// The residual of Gauss's lemma, |(1/2 M + K) 1| / |1/2 M 1|, for the double layer K of Laplace and its adjoint (whose
/// rows, summed, satisfy it), with functions of order `order`: the larger of the two.
template <class T>
double gauss_residual(const Mesh<T, 2, 3>& mesh, int order, const BemQuadrature& quadrature) {
  const BemModel<T, 3, Medium<T>> model({Medium<T>::other(0), Medium<T>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<T, 2, 3> space(mesh, Family::Lagrange, order);
  constexpr auto val = Operator::value;
  const Vector<T> one = Vector<T>::Ones(space.num_dofs());
  auto M = boundary_operator<T>(model, {{&space}});
  M.add_local(0, val, 0, val, T(0.5));
  Matrix<T> m, k;
  assemble(M, m);
  double worst = 0;
  for (const KernelPart part : {KernelPart::normal_y, KernelPart::normal_x}) {
    auto K = boundary_operator<T>(model, {{&space}}, quadrature);
    K.add(0, val, 0, val, Side::inside, laplace(part)).add_local(0, val, 0, val, T(0.5));
    MatrixOptions options;
    options.threads = 8;
    k.resize(0, 0);
    assemble(K, k, options);
    if (part == KernelPart::normal_x) k.transposeInPlace();
    worst = std::max(worst, double((k * one).norm() / (m * one).norm()));
  }
  return worst;
}

/// The same for the six rigid motions and the double layer of a tensor kernel, with 3 copies of the Lagrange space of
/// the order of the cells, which holds them exactly.
template <class Family_>
double rigid_residual(const Mesh<double, 2, 3>& mesh, const Medium<double>& medium, Family_&& family,
                      const BemQuadrature& quadrature) {
  const BemModel<double, 3, Medium<double>> model({medium, Medium<double>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, mesh.cell_orders(0)[0]);
  auto K = boundary_operator<double>(model, {{&space, 3}}, quadrature), M = boundary_operator<double>(model, {{&space, 3}});
  K.add(0, Operator::value, 0, Operator::value, Side::inside, family(KernelPart::normal_y));
  K.add_local(0, Operator::value, 0, Operator::value, 0.5);
  M.add_local(0, Operator::value, 0, Operator::value, 0.5);
  MatrixOptions options;
  options.threads = 8;
  Matrix<double> k, m;
  assemble(K, k, options);
  assemble(M, m);
  const PointMatrix<double, 3> x = space.dof_points();
  const Index n = space.num_dofs();
  double worst = 0;
  for (int motion = 0; motion < 6; ++motion) {
    const Eigen::Vector3d e = Eigen::Vector3d::Unit(motion % 3);
    Vector<double> u(3 * n);
    for (Index i = 0; i < n; ++i) {
      const Eigen::Vector3d at = motion < 3 ? e : Eigen::Vector3d(e.cross(Eigen::Vector3d(x.col(i))));
      for (int c = 0; c < 3; ++c) u(c * n + i) = at(c);
    }
    worst = std::max(worst, (k * u).norm() / (m * u).norm());
  }
  return worst;
}

TEST(BemHighOrder, GaussLemma) {
  // At the default rules and at finer ones. Rules that take the double layer for a weak singularity between two cells
  // that meet at an angle leave 2.6e-2 on the cube, and 5e-3 with 12 points per direction.
  const auto expect = [](const char* name, const Mesh<double, 2, 3>& mesh, int order, double bound, double fine) {
    const double at_default = gauss_residual(mesh, order, BemQuadrature{}), at_fine = gauss_residual(mesh, order, fine_rules());
    std::printf("Gauss's lemma, %s: %.1e, with finer rules %.1e\n", name, at_default, at_fine);
    EXPECT_LT(at_default, bound) << name;
    EXPECT_LT(at_fine, fine) << name;
  };
  expect("cube of 12 triangles, P1", test::triangle_cube<double>(), 1, 2e-4, 2e-6);
  expect("cube of 6 quadrangles, Q1", test::quadrangle_cube<double>(1, 1, false), 1, 2e-6, 1e-9);
  expect("cube of 6 quadrangles of order 2, Q3", test::quadrangle_cube<double>(1, 2, false), 3, 5e-7, 1e-10);
  for (const int order : {1, 2, 3, 4})
    expect(("8 triangles of order " + std::to_string(order) + " on the sphere").c_str(), test::sphere<double>(0, order), order, 6e-5, 1e-6);
  for (const int order : {2, 3, 4})
    expect(("6 quadrangles of order " + std::to_string(order) + " on the sphere").c_str(), test::quadrangle_cube<double>(1, order, true), order, 8e-5, 1e-6);
  EXPECT_LT(gauss_residual(test::triangle_cube<float>(), 1, BemQuadrature{}), 2e-4);
}

/// Prints the errors, and checks that each one is below its bound and below the one before divided by `factor`.
void expect_decreasing(const char* name, const std::vector<double>& errors, double last, double factor) {
  std::printf("%s:", name);
  for (const double e : errors) std::printf(" %.1e", e);
  std::printf("\n");
  for (std::size_t k = 1; k < errors.size(); ++k) EXPECT_LT(errors[k], errors[k - 1] / factor) << name << " " << k;
  EXPECT_LT(errors.back(), last) << name;
}

TEST(BemHighOrder, LaplaceOnTriangles) {
  // Eight triangles, an octahedron whose faces are octants of the sphere, then 32: orders 1 to 4 of the geometry and of
  // the space.
  std::vector<double> eight, more;
  for (const int order : {1, 2, 3, 4}) eight.push_back(sphere_error(test::sphere<double>(0, order), order, fine_rules()));
  for (const int order : {1, 2, 3, 4}) more.push_back(sphere_error(test::sphere<double>(1, order), order, fine_rules()));
  expect_decreasing("Laplace, 8 triangles, orders 1 to 4", eight, 1.5e-2, 1.3);
  expect_decreasing("Laplace, 32 triangles, orders 1 to 4", more, 4e-4, 1.8);
}

TEST(BemHighOrder, LaplaceOnQuadrangles) {
  std::vector<double> errors;
  for (const int order : {1, 2, 3, 4}) errors.push_back(sphere_error(test::quadrangle_cube<double>(1, order, true), order, fine_rules()));
  expect_decreasing("Laplace, 6 quadrangles, orders 1 to 4", errors, 1.2e-4, 2);
}

TEST(BemHighOrder, Float) {
  const double in_float = sphere_error(test::sphere<float>(0, 3), 3, BemQuadrature{});
  const double in_double = sphere_error(test::sphere<double>(0, 3), 3, BemQuadrature{});
  std::printf("8 triangles of order 3 at the default rules: %.2e in float, %.2e in double\n", in_float, in_double);
  EXPECT_NEAR(in_float, in_double, 2e-5);
}

TEST(BemHighOrder, HelmholtzOnTheSphere) {
  // V Y_0 = i k j_0(k) h_0(k) = sin(k) exp(i k) / k, for k = 2 on 8 and 32 triangles.
  const C k = 2;
  const C exact = std::sin(k) * std::exp(C(0, 1) * k) / k;
  for (const int level : {0, 1}) {
    std::vector<double> errors;
    for (const int order : {2, 3, 4}) {
      const Mesh<double, 2, 3> mesh = test::sphere<double>(level, order);
      const BemModel<double, 3> model({Medium<C>::other(0), Medium<C>::other(1)}, {{&mesh, 0, 1}});
      const FunctionSpace<double, 2, 3> space(mesh, Family::Lagrange, order);
      auto V = boundary_operator<C>(model, {{&space}}, fine_rules());
      V.add(0, Operator::value, 0, Operator::value, Side::inside, Helmholtz<double, 3>(k));
      auto M = boundary_operator<double>(model, {{&space}});
      M.add_local(0, Operator::value, 0, Operator::value);
      MatrixOptions options;
      options.threads = 8;
      Matrix<C> v;
      Matrix<double> m;
      assemble(V, v, options);
      assemble(M, m);
      errors.push_back(std::abs(v.sum() / m.sum() / exact - 1.0));
    }
    expect_decreasing(level ? "Helmholtz, 32 triangles, orders 2 to 4" : "Helmholtz, 8 triangles, orders 2 to 4", errors, level ? 8e-4 : 2e-2, 1.5);
  }
}

TEST(BemHighOrder, RigidMotions) {
  // With functions of the order of the cells, the rotations are in the space too.
  const Medium<double> solid = Medium<double>::elastic(0, 0, 2.0, 0.7, 1.0), fluid = Medium<double>::viscous(0, 0.7);
  const auto expect = [&](const char* name, const Mesh<double, 2, 3>& mesh, double bound) {
    const double elastic = rigid_residual(mesh, solid, lame, fine_rules()), viscous = rigid_residual(mesh, fluid, stokes, fine_rules());
    std::printf("rigid motions, %s: Lame %.1e, Stokes %.1e\n", name, elastic, viscous);
    EXPECT_LT(elastic, bound) << name;
    EXPECT_LT(viscous, bound) << name;
  };
  expect("cube of 12 triangles", test::triangle_cube<double>(), 1e-5);
  for (const int order : {2, 3, 4})
    expect(("8 triangles of order " + std::to_string(order) + " on the sphere").c_str(), test::sphere<double>(0, order), 5e-6);
}

TEST(BemHighOrder, Circle) {
  // V and W of Laplace on the unit circle for cos(t): 1/2 and 1/2; 4 lines of order 2 to 4, then 8.
  for (const int cells : {4, 8}) {
    std::vector<double> errors;
    for (const int order : {2, 3, 4}) {
      const Mesh<double, 1, 2> mesh = test::circle<double>(cells, order);
      const BemModel<double, 2, Medium<double>> model({Medium<double>::other(0), Medium<double>::other(1)}, {{&mesh, 0, 1}});
      const FunctionSpace<double, 1, 2> space(mesh, Family::Lagrange, order);
      constexpr auto val = Operator::value, curl = Operator::curlS;
      auto V = boundary_operator<double>(model, {{&space}}, fine_rules()), W = boundary_operator<double>(model, {{&space}}, fine_rules()),
           M = boundary_operator<double>(model, {{&space}});
      V.add(0, val, 0, val, Side::inside, laplace());
      W.add(0, curl, 0, curl, Side::inside, laplace());
      M.add_local(0, val, 0, val);
      Matrix<double> v, w, m;
      assemble(V, v);
      assemble(W, w);
      assemble(M, m);
      const Vector<double> u = test::interpolate(space, [](const Eigen::Vector2d& x) { return x(0); });
      const double norm = u.dot(m * u);
      errors.push_back(std::max(std::abs(u.dot(v * u) / norm - 0.5), std::abs(u.dot(w * u) / norm - 0.5)));
    }
    expect_decreasing(cells == 4 ? "circle of 4 lines, orders 2 to 4" : "circle of 8 lines, orders 2 to 4", errors, cells == 4 ? 3e-5 : 6e-7, 4);
  }
}

}  // namespace
}  // namespace fe
