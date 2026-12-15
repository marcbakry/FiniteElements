// Tests of the integration of exponentially decaying kernels, when the kernel decays over a fraction of the cells: the
// single layer on the constants against its exact eigenvalue, on the sphere (modified Helmholtz, and Helmholtz in a
// conductor whose wavenumber has as large an imaginary part as real) and on the circle (modified Helmholtz), up to
// kappa h = 45, where the radial pieces of the touching rules matter (without them the error is 3e-2 at kappa h = 18
// and 0.4 at kappa h = 45); and between two concentric spheres closer than their cells, where only pairs that do not
// touch interact, across a gap of 1 / kappa.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

/// <A 1, 1> / <1, 1> for an operator on the constants of a space.
template <class S, class Op, class Mass>
S quotient_on_one(const Op& op, const Mass& mass, Index n) {
  MatrixOptions options;
  options.threads = 0;
  Matrix<S> a;
  Matrix<double> m;
  assemble(op, a, options);
  assemble(mass, m);
  const Vector<double> one = Vector<double>::Ones(n);
  return one.cast<S>().dot(a * one.cast<S>()) / one.dot(m * one);
}

TEST(BemDecay, ModifiedHelmholtzSphere) {
  // On the unit sphere, V 1 = (1 - exp(-2 kappa)) / (2 kappa). The cells of order 2 are about 0.45 across.
  const Mesh<double, 2, 3> mesh = test::sphere<double>(2, 2);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  for (const double kappa : {10.0, 40.0, 100.0}) {
    const BemModel<double, 3, Medium<double>> model({Medium<double>::screened(0, kappa), Medium<double>::other(1)},
                                                    {{&mesh, 0, 1}});
    auto V = boundary_operator<double>(model, {{&p1}});
    V.add(0, Operator::value, 0, Operator::value, Side::inside, modified_helmholtz());
    auto M = boundary_operator<double>(model, {{&p1}});
    M.add_local(0, Operator::value, 0, Operator::value);
    const auto start = std::chrono::steady_clock::now();
    const double q = quotient_on_one<double>(V, M, p1.num_dofs());
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double exact = (1 - std::exp(-2 * kappa)) / (2 * kappa), error = q / exact - 1;
    std::printf("modified Helmholtz on the sphere, kappa %g: error %.1e (%.1f s)\n", kappa, error, seconds);
    // Measured: 1.6e-5, 2.1e-5 and 2.3e-5, the accuracy of the touching rules.
    EXPECT_LT(std::abs(error), 6e-5) << kappa;
  }
}

TEST(BemDecay, ConductorSphere) {
  // Helmholtz with k = 30 (1 + i), a skin depth of 1/30 for cells of 0.45: V 1 = (exp(2 i k) - 1) / (2 i k).
  const Mesh<double, 2, 3> mesh = test::sphere<double>(2, 2);
  const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
  const C k(30, 30);
  const BemModel<double, 3> model({Medium<C>::other(0), Medium<C>::other(1)}, {{&mesh, 0, 1}});
  auto V = boundary_operator<C>(model, {{&p1}});
  V.add(0, Operator::value, 0, Operator::value, Side::inside, Helmholtz<double, 3>(k));
  auto M = boundary_operator<double>(model, {{&p1}});
  M.add_local(0, Operator::value, 0, Operator::value);
  const C q = quotient_on_one<C>(V, M, p1.num_dofs());
  const C exact = (std::exp(C(0, 2) * k) - 1.0) / (C(0, 2) * k);
  const double error = std::abs(q / exact - 1.0);
  std::printf("Helmholtz in a conductor, k = 30 (1 + i): error %.1e\n", error);
  EXPECT_LT(error, 6e-5);  // measured: 2.2e-5
}

TEST(BemDecay, ModifiedHelmholtzCircle) {
  // On the unit circle, V 1 = I_0(kappa) K_0(kappa), whose asymptotic series 1/(2 kappa) (1 + 1/(8 kappa^2) +
  // 27/(128 kappa^4) + 1125/(1024 kappa^6)) is exact to 1e-10 at kappa = 40. Lines of order 2, 0.1 across.
  const Mesh<double, 1, 2> mesh = test::circle<double>(64, 2);
  const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
  for (const double kappa : {40.0, 400.0}) {
    const BemModel<double, 2, Medium<double>> model({Medium<double>::screened(0, kappa), Medium<double>::other(1)},
                                                    {{&mesh, 0, 1}});
    auto V = boundary_operator<double>(model, {{&p1}});
    V.add(0, Operator::value, 0, Operator::value, Side::inside, modified_helmholtz());
    auto M = boundary_operator<double>(model, {{&p1}});
    M.add_local(0, Operator::value, 0, Operator::value);
    const double q = quotient_on_one<double>(V, M, p1.num_dofs());
    const double x2 = kappa * kappa;
    const double exact = (1 + 1 / (8 * x2) + 27 / (128 * x2 * x2) + 1125 / (1024 * x2 * x2 * x2)) / (2 * kappa);
    const double error = q / exact - 1;
    std::printf("modified Helmholtz on the circle, kappa %g: error %.1e\n", kappa, error);
    EXPECT_LT(std::abs(error), 2e-7) << kappa;  // measured: 1.7e-8 and 3.7e-8
  }
}

TEST(BemDecay, CloseSpheres) {
  // The single layer of the outer sphere (radius R) on the inner one (radius 1) through a screened shell: for the
  // constant density, (R / kappa) exp(-kappa R) sinh(kappa). The gap is 0.05 = 1 / kappa, the cells about 0.45.
  const double R = 1.05, kappa = 20;
  const Mesh<double, 2, 3> inner = test::sphere<double>(2, 2), outer = test::sphere<double>(2, 2, R);
  const BemModel<double, 3, Medium<double>> model(
      {Medium<double>::other(0), Medium<double>::screened(1, kappa), Medium<double>::other(2)},
      {{&inner, 0, 1}, {&outer, 1, 2}});
  const FunctionSpace<double, 2, 3> p1(inner, Family::Lagrange, 1), q1(outer, Family::Lagrange, 1);
  auto A = boundary_operator<double>(model, {{&p1}}, {{&q1}});
  A.add(0, Operator::value, 0, Operator::value, Side::outside, modified_helmholtz());
  auto M = boundary_operator<double>(model, {{&p1}});
  M.add_local(0, Operator::value, 0, Operator::value);
  MatrixOptions options;
  options.threads = 0;
  Matrix<double> a, m;
  assemble(A, a, options);
  assemble(M, m);
  const double exact = R / kappa * std::exp(-kappa * R) * std::sinh(kappa), error = a.sum() / m.sum() / exact - 1;
  std::printf("modified Helmholtz between close spheres, kappa gap = 1: error %.1e\n", error);
  // Measured: 3.7e-4, the error of the curved geometry across the gap (2.3e-5 with 512 cells per sphere); the same with
  // finer rules (near_degree 14, subdivisions 8) to three digits.
  EXPECT_LT(std::abs(error), 1e-3);
}

TEST(BemDecay, BesideAnotherKernel) {
  // A decaying kernel and the Laplace kernel in one operator, whose pairs of cells they share: the decaying one is
  // skipped where it is negligible, and only there. The entries of the cells that do not touch are the sums of those
  // of the two operators assembled apart (the touching ones get a finer rule for both kernels).
  const Mesh<double, 2, 3> mesh = test::sphere<double>(2, 2);
  const BemModel<double, 3, Medium<double>> model({Medium<double>::other(0), Medium<double>::other(1)}, {{&mesh, 0, 1}});
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  const ModifiedHelmholtz<double, 3> screened(40);  // below 1e-12 beyond 0.7, a third of the sphere
  Matrix<double> both, alone, plain;
  constexpr auto val = Operator::value;
  auto A = boundary_operator<double>(model, {{&p0}});
  A.add(0, val, 0, val, Side::inside, screened).add(0, val, 0, val, Side::inside, laplace());
  auto S = boundary_operator<double>(model, {{&p0}});
  S.add(0, val, 0, val, Side::inside, screened);
  auto L = boundary_operator<double>(model, {{&p0}});
  L.add(0, val, 0, val, Side::inside, laplace());
  MatrixOptions options;
  options.threads = 0;
  assemble(A, both, options);
  assemble(S, alone, options);
  assemble(L, plain, options);
  const double scale = plain.cwiseAbs().maxCoeff();
  double apart = 0, touching = 0;
  for (Index i = 0; i < mesh.num_cells(); ++i)
    for (Index j = 0; j < mesh.num_cells(); ++j) {
      const auto contact = detail::topological_contact(mesh, i, j);
      const double error = std::abs(both(i, j) - alone(i, j) - plain(i, j));
      if (contact.same_element || !contact.shared_vertices.empty())
        touching = std::max(touching, error);
      else  // small entries of the decaying kernel, from the corners of the cells: each to a thousandth of itself
        apart = std::max(apart, error - 1e-3 * std::abs(alone(i, j)));
    }
  EXPECT_LT(apart, 1e-15 * scale);
  EXPECT_LT(touching, 1e-4 * scale);
}

}  // namespace
}  // namespace fe
