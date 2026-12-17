// Tests of the H-decompositions on boundary operators, against the dense LU of the same matrix: the scattering of a
// wave by rigid spheres, PMCHWT by blocks, its loops and stars at low frequency, elastostatics and the plane, on meshes
// of high order too; H-LDL^T and H-Cholesky where the operator allows them; and a coarse decomposition as a
// preconditioner.

#include <gtest/gtest.h>

#include <Eigen/LU>

#include <complex>
#include <cstdio>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/assemble.hpp"
#include "fe/bem/maxwell_formulation.hpp"
#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/gmres.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Waves = BemModel<double, 3>;
constexpr auto val = Operator::value;

MatrixOptions clusters_of(int leaf_size, double tolerance) {
  MatrixOptions options;
  options.threads = 8;
  options.clusters.leaf_size = leaf_size;
  options.hierarchical.tolerance = tolerance;
  return options;
}

template <class S>
int low_rank_blocks(const HMatrix<S>& A) {
  int count = 0;
  for (const auto* leaf : detail::HAccess<S>::leaves(A))
    count += leaf->kind == detail::HKind::low_rank && !leaf->zero();
  return count;
}

/// Solves an operator by the decompositions `kinds` of its H-matrix, built and factorised to several tolerances, and
/// compares with the dense solution.
template <class S, class Model>
void check(const std::string& name, const BoundaryOperator<S, Model>& op, const Matrix<S>& b, int leaf_size,
           const std::vector<Factorization>& kinds, double margin = 20) {
  Matrix<S> A;
  assemble(op, A, clusters_of(leaf_size, 1e-4));
  const Matrix<S> exact = A.partialPivLu().solve(b);
  for (const Factorization kind : kinds)
    for (const double tolerance : {1e-3, 1e-5}) {
      const MatrixOptions options = clusters_of(leaf_size, tolerance);
      HMatrix<S> H;
      assemble(op, H, options);
      EXPECT_GT(low_rank_blocks(H), 5) << name << ": a decomposition without low-rank block proves nothing";
      Matrix<S> y = b;
      Decomposition<S>(std::move(H), kind, options).solve(y, 8);
      const double error = double((y - exact).norm() / exact.norm());
      std::printf("%-44s %4d unknowns, %s, tolerance %.0e: error %.1e\n", name.c_str(), int(op.rows()),
                  kind == Factorization::lu     ? "H-LU      "
                  : kind == Factorization::ldlt ? "H-LDL^T   "
                                                : "H-Cholesky",
                  tolerance, error);
      EXPECT_LT(error, margin * tolerance) << name << ", " << int(kind);
    }
}

/// `count` unit spheres in a row, 3 apart, in one mesh.
Mesh<double, 2, 3> row_of_spheres(int count, int level, int order) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int s = 0; s < count; ++s)
    for (std::array<Eigen::Vector3d, 3> triangle : test::sphere_triangles(level)) {
      for (Eigen::Vector3d& x : triangle) x(0) += 3 * s;
      flat.push_back(triangle);
    }
  return test::triangle_mesh<double>(flat, order, [](const Eigen::Vector3d& x) -> Eigen::Vector3d {
    const Eigen::Vector3d centre(3 * std::round(x(0) / 3), 0, 0);
    return centre + (x - centre).normalized();
  });
}

TEST(BemHDecomposition, AcousticScattering) {
  // The equation of Burton and Miller, which is not symmetric, around rigid spheres: cells of order 2, and a few of
  // order 3 with functions of degree 3.
  for (const int order : {2, 3}) {
    const auto mesh = order == 2 ? row_of_spheres(5, 2, 2) : row_of_spheres(4, 1, 3);
    const double k = order == 2 ? 1.7 : 0.8;  // about 6 cells per wavelength
    const Waves model({Medium<C>::acoustic(0, 1, 2 * test::pi / k, 1), Medium<C>::rigid(1)}, {{&mesh, 1, 0}});
    const AcousticPlaneWave<double, 3> wave(1, 0, Eigen::Vector3d(1, 0, 0));
    AcousticOptions formulation;
    formulation.order = order == 2 ? 1 : 3;
    const AcousticFormulation acoustics(model, {&wave}, formulation);
    Matrix<C> b;
    acoustics.right_sides(b);
    check<C>(order == 2 ? "5 rigid spheres, P1" : "4 rigid spheres, 128 cells of order 3, P3", acoustics.op(), b, 24,
             {Factorization::lu});
  }
}

TEST(BemHDecomposition, ElectromagneticScattering) {
  // PMCHWT by blocks, each current with its clusters: J and M have other units, and their blocks norms between 1e4 and
  // 1e-1, so that one H-matrix for all of them would lose the small ones at the tolerance of the large ones.
  const auto mesh = row_of_spheres(5, 1, 2);
  const ElectromagneticPlaneWave<double> wave(1, 0, {0, 0, 1}, {1, 0, 0});
  for (const bool loop_star : {false, true}) {
    const double k = loop_star ? 1e-3 : 0.6;  // about 6 cells per wavelength in the glass for k = 0.6
    const double frequency = k * 299792458.0 / (2 * test::pi);
    const Waves model({Medium<C>::electromagnetic(0, frequency, 1), Medium<C>::electromagnetic(1, frequency, 2.25)},
                      {{&mesh, 1, 0}});
    MaxwellOptions formulation;
    formulation.loop_star = loop_star;
    const MaxwellFormulation pmchwt(model, {&wave}, formulation);
    Matrix<C> b, A;
    pmchwt.right_sides(b);
    assemble(pmchwt.op(), A, clusters_of(16, 1e-5));
    const Matrix<C> exact = A.partialPivLu().solve(b);
    for (const double tolerance : {1e-3, 1e-5}) {
      const MatrixOptions options = clusters_of(16, tolerance);
      BlockMatrix<C> blocks;
      assemble(pmchwt.op(), blocks, {Format::hierarchical}, options);
      Matrix<C> y = b;
      Decomposition<C>(std::move(blocks), Factorization::lu, options).solve(y, 8);
      const double error = (y - exact).norm() / exact.norm();
      std::printf("PMCHWT%s, k = %g: %d unknowns by blocks, tolerance %.0e: error %.1e\n",
                  loop_star ? ", loops and stars" : "", k, int(b.rows()), tolerance, error);
      EXPECT_LT(error, 10 * tolerance);
    }
  }
}

TEST(BemHDecomposition, SymmetricOperators) {
  const auto mesh = row_of_spheres(4, 2, 2), coarse = row_of_spheres(5, 1, 3);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0), rt(mesh, Family::RT, 0), p1(coarse, Family::Lagrange, 1);
  const double k = 1.7;  // about 6 cells per wavelength
  const auto medium = [&](int id) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
  const Waves waves({medium(0), medium(1)}, {{&mesh, 1, 0}});
  const auto random = [](Index n) { return Matrix<C>(Matrix<double>::Random(n, 2).cast<C>()); };
  auto V = boundary_operator<C>(waves, {{&p0}});
  V.add(0, val, 0, val, Side::outside, helmholtz());
  check<C>("V of Helmholtz, P0", V, random(V.rows()), 24, {Factorization::lu, Factorization::ldlt});
  auto T = boundary_operator<C>(waves, {{&rt}});
  T.add(0, val, 0, val, Side::outside, helmholtz())
      .add(0, Operator::div, 0, Operator::div, Side::outside, helmholtz(), C(-1 / (k * k)));
  check<C>("T of the EFIE, RT_0", T, random(T.rows()), 24, {Factorization::lu, Factorization::ldlt}, 60);
  // Positive definite ones: the single layer of Laplace, and the displacements of elastostatics on cells of order 3.
  const BemModel<double, 3, Medium<double>> laplacian({Medium<double>::other(0), Medium<double>::other(1)},
                                                      {{&mesh, 1, 0}});
  auto L = boundary_operator<double>(laplacian, {{&p0}});
  L.add(0, val, 0, val, Side::outside, laplace());
  check<double>("V of Laplace, P0", L, Matrix<double>::Random(L.rows(), 2), 24,
                {Factorization::lu, Factorization::cholesky, Factorization::ldlt});
  const BemModel<double, 3, Medium<double>> solid(
      {Medium<double>::elastic(0, 0, 2, 1, 1), Medium<double>::elastic(1, 0, 2, 1, 1)}, {{&coarse, 1, 0}});
  auto U = boundary_operator<double>(solid, {{&p1, 3}});
  U.add(0, val, 0, val, Side::outside, lame());
  check<double>("elastostatics, 5 spheres, cells of order 3", U, Matrix<double>::Random(U.rows(), 2), 18,
                {Factorization::lu, Factorization::cholesky, Factorization::ldlt});
}

TEST(BemHDecomposition, InThePlane) {
  const auto mesh = test::circle<double>(80, 4);
  const FunctionSpace<double, 1, 2> p3(mesh, Family::Lagrange, 3);
  const auto medium = [](int id) { return Medium<C>::acoustic(id, 1, 2 * test::pi / 4, 1); };
  const BemModel<double, 2> model({medium(0), medium(1)}, {{&mesh, 1, 0}});
  auto op = boundary_operator<C>(model, {{&p3}});
  op.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y))
      .add(0, val, 0, val, Side::outside, helmholtz(), C(0, -4))
      .add_local(0, val, 0, val, C(0.5));
  check<C>("circle of order 4, P3, combined field", op, Matrix<double>::Random(op.rows(), 2).cast<C>(), 16,
           {Factorization::lu});
}

TEST(BemHDecomposition, Preconditioner) {
  // The EFIE, whose condition number grows when the mesh is refined: GMRES alone needs many iterations, and few with a
  // coarse H-LDL^T.
  const auto mesh = row_of_spheres(6, 2, 2);
  const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0);
  const double k = 1.7;
  const auto medium = [&](int id) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
  const Waves waves({medium(0), medium(1)}, {{&mesh, 1, 0}});
  auto T = boundary_operator<C>(waves, {{&rt}});
  T.add(0, val, 0, val, Side::outside, helmholtz())
      .add(0, Operator::div, 0, Operator::div, Side::outside, helmholtz(), C(-1 / (k * k)));
  HMatrix<C> H;
  assemble(T, H, clusters_of(24, 1e-6));
  const Matrix<C> b = Matrix<double>::Random(T.rows(), 1).cast<C>();
  GmresOptions iterations;
  iterations.threads = 8;
  iterations.tolerance = 1e-8;
  Matrix<C> x = Matrix<C>::Zero(T.rows(), 1), y = x;
  const GmresResult alone = gmres(H, b, x, nullptr, iterations)[0];
  const Decomposition<C> M(H.copy(), Factorization::ldlt, clusters_of(24, 1e-2));
  const GmresResult preconditioned = gmres(H, b, y, &M, iterations)[0];
  std::printf("EFIE, %d unknowns: GMRES in %d iterations alone, %d with an H-LDL^T at 1e-2\n", int(T.rows()),
              alone.iterations, preconditioned.iterations);
  EXPECT_TRUE(preconditioned.converged);
  EXPECT_LT(preconditioned.iterations, 15);
  EXPECT_LT(5 * preconditioned.iterations, alone.iterations);
}

}  // namespace
}  // namespace fe
