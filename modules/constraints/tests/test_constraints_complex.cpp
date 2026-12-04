// Tests of complex constraints (module 4, phase 1 of project 5): both methods against complex Lagrange multipliers on
// non-Hermitian matrices, with the reduced system checked against C^H A C and C^H (B - A g); every sparse format
// against the dense functions; Hermitian matrices kept Hermitian; the conjugate rows of a Floquet-Bloch condition,
// through the eigenvalues of the quasi-periodic 1D chain in closed form; complex data in constrain_trace for each kind
// of family; constrain_periodic with complex factors; and a quasi-periodic problem in 2D that converges at the order of
// Q2 by both methods.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <utility>
#include <vector>

#include "space_constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::colour_box;
using test::constrained_values;
using test::make_constraints;
using test::random_lines;
using test::random_matrix;
using test::random_system;
using test::reference_solution;
using test::relative_error;

template <class S>
class ConstraintsComplex : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsComplex, test::ComplexScalars);

constexpr double pi = 3.14159265358979323846;

/// Tolerance of the comparisons of solutions and matrices: well-conditioned systems of a few dozen unknowns.
template <class S>
test::RealOf<S> solve_tolerance() {
  return test::tolerance<test::RealOf<S>>(1000);
}

/// The solution of the reduced system, expanded, and that of the eliminated system, distributed.
template <class S>
Matrix<S> solve_reduced(const AffineConstraints<S>& c, const Matrix<S>& a, const Matrix<S>& b) {
  const Matrix<S> ar = reduce(c, a);
  return expand(c, ar.partialPivLu().solve(reduce_rhs(c, a, b)));
}
template <class S>
Matrix<S> solve_eliminated(const AffineConstraints<S>& c, Matrix<S> a, Matrix<S> b) {
  eliminate(c, a, b);
  Matrix<S> x = a.partialPivLu().solve(b);
  distribute(c, x);
  return x;
}

// --- the algebra of linear_system.hpp ---

TYPED_TEST(ConstraintsComplex, BothMethodsMatchMultipliers) {
  using S = TypeParam;
  const Index n = 40;
  int complex_seeds = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    const std::vector<test::TestLine<S>> lines = random_lines<S>(n, seed);
    const AffineConstraints<S> c = make_constraints(n, lines);
    const Matrix<S> a = random_system<S>(n, seed + 100, false);
    const Matrix<S> b = random_matrix<S>(n, 3, seed + 200);
    const Matrix<S> expected = reference_solution(a, b, lines);
    EXPECT_LE(relative_error(solve_reduced(c, a, b), expected), solve_tolerance<S>());
    EXPECT_LE(relative_error(solve_eliminated(c, a, b), expected), solve_tolerance<S>());

    // The reduced system is C^H A C and C^H (B - A g), C and g read through expand: the conjugate transpose, not C^T.
    const auto [g, cm] = test::probe(c);
    const Matrix<S> ar = reduce(c, a);
    EXPECT_LE(relative_error(ar, Matrix<S>(cm.adjoint() * a * cm)), solve_tolerance<S>());
    const Matrix<S> lifted = b - a * g.replicate(1, b.cols());
    EXPECT_LE(relative_error(reduce_rhs(c, a, b), Matrix<S>(cm.adjoint() * lifted)), solve_tolerance<S>());
    // Where some coefficient of C has an imaginary part, C^T A C differs from the reduced matrix.
    if ((cm.imag().array() != test::RealOf<S>(0)).any()) {
      EXPECT_GT(relative_error(ar, Matrix<S>(cm.transpose() * a * cm)), test::RealOf<S>(1e-2));
      ++complex_seeds;
    }
  }
  EXPECT_GE(complex_seeds, 4);
}

TYPED_TEST(ConstraintsComplex, SparseFormatsMatchDense) {
  using S = TypeParam;
  const Index n = 30;
  const AffineConstraints<S> c = make_constraints(n, random_lines<S>(n, 7));
  const Matrix<S> a = random_system<S>(n, 8, false);
  const Matrix<S> b = random_matrix<S>(n, 2, 9);
  using R = test::RealOf<S>;
  const R tol = solve_tolerance<S>();
  const auto close_to = [tol](const Matrix<S>& x, const Matrix<S>& y) { return relative_error(x, y) <= tol; };
  const Matrix<S> ar = reduce(c, a);
  const Matrix<S> br = reduce_rhs(c, a, b);
  Matrix<S> ae = a, be = b;
  eliminate(c, ae, be);

  // Eigen::SparseMatrix of both storage orders.
  const Eigen::SparseMatrix<S> csc = a.sparseView();
  const Eigen::SparseMatrix<S, Eigen::RowMajor> csr = csc;
  EXPECT_TRUE(close_to(Matrix<S>(reduce(c, csc).toDense()), ar));
  EXPECT_TRUE(close_to(Matrix<S>(reduce(c, csr).toDense()), ar));
  EXPECT_TRUE(close_to(reduce_rhs(c, csc, b), br));
  EXPECT_TRUE(close_to(reduce_rhs(c, csr, b), br));
  Eigen::SparseMatrix<S> csc_e = csc;
  Matrix<S> b_csc = b;
  eliminate(c, csc_e, b_csc);
  EXPECT_TRUE(close_to(Matrix<S>(csc_e.toDense()), ae));
  EXPECT_TRUE(close_to(b_csc, be));
  Eigen::SparseMatrix<S, Eigen::RowMajor> csr_e = csr;
  Matrix<S> b_csr = b;
  eliminate(c, csr_e, b_csr);
  EXPECT_TRUE(close_to(Matrix<S>(csr_e.toDense()), ae));

  // A map over CSC arrays (the full pattern, so that the elimination finds every entry).
  std::vector<int> outer(csc.outerIndexPtr(), csc.outerIndexPtr() + n + 1);
  std::vector<int> inner(csc.innerIndexPtr(), csc.innerIndexPtr() + csc.nonZeros());
  std::vector<S> values(csc.valuePtr(), csc.valuePtr() + csc.nonZeros());
  Eigen::Map<Eigen::SparseMatrix<S>> map(n, n, csc.nonZeros(), outer.data(), inner.data(), values.data());
  EXPECT_TRUE(close_to(Matrix<S>(reduce(c, map).toDense()), ar));
  Matrix<S> b_map = b;
  eliminate(c, map, b_map);
  EXPECT_TRUE(close_to(Matrix<S>(Eigen::SparseMatrix<S>(map).toDense()), ae));
  EXPECT_TRUE(close_to(b_map, be));

  // Triplets, each entry given in two halves: reduce, reduce_rhs, eliminate, and merge_duplicates.
  std::vector<Eigen::Triplet<S>> triplets;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < n; ++i) {
      // Halving each part is exact, so the merged entries equal those of a.
      triplets.emplace_back(static_cast<int>(i), static_cast<int>(j), a(i, j) / R(2));
      triplets.emplace_back(static_cast<int>(i), static_cast<int>(j), a(i, j) / R(2));
    }
  const auto dense = [](const std::vector<Eigen::Triplet<S>>& t, Index rows) {
    Eigen::SparseMatrix<S> m(rows, rows);
    m.setFromTriplets(t.begin(), t.end());
    return Matrix<S>(m.toDense());
  };
  EXPECT_TRUE(close_to(dense(reduce(c, triplets), ar.rows()), ar));
  EXPECT_TRUE(close_to(reduce_rhs(c, triplets, b), br));
  std::vector<Eigen::Triplet<S>> merged = triplets;
  merge_duplicates(merged);
  EXPECT_EQ(merged.size(), triplets.size() / 2);
  EXPECT_EQ(dense(merged, n), a);
  Matrix<S> b_triplets = b;
  eliminate(c, triplets, b_triplets);
  EXPECT_TRUE(close_to(dense(triplets, n), ae));
  EXPECT_TRUE(close_to(b_triplets, be));
}

TYPED_TEST(ConstraintsComplex, HermitianMatricesStayHermitian) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  const Index n = 30;
  for (unsigned seed = 1; seed <= 3; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    const AffineConstraints<S> c = make_constraints(n, random_lines<S>(n, seed + 10));
    const Matrix<S> a = random_system<S>(n, seed + 20, true);  // Hermitian positive definite
    const Matrix<S> ar = reduce(c, a);
    EXPECT_LE(relative_error(ar, Matrix<S>(ar.adjoint())), solve_tolerance<S>());
    // Positive definite as well: a Cholesky factorization succeeds.
    EXPECT_EQ(ar.llt().info(), Eigen::Success);
    Matrix<S> ae = a, be = random_matrix<S>(n, 1, seed);
    eliminate(c, ae, be);
    EXPECT_LE(relative_error(ae, Matrix<S>(ae.adjoint())), solve_tolerance<S>());
    for (Index i = 0; i < n; ++i)
      if (c.is_constrained(i)) EXPECT_EQ(ae(i, i).imag(), R(0)) << "the diagonal of unknown " << i;
  }
}

TYPED_TEST(ConstraintsComplex, BlochEigenvaluesOfAPeriodicChain) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  // P1 elements of size h on [0, 1], with x_n = exp(i theta) x_0. The discrete Bloch waves x_j = exp(i phi j), with
  // exp(i phi n) = exp(i theta), give the eigenvalues lambda = (6 / h^2) (1 - cos phi) / (2 + cos phi) of K x =
  // lambda M x, for phi = (theta + 2 pi m) / n, m = 0, ..., n - 1.
  const int n = 12;
  const R h = R(1) / R(n), theta = R(0.7);
  Matrix<S> k = Matrix<S>::Zero(n + 1, n + 1), m = Matrix<S>::Zero(n + 1, n + 1);
  for (int e = 0; e < n; ++e)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        k(e + a, e + b) += S((a == b ? R(1) : R(-1)) / h);
        m(e + a, e + b) += S((a == b ? R(2) : R(1)) * h / R(6));
      }
  const S factor = std::polar(R(1), theta);
  AffineConstraints<S> c(n + 1);
  c.constrain(n, {{0, factor}});
  c.close();
  const Matrix<S> kr = reduce(c, k), mr = reduce(c, m);

  // The equation of x_0 couples x_{n-1} = exp(i theta) x_{-1} through exp(-i theta), the conjugate of the factor.
  EXPECT_LE(std::abs(kr(0, n - 1) - std::conj(factor) * S(-R(1) / h)), test::tolerance<R>(100) / h);
  EXPECT_LE(std::abs(kr(n - 1, 0) - factor * S(-R(1) / h)), test::tolerance<R>(100) / h);

  const Eigen::GeneralizedSelfAdjointEigenSolver<Matrix<S>> solver(kr, mr);
  ASSERT_EQ(solver.info(), Eigen::Success);
  std::vector<R> expected;
  for (int j = 0; j < n; ++j) {
    const R phi = (theta + R(2 * pi) * R(j)) / R(n);
    expected.push_back(R(6) / (h * h) * (R(1) - std::cos(phi)) / (R(2) + std::cos(phi)));
  }
  std::sort(expected.begin(), expected.end());
  for (int j = 0; j < n; ++j)
    EXPECT_NEAR(solver.eigenvalues()(j), expected[static_cast<std::size_t>(j)], solve_tolerance<S>() * expected.back())
        << "eigenvalue " << j;
}

// --- the functions of space_constraints.hpp ---

/// Two real polynomials, for the real and the imaginary parts of the data: each row r of the values.
template <class R>
void real_part(PointsIn<R, 2> x, MatrixOut<R> values) {
  for (Eigen::Index r = 0; r < values.rows(); ++r)
    values.row(r) = (R(r + 1) * x.row(0).array() + x.row(1).array().square()).matrix();
}
template <class R>
void imaginary_part(PointsIn<R, 2> x, MatrixOut<R> values) {
  for (Eigen::Index r = 0; r < values.rows(); ++r)
    values.row(r) = (R(2) * x.row(1).array() - x.row(0).array() * x.row(1).array() + R(r)).matrix();
}

/// constrain_trace with complex data against two real calls, one per part: the values are the same, bit for bit, in a
/// space placed at unknown 2 of a larger system; the homogeneous version constrains the same unknowns to zero.
template <class S, int Dim, int SpaceDim>
void check_complex_trace(const FunctionSpace<test::RealOf<S>, Dim, SpaceDim>& space, const std::vector<int>& colors) {
  using R = test::RealOf<S>;
  SCOPED_TRACE(std::string(detail::name(space.family())));
  const Index first = 2, n = first + space.num_dofs() + 1;
  const auto data = [](PointsIn<R, SpaceDim> x, MatrixOut<S> values) {
    Matrix<R> re(values.rows(), values.cols()), im(values.rows(), values.cols());
    real_part<R>(x, re);
    imaginary_part<R>(x, im);
    values.real() = re;
    values.imag() = im;
  };
  AffineConstraints<R> real(n), imaginary(n);
  constrain_trace(real, space, real_part<R>, colors, first);
  constrain_trace(imaginary, space, imaginary_part<R>, colors, first);
  AffineConstraints<S> complex(n), zero(n);
  constrain_trace(complex, space, data, colors, first);
  constrain_trace(zero, space, colors, first);
  real.close();
  imaginary.close();
  complex.close();
  zero.close();

  const std::map<Index, R> re = constrained_values(real), im = constrained_values(imaginary);
  const std::map<Index, S> values = constrained_values(complex), zeros = constrained_values(zero);
  ASSERT_FALSE(values.empty());
  ASSERT_EQ(values.size(), re.size());
  EXPECT_EQ(zeros.size(), values.size());
  bool imaginary_parts = false;
  for (const auto& [dof, value] : values) {
    EXPECT_EQ(value, S(re.at(dof), im.at(dof))) << "DOF " << dof;
    EXPECT_EQ(zeros.at(dof), S(0)) << "DOF " << dof;
    imaginary_parts = imaginary_parts || value.imag() != R(0);
  }
  EXPECT_TRUE(imaginary_parts);
  EXPECT_FALSE(complex.is_constrained(0));
  EXPECT_FALSE(complex.is_constrained(n - 1));
}

TYPED_TEST(ConstraintsComplex, TraceOfComplexData) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  Mesh<R, 2> triangles = test::rotated(test::triangle_grid<R>(3, 2), 1);
  colour_box<R>(triangles, {R(3), R(2)});
  check_complex_trace<S>(FunctionSpace<R, 2>(triangles, Family::Lagrange, 2), {1, 3});
  check_complex_trace<S>(FunctionSpace<R, 2>(triangles, Family::RT, 1), {1, 2, 3, 4});  // the flux g, one row
  Mesh<R, 2> quadrangles = test::quad_grid<R>(3, 2);
  colour_box<R>(quadrangles, {R(3), R(2)});
  check_complex_trace<S>(FunctionSpace<R, 2>(quadrangles, Family::N1, 1), {2, 4});  // two rows
  check_complex_trace<S>(FunctionSpace<R, 2>(quadrangles, Family::Serendipity, 2), {});
}

/// The unit square cut into k x k quadrangles of order 2, its sides coloured 1 (x = 0), 2 (x = 1), 3 (y = 0) and
/// 4 (y = 1).
template <class R>
Mesh<R, 2> unit_square(int k) {
  Mesh<R, 2> mesh = test::quad_grid<R>(k, k, 2);
  mesh.nodes() /= R(k);
  colour_box<R>(mesh, {R(1), R(1)});
  return mesh;
}

/// The translation by (dx, dy), as a batch transform.
template <class R>
auto translation(R dx, R dy) {
  return [dx, dy](PointsIn<R, 2> x, MatrixOut<R> y) {
    y = x;
    y.row(0).array() += dx;
    y.row(1).array() += dy;
  };
}

TYPED_TEST(ConstraintsComplex, PeriodicWithComplexFactors) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  const Mesh<R, 2> mesh = unit_square<R>(4);
  const FunctionSpace<R, 2> space(mesh, Family::Lagrange, 2);
  const PointMatrix<R, 2> points = space.dof_points();
  const Index first = 1, n = first + space.num_dofs();

  // A Floquet-Bloch condition between the sides x = 1 and x = 0: u(1, y) = exp(0.9 i) u(0, y).
  const S factor = std::polar(R(1), R(0.9));
  AffineConstraints<S> floquet(n);
  constrain_periodic(floquet, space, {2}, {1}, translation<R>(-1, 0), factor, first);
  floquet.close();
  const std::vector<Index> sources = space.boundary_dofs({2}), targets = space.boundary_dofs({1});
  EXPECT_EQ(floquet.num_constrained(), static_cast<Index>(sources.size()));
  const Matrix<S> x = expand(floquet, random_matrix<S>(static_cast<Index>(floquet.free_dofs().size()), 1, 3));
  int pairs = 0;
  for (const Index j : sources)
    for (const Index k : targets)
      if (std::abs(points(1, j) - points(1, k)) < R(1e-3)) {
        EXPECT_LE(std::abs(x(first + j, 0) - factor * x(first + k, 0)), solve_tolerance<S>()) << "DOF " << j;
        ++pairs;
      }
  EXPECT_EQ(pairs, static_cast<int>(sources.size()));

  // A quarter turn about the origin, (x, y) -> (-y, x), with the factor i of the first mode of four sectors: the side
  // y = 0 onto the side x = 0. The origin is its own image, and the factor is not 1, so its DOF is set to zero.
  const auto quarter_turn = [](PointsIn<R, 2> p, MatrixOut<R> y) {
    y.row(0) = -p.row(1);
    y.row(1) = p.row(0);
  };
  AffineConstraints<S> sector(space.num_dofs());
  constrain_periodic(sector, space, {3}, {1}, quarter_turn, S(0, 1));
  sector.close();
  Index origin = -1;
  for (Index j = 0; j < space.num_dofs(); ++j)
    if (points.col(j).norm() < R(1e-3)) origin = j;
  ASSERT_GE(origin, 0);
  EXPECT_TRUE(sector.is_constrained(origin));
  EXPECT_EQ(sector.num_constrained(), static_cast<Index>(space.boundary_dofs({3}).size()));
  const Matrix<S> y = expand(sector, random_matrix<S>(static_cast<Index>(sector.free_dofs().size()), 1, 4));
  EXPECT_EQ(y(origin, 0), S(0));

  // An integer factor converts to the complex scalar.
  AffineConstraints<S> anti(space.num_dofs());
  constrain_periodic(anti, space, {2}, {1}, translation<R>(-1, 0), -1);
  anti.close();
  EXPECT_EQ(anti.num_constrained(), static_cast<Index>(sources.size()));
}

/// The L2 error of -laplacian(u) + u = f on the unit square cut into k x k quadrangles, with Q2 elements and u
/// quasi-periodic, u(x + 1, y) = exp(i kx) u(x, y) and u(x, y + 1) = exp(i ky) u(x, y), for u = exp(i (kx x + ky y)),
/// so f = (kx^2 + ky^2 + 1) u. The matrix is real, the load and the factors complex. Solved by the reduction, or by
/// the elimination.
template <class S>
test::RealOf<S> quasi_periodic_error(int k, bool eliminated) {
  using R = test::RealOf<S>;
  const R kx = R(2.0), ky = R(-1.3);
  const auto exact = [kx, ky](R x, R y) { return std::polar(R(1), kx * x + ky * y); };
  const Mesh<R, 2> mesh = unit_square<R>(k);
  const FunctionSpace<R, 2> space(mesh, Family::Lagrange, 2);
  const Index n = space.num_dofs();
  Matrix<S> a = Matrix<S>::Zero(n, n);
  Matrix<S> b = Matrix<S>::Zero(n, 1);
  CellValues<R, 2> values(space);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<R, 2>(Shape::quadrangle, 6));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    const auto grad = values.grad_bf();
    const Span<Index> dofs = values.dofs();
    for (int q = 0; q < values.num_points(); ++q)
      for (int i = 0; i < values.size(); ++i) {
        b(dofs[i], 0) += w(q) * (kx * kx + ky * ky + R(1)) * exact(x(0, q), x(1, q)) * phi[q](i, 0);
        for (int j = 0; j < values.size(); ++j)
          a(dofs[i], dofs[j]) += w(q) * (grad[q].row(i).dot(grad[q].row(j)) + phi[q](i, 0) * phi[q](j, 0));
      }
  }
  AffineConstraints<S> c(n);
  constrain_periodic(c, space, {2}, {1}, translation<R>(-1, 0), std::polar(R(1), kx));  // x = 1 onto x = 0
  constrain_periodic(c, space, {4}, {3}, translation<R>(0, -1), std::polar(R(1), ky));  // y = 1 onto y = 0
  c.close();
  const Matrix<S> u = eliminated ? solve_eliminated(c, a, b) : solve_reduced(c, a, b);

  R e = 0;
  for (Index cell = 0; cell < mesh.num_cells(); ++cell) {
    values.reinit(cell, quadrature<R, 2>(Shape::quadrangle, 8));
    const auto w = values.weights();
    const auto x = values.points();
    const auto phi = values.bf();
    for (int q = 0; q < values.num_points(); ++q) {
      S u_h = 0;
      for (int i = 0; i < values.size(); ++i) u_h += u(values.dofs()[i], 0) * phi[q](i, 0);
      e += w(q) * std::norm(u_h - exact(x(0, q), x(1, q)));
    }
  }
  return std::sqrt(e);
}

TYPED_TEST(ConstraintsComplex, QuasiPeriodicProblemConverges) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  const R coarse = quasi_periodic_error<S>(4, false), fine = quasi_periodic_error<S>(8, false);
  const R rate = std::log2(coarse / fine);
  EXPECT_NEAR(rate, R(3), R(0.2)) << "errors " << coarse << " and " << fine;
  EXPECT_LT(fine, R(1e-3));
  EXPECT_NEAR(quasi_periodic_error<S>(8, true), fine, R(1e-2) * fine);
}

}  // namespace
}  // namespace fe
