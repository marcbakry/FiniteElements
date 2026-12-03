// Tests of the dense functions of module 4 (phase 1): the reduction (reduce, reduce_rhs, expand) and the elimination
// (eliminate, distribute) against a solution computed independently with Lagrange multipliers, on non-symmetric and
// symmetric matrices with Dirichlet lines, chains and lines with several masters; the structure of the eliminated
// system; the diagonal rule; the symmetry; the edge cases; a 1D Laplacian; the errors.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::make_constraints;
using test::random_lines;
using test::random_matrix;
using test::random_system;
using test::reference_solution;
using test::relative_error;

template <class T>
class ConstraintsDense : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsDense, test::Scalars);

/// Tolerance of the comparisons with the reference: well-conditioned systems of 40 unknowns.
template <class T>
T solve_tolerance() {
  return test::tolerance<T>(1000);
}

/// Solution of the reduced system, expanded.
template <class T>
Matrix<T> solve_reduced(const AffineConstraints<T>& c, const Matrix<T>& a, const Matrix<T>& b) {
  const Matrix<T> ar = reduce(c, a);
  const Matrix<T> br = reduce_rhs(c, a, b);
  return expand(c, ar.partialPivLu().solve(br));
}

/// Solution of the eliminated system, distributed.
template <class T>
Matrix<T> solve_eliminated(const AffineConstraints<T>& c, Matrix<T> a, Matrix<T> b) {
  eliminate(c, a, b);
  Matrix<T> x = a.partialPivLu().solve(b);
  distribute(c, x);
  return x;
}

TYPED_TEST(ConstraintsDense, BothMethodsMatchMultipliers) {
  using T = TypeParam;
  const Index n = 40;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    const std::vector<test::TestLine<T>> lines = random_lines<T>(n, seed);
    const AffineConstraints<T> c = make_constraints(n, lines);
    const bool symmetric = seed % 3 == 0;  // mostly non-symmetric: the general case
    const Matrix<T> a = random_system<T>(n, seed, symmetric);
    const Matrix<T> b = random_matrix<T>(n, 3, seed + 100);  // three right sides
    const Matrix<T> reference = reference_solution(a, b, lines);
    EXPECT_LE(relative_error(solve_reduced(c, a, b), reference), solve_tolerance<T>());
    EXPECT_LE(relative_error(solve_eliminated(c, a, b), reference), solve_tolerance<T>());
  }
}

TYPED_TEST(ConstraintsDense, LinesGivenInAnyOrderAndReplaced) {
  using T = TypeParam;
  const Index n = 30;
  std::vector<test::TestLine<T>> lines = random_lines<T>(n, 7);
  // Replace some lines by later ones (the last one wins), and give the lines in reverse order.
  for (std::size_t k = 0; k < lines.size(); k += 3) lines.push_back({lines[k].dof, {}, T(0.5)});
  std::vector<test::TestLine<T>> reversed(lines.rbegin(), lines.rend());
  // In reverse order, the replacing lines come first: make them last again.
  std::stable_partition(reversed.begin(), reversed.end(), [&](const test::TestLine<T>& line) {
    return !(line.terms.empty() && line.value == T(0.5));
  });
  const AffineConstraints<T> c = make_constraints(n, reversed);
  const Matrix<T> a = random_system<T>(n, 7, false);
  const Matrix<T> b = random_matrix<T>(n, 2, 8);
  const Matrix<T> reference = reference_solution(a, b, reversed);
  EXPECT_LE(relative_error(solve_reduced(c, a, b), reference), solve_tolerance<T>());
  EXPECT_LE(relative_error(solve_eliminated(c, a, b), reference), solve_tolerance<T>());
}

TYPED_TEST(ConstraintsDense, EliminatedStructure) {
  using T = TypeParam;
  const Index n = 25;
  const std::vector<test::TestLine<T>> lines = random_lines<T>(n, 11);
  const AffineConstraints<T> c = make_constraints(n, lines);
  const Matrix<T> a = random_system<T>(n, 11, false);
  const Matrix<T> b = random_matrix<T>(n, 2, 12);
  Matrix<T> ae = a, be = b;
  eliminate(c, ae, be);
  const std::vector<Index>& free = c.free_dofs();
  const auto [g, matrix] = test::probe(c);
  for (Index s = 0; s < n; ++s) {
    if (!c.is_constrained(s)) continue;
    for (Index j = 0; j < n; ++j) {
      if (j == s) continue;
      EXPECT_EQ(ae(s, j), T(0));
      EXPECT_EQ(ae(j, s), T(0));
    }
    EXPECT_EQ(ae(s, s), a(s, s));  // the original diagonal is kept
    EXPECT_EQ(be(s, 0), a(s, s) * g(s, 0));
    EXPECT_EQ(be(s, 1), a(s, s) * g(s, 0));
  }
  // The free block and the free right sides are those of the reduction, and C^T A C by plain products.
  const Matrix<T> ar = reduce(c, a);
  const Matrix<T> product = matrix.transpose() * a * matrix;
  const Matrix<T> free_block = ae(free, free);
  EXPECT_LE(relative_error(free_block, ar), test::tolerance<T>(100));
  EXPECT_LE(relative_error(ar, product), test::tolerance<T>(100) * static_cast<T>(n));
  const Matrix<T> free_rows = be(free, Eigen::placeholders::all);
  const Matrix<T> rhs = matrix.transpose() * (b - a * g.replicate(1, 2));
  EXPECT_LE(relative_error(free_rows, reduce_rhs(c, a, b)), test::tolerance<T>(100));
  EXPECT_LE(relative_error(reduce_rhs(c, a, b), rhs), test::tolerance<T>(100) * static_cast<T>(n));
}

TYPED_TEST(ConstraintsDense, ZeroDiagonal) {
  using T = TypeParam;
  // A zero diagonal entry on a constrained row: the mean of the absolute values of the non-zero diagonal entries.
  Matrix<T> a(4, 4);
  a << 2, 1, 0, 0,  //
      1, 0, 1, 0,   //
      0, 1, -4, 1,  //
      0, 0, 1, 6;
  AffineConstraints<T> c(4);
  c.constrain(1, T(3));
  c.close();
  Matrix<T> ae = a;
  Vector<T> b = Vector<T>::Ones(4);
  eliminate(c, ae, b);
  EXPECT_EQ(ae(1, 1), T(4));  // (2 + 4 + 6) / 3
  EXPECT_EQ(b(1), T(12));
  Vector<T> x = ae.partialPivLu().solve(b);
  distribute(c, x);
  EXPECT_NEAR(x(1), T(3), test::tolerance<T>(10));

  // Without any non-zero diagonal entry: 1.
  Matrix<T> z = Matrix<T>::Zero(2, 2);
  z(0, 1) = z(1, 0) = 1;
  AffineConstraints<T> first(2);
  first.constrain(0, T(2));
  first.close();
  Matrix<T> rhs(2, 0);  // no right side at all
  eliminate(first, z, rhs);
  EXPECT_EQ(z(0, 0), T(1));
  EXPECT_EQ(z(1, 0), T(0));
  EXPECT_EQ(z(0, 1), T(0));
}

TYPED_TEST(ConstraintsDense, SymmetryKept) {
  using T = TypeParam;
  const Index n = 30;
  for (unsigned seed = 21; seed <= 23; ++seed) {
    const AffineConstraints<T> c = make_constraints(n, random_lines<T>(n, seed));
    const Matrix<T> a = random_system<T>(n, seed, true);  // symmetric positive definite
    const Matrix<T> ar = reduce(c, a);
    EXPECT_LE(relative_error<T>(ar, ar.transpose()), test::tolerance<T>(10));
    EXPECT_EQ(Eigen::LLT<Matrix<T>>(ar).info(), Eigen::Success);
    Matrix<T> ae = a;
    Matrix<T> b(n, 0);
    eliminate(c, ae, b);
    EXPECT_LE(relative_error<T>(ae, ae.transpose()), test::tolerance<T>(10));
    EXPECT_EQ(Eigen::LLT<Matrix<T>>(ae).info(), Eigen::Success);
  }
}

TYPED_TEST(ConstraintsDense, NothingOrEverythingConstrained) {
  using T = TypeParam;
  const Matrix<T> a = random_system<T>(5, 31, false);
  const Matrix<T> b = random_matrix<T>(5, 2, 32);

  AffineConstraints<T> none(5);
  none.close();
  EXPECT_EQ(reduce(none, a), a);
  EXPECT_EQ(reduce_rhs(none, a, b), b);
  EXPECT_EQ(expand(none, b), b);
  Matrix<T> ae = a, be = b;
  eliminate(none, ae, be);
  EXPECT_EQ(ae, a);
  EXPECT_EQ(be, b);

  AffineConstraints<T> all(5);
  for (Index d = 0; d < 5; ++d) all.constrain(d, static_cast<T>(d));
  all.close();
  EXPECT_EQ(reduce(all, a).size(), 0);
  EXPECT_EQ(reduce_rhs(all, a, b).rows(), 0);
  const Matrix<T> x = expand(all, Matrix<T>(0, 2));
  for (Index d = 0; d < 5; ++d) EXPECT_EQ(x(d, 1), static_cast<T>(d));
  eliminate(all, ae, be);
  EXPECT_TRUE(ae.isDiagonal());
  EXPECT_EQ(solve_eliminated(all, a, b), x);
}

TYPED_TEST(ConstraintsDense, VectorsAndCallerStorage) {
  using T = TypeParam;
  const Index n = 20;
  const std::vector<test::TestLine<T>> lines = random_lines<T>(n, 41);
  const AffineConstraints<T> c = make_constraints(n, lines);
  const Matrix<T> a = random_system<T>(n, 41, false);
  const Vector<T> b = random_matrix<T>(n, 1, 42);
  const Index nf = static_cast<Index>(c.free_dofs().size());

  // One right side as a vector, results converted to vectors.
  const Vector<T> br = reduce_rhs(c, a, b);
  const Vector<T> x = expand(c, reduce(c, a).partialPivLu().solve(br));
  EXPECT_LE(relative_error<T>(x, reference_solution<T>(a, b, lines)), solve_tolerance<T>());
  Matrix<T> ae = a;
  Vector<T> be = b;
  eliminate(c, ae, be);
  Vector<T> y = ae.partialPivLu().solve(be);
  distribute(c, y);
  EXPECT_LE(relative_error<T>(y, x), solve_tolerance<T>());

  // Versions writing into caller storage, also into blocks.
  Matrix<T> storage = Matrix<T>::Zero(nf + 2, 3);
  reduce_rhs(c, a, b, storage.block(1, 1, nf, 1));
  EXPECT_EQ(Vector<T>(storage.block(1, 1, nf, 1)), br);
  Matrix<T> full(n, 1);
  expand(c, br, full);
  EXPECT_EQ(full, expand(c, br));
  EXPECT_THROW(reduce_rhs(c, a, b, storage), std::invalid_argument);
  EXPECT_THROW(expand(c, br, storage), std::invalid_argument);
}

TYPED_TEST(ConstraintsDense, Laplacian1D) {
  using T = TypeParam;
  // -u'' = 0 on [0, 1] by finite differences, u(0) = 1 and u(1) = 3: the solution is linear, 1 + 2x, at every node.
  const Index n = 11;
  Matrix<T> a = Matrix<T>::Zero(n, n);
  for (Index i = 0; i < n; ++i) {
    a(i, i) = 2;
    if (i > 0) a(i, i - 1) = -1;
    if (i + 1 < n) a(i, i + 1) = -1;
  }
  const Vector<T> b = Vector<T>::Zero(n);
  AffineConstraints<T> dirichlet(n);
  dirichlet.constrain(0, T(1));
  dirichlet.constrain(n - 1, T(3));
  dirichlet.close();
  const Vector<T> u = solve_reduced<T>(dirichlet, a, b);
  const Vector<T> v = solve_eliminated<T>(dirichlet, a, b);
  for (Index i = 0; i < n; ++i) {
    const T exact = T(1) + T(2) * static_cast<T>(i) / static_cast<T>(n - 1);
    EXPECT_NEAR(u(i), exact, test::tolerance<T>(100));
    EXPECT_NEAR(v(i), exact, test::tolerance<T>(100));
  }

  // -u'' + u = 1 with a periodic condition, x_last = x_0, by P1 elements of size h with a lumped mass. The matrix is
  // that of the Neumann problem, whose end rows hold one element each; tying the ends adds them into the periodic row.
  // The solution is 1.
  const T h = T(1) / static_cast<T>(n - 1);
  Matrix<T> k = a / h;
  k(0, 0) = k(n - 1, n - 1) = T(1) / h;
  Vector<T> mass = Vector<T>::Constant(n, h);
  mass(0) = mass(n - 1) = h / 2;
  k.diagonal() += mass;
  AffineConstraints<T> tied(n);
  tied.constrain(n - 1, {{0, T(1)}});
  tied.close();
  const Vector<T> ones = Vector<T>::Ones(n);
  EXPECT_LE(relative_error<T>(solve_reduced<T>(tied, k, mass), ones), test::tolerance<T>(1000));
  EXPECT_LE(relative_error<T>(solve_eliminated<T>(tied, k, mass), ones), test::tolerance<T>(1000));
}

TYPED_TEST(ConstraintsDense, Errors) {
  using T = TypeParam;
  AffineConstraints<T> open(3);
  Matrix<T> a = Matrix<T>::Identity(3, 3);
  Matrix<T> b = Matrix<T>::Ones(3, 1);
  EXPECT_THROW(reduce(open, a), std::invalid_argument);
  EXPECT_THROW(reduce_rhs(open, a, b), std::invalid_argument);
  EXPECT_THROW(expand(open, b), std::invalid_argument);
  EXPECT_THROW(eliminate(open, a, b), std::invalid_argument);
  EXPECT_THROW(distribute(open, b), std::invalid_argument);

  AffineConstraints<T> c(3);
  c.constrain(1, T(2));
  c.close();
  Matrix<T> wrong = Matrix<T>::Identity(2, 3);
  EXPECT_THROW(reduce(c, wrong), std::invalid_argument);
  EXPECT_THROW(reduce_rhs(c, wrong, b), std::invalid_argument);
  EXPECT_THROW(reduce_rhs(c, a, Matrix<T>(2, 1)), std::invalid_argument);
  EXPECT_THROW(expand(c, Matrix<T>(3, 1)), std::invalid_argument);  // 2 free unknowns, not 3
  EXPECT_THROW(eliminate(c, wrong, b), std::invalid_argument);
  Matrix<T> short_rhs(2, 1);
  EXPECT_THROW(eliminate(c, a, short_rhs), std::invalid_argument);
  EXPECT_THROW(distribute(c, short_rhs), std::invalid_argument);
  try {
    reduce(c, wrong);
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("reduce: A is 2 x 3, expected 3 x 3"), std::string::npos) << e.what();
  }
}

}  // namespace
}  // namespace fe
