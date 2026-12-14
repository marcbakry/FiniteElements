// Tests of GMRES for the four scalars: without preconditioner, with an exact decomposition (one iteration), with the
// decomposition of an approximation (a few iterations, the use of a coarse H-LU), refining the solutions of a
// decomposition, with several right sides including a zero one, with restarts, on a generator, the iteration limit and
// the errors.

#include <gtest/gtest.h>

#include <Eigen/QR>

#include <stdexcept>

#include "linalg_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgGmres : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgGmres, test::AllScalars);

/// The tolerance that the scalar can reach.
template <class S>
double tolerance() {
  return std::is_same_v<test::RealOf<S>, float> ? 1e-5 : 1e-11;
}

/// max over the columns of |b - A x| / |b|.
template <class S>
double worst_residual(const Matrix<S>& a, const Matrix<S>& x, const Matrix<S>& b) {
  double worst = 0;
  for (Index c = 0; c < b.cols(); ++c)
    if (b.col(c).norm() > 0)
      worst = std::max(worst, static_cast<double>((b.col(c) - a * x.col(c)).norm() / b.col(c).norm()));
  return worst;
}

TYPED_TEST(LinalgGmres, WithoutPreconditioner) {
  using S = TypeParam;
  const Index n = 80;
  const Matrix<S> a = test::general_matrix<S>(n, 1);
  const Matrix<S> b = test::random_matrix<S>(n, 3, 2);
  const DenseMatrix<S> A{Matrix<S>(a)};
  Matrix<S> x = Matrix<S>::Zero(n, 3);
  GmresOptions options;
  options.tolerance = tolerance<S>();
  const std::vector<GmresResult> results = gmres(A, b, x, nullptr, options);
  ASSERT_EQ(results.size(), 3u);
  for (const GmresResult& result : results) {
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.residual, options.tolerance);
    EXPECT_GT(result.iterations, 1);
  }
  EXPECT_LE(worst_residual<S>(a, x, b), options.tolerance);
}

TYPED_TEST(LinalgGmres, OneCycleReachesTheMinimalResidual) {
  using S = TypeParam;
  using R = test::RealOf<S>;
  // After one cycle of m steps from x = 0, GMRES holds the x of the Krylov space K_m(A, b) whose residual is the
  // smallest. The reference solves that least-squares problem directly, by Householder QR of A V, V an orthonormal
  // basis of K_m: it checks the rotations, including their complex phases, which restarts would otherwise hide.
  const Index n = 60;
  const int m = 8;
  Matrix<S> a = test::random_matrix<S>(n, n, 30);
  a.diagonal().array() += S(8);  // eigenvalues around 8 within about 4.5: slow enough to leave a residual
  const Matrix<S> b = test::random_matrix<S>(n, 1, 31);
  Matrix<S> V(n, m);
  V.col(0) = b / b.norm();
  for (int j = 1; j < m; ++j) {
    Vector<S> w = a * V.col(j - 1);
    for (int pass = 0; pass < 2; ++pass)
      for (int i = 0; i < j; ++i) w -= V.col(i).dot(w) * V.col(i);
    V.col(j) = w / w.norm();
  }
  const Matrix<S> AV = a * V;
  const Vector<S> y = AV.colPivHouseholderQr().solve(b);
  const double reference = static_cast<double>((b - AV * y).norm() / b.norm());

  const DenseMatrix<S> A{Matrix<S>(a)};
  Matrix<S> x = Matrix<S>::Zero(n, 1);
  GmresOptions options;
  options.tolerance = 1e-15;  // not reached: the cycle runs its m steps
  options.restart = m;
  options.max_iterations = m;
  const GmresResult result = gmres(A, b, x, nullptr, options)[0];
  EXPECT_EQ(result.iterations, m);
  EXPECT_FALSE(result.converged);
  EXPECT_GT(reference, 1e-4);
  EXPECT_NEAR(result.residual, reference, reference * (std::is_same_v<R, float> ? 1e-2 : 1e-8));
}

TYPED_TEST(LinalgGmres, ExactPreconditionerTakesOneIteration) {
  using S = TypeParam;
  const Index n = 60;
  const Matrix<S> a = test::general_matrix<S>(n, 3);
  const Matrix<S> b = test::random_matrix<S>(n, 2, 4);
  const DenseMatrix<S> A{Matrix<S>(a)};
  const Decomposition<S> M(A.copy());
  Matrix<S> x = Matrix<S>::Zero(n, 2);
  GmresOptions options;
  options.tolerance = tolerance<S>() * 10;
  for (const GmresResult& result : gmres(A, b, x, &M, options)) {
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 2);
  }
}

TYPED_TEST(LinalgGmres, ApproximatePreconditioner) {
  using S = TypeParam;
  // M decomposes A plus a perturbation of 1 %, as an H-LU at a coarse tolerance would.
  const Index n = 120;
  const Matrix<S> a = test::general_matrix<S>(n, 5);
  const Matrix<S> perturbed = a + Matrix<S>(test::random_matrix<S>(n, n, 6) * S(0.01f * static_cast<float>(n) / 10));
  const Matrix<S> b = test::random_matrix<S>(n, 4, 7);
  const DenseMatrix<S> A{Matrix<S>(a)};
  const Decomposition<S> M{DenseMatrix<S>(Matrix<S>(perturbed))};
  Matrix<S> x = Matrix<S>::Zero(n, 4);
  GmresOptions options;
  options.tolerance = tolerance<S>();
  options.threads = 2;
  int most = 0;
  for (const GmresResult& result : gmres(A, b, x, &M, options)) {
    EXPECT_TRUE(result.converged);
    most = std::max(most, result.iterations);
  }
  EXPECT_LE(most, 12);
  EXPECT_LE(worst_residual<S>(a, x, b), options.tolerance);

  // Refinement: the solutions of an approximate decomposition as initial guesses.
  Matrix<S> refined = b;
  M.solve(refined);
  const double initial = worst_residual<S>(a, refined, b);
  EXPECT_GT(initial, options.tolerance);
  for (const GmresResult& result : gmres(A, b, refined, &M, options)) {
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, most);
  }
}

TYPED_TEST(LinalgGmres, ZeroColumnRestartsAndGenerators) {
  using S = TypeParam;
  const Index n = 70;
  const Matrix<S> a = test::general_matrix<S>(n, 8);
  Matrix<S> b = test::random_matrix<S>(n, 3, 9);
  b.col(1).setZero();
  // A generator: the default product through entries().
  const auto A = generator<S>(n, n, [&a](IndexList rows, IndexList cols, MatrixOut<S> out) {
    for (Index j = 0; j < cols.size(); ++j)
      for (Index i = 0; i < rows.size(); ++i) out(i, j) = a(rows[i], cols[j]);
  });
  Matrix<S> x = Matrix<S>::Ones(n, 3);
  GmresOptions options;
  options.tolerance = tolerance<S>();
  options.restart = 5;  // many cycles
  const std::vector<GmresResult> results = gmres(A, b, x, nullptr, options);
  EXPECT_TRUE(results[1].converged);
  EXPECT_EQ(results[1].iterations, 0);
  EXPECT_TRUE(x.col(1).isZero(0));
  EXPECT_TRUE(results[0].converged && results[2].converged);
  EXPECT_GT(results[0].iterations, 5);  // more than one cycle
  EXPECT_LE(worst_residual<S>(a, x, b), options.tolerance);
}

TYPED_TEST(LinalgGmres, IterationLimit) {
  using S = TypeParam;
  const Index n = 100;
  const Matrix<S> a = test::random_matrix<S>(n, n, 10);  // not dominant: slow convergence
  const Matrix<S> b = test::random_matrix<S>(n, 1, 11);
  const DenseMatrix<S> A{Matrix<S>(a)};
  Matrix<S> x = Matrix<S>::Zero(n, 1);
  GmresOptions options;
  options.tolerance = tolerance<S>();
  options.max_iterations = 7;
  const GmresResult result = gmres(A, b, x, nullptr, options)[0];
  EXPECT_FALSE(result.converged);
  EXPECT_EQ(result.iterations, 7);
  EXPECT_GT(result.residual, options.tolerance);
  EXPECT_LT(result.residual, 1);
}

TYPED_TEST(LinalgGmres, Errors) {
  using S = TypeParam;
  const DenseMatrix<S> A{test::general_matrix<S>(10, 12)};
  const DenseMatrix<S> rectangular(10, 9);
  const Matrix<S> b = test::random_matrix<S>(10, 1, 13);
  Matrix<S> x = Matrix<S>::Zero(10, 1), wrong = Matrix<S>::Zero(9, 1);
  EXPECT_THROW(gmres(rectangular, b, x), std::invalid_argument);
  EXPECT_THROW(gmres(A, b, wrong), std::invalid_argument);
  const Decomposition<S> M(DenseMatrix<S>(test::general_matrix<S>(9, 14)));
  EXPECT_THROW(gmres(A, b, x, &M), std::invalid_argument);
  GmresOptions options;
  options.restart = 0;
  EXPECT_THROW(gmres(A, b, x, nullptr, options), std::invalid_argument);
  options.restart = 10;
  options.tolerance = 0;
  EXPECT_THROW(gmres(A, b, x, nullptr, options), std::invalid_argument);
}

}  // namespace
}  // namespace fe
