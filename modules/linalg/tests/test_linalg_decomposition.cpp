// Tests of the dense decompositions for the four scalars: LU with pivoting, Cholesky and LDL^T against Eigen's solvers,
// on one panel and on many, in RAM and on disk with and without resident panels (the same bits), for any number of
// threads (the same bits), with many right sides, the lower triangle only for Cholesky and LDL^T, and the errors.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <limits>
#include <stdexcept>
#include <utility>

#include "linalg_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgDecomposition : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgDecomposition, test::AllScalars);

/// A DenseMatrix holding a, in RAM or on disk.
template <class S>
DenseMatrix<S> dense(const Matrix<S>& a, bool disk, const std::filesystem::path& folder) {
  if (!disk) return DenseMatrix<S>(Matrix<S>(a));
  DenseMatrix<S> m(a.rows(), a.cols(), test::on_disk(folder));
  m.add(0, 0, a);
  return m;
}

/// The solutions of a X = b by a decomposition of a copy of a.
template <class S>
Matrix<S> solve(const Matrix<S>& a, const Matrix<S>& b, Factorization kind, const MatrixOptions& options, bool disk,
                const std::filesystem::path& folder, int threads = 1) {
  const Decomposition<S> d(dense(a, disk, folder), kind, options);
  Matrix<S> x = b;
  d.solve(x, threads);
  return x;
}

/// The matrix of each factorization: general, Hermitian positive definite, complex symmetric.
template <class S>
Matrix<S> matrix_for(Factorization kind, Index n, unsigned seed) {
  switch (kind) {
    case Factorization::lu:
      return test::general_matrix<S>(n, seed);
    case Factorization::cholesky:
      return test::hermitian_matrix<S>(n, seed);
    case Factorization::ldlt:
      return test::symmetric_matrix<S>(n, seed);
  }
  return {};
}

constexpr Factorization kinds[] = {Factorization::lu, Factorization::cholesky, Factorization::ldlt};

TYPED_TEST(LinalgDecomposition, SolvesLikeEigen) {
  using S = TypeParam;
  test::ScratchFolder folder("decomposition_eigen");
  for (const Factorization kind : kinds)
    for (const Index n : {1, 5, 37, 300}) {
      const Matrix<S> a = matrix_for<S>(kind, n, 20 + static_cast<unsigned>(n));
      const Matrix<S> b = test::random_matrix<S>(n, 3, 30);
      const Matrix<S> reference = a.partialPivLu().solve(b);
      for (const Index tile : {1, 4, 8, 37, 2048}) {
        MatrixOptions options;
        options.tile = tile;
        const Matrix<S> x = solve<S>(a, b, kind, options, false, folder.path());
        EXPECT_LE(test::relative_error<S>(x, reference), test::eps<S>(5000))
            << "factorization " << static_cast<int>(kind) << ", n = " << n << ", tile = " << tile;
      }
    }
}

TYPED_TEST(LinalgDecomposition, LuPivots) {
  using S = TypeParam;
  // Zeros on the diagonal: no step can go without an interchange. Panels of 6 columns are factorised column by
  // column; panels of 40 and 100 go through the recursion of lu_panel, which applies the interchanges of each half to
  // the other.
  const Index n = 100;
  Matrix<S> a = test::random_matrix<S>(n, n, 40);
  for (Index i = 0; i < n; ++i) {
    a(i, i) = S(0);
    a(i, (i + 1) % n) += S(static_cast<test::RealOf<S>>(2 * n));
  }
  const Matrix<S> b = test::random_matrix<S>(n, 2, 41);
  for (const Index tile : {6, 40, 100}) {
    MatrixOptions options;
    options.tile = tile;
    const Matrix<S> x = solve<S>(a, b, Factorization::lu, options, false, {});
    EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(2000)) << "tile " << tile;
  }
}

TYPED_TEST(LinalgDecomposition, LdltOfAnIndefiniteMatrix) {
  using S = TypeParam;
  const Index n = 60;
  Matrix<S> a = test::symmetric_matrix<S>(n, 50);
  for (Index i = 0; i < n; i += 2) a(i, i) -= S(static_cast<test::RealOf<S>>(3 * n));  // negative pivots too
  const Matrix<S> b = test::random_matrix<S>(n, 2, 51);
  MatrixOptions options;
  options.tile = 16;
  const Matrix<S> x = solve<S>(a, b, Factorization::ldlt, options, false, {});
  EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(2000));
}

TYPED_TEST(LinalgDecomposition, LowerTriangleOnly) {
  using S = TypeParam;
  const Index n = 50;
  const S nan(std::numeric_limits<test::RealOf<S>>::quiet_NaN());
  for (const Factorization kind : {Factorization::cholesky, Factorization::ldlt}) {
    const Matrix<S> a = matrix_for<S>(kind, n, 60);
    Matrix<S> lower = a;
    lower.template triangularView<Eigen::StrictlyUpper>().setConstant(nan);
    const Matrix<S> b = test::random_matrix<S>(n, 2, 61);
    MatrixOptions options;
    options.tile = 7;
    const Matrix<S> x = solve<S>(lower, b, kind, options, false, {});
    EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(2000));
  }
}

TYPED_TEST(LinalgDecomposition, DiskGivesTheSameBits) {
  using S = TypeParam;
  test::ScratchFolder folder("decomposition_disk");
  const Index n = 150, tile = 32;  // 5 panels
  for (const Factorization kind : kinds) {
    const Matrix<S> a = matrix_for<S>(kind, n, 70);
    const Matrix<S> b = test::random_matrix<S>(n, 4, 71);
    MatrixOptions options;
    options.tile = tile;
    const Matrix<S> in_ram = solve<S>(a, b, kind, options, false, folder.path());
    // Every panel resident (the default budget), none (two panels exactly), and three of five.
    const std::uint64_t panel = detail::storage_bytes(n, tile, sizeof(S));
    for (const std::uint64_t budget : {std::uint64_t(0), 2 * panel, 5 * panel}) {
      options.memory.budget = budget;
      const Matrix<S> on_disk = solve<S>(a, b, kind, options, true, folder.path());
      EXPECT_TRUE(test::same_bits<S>(on_disk, in_ram)) << "factorization " << static_cast<int>(kind)
                                                       << ", budget " << budget;
    }
    options.memory.budget = 2 * panel - 1;  // two panels do not fit
    EXPECT_THROW(solve<S>(a, b, kind, options, true, folder.path()), std::runtime_error);
  }
  EXPECT_EQ(folder.files(), 0);
}

TYPED_TEST(LinalgDecomposition, ThreadsGiveTheSameBits) {
  using S = TypeParam;
  test::ScratchFolder folder("decomposition_threads");
  const Index n = 700;  // pieces of rows and columns of 256 in the products and the solves
  for (const Factorization kind : kinds) {
    const Matrix<S> a = matrix_for<S>(kind, n, 80);
    const Matrix<S> b = test::random_matrix<S>(n, 300, 81);
    MatrixOptions options;
    options.tile = 300;
    const Matrix<S> one = solve<S>(a, b, kind, options, false, folder.path(), 1);
    EXPECT_LE(test::relative_error<S>(Matrix<S>(a * one), b), test::eps<S>(20000));
    options.threads = 8;
    EXPECT_TRUE(test::same_results<S>(solve<S>(a, b, kind, options, false, folder.path(), 0), one, test::eps<S>(20000)));
    options.threads = 3;
    EXPECT_TRUE(test::same_results<S>(solve<S>(a, b, kind, options, true, folder.path(), 5), one, test::eps<S>(20000)));
  }
}

TYPED_TEST(LinalgDecomposition, ConsumesTheMatrix) {
  using S = TypeParam;
  const Matrix<S> a = test::general_matrix<S>(20, 90);
  DenseMatrix<S> A{Matrix<S>(a)};
  Decomposition<S> d(std::move(A));
  EXPECT_EQ(A.rows(), 0);  // the factors took the storage of A
  EXPECT_EQ(d.size(), 20);
  EXPECT_EQ(d.kind(), Factorization::lu);
  // To keep the matrix, the decomposition takes a copy.
  const DenseMatrix<S> kept{Matrix<S>(a)};
  const Decomposition<S> e(kept.copy());
  EXPECT_TRUE(test::same_bits<S>(kept.matrix(), a));
  Decomposition<S> moved = std::move(d);
  Matrix<S> x = test::random_matrix<S>(20, 1, 91);
  EXPECT_NO_THROW(moved.solve(x));
  EXPECT_THROW(d.solve(x), std::invalid_argument);  // moved from
}

TYPED_TEST(LinalgDecomposition, EmptyMatrix) {
  using S = TypeParam;
  for (const Factorization kind : kinds) {
    const Decomposition<S> d(DenseMatrix<S>(0, 0), kind);
    Matrix<S> x(0, 3);
    EXPECT_NO_THROW(d.solve(x));
  }
}

TYPED_TEST(LinalgDecomposition, Errors) {
  using S = TypeParam;
  EXPECT_THROW(Decomposition<S>(DenseMatrix<S>(3, 4)), std::invalid_argument);
  Matrix<S> singular = test::general_matrix<S>(10, 100);
  singular.col(4).setZero();
  EXPECT_THROW(Decomposition<S>(DenseMatrix<S>(std::move(singular))), std::runtime_error);
  Matrix<S> indefinite = test::hermitian_matrix<S>(10, 101);
  indefinite(6, 6) = S(-1000);
  EXPECT_THROW(Decomposition<S>(DenseMatrix<S>(std::move(indefinite)), Factorization::cholesky), std::runtime_error);
  Matrix<S> swap = Matrix<S>::Zero(2, 2);
  swap(0, 1) = swap(1, 0) = S(1);
  EXPECT_THROW(Decomposition<S>(DenseMatrix<S>(std::move(swap)), Factorization::ldlt), std::runtime_error);
  const Decomposition<S> d(DenseMatrix<S>(test::general_matrix<S>(10, 102)));
  Matrix<S> wrong(9, 1);
  EXPECT_THROW(d.solve(wrong), std::invalid_argument);
  MatrixOptions options;
  options.tile = 0;
  EXPECT_THROW(Decomposition<S>(DenseMatrix<S>(test::general_matrix<S>(3, 103)), Factorization::lu, options),
               std::invalid_argument);
}

}  // namespace
}  // namespace fe
