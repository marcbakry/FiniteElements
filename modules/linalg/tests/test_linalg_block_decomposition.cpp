// Tests of the block decompositions for the four scalars: LU, Cholesky and LDL^T of block matrices against Eigen, with
// pivoting inside the diagonal blocks, the fill-in of zero blocks (in RAM and on disk), blocks of the user, blocks on
// disk and diagonal blocks on disk, the lower blocks only for Cholesky and LDL^T, the independence of the number of
// threads, files, GMRES on a block matrix, and the errors.

#include <gtest/gtest.h>

#include <Eigen/LU>

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "block_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgBlockDecomposition : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgBlockDecomposition, test::AllScalars);

using test::Kind;

constexpr Factorization kinds[] = {Factorization::lu, Factorization::cholesky, Factorization::ldlt};

/// A matrix of the factorization (general, Hermitian positive definite, complex symmetric) whose blocks of the pattern
/// `kinds` (symmetric for Cholesky and LDL^T) are zero, and the block matrix of it.
template <class S>
BlockMatrix<S> system(Factorization factorization, const std::vector<Index>& sizes, const std::vector<Kind>& pattern,
                      const std::filesystem::path& folder, Matrix<S>& a, unsigned seed) {
  Index n = 0;
  for (const Index size : sizes) n += size;
  const Matrix<S> r = test::random_matrix<S>(n, n, seed);
  // Zero the blocks of the pattern first, then make the matrix dominant on the diagonal, so that every diagonal block
  // is invertible and the decomposition without pivoting across blocks is stable.
  Matrix<S> m = r;
  BlockMatrix<S> shape(sizes, sizes);
  for (int i = 0; i < shape.block_rows(); ++i)
    for (int j = 0; j < shape.block_cols(); ++j)
      if (pattern[static_cast<std::size_t>(i) * sizes.size() + static_cast<std::size_t>(j)] == Kind::zero)
        m.block(shape.row_offset(i), shape.col_offset(j), sizes[static_cast<std::size_t>(i)],
                sizes[static_cast<std::size_t>(j)])
            .setZero();
  if (factorization == Factorization::lu) {
    a = m;
  } else if (factorization == Factorization::cholesky) {
    a = (m + m.adjoint()) / S(2);
  } else {
    a = (m + m.transpose()) / S(2);
  }
  a.diagonal().array() += S(static_cast<test::RealOf<S>>(n));
  return test::block_matrix<S>(a, sizes, sizes, pattern, folder);
}

/// The solutions of the block decomposition of A for b.
template <class S>
Matrix<S> solve(BlockMatrix<S>&& A, Factorization factorization, const Matrix<S>& b, const MatrixOptions& options = {},
                int threads = 1) {
  const Decomposition<S> d(std::move(A), factorization, options);
  Matrix<S> x = b;
  d.solve(x, threads);
  return x;
}

TYPED_TEST(LinalgBlockDecomposition, SolvesLikeEigen) {
  using S = TypeParam;
  test::ScratchFolder folder("block_decomposition_eigen");
  // Three blocks of different sizes; the zero blocks (1, 2) and (2, 1) receive products at the first step (fill-in);
  // a block of the user and blocks on disk.
  const std::vector<Index> sizes = {30, 17, 45};
  const std::vector<Kind> pattern = {Kind::ram,  Kind::disk, Kind::ram,   //
                                     Kind::user, Kind::ram,  Kind::zero,  //
                                     Kind::disk, Kind::zero, Kind::disk};
  for (const Factorization factorization : kinds) {
    std::vector<Kind> p = pattern;
    if (factorization != Factorization::lu) p[1] = p[3] = Kind::user;  // the pattern of a symmetric matrix
    Matrix<S> a;
    BlockMatrix<S> A = system<S>(factorization, sizes, p, folder.path(), a, 10);
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 3, 11);
    MatrixOptions options;
    options.tile = 8;  // several panels in each diagonal block
    const Matrix<S> x = solve<S>(std::move(A), factorization, b, options);
    EXPECT_EQ(A.rows(), 0);  // the factors took the blocks
    EXPECT_LE(test::relative_error<S>(x, Matrix<S>(a.partialPivLu().solve(b))), test::eps<S>(5000))
        << "factorization " << static_cast<int>(factorization);
  }
}

TYPED_TEST(LinalgBlockDecomposition, PivotsInsideTheDiagonalBlocks) {
  using S = TypeParam;
  // Diagonal blocks with zeros on their diagonal: LU pivots inside each of them.
  const std::vector<Index> sizes = {12, 20};
  Matrix<S> a = test::random_matrix<S>(32, 32, 20);
  for (Index i = 0; i < 32; ++i) {
    const Index first = i < 12 ? 0 : 12, size = i < 12 ? 12 : 20;
    a(i, i) = S(0);
    a(i, first + (i - first + 1) % size) += S(64);
  }
  BlockMatrix<S> A = test::block_matrix<S>(a, sizes, sizes, {Kind::ram, Kind::ram, Kind::ram, Kind::ram}, {});
  const Matrix<S> b = test::random_matrix<S>(32, 2, 21);
  MatrixOptions options;
  options.tile = 5;
  const Matrix<S> x = solve<S>(std::move(A), Factorization::lu, b, options);
  EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(5000));
}

TYPED_TEST(LinalgBlockDecomposition, LowerBlocksOnly) {
  using S = TypeParam;
  test::ScratchFolder folder("block_decomposition_lower");
  const std::vector<Index> sizes = {10, 14, 9};
  const S nan(std::numeric_limits<test::RealOf<S>>::quiet_NaN());
  for (const Factorization factorization : {Factorization::cholesky, Factorization::ldlt}) {
    Matrix<S> a;
    BlockMatrix<S> A = system<S>(factorization, sizes, std::vector<Kind>(9, Kind::ram), folder.path(), a, 30);
    // NaN in the upper blocks and in the strict upper triangle of the diagonal blocks: never read.
    for (int i = 0; i < 3; ++i)
      for (int j = i + 1; j < 3; ++j)
        A.put(i, j, DenseMatrix<S>(Matrix<S>::Constant(sizes[static_cast<std::size_t>(i)],
                                                        sizes[static_cast<std::size_t>(j)], nan)));
    BlockMatrix<S> B(sizes, sizes);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j <= i; ++j) {
        Matrix<S> block(sizes[static_cast<std::size_t>(i)], sizes[static_cast<std::size_t>(j)]);
        A.dense(i, j).read(0, 0, block);
        if (i == j) block.template triangularView<Eigen::StrictlyUpper>().setConstant(nan);
        B.put(i, j, DenseMatrix<S>(std::move(block)));
      }
    for (int i = 0; i < 3; ++i)
      for (int j = i + 1; j < 3; ++j)
        B.put(i, j, DenseMatrix<S>(Matrix<S>::Constant(sizes[static_cast<std::size_t>(i)],
                                                        sizes[static_cast<std::size_t>(j)], nan)));
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 2, 31);
    const Matrix<S> x = solve<S>(std::move(B), factorization, b);
    EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(5000));
  }
}

TYPED_TEST(LinalgBlockDecomposition, OnDisk) {
  using S = TypeParam;
  test::ScratchFolder folder("block_decomposition_disk");
  const std::vector<Index> sizes = {25, 35, 20};
  // Every block on disk, the diagonal ones included, and the fill-in of the zero blocks (1, 2) and (2, 1), which goes
  // on disk too: the budget holds two panels of the largest diagonal block and little more.
  const std::vector<Kind> pattern = {Kind::disk, Kind::disk, Kind::disk,  //
                                     Kind::disk, Kind::disk, Kind::zero,  //
                                     Kind::disk, Kind::zero, Kind::disk};
  for (const Factorization factorization : kinds) {
    Matrix<S> a;
    BlockMatrix<S> A = system<S>(factorization, sizes, pattern, folder.path(), a, 40);
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 2, 41);
    MatrixOptions options;
    options.tile = 6;
    options.memory.folder = folder.path();
    options.memory.budget = (2 * 35 * 6 + 100) * sizeof(S);  // the fill-in, 700 entries for LU, does not fit
    const Matrix<S> x = solve<S>(std::move(A), factorization, b, options);
    EXPECT_LE(test::relative_error<S>(x, Matrix<S>(a.partialPivLu().solve(b))), test::eps<S>(5000))
        << "factorization " << static_cast<int>(factorization);
  }
  EXPECT_EQ(folder.files(), 0);
}

TYPED_TEST(LinalgBlockDecomposition, ThreadsAndManyBlocks) {
  using S = TypeParam;
  test::ScratchFolder folder("block_decomposition_threads");
  // Six blocks with zero blocks scattered: the fill-in follows the pattern of the elimination.
  const std::vector<Index> sizes = {40, 7, 33, 21, 50, 12};
  std::vector<Kind> pattern(36, Kind::ram);
  for (const auto& [i, j] : std::vector<std::pair<int, int>>{{0, 3}, {3, 0}, {1, 4}, {4, 1}, {2, 5}, {5, 2}, {0, 5},
                                                             {5, 0}, {1, 2}, {2, 1}})
    pattern[static_cast<std::size_t>(6 * i + j)] = Kind::zero;
  for (const Factorization factorization : kinds) {
    Matrix<S> a;
    BlockMatrix<S> A = system<S>(factorization, sizes, pattern, folder.path(), a, 50);
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 300, 51);
    MatrixOptions options;
    options.tile = 16;
    const BlockMatrix<S> copy = A.copy();
    const Matrix<S> one = solve<S>(std::move(A), factorization, b, options, 1);
    EXPECT_LE(test::relative_error<S>(Matrix<S>(a * one), b), test::eps<S>(20000));
    options.threads = 8;
    BlockMatrix<S> again = copy.copy();
    EXPECT_TRUE(test::same_results<S>(solve<S>(std::move(again), factorization, b, options, 0), one,
                                      test::eps<S>(20000)));
  }
}

TYPED_TEST(LinalgBlockDecomposition, Files) {
  using S = TypeParam;
  test::ScratchFolder folder("block_decomposition_files");
  const std::filesystem::path file = folder.path() / "factors.fe";
  const std::vector<Index> sizes = {15, 22};
  for (const Factorization factorization : kinds) {
    Matrix<S> a;
    BlockMatrix<S> A =
        system<S>(factorization, sizes, {Kind::ram, Kind::disk, Kind::disk, Kind::ram}, folder.path(), a, 60);
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 2, 61);
    MatrixOptions options;
    options.tile = 7;
    const Decomposition<S> d(std::move(A), factorization, options);
    Matrix<S> expected = b;
    d.solve(expected);
    d.save(file);
    EXPECT_EQ(file_info(file).factorization, factorization);
    for (const MemoryOptions& memory : {MemoryOptions{}, test::on_disk(folder.path())}) {
      const Decomposition<S> e = Decomposition<S>::load(file, memory);
      Matrix<S> x = b;
      e.solve(x);
      EXPECT_TRUE(test::same_bits<S>(x, expected));
    }
  }
}

TYPED_TEST(LinalgBlockDecomposition, Gmres) {
  using S = TypeParam;
  const std::vector<Index> sizes = {20, 30};
  Matrix<S> a = test::random_matrix<S>(50, 50, 70);
  a.diagonal().array() += S(50);
  const BlockMatrix<S> A = test::block_matrix<S>(a, sizes, sizes, {Kind::ram, Kind::user, Kind::zero, Kind::ram}, {});
  const Matrix<S> b = test::random_matrix<S>(50, 2, 71);
  Matrix<S> x = Matrix<S>::Zero(50, 2);
  GmresOptions options;
  options.tolerance = std::is_same_v<test::RealOf<S>, float> ? 1e-5 : 1e-11;
  for (const GmresResult& result : gmres(A, b, x, nullptr, options)) EXPECT_TRUE(result.converged);
  EXPECT_LE(test::relative_error<S>(Matrix<S>(a * x), b), test::eps<S>(1e5));
}

TYPED_TEST(LinalgBlockDecomposition, Errors) {
  using S = TypeParam;
  BlockMatrix<S> rectangular({3, 4}, {4, 3});
  EXPECT_THROW(Decomposition<S>(std::move(rectangular)), std::invalid_argument);
  BlockMatrix<S> zero_diagonal({3, 4}, {3, 4});
  zero_diagonal.put(0, 0, DenseMatrix<S>(test::general_matrix<S>(3, 80)));
  zero_diagonal.put(1, 0, DenseMatrix<S>(test::random_matrix<S>(4, 3, 81)));
  EXPECT_THROW(Decomposition<S>(std::move(zero_diagonal)), std::runtime_error);
  BlockMatrix<S> singular({3}, {3});
  singular.put(0, 0, DenseMatrix<S>(3, 3));  // a dense block of zeros: a zero pivot inside it
  EXPECT_THROW(Decomposition<S>(std::move(singular)), std::runtime_error);
}

}  // namespace
}  // namespace fe
