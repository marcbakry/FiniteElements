// Tests of the sparse blocks of block matrices for the four scalars: their storage, the products on several threads,
// the copies, the sums, the files and the damaged ones; the leaves that a decomposition makes of them; the
// decompositions with and without clusters, in RAM and on disk; the clusters given by set_clusters, for dense blocks
// too; GMRES; and the errors.

#include <gtest/gtest.h>

#include <Eigen/LU>
#include <Eigen/SparseCore>

#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

#include "block_test_helpers.hpp"
#include "fe/linalg/detail/h_factors.hpp"
#include "fe/linalg/gmres.hpp"
#include "h_test_helpers.hpp"

namespace fe {
namespace {

using test::h_options;
using test::RealOf;
using test::tolerance_for;
using test::tree_of;
using C = std::complex<double>;
constexpr Factorization all_kinds[] = {Factorization::lu, Factorization::cholesky, Factorization::ldlt};

template <class S>
class LinalgSparseBlocks : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgSparseBlocks, test::AllScalars);

/// A random matrix with about `per_column` entries in each column, and some columns and rows without any.
template <class S>
Eigen::SparseMatrix<S> random_sparse(Index rows, Index cols, int per_column, unsigned seed) {
  std::mt19937 random(seed);
  std::vector<Eigen::Triplet<S>> entries;
  for (Index j = 0; j < cols; ++j)
    for (int k = 0; k < per_column && j % 7 != 3; ++k) {
      const auto i = static_cast<int>(random() % static_cast<unsigned>(rows));
      if (i % 11 != 5) entries.emplace_back(i, static_cast<int>(j), test::random_scalar<S>(random));
    }
  Eigen::SparseMatrix<S> A(rows, cols);
  A.setFromTriplets(entries.begin(), entries.end());
  return A;
}

/// n x n x n points of a grid of step 1.
Eigen::Matrix3Xd grid(int n) {
  Eigen::Matrix3Xd x(3, n * n * n);
  for (int i = 0; i < n * n * n; ++i) x.col(i) << i % n, (i / n) % n, i / (n * n);
  return x;
}

/// A matrix between neighbours of a cloud of points: general for LU, Hermitian positive definite for Cholesky and
/// complex symmetric for LDL^T. The neighbours are at a distance of at most `reach`.
template <class S>
Eigen::SparseMatrix<S> neighbours(Factorization kind, const Eigen::Matrix3Xd& x, double reach = 1.1) {
  std::vector<Eigen::Triplet<S>> entries;
  for (int j = 0; j < x.cols(); ++j)
    for (int i = 0; i < x.cols(); ++i) {
      const Eigen::Vector3d d = x.col(i) - x.col(j);
      if (d.norm() > reach) continue;
      C value = i == j ? C(8, kind == Factorization::cholesky ? 0 : 1) : C(-1);
      if (i != j && kind == Factorization::cholesky) value *= std::exp(C(0, d.sum()));
      if (i != j && kind == Factorization::lu) value *= C(1 + 0.1 * d.sum(), 0.2);
      if constexpr (test::is_complex<S>)
        entries.emplace_back(i, j, S(value));
      else
        entries.emplace_back(i, j, static_cast<S>(value.real()));
    }
  Eigen::SparseMatrix<S> A(x.cols(), x.cols());
  A.setFromTriplets(entries.begin(), entries.end());
  return A;
}

TYPED_TEST(LinalgSparseBlocks, Storage) {
  using S = TypeParam;
  BlockMatrix<S> A({30, 20}, {30, 50});
  Eigen::SparseMatrix<S> a = random_sparse<S>(20, 50, 4, 1);
  const Matrix<S> dense = a;
  const S* const values = a.valuePtr();
  A.put(1, 1, std::move(a));
  EXPECT_EQ(a.rows(), 0);  // moved, not copied
  EXPECT_EQ(A.format(1, 1), Format::sparse);
  EXPECT_EQ(A.sparse(1, 1).valuePtr(), values);
  EXPECT_TRUE(test::same_bits<S>(Matrix<S>(A.sparse(1, 1)), dense));
  // A matrix that is not compressed, and one whose rows are not sorted.
  Eigen::SparseMatrix<S> inserted(30, 30);
  inserted.reserve(Eigen::VectorXi::Constant(30, 5));
  for (int i = 29; i > 19; --i) inserted.insert(i, 4) = S(RealOf<S>(i));
  ASSERT_FALSE(inserted.isCompressed());
  const Matrix<S> expected = inserted;
  A.put(0, 0, std::move(inserted));
  EXPECT_TRUE(A.sparse(0, 0).isCompressed());
  EXPECT_TRUE(test::same_bits<S>(Matrix<S>(A.sparse(0, 0)), expected));
  Eigen::SparseMatrix<S> unsorted(30, 30);
  unsorted.resizeNonZeros(3);
  for (int k = 0; k < 3; ++k) unsorted.innerIndexPtr()[k] = 2 * (2 - k), unsorted.valuePtr()[k] = S(RealOf<S>(k + 1));
  for (int j = 0; j < 30; ++j) unsorted.outerIndexPtr()[j + 1] = 3;  // column 0: the rows 4, 2, 0
  A.put(0, 0, std::move(unsorted));
  EXPECT_EQ(A.sparse(0, 0).innerIndexPtr()[0], 0);
  EXPECT_EQ(A.sparse(0, 0).coeff(4, 0), S(1));
  EXPECT_EQ(A.sparse(0, 0).coeff(0, 0), S(3));
  A.put(0, 0, DenseMatrix<S>(30, 30));  // another format instead
  EXPECT_EQ(A.format(0, 0), Format::dense);
  // Errors.
  EXPECT_THROW(A.sparse(0, 0), std::invalid_argument);
  EXPECT_THROW(A.sparse(0, 2), std::invalid_argument);
  EXPECT_THROW(A.dense(1, 1), std::invalid_argument);
  EXPECT_THROW(A.put(0, 1, Eigen::SparseMatrix<S>(30, 49)), std::invalid_argument);
  const auto tree = tree_of<S>(test::sphere_points(30)), small = tree_of<S>(test::sphere_points(20));
  EXPECT_NO_THROW(A.set_clusters(0, tree));
  EXPECT_NO_THROW(A.set_clusters(0, nullptr));
  EXPECT_THROW(A.set_clusters(0, small), std::invalid_argument);
  EXPECT_THROW(A.set_clusters(1, small), std::invalid_argument);  // 20 rows and 50 columns
  EXPECT_THROW(A.set_clusters(2, small), std::invalid_argument);
  EXPECT_THROW(A.set_clusters(-1, small), std::invalid_argument);
}

TYPED_TEST(LinalgSparseBlocks, Products) {
  // Beside a dense block, with enough entries for several threads, and the same bits for any number of them.
  using S = TypeParam;
  const Index m = 3001, n = 2500;
  const Matrix<S> d = test::random_matrix<S>(m, 3, 1);
  BlockMatrix<S> A({m, 10}, {3, n});
  A.put(0, 0, DenseMatrix<S>(Matrix<S>(d)));
  A.put(0, 1, random_sparse<S>(m, n, 60, 2));
  A.put(1, 1, random_sparse<S>(10, n, 1, 3));
  A.put(1, 0, Eigen::SparseMatrix<S>(10, 3));  // without entries
  Matrix<S> a = Matrix<S>::Zero(m + 10, n + 3);
  a.topLeftCorner(m, 3) = d;
  a.topRightCorner(m, n) = Matrix<S>(A.sparse(0, 1));
  a.bottomRightCorner(10, n) = Matrix<S>(A.sparse(1, 1));
  const S alpha = test::is_complex<S> ? S(2) : S(-1), beta(3);
  for (const Index columns : {1, 5}) {
    const Matrix<S> X = test::random_matrix<S>(n + 3, columns, 4), Y0 = test::random_matrix<S>(m + 10, columns, 5);
    Matrix<S> one = Y0;
    A.multiply(alpha, X, beta, one, 1);
    EXPECT_LE(test::relative_error<S>(one, Matrix<S>(alpha * a * X + beta * Y0)), test::eps<S>(1000));
    for (const int threads : {2, 3, 8}) {
      Matrix<S> y = Y0;
      A.multiply(alpha, X, beta, y, threads);
      EXPECT_TRUE(test::same_results<S>(y, one, test::eps<S>(1000))) << threads << " threads";
    }
  }
}

TYPED_TEST(LinalgSparseBlocks, CopiesAndSums) {
  using S = TypeParam;
  test::ScratchFolder folder("sparse_copies");
  const Index n = 40;
  const auto matrix = [&](unsigned seed) {
    BlockMatrix<S> A({n, n}, {n, n});
    A.put(0, 0, random_sparse<S>(n, n, 5, seed));
    A.put(1, 1, DenseMatrix<S>(test::random_matrix<S>(n, n, seed + 1)));
    return A;
  };
  BlockMatrix<S> A = matrix(1), B = matrix(11);
  B.put(1, 0, random_sparse<S>(n, n, 3, 12));
  const Matrix<S> a = test::entries(A), b = test::entries(B);
  // The dense block goes on disk when the two blocks do not fit, and the sparse one stays in RAM.
  MemoryOptions memory;
  memory.folder = folder.path();
  const std::uint64_t dense_bytes = detail::storage_bytes(n, n, sizeof(S));
  const std::uint64_t sparse_bytes = detail::sparse_bytes<S>(n, A.sparse(0, 0).nonZeros());
  EXPECT_EQ(sparse_bytes, std::uint64_t(A.sparse(0, 0).nonZeros()) * (sizeof(S) + 4) + 4 * (n + 1));
  for (const bool fits : {true, false}) {
    memory.budget = dense_bytes + sparse_bytes - (fits ? 0 : 1);
    const BlockMatrix<S> copy = A.copy(memory);
    EXPECT_EQ(copy.format(0, 0), Format::sparse);
    EXPECT_NE(copy.sparse(0, 0).valuePtr(), A.sparse(0, 0).valuePtr());
    EXPECT_EQ(copy.dense(1, 1).in_core(), fits);
    EXPECT_TRUE(test::same_bits<S>(test::entries(copy), a));
  }
  // Two sparse blocks, and a zero block that receives one.
  add(-2, B, A);
  EXPECT_EQ(A.format(0, 0), Format::sparse);
  EXPECT_EQ(A.format(1, 0), Format::sparse);
  EXPECT_EQ(A.format(0, 1), Format::zero);
  EXPECT_LE(test::relative_error<S>(test::entries(A), Matrix<S>(a - S(2) * b)), test::eps<S>(100));
  // A sparse block and one of another format, on both sides.
  BlockMatrix<S> other = matrix(21);
  other.put(0, 0, DenseMatrix<S>(n, n));
  EXPECT_THROW(add(1, other, A), std::invalid_argument);
  EXPECT_THROW(add(1, A, other), std::invalid_argument);
}

TYPED_TEST(LinalgSparseBlocks, Files) {
  using S = TypeParam;
  test::ScratchFolder folder("sparse_files");
  const std::filesystem::path file = folder.path() / "a.fe", damaged = folder.path() / "b.fe";
  const Index n = 60;
  const auto tree = tree_of<S>(test::sphere_points(n));
  BlockMatrix<S> A({n, 20}, {n, 20, 30});
  A.put(0, 0, random_sparse<S>(n, n, 4, 1));
  A.put(0, 2, random_sparse<S>(n, 30, 2, 2));
  A.put(1, 0, DenseMatrix<S>(test::random_matrix<S>(20, n, 3)));
  A.put(1, 1, Eigen::SparseMatrix<S>(20, 20));
  A.set_clusters(0, tree);
  A.save(file);
  EXPECT_EQ(file_info(file).version, 2);
  for (const bool disk : {false, true}) {
    const BlockMatrix<S> B = BlockMatrix<S>::load(file, disk ? test::on_disk(folder.path()) : MemoryOptions{});
    EXPECT_EQ(B.format(0, 0), Format::sparse);
    EXPECT_EQ(B.format(0, 1), Format::zero);
    EXPECT_EQ(B.sparse(1, 1).nonZeros(), 0);
    EXPECT_EQ(B.dense(1, 0).in_core(), !disk);
    EXPECT_TRUE(test::same_bits<S>(test::entries(B), test::entries(A)));
    const auto& clusters = detail::BlockAccess<S>::clusters(B);
    ASSERT_EQ(clusters.size(), 2u);
    ASSERT_TRUE(clusters[0]);
    EXPECT_TRUE(detail::ClusterAccess::same(*clusters[0], *tree));
    EXPECT_FALSE(clusters[1]);
  }
  std::filesystem::copy_file(file, damaged);
  std::filesystem::resize_file(damaged, std::filesystem::file_size(file) - 8);
  EXPECT_THROW(BlockMatrix<S>::load(damaged), std::runtime_error);
}

TYPED_TEST(LinalgSparseBlocks, DamagedFiles) {
  // The file of an identity matrix with its clusters, where one 32-bit number is replaced by another one: a number of
  // entries, the size of the tree, the starts of the columns, and the rows of the entries.
  using S = TypeParam;
  test::ScratchFolder folder("sparse_damaged_files");
  const std::filesystem::path file = folder.path() / "a.fe", damaged = folder.path() / "b.fe";
  const Index n = 60;
  Eigen::SparseMatrix<S> identity(n, n);
  identity.setIdentity();
  BlockMatrix<S> A({n}, {n});
  A.put(0, 0, std::move(identity));
  A.set_clusters(0, tree_of<S>(test::sphere_points(n)));
  A.save(file);
  const auto load_with = [&](std::uint64_t at, std::int32_t value) {
    std::filesystem::copy_file(file, damaged, std::filesystem::copy_options::overwrite_existing);
    std::fstream stream(damaged, std::ios::binary | std::ios::in | std::ios::out);
    stream.seekp(static_cast<std::streamoff>(at));
    stream.write(reinterpret_cast<const char*>(&value), 4);
    stream.close();
    return BlockMatrix<S>::load(damaged);
  };
  const std::uint64_t entries = 32 + 8 * 5,
                      tree = entries + 8 + 8;  // after the numbers of blocks, the sizes, the format
  const std::uint64_t rows = std::filesystem::file_size(file) - n * (sizeof(S) + 4), starts = rows - 4 * (n + 1);
  EXPECT_NO_THROW(load_with(entries, n));
  EXPECT_THROW(load_with(entries, n - 1), std::invalid_argument);
  EXPECT_THROW(load_with(entries + 4, -1), std::invalid_argument);  // a negative number
  EXPECT_THROW(load_with(entries + 4, 1), std::invalid_argument);   // 2^32 entries more
  EXPECT_NO_THROW(load_with(tree + 8, n));
  EXPECT_THROW(load_with(tree + 8, n + 1), std::invalid_argument);
  EXPECT_NO_THROW(load_with(starts, 0));
  EXPECT_THROW(load_with(starts, 1), std::invalid_argument);
  EXPECT_THROW(load_with(starts + 4, 3), std::invalid_argument);  // after the start of the next column
  EXPECT_THROW(load_with(starts + 4 * n, n + 1), std::invalid_argument);
  EXPECT_NO_THROW(load_with(rows, 1));  // another matrix
  EXPECT_THROW(load_with(rows, -1), std::invalid_argument);
  EXPECT_THROW(load_with(rows + 4 * (n - 1), n), std::invalid_argument);
}

TYPED_TEST(LinalgSparseBlocks, FilesOfTheFirstVersion) {
  // A file of version 1 has no clusters: the flags of the clusters taken away, and another number in the header.
  using S = TypeParam;
  test::ScratchFolder folder("sparse_first_version");
  const std::filesystem::path file = folder.path() / "a.fe";
  BlockMatrix<S> A({5, 8}, {5, 8});
  A.put(0, 0, DenseMatrix<S>(test::random_matrix<S>(5, 5, 1)));
  A.put(1, 0, DenseMatrix<S>(test::random_matrix<S>(8, 5, 2)));
  A.save(file);
  std::ifstream in(file, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  bytes[8] = 1;
  bytes.erase(32 + 8 * (2 + 4 + 4), 16);  // after the header, the numbers of blocks, the sizes and the formats
  std::ofstream(file, std::ios::binary | std::ios::trunc) << bytes;
  EXPECT_EQ(file_info(file).version, 1);
  EXPECT_TRUE(test::same_bits<S>(test::entries(BlockMatrix<S>::load(file)), test::entries(A)));
}

TYPED_TEST(LinalgSparseBlocks, Leaves) {
  // The leaves made of a sparse matrix: without entry, they take no memory; the close ones have the entries, bit for
  // bit; the far ones are low rank, within the tolerance, and dense when their entries are too many for that.
  using S = TypeParam;
  const int n = 12;
  const Eigen::Matrix3Xd x = grid(n), y = x.leftCols(n * n * 8);
  ClusterOptions clusters;
  clusters.leaf_size = 20;
  const auto rows = tree_of<S>(x, clusters), cols = tree_of<S>(y, clusters);
  const IndexVector &row = detail::ClusterAccess::order(*rows), &col = detail::ClusterAccess::order(*cols);
  const MatrixOptions options = h_options(tolerance_for<S>(1e-2));
  std::vector<detail::HBlock<S>*> leaves;
  const auto root =
      detail::block_tree<S>(detail::ClusterAccess::clusters(*rows), 0, detail::ClusterAccess::clusters(*cols), 0,
                            options.hierarchical, nullptr, leaves);
  // The neighbours, a few entries anywhere, large or small, two full columns, two full rows, and all the entries of six
  // small far leaves.
  Matrix<S> exact = Matrix<S>(neighbours<S>(Factorization::lu, x)).leftCols(y.cols());
  std::mt19937 random(3);
  for (int k = 0; k < 300; ++k)
    exact(Index(random() % unsigned(x.cols())), Index(random() % unsigned(y.cols()))) =
        S(RealOf<S>(k % 2 == 0 ? 1 : 1e-3));
  for (const Index j : {5, 900}) exact.col(j) = test::random_matrix<S>(x.cols(), 1, unsigned(j));
  for (const Index i : {8, 1500}) exact.row(i) = test::random_matrix<S>(1, y.cols(), unsigned(i));
  int full = 0;
  for (const detail::HBlock<S>* leaf : leaves)
    if (leaf->admissible && std::min(leaf->m, leaf->n) > 4 && std::max(leaf->m, leaf->n) <= 20 && full < 6) {
      exact(row.segment(leaf->i, leaf->m), col.segment(leaf->j, leaf->n)) =
          test::random_matrix<S>(leaf->m, leaf->n, unsigned(++full));
    }
  ASSERT_EQ(full, 6);
  detail::fill_leaves<S>(leaves, Eigen::SparseMatrix<S>(exact.sparseView()), row, col, options.hierarchical, 8);
  int empty = 0, dense = 0, low_rank = 0;
  double error = 0;
  for (const detail::HBlock<S>* leaf : leaves) {
    const Matrix<S> part = exact(row.segment(leaf->i, leaf->m), col.segment(leaf->j, leaf->n));
    if ((part.array() == S(0)).all()) {
      EXPECT_TRUE(leaf->zero());
      ++empty;
      continue;
    }
    const Index fewest =
        std::min((part.array() != S(0)).rowwise().any().count(), (part.array() != S(0)).colwise().any().count());
    EXPECT_EQ(leaf->kind == detail::HKind::low_rank,
              leaf->admissible && detail::low_rank_pays(leaf->m, leaf->n, fewest));
    if (leaf->kind == detail::HKind::dense) {
      EXPECT_TRUE(test::same_bits<S>(leaf->factors.u, part));
      leaf->admissible ? --full : ++dense;
    } else {
      error = std::max(error, double((leaf->factors.u * leaf->factors.v.adjoint() - part).norm() / part.norm()));
      ++low_rank;
    }
  }
  EXPECT_LE(error, 1.01 * options.hierarchical.tolerance);
  EXPECT_GT(error, 1e-4);  // truncated, not only copied
  EXPECT_LE(full, 0);
  EXPECT_GT(empty, 100);
  EXPECT_GT(dense, 50);
  EXPECT_GT(low_rank, 50);
}

TYPED_TEST(LinalgSparseBlocks, Decompositions) {
  // A grid and a surface beside it: the neighbours on the grid, a sparse coupling with the surface, and an H-matrix or
  // a dense block there. Without clusters the sparse blocks become dense; with them, the solutions have the tolerance.
  using S = TypeParam;
  test::ScratchFolder folder("sparse_decompositions");
  const int n = 8;
  const Eigen::Matrix3Xd x = grid(n), y = x.leftCols(2 * n * n);
  const Index nx = x.cols(), ny = y.cols();
  ClusterOptions clusters;
  clusters.leaf_size = 16;
  const auto tx = tree_of<S>(x, clusters), ty = tree_of<S>(y, clusters);
  const double tolerance = tolerance_for<S>(1e-6);
  for (const Factorization kind : all_kinds) {
    const bool lower = kind != Factorization::lu;
    const Eigen::SparseMatrix<S> K = neighbours<S>(kind, x);
    const Eigen::SparseMatrix<S> B = neighbours<S>(Factorization::lu, x, 0.5).topRows(ny);
    Matrix<S> kernel = test::matrix_of(test::wave<S>(y, y, 1.0, 40));
    if (kind == Factorization::cholesky) kernel = kernel.real().template cast<S>().eval();
    Matrix<S> a = Matrix<S>::Zero(nx + ny, nx + ny);
    a.topLeftCorner(nx, nx) = Matrix<S>(K);
    a.bottomLeftCorner(ny, nx) = Matrix<S>(B);
    a.topRightCorner(nx, ny) =
        kind == Factorization::cholesky ? Matrix<S>(Matrix<S>(B).adjoint()) : Matrix<S>(Matrix<S>(B).transpose());
    a.bottomRightCorner(ny, ny) = kernel;
    const Matrix<S> b = test::random_matrix<S>(nx + ny, 3, 2), exact = a.partialPivLu().solve(b);
    // Cholesky and LDL^T read the lower triangle only: that of the grid is given alone.
    const auto matrix = [&](bool hierarchical) {
      BlockMatrix<S> A({nx, ny}, {nx, ny});
      A.put(0, 0,
            lower ? Eigen::SparseMatrix<S>(K.template triangularView<Eigen::Lower>()) : Eigen::SparseMatrix<S>(K));
      A.put(1, 0, Eigen::SparseMatrix<S>(B));
      if (!lower) A.put(0, 1, Eigen::SparseMatrix<S>(B.transpose()));
      if (hierarchical)
        A.put(1, 1, HMatrix<S>(ty, ty, test::MatrixOf<S>(kernel), h_options(tolerance)));
      else
        A.put(1, 1, DenseMatrix<S>(Matrix<S>(kernel)));
      return A;
    };
    const auto error = [&](BlockMatrix<S>&& A, const MatrixOptions& options) {
      const Decomposition<S> d(std::move(A), kind, options);
      Matrix<S> z = b;
      d.solve(z, 8);
      return double((z - exact).norm() / exact.norm());
    };
    for (const bool disk : {false, true}) {
      MatrixOptions options = h_options(tolerance);
      if (disk) options.memory = test::on_disk(folder.path());
      // Without any cluster, as a matrix of dense blocks.
      EXPECT_LT(error(matrix(false), options), test::eps<S>(1000)) << int(kind);
      // With the clusters of the surface only: the sparse blocks are dense, cut along them.
      EXPECT_LT(error(matrix(true), options), 20 * tolerance) << int(kind);
      // With the clusters of the grid, beside an H-matrix and beside a dense block without clusters, then with them.
      for (const int given : {0, 1, 2}) {
        BlockMatrix<S> A = matrix(given == 0);
        A.set_clusters(0, tx);
        if (given == 2) A.set_clusters(1, ty);
        EXPECT_LT(error(std::move(A), options), 20 * tolerance) << int(kind) << ", case " << given;
      }
    }
  }
}

TYPED_TEST(LinalgSparseBlocks, BlocksOfTheDecomposition) {
  // With clusters, the sparse blocks have hierarchical factors, also after a copy or a file; a dense block is cut in
  // its leaves, all of them dense; and nothing is above the diagonal for LDL^T. The results have the same bits for any
  // number of threads.
  using S = TypeParam;
  test::ScratchFolder folder("sparse_factors");
  const int n = 13;
  const Eigen::Matrix3Xd x = grid(n), y = x.leftCols(n * n);
  const Index nx = x.cols(), ny = y.cols();
  ClusterOptions clusters;
  clusters.leaf_size = 16;
  BlockMatrix<S> A({nx, ny}, {nx, ny});
  const Matrix<S> kernel = test::matrix_of(test::wave<S>(y, y, 1.0, 40));
  A.put(0, 0, neighbours<S>(Factorization::ldlt, x));
  A.put(1, 0, Eigen::SparseMatrix<S>(neighbours<S>(Factorization::ldlt, x, 0.5).topRows(ny)));
  A.put(1, 1, DenseMatrix<S>(Matrix<S>(kernel)));
  A.set_clusters(0, tree_of<S>(x, clusters));
  A.set_clusters(1, tree_of<S>(y, clusters));
  A.save(folder.path() / "a.fe");
  const Matrix<S> b = test::random_matrix<S>(nx + ny, 1, 1);
  Matrix<S> first;
  for (const int way : {0, 1, 2}) {
    const MatrixOptions options = h_options(1e-2, way == 1 ? 8 : way == 2 ? 3 : 1);
    const detail::HFactors<S> factors(way == 2 ? BlockMatrix<S>::load(folder.path() / "a.fe") : A.copy(),
                                      Factorization::ldlt, options);
    Index stored[2][2] = {}, low_rank[2][2] = {}, leaves[2][2] = {};
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        detail::for_each_leaf<const detail::HBlock<S>>(factors.root()->son(i, j), [&](const detail::HBlock<S>& leaf) {
          stored[i][j] += leaf.entries();
          low_rank[i][j] += leaf.kind == detail::HKind::low_rank && !leaf.zero();
          ++leaves[i][j];
        });
    EXPECT_GT(low_rank[0][0], 20);
    EXPECT_LT(stored[0][0], nx * nx / 4);
    EXPECT_GT(low_rank[1][0], 0);
    EXPECT_LT(stored[1][0], ny * nx / 2);
    EXPECT_EQ(stored[0][1], 0);
    EXPECT_GT(leaves[1][1], 20);
    EXPECT_EQ(low_rank[1][1], 0);
    EXPECT_GT(stored[1][1], ny * ny / 2);
    EXPECT_LT(stored[1][1], ny * ny * 3 / 4);  // the lower half, and the diagonal leaves
    Matrix<S> z = b;
    factors.solve(z, 1);
    if (way == 0)
      first = z;
    else
      EXPECT_TRUE(test::same_results<S>(z, first, test::eps<S>(1000))) << "way " << way;
  }
}

TYPED_TEST(LinalgSparseBlocks, Budget) {
  // The close leaves of the new blocks count in full, since the products fill them: they go on disk when they do not
  // fit in the budget, and a residence in RAM is refused.
  using S = TypeParam;
  test::ScratchFolder folder("sparse_budget");
  const Eigen::Matrix3Xd x = grid(8);
  ClusterOptions clusters;
  clusters.leaf_size = 16;
  const auto tree = tree_of<S>(x, clusters);
  MatrixOptions options = h_options(tolerance_for<S>(1e-4));
  options.memory.folder = folder.path();
  std::vector<detail::HBlock<S>*> leaves;
  const auto root =
      detail::block_tree<S>(detail::ClusterAccess::clusters(*tree), 0, detail::ClusterAccess::clusters(*tree), 0,
                            options.hierarchical, nullptr, leaves);
  for (const Factorization kind : {Factorization::lu, Factorization::ldlt}) {
    std::uint64_t close = 0;
    for (const detail::HBlock<S>* leaf : leaves)
      if (!leaf->admissible && (kind == Factorization::lu || leaf->i >= leaf->j))
        close += detail::storage_bytes(leaf->m, leaf->n, sizeof(S));
    const auto matrix = [&] {
      BlockMatrix<S> A({x.cols()}, {x.cols()});
      A.put(0, 0, neighbours<S>(kind, x));
      A.set_clusters(0, tree);
      return A;
    };
    for (const bool fits : {true, false}) {
      options.memory.budget = close - (fits ? 0 : 1);
      options.memory.residence = Residence::automatic;
      const detail::HFactors<S> factors(matrix(), kind, options);
      EXPECT_EQ(folder.files(), fits ? 0 : 1);
      detail::for_each_leaf<const detail::HBlock<S>>(*factors.root(), [&](const detail::HBlock<S>& leaf) {
        if (!leaf.zero()) EXPECT_EQ(leaf.file != nullptr, !fits);
      });
      const Matrix<S> z = test::random_matrix<S>(x.cols(), 2, 1);
      Matrix<S> b = Matrix<S>(neighbours<S>(kind, x)) * z;
      factors.solve(b, 1);
      EXPECT_LT(double((b - z).norm() / z.norm()), 20 * options.hierarchical.tolerance);
      options.memory.residence = Residence::in_core;
      if (fits)
        EXPECT_NO_THROW(Decomposition<S>(matrix(), kind, options));
      else
        EXPECT_THROW(Decomposition<S>(matrix(), kind, options), std::runtime_error);
    }
  }
}

TYPED_TEST(LinalgSparseBlocks, Gmres) {
  // The products of the sparse blocks as they are, preconditioned by a coarse decomposition of a copy.
  using S = TypeParam;
  const int n = 9;
  const Eigen::Matrix3Xd x = grid(n), y = x.leftCols(n * n);
  const Index nx = x.cols(), ny = y.cols();
  const auto ty = tree_of<S>(y);
  const MatrixOptions coarse = h_options(1e-2);
  BlockMatrix<S> A({nx, ny}, {nx, ny});
  A.put(0, 0, neighbours<S>(Factorization::ldlt, x));
  A.put(1, 0, Eigen::SparseMatrix<S>(neighbours<S>(Factorization::ldlt, x, 0.5).topRows(ny)));
  A.put(0, 1, Eigen::SparseMatrix<S>(A.sparse(1, 0).transpose()));
  A.put(1, 1, HMatrix<S>(ty, ty, test::wave<S>(y, y, 1.0, 40), h_options(tolerance_for<S>(1e-6))));
  A.set_clusters(0, tree_of<S>(x));
  const Matrix<S> z = test::random_matrix<S>(nx + ny, 2, 1);
  Matrix<S> b(nx + ny, 2), out = Matrix<S>::Zero(nx + ny, 2);
  A.multiply(S(1), z, S(0), b, 8);
  const Decomposition<S> M(A.copy(), Factorization::ldlt, coarse);
  GmresOptions options;
  options.threads = 8;
  options.tolerance = std::is_same_v<RealOf<S>, float> ? 1e-5 : 1e-10;
  for (const GmresResult& result : gmres(A, b, out, &M, options)) {
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 10);
  }
  EXPECT_LT(double((out - z).norm() / z.norm()), 100 * options.tolerance);
}

TYPED_TEST(LinalgSparseBlocks, Errors) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = grid(6);
  const Index n = x.cols();
  const auto tree = tree_of<S>(x), flat = tree_of<S>(x.topRows(2));
  ClusterOptions clusters;
  clusters.leaf_size = 10;
  const auto other = tree_of<S>(x, clusters);
  const MatrixOptions options = h_options(1e-3);
  const Eigen::SparseMatrix<S> K = neighbours<S>(Factorization::lu, x);
  const auto matrix = [&](std::shared_ptr<const ClusterTree<RealOf<S>>> second) {
    BlockMatrix<S> A({n, n}, {n, n});
    A.put(0, 0, Eigen::SparseMatrix<S>(K));
    A.put(1, 0, Eigen::SparseMatrix<S>(K));
    A.put(1, 1, HMatrix<S>(tree, tree, test::MatrixOf<S>(Matrix<S>(K)), options));
    A.set_clusters(0, tree);
    A.set_clusters(1, std::move(second));
    return A;
  };
  EXPECT_NO_THROW(Decomposition<S>(matrix(nullptr), Factorization::lu, options));
  EXPECT_NO_THROW(Decomposition<S>(matrix(tree_of<S>(x)), Factorization::lu, options));  // an equal tree
  EXPECT_THROW(Decomposition<S>(matrix(other), Factorization::lu, options), std::invalid_argument);
  // Clusters in the plane and in space for the two sides of a sparse block.
  BlockMatrix<S> mixed = matrix(nullptr);
  mixed.put(1, 1, Eigen::SparseMatrix<S>(K));
  mixed.set_clusters(1, flat);
  EXPECT_THROW(Decomposition<S>(std::move(mixed), Factorization::lu, options), std::invalid_argument);
  // A diagonal block without entry, and one that is zero.
  for (const bool clustered : {false, true})
    for (const bool zero : {false, true}) {
      BlockMatrix<S> A({n}, {n});
      if (!zero) A.put(0, 0, Eigen::SparseMatrix<S>(n, n));
      if (clustered) A.set_clusters(0, tree);
      for (const Factorization kind : all_kinds)
        EXPECT_THROW(Decomposition<S>(A.copy(), kind, options), std::runtime_error) << clustered << zero;
    }
  // Unknowns without index, with clusters or not.
  const auto none = tree_of<S>(Eigen::Matrix3Xd(3, 0));
  for (const bool clustered : {false, true}) {
    BlockMatrix<S> A({0, n}, {0, n});
    A.put(1, 0, Eigen::SparseMatrix<S>(n, 0));
    A.put(1, 1, Eigen::SparseMatrix<S>(K));
    A.put(0, 0, HMatrix<S>(none, none, test::MatrixOf<S>(Matrix<S>(0, 0)), options));
    if (clustered) A.set_clusters(0, none), A.set_clusters(1, tree);
    const Matrix<S> z = test::random_matrix<S>(n, 1, 1);
    Matrix<S> b = K * z;
    Decomposition<S>(std::move(A), Factorization::lu, options).solve(b);
    EXPECT_LT(double((b - z).norm() / z.norm()), 1e-2);
  }
}

}  // namespace
}  // namespace fe
