// Tests of the decompositions of hierarchical matrices for the four scalars: H-LU, H-Cholesky and H-LDL^T against dense
// solutions, for several tolerances, clusters and right sides; the triangle that they read; the pivots inside the
// leaves; the same factors for any number of threads, in RAM and on disk; the files; GMRES with a coarse decomposition
// and with an accurate one; the block matrices that mix every format; and the errors.

#include <gtest/gtest.h>

#include <Eigen/LU>

#include <fstream>
#include <iterator>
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
class LinalgHDecomposition : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgHDecomposition, test::AllScalars);

/// The entry between two points of a matrix that a factorization can take: general for LU, Hermitian positive definite
/// for Cholesky and complex symmetric for LDL^T. `diagonal` makes it well conditioned enough.
C entry(Factorization kind, const Eigen::Vector3d& x, const Eigen::Vector3d& y, double diagonal) {
  const double r = (x - y).norm();
  if (r < 1e-12) return diagonal;
  switch (kind) {
    case Factorization::lu:
      return (1 + 0.5 * x(0) - 0.3 * y(1)) * std::exp(C(0, 3 * r)) / r;
    case Factorization::cholesky:
      return std::exp(C(0, 3 * (x - y).dot(Eigen::Vector3d(1, 0.5, -0.4)))) / r;
    case Factorization::ldlt:
      break;
  }
  return std::exp(C(0, 3 * r)) / r;
}
template <class S>
auto matrix_between(Factorization kind, const Eigen::Matrix3Xd& x) {
  return test::entries_of<S>(x.cols(), x.cols(), [=](Index i, Index j) {
    return entry(kind, x.col(i), x.col(j), 2 * std::sqrt(double(x.cols())));
  });
}

/// The bytes of a file: two decompositions with the same factors write the same ones.
std::vector<char> bytes_of(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

TYPED_TEST(LinalgHDecomposition, SolutionsAgainstDenseOnes) {
  using S = TypeParam;
  const Index n = 900;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  for (const Factorization kind : all_kinds) {
    const auto g = matrix_between<S>(kind, x);
    const Matrix<S> a = test::matrix_of(g), b = test::random_matrix<S>(n, 20, 1);
    const Matrix<S> exact = a.partialPivLu().solve(b);
    for (const double tolerance : {1e-2, 1e-4, 1e-7}) {
      if (tolerance != tolerance_for<S>(tolerance) && tolerance < 1e-3) continue;  // float
      const MatrixOptions options = h_options(tolerance);
      const auto tree = tree_of<S>(x);
      const Decomposition<S> d(HMatrix<S>(tree, tree, g, options), kind, options);
      EXPECT_EQ(d.size(), n);
      EXPECT_EQ(d.kind(), kind);
      for (const Index columns : {1, 3, 20})
        for (const int threads : {1, 8}) {
          Matrix<S> y = b.leftCols(columns);
          d.solve(y, threads);
          const double error = double((y - exact.leftCols(columns)).norm() / exact.leftCols(columns).norm());
          EXPECT_LT(error, 10 * tolerance) << int(kind) << ", tolerance " << tolerance << ", " << columns << " columns";
        }
    }
  }
}

TYPED_TEST(LinalgHDecomposition, AnyClusters) {
  // One cluster, where the decomposition is the dense one; leaves of one index; unbalanced trees; and other blocks.
  using S = TypeParam;
  const Index n = 260;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const double tolerance = tolerance_for<S>(1e-6);
  for (const Factorization kind : all_kinds) {
    const auto g = matrix_between<S>(kind, x);
    const Matrix<S> b = test::random_matrix<S>(n, 2, 1), exact = test::matrix_of(g).partialPivLu().solve(b);
    for (int k = 0; k < 6; ++k) {
      MatrixOptions options = h_options(tolerance);
      ClusterOptions& clusters = options.clusters;
      clusters.leaf_size = k == 0 ? 1000 : k == 1 ? 1 : 12;
      if (k == 2) clusters.splitting = Splitting::principal;
      if (k == 3) clusters.splitting = Splitting::median;
      if (k == 4) clusters.split = [](Eigen::Ref<IndexVector> indices) { return indices.size() / 5 + 1; };
      if (k == 5) options.hierarchical.eta = 0.5;
      const auto tree = tree_of<S>(x, clusters);
      const Decomposition<S> d(HMatrix<S>(tree, tree, g, options), kind, options);
      Matrix<S> y = b;
      d.solve(y);
      EXPECT_LT(double((y - exact).norm() / exact.norm()), k == 0 ? test::eps<S>(1000) : 20 * tolerance)
          << int(kind) << ", case " << k;
    }
  }
}

TYPED_TEST(LinalgHDecomposition, LowerTriangleOnly) {
  // What is above the diagonal does not change Cholesky and LDL^T.
  using S = TypeParam;
  const Index n = 400;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  std::vector<Index> position(static_cast<std::size_t>(n));
  for (Index p = 0; p < n; ++p) position[static_cast<std::size_t>(detail::ClusterAccess::order(*tree)[p])] = p;
  const MatrixOptions options = h_options(tolerance_for<S>(1e-5));
  const Matrix<S> b = test::random_matrix<S>(n, 2, 1);
  for (const Factorization kind : {Factorization::cholesky, Factorization::ldlt}) {
    const auto g = matrix_between<S>(kind, x);
    const auto other = test::entries_of<S>(n, n, [&](Index i, Index j) {
      const bool above = position[static_cast<std::size_t>(i)] < position[static_cast<std::size_t>(j)];
      return above ? C(7, 1) : entry(kind, x.col(i), x.col(j), 2 * std::sqrt(double(n)));
    });
    Matrix<S> y = b, z = b;
    Decomposition<S>(HMatrix<S>(tree, tree, g, options), kind, options).solve(y);
    Decomposition<S>(HMatrix<S>(tree, tree, other, options), kind, options).solve(z);
    EXPECT_EQ(y, z) << int(kind);
  }
}

TYPED_TEST(LinalgHDecomposition, PivotsInsideTheLeaves) {
  // The rows of a good matrix are exchanged two by two inside the leaves: the diagonal has small entries, and LU
  // without interchanges would lose the solution.
  using S = TypeParam;
  const Index n = 500;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  IndexVector row = IndexVector::LinSpaced(n, 0, n - 1);
  const IndexVector& order = detail::ClusterAccess::order(*tree);
  for (const detail::Cluster& c : detail::ClusterAccess::clusters(*tree))
    for (Index k = 0; c.leaf() && k + 1 < c.size; k += 2)
      std::swap(row[order[c.first + k]], row[order[c.first + k + 1]]);
  const double diagonal = 2 * std::sqrt(double(n));
  const auto g = test::entries_of<S>(
      n, n, [&](Index i, Index j) { return entry(Factorization::lu, x.col(row[i]), x.col(j), diagonal); });
  const double tolerance = tolerance_for<S>(1e-6);
  const MatrixOptions options = h_options(tolerance);
  const Matrix<S> b = test::random_matrix<S>(n, 2, 1), exact = test::matrix_of(g).partialPivLu().solve(b);
  Matrix<S> y = b;
  Decomposition<S>(HMatrix<S>(tree, tree, g, options), Factorization::lu, options).solve(y);
  EXPECT_LT(double((y - exact).norm() / exact.norm()), 20 * tolerance);
}

TYPED_TEST(LinalgHDecomposition, SameFactorsForAnyThreadsAndOnDisk) {
  using S = TypeParam;
  test::ScratchFolder folder("h_decomposition");
  const Index n = 800;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  const Matrix<S> b = test::random_matrix<S>(n, 5, 1);
  for (const Factorization kind : all_kinds) {
    MatrixOptions options = h_options(tolerance_for<S>(1e-4), 1);
    const HMatrix<S> H(tree, tree, matrix_between<S>(kind, x), options);
    std::vector<char> first;
    Matrix<S> solution;
    for (int k = 0; k < 4; ++k) {  // one thread, eight, on disk, on disk with a budget that keeps nothing in RAM
      options.threads = k == 0 ? 1 : 8;
      options.memory = k < 2 ? MemoryOptions{} : test::on_disk(folder.path());
      if (k == 3) options.memory.budget = 1;
      const Decomposition<S> d(H.copy(options.memory), kind, options);
      d.save(folder.path() / "factors.fe");
      const std::vector<char> bytes = bytes_of(folder.path() / "factors.fe");
      Matrix<S> y = b;
      d.solve(y, 8);
      if (k == 0) {
        first = bytes;
        solution = y;
        continue;
      }
      EXPECT_TRUE(bytes == first) << int(kind) << ", case " << k;
      EXPECT_LT((y - solution).norm(), test::eps<S>(1000) * solution.norm()) << int(kind) << ", case " << k;
    }
  }
}

TYPED_TEST(LinalgHDecomposition, Files) {
  using S = TypeParam;
  test::ScratchFolder folder("h_decomposition_files");
  const std::filesystem::path file = folder.path() / "d.fe", copy = folder.path() / "damaged.fe";
  const Index n = 300;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  ClusterOptions clusters;
  clusters.leaf_size = 20;
  const auto tree = tree_of<S>(x, clusters);
  const Matrix<S> b = test::random_matrix<S>(n, 2, 1);
  for (const Factorization kind : all_kinds) {
    const MatrixOptions options = h_options(tolerance_for<S>(1e-4));
    const Decomposition<S> d(HMatrix<S>(tree, tree, matrix_between<S>(kind, x), options), kind, options);
    Matrix<S> y = b;
    d.solve(y);
    d.save(file);
    const FileInfo info = file_info(file);
    EXPECT_EQ(info.kind, StoredKind::decomposition);
    EXPECT_EQ(info.factorization, kind);
    EXPECT_EQ(info.rows, n);
    for (const bool disk : {false, true}) {
      const auto e = Decomposition<S>::load(file, disk ? test::on_disk(folder.path()) : MemoryOptions{});
      EXPECT_EQ(e.kind(), kind);
      Matrix<S> z = b;
      e.solve(z);
      EXPECT_LT((y - z).norm(), test::eps<S>(1000) * y.norm()) << int(kind);
    }
    // Damaged files: cut anywhere, or with another number in the structure.
    const std::vector<char> bytes = bytes_of(file);
    const auto write = [&](std::vector<char> data) {
      std::ofstream(copy, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
    };
    for (const double part : {0.01, 0.1, 0.5, 0.99}) {
      write({bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(part * double(bytes.size()))});
      EXPECT_ANY_THROW(Decomposition<S>::load(copy)) << part;
    }
    // The payload: the tag, the order, the pivots or D, then the blocks of the tree, six integers each.
    const std::size_t entry_size = kind == Factorization::lu     ? sizeof(Index)
                                   : kind == Factorization::ldlt ? sizeof(S)
                                                                 : 0;
    const std::size_t tree_at = 32 + 8 + std::size_t(n) * (sizeof(Index) + entry_size);
    for (const std::size_t at : {std::size_t(40), tree_at, tree_at + 16, tree_at + 32, tree_at + 48, tree_at + 64}) {
      std::vector<char> data = bytes;
      data[at] = static_cast<char>(data[at] + 5);
      write(data);
      EXPECT_THROW(Decomposition<S>::load(copy), std::invalid_argument) << int(kind) << ", byte " << at;
    }
    std::vector<char> data = bytes;
    if (kind == Factorization::lu) {  // an interchange with a row outside its leaf
      data[40 + std::size_t(n) * sizeof(Index) + 1] = 5;
      write(data);
      EXPECT_THROW(Decomposition<S>::load(copy), std::invalid_argument);
      data = bytes;
    }
    // The first leaf of the tree, which is on the diagonal, as a low-rank block.
    std::size_t leaf = tree_at;
    while (data[leaf + 16] == char(detail::HKind::split)) leaf += 48;
    ASSERT_EQ(data[leaf + 16], char(detail::HKind::dense));
    data[leaf + 16] = char(detail::HKind::low_rank);
    write(data);
    EXPECT_THROW(Decomposition<S>::load(copy), std::invalid_argument) << int(kind);
  }
}

TYPED_TEST(LinalgHDecomposition, WithGmres) {
  // A coarse decomposition makes GMRES converge in a few iterations, also with blocks of a rank that is too small, and
  // an accurate one gives a solution that GMRES refines.
  using S = TypeParam;
  const bool single = std::is_same_v<RealOf<S>, float>;
  const Index n = 1500;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  const auto g = test::entries_of<S>(n, n, [&](Index i, Index j) {
    return entry(Factorization::ldlt, x.col(i), x.col(j), 0.6 * std::sqrt(double(n)));  // close to singular
  });
  const HMatrix<S> H(tree, tree, g, h_options(single ? 1e-5 : 1e-9));
  const Matrix<S> exact = test::random_matrix<S>(n, 3, 1);
  Matrix<S> b(n, 3);
  H.multiply(S(1), exact, S(0), b, 8);
  GmresOptions iterations;
  iterations.tolerance = single ? 1e-4 : 1e-10;
  iterations.threads = 8;
  const auto solve = [&](const Decomposition<S>* M) {
    Matrix<S> y = Matrix<S>::Zero(n, 3);
    const std::vector<GmresResult> results = gmres(H, b, y, M, iterations);
    int most = 0;
    for (const GmresResult& r : results) {
      EXPECT_TRUE(r.converged);
      most = std::max(most, r.iterations);
    }
    EXPECT_LT(double((y - exact).norm() / exact.norm()), 1e3 * iterations.tolerance);
    return most;
  };
  const int alone = solve(nullptr);
  MatrixOptions options = h_options(3e-2);
  const int coarse = solve(std::make_unique<Decomposition<S>>(H.copy(), Factorization::ldlt, options).get());
  options = h_options(single ? 1e-4 : 1e-7);
  const int accurate = solve(std::make_unique<Decomposition<S>>(H.copy(), Factorization::lu, options).get());
  options.hierarchical.max_rank = 4;
  const int small_rank = solve(std::make_unique<Decomposition<S>>(H.copy(), Factorization::lu, options).get());
  std::printf("GMRES: %d iterations alone, %d with a coarse H-LDL^T, %d with an accurate H-LU, %d with ranks of 4\n",
              alone, coarse, accurate, small_rank);
  EXPECT_LT(2 * coarse, alone);
  EXPECT_LE(accurate, 3);
  EXPECT_LT(2 * small_rank, alone);
}

/// The formats of the blocks of a test matrix.
enum class Put { zero, dense, disk, user, hierarchical, sparse };

TYPED_TEST(LinalgHDecomposition, BlockMatricesOfEveryFormat) {
  // Three groups of points and a small one, with formats drawn at random: hierarchical blocks beside dense ones, on
  // disk or not, sparse ones, blocks of the user and zeros, which receive products. Half of the groups have clusters of
  // their own. The diagonal is large, for a kernel that the sparse blocks cut is not definite any more. The solutions
  // are those of the dense matrix.
  using S = TypeParam;
  test::ScratchFolder folder("h_blocks_decomposition");
  const std::vector<Index> sizes = {150, 90, 130, 4};
  const double tolerance = tolerance_for<S>(1e-6);
  ClusterOptions clusters;
  clusters.leaf_size = 16;
  std::vector<Eigen::Matrix3Xd> x;
  std::vector<std::shared_ptr<const ClusterTree<RealOf<S>>>> trees;
  for (std::size_t k = 0; k < sizes.size(); ++k) {
    x.push_back(test::sphere_points(sizes[k], 1.5 * double(k)));
    trees.push_back(tree_of<S>(x.back(), clusters));
  }
  std::mt19937 random(7);
  int used[6] = {};
  for (int draw = 0; draw < 24; ++draw) {
    const Factorization kind = all_kinds[draw % 3];
    const bool lower = kind != Factorization::lu;
    MatrixOptions options = h_options(tolerance);
    if (draw % 6 >= 3) options.memory = test::on_disk(folder.path());
    if (draw % 6 == 5) options.memory.budget = 1;
    BlockMatrix<S> A(sizes, sizes);
    Matrix<S> a = Matrix<S>::Zero(A.rows(), A.cols());
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        Put put = static_cast<Put>(random() % 6);
        if (i == j && put == Put::zero) put = Put::hierarchical;
        if (i == 3 && j == 3) put = Put::dense;  // the small group: without clusters, unless a block beside gives them
        const auto g = test::entries_of<S>(sizes[std::size_t(i)], sizes[std::size_t(j)], [&, i, j](Index p, Index q) {
          return entry(kind, x[std::size_t(i)].col(p), x[std::size_t(j)].col(q), 200);
        });
        Matrix<S> block = test::matrix_of(g);
        if (put == Put::sparse)  // the neighbours, and a few others
          for (Index q = 0; q < block.cols(); ++q)
            for (Index p = 0; p < block.rows(); ++p)
              if ((x[std::size_t(i)].col(p) - x[std::size_t(j)].col(q)).norm() > 0.4 && (p + q) % 61 != 0)
                block(p, q) = S(0);
        if (lower && i < j) {  // never read
          if (put == Put::hierarchical)
            A.put(i, j, HMatrix<S>(trees[std::size_t(i)], trees[std::size_t(j)], g, options));
          continue;
        }
        ++used[int(put)];
        if (put == Put::zero) continue;
        a.block(A.row_offset(i), A.col_offset(j), block.rows(), block.cols()) = block;
        if (lower && i > j)
          a.block(A.row_offset(j), A.col_offset(i), block.cols(), block.rows()) =
              kind == Factorization::cholesky ? Matrix<S>(block.adjoint()) : Matrix<S>(block.transpose());
        if (put == Put::dense) A.put(i, j, DenseMatrix<S>(Matrix<S>(block)));
        if (put == Put::disk) {
          DenseMatrix<S> on_disk(block.rows(), block.cols(), test::on_disk(folder.path()));
          on_disk.add(0, 0, block);
          A.put(i, j, std::move(on_disk));
        }
        if (put == Put::user) A.put(i, j, std::make_shared<test::MatrixOf<S>>(block));
        if (put == Put::sparse) A.put(i, j, Eigen::SparseMatrix<S>(block.sparseView()));
        if (put == Put::hierarchical) A.put(i, j, HMatrix<S>(trees[std::size_t(i)], trees[std::size_t(j)], g, options));
      }
    for (int k = 0; k < 4; ++k)
      if (random() % 2 == 0) A.set_clusters(k, trees[std::size_t(k)]);
    const Matrix<S> b = test::random_matrix<S>(a.rows(), 3, unsigned(draw)), exact = a.partialPivLu().solve(b);
    const Decomposition<S> d(std::move(A), kind, options);
    EXPECT_EQ(A.rows(), 0);
    Matrix<S> y = b;
    d.solve(y, 8);
    EXPECT_LT(double((y - exact).norm() / exact.norm()), 50 * tolerance) << "draw " << draw;
    if (draw % 6 < 4) {
      d.save(folder.path() / "blocks.fe");
      Matrix<S> z = b;
      Decomposition<S>::load(folder.path() / "blocks.fe").solve(z);
      EXPECT_LT((y - z).norm(), test::eps<S>(1000) * y.norm()) << "draw " << draw;
    }
  }
  for (const int count : used) EXPECT_GT(count, 5);
}

TYPED_TEST(LinalgHDecomposition, FormatsOfTheNewBlocks) {
  // Two groups of points and a dense one that see each other through the first group only: the products fill their
  // blocks, which are hierarchical between two groups with clusters and dense otherwise. Cholesky and LDL^T keep
  // nothing above the diagonal.
  using S = TypeParam;
  const Index n = 600, few = 10;
  const std::vector<Index> sizes = {n, n, n, few};
  std::vector<Eigen::Matrix3Xd> x;
  for (int k = 0; k < 4; ++k) x.push_back(test::sphere_points(sizes[std::size_t(k)], 3.0 * k));
  ClusterOptions clusters;
  clusters.leaf_size = 30;
  std::vector<std::shared_ptr<const ClusterTree<RealOf<S>>>> trees;
  for (int k = 0; k < 3; ++k) trees.push_back(tree_of<S>(x[std::size_t(k)], clusters));
  const MatrixOptions options = h_options(1e-3);
  // The blocks that stay zero: those above the diagonal, or, for LU, those above the block (2, 2) and beside it, as
  // block (0, 2) is left out.
  const auto no_products = [](Factorization kind, int i, int j) {
    return kind == Factorization::lu ? j == 2 && i != 2 : i < j;
  };
  for (const Factorization kind : all_kinds) {
    BlockMatrix<S> A(sizes, sizes);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        if (i != j && i != 0 && j != 0) continue;
        if (no_products(kind, i, j)) continue;
        const auto g = test::entries_of<S>(sizes[std::size_t(i)], sizes[std::size_t(j)], [&, i, j](Index p, Index q) {
          return entry(kind, x[std::size_t(i)].col(p), x[std::size_t(j)].col(q), 100);
        });
        if (i < 3 && j < 3)
          A.put(i, j, HMatrix<S>(trees[std::size_t(i)], trees[std::size_t(j)], g, options));
        else
          A.put(i, j, DenseMatrix<S>(test::matrix_of(g)));
      }
    const detail::HFactors<S> factors(std::move(A), kind, options);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        Index leaves = 0, low_rank = 0, entries = 0, above = 0;
        detail::for_each_leaf<const detail::HBlock<S>>(factors.root()->son(i, j), [&](const detail::HBlock<S>& leaf) {
          ++leaves;
          low_rank += leaf.kind == detail::HKind::low_rank;
          entries += leaf.factors.u.size() + leaf.factors.v.size();
          if (leaf.i < leaf.j) above += leaf.factors.u.size() + leaf.factors.v.size();
        });
        if (kind != Factorization::lu) EXPECT_EQ(above, 0) << int(kind) << ": " << i << ", " << j;
        if (no_products(kind, i, j)) {
          EXPECT_EQ(leaves, 1) << int(kind) << ": " << i << ", " << j;
          EXPECT_EQ(entries, 0) << int(kind) << ": " << i << ", " << j;
        } else if (i < 3 && j < 3) {
          if (std::abs(i - j) < 2) EXPECT_GT(leaves, 1) << int(kind) << ": " << i << ", " << j;  // close groups
          EXPECT_GT(low_rank, 0) << int(kind) << ": " << i << ", " << j;
        } else {
          EXPECT_EQ(low_rank, 0) << int(kind) << ": " << i << ", " << j;
          EXPECT_EQ(entries, sizes[std::size_t(i)] * sizes[std::size_t(j)]) << int(kind) << ": " << i << ", " << j;
        }
      }
  }
}

TYPED_TEST(LinalgHDecomposition, NewBlocksOnDisk) {
  // The blocks that the decomposition creates, those of the user and the fill-in, go on disk when they do not fit in
  // the budget with the blocks in RAM.
  using S = TypeParam;
  test::ScratchFolder folder("h_new_blocks");
  const Index n = 300;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  const auto g = matrix_between<S>(Factorization::lu, x);
  MatrixOptions options = h_options(tolerance_for<S>(1e-5));
  options.memory.folder = folder.path();
  const Matrix<S> b = test::random_matrix<S>(2 * n, 2, 1);
  Matrix<S> in_ram;
  for (const bool small : {false, true}) {
    BlockMatrix<S> A({n, n}, {n, n});
    A.put(0, 0, HMatrix<S>(tree, tree, g, options));
    A.put(1, 0, std::make_shared<test::MatrixOf<S>>(test::matrix_of(g) / S(5)));
    A.put(1, 1, HMatrix<S>(tree, tree, g, options));
    if (small)
      options.memory.budget = A.hierarchical(0, 0).memory() + A.hierarchical(1, 1).memory() + std::uint64_t(n * n);
    const detail::HFactors<S> factors(std::move(A), Factorization::lu, options);
    EXPECT_EQ(folder.files(), small ? 1 : 0);
    detail::for_each_leaf<const detail::HBlock<S>>(*factors.root(), [&](const detail::HBlock<S>& leaf) {
      EXPECT_EQ(leaf.file != nullptr, small && leaf.i >= n && leaf.j < n);  // the block of the user
    });
    Matrix<S> y = b;
    factors.solve(y, 1);
    if (small)
      EXPECT_LT((y - in_ram).norm(), test::eps<S>(1000) * in_ram.norm());
    else
      in_ram = y;
  }
}

TYPED_TEST(LinalgHDecomposition, Errors) {
  using S = TypeParam;
  const Index n = 200;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  ClusterOptions clusters;
  clusters.leaf_size = 20;
  const auto tree = tree_of<S>(x, clusters), other = tree_of<S>(x),
             half = tree_of<S>(test::sphere_points(100), clusters);
  const auto g = matrix_between<S>(Factorization::ldlt, x);
  const MatrixOptions options = h_options(1e-3);
  const auto h = [&](const auto& generator) { return HMatrix<S>(tree, tree, generator, options); };
  // Other clusters for the rows and the columns, and a matrix that is not square.
  EXPECT_THROW(Decomposition<S>(HMatrix<S>(tree, other, g, options)), std::invalid_argument);
  const auto wide = test::entries_of<S>(n, 100, [](Index, Index) { return C(1); });
  EXPECT_THROW(Decomposition<S>(HMatrix<S>(tree, half, wide, options)), std::invalid_argument);
  MatrixOptions wrong = options;
  wrong.hierarchical.tolerance = 2;
  EXPECT_THROW(Decomposition<S>(h(g), Factorization::lu, wrong), std::invalid_argument);
  wrong = options;
  wrong.threads = -1;
  EXPECT_THROW(Decomposition<S>(h(g), Factorization::lu, wrong), std::invalid_argument);
  // Singular and indefinite matrices, whose message gives a row of the block.
  const auto zero = test::entries_of<S>(n, n, [](Index, Index) { return C(0); });
  for (const Factorization kind : all_kinds) EXPECT_THROW(Decomposition<S>(h(zero), kind, options), std::runtime_error);
  const auto negative = test::entries_of<S>(n, n, [](Index i, Index j) { return C(i != j ? 0 : i == 57 ? -1 : 1); });
  try {
    const Decomposition<S> d(h(negative), Factorization::cholesky, options);
    FAIL();
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("not positive definite"), std::string::npos) << e.what();
    // The leaf of row 57 has one or several rows; the message names the first one in the order of the tree.
    const IndexVector& order = detail::ClusterAccess::order(*tree);
    for (const detail::Cluster& c : detail::ClusterAccess::clusters(*tree))
      if (c.leaf() && (order.segment(c.first, c.size).array() == 57).any())
        EXPECT_NE(std::string(e.what()).find("with row " + std::to_string(order[c.first]) + " "), std::string::npos)
            << e.what();
  }
  EXPECT_NO_THROW(Decomposition<S>(h(negative), Factorization::ldlt, options));
  // An admissibility of the user that stops at a block between a cluster and itself: it works where the others stop
  // too, and it is refused where they are cut.
  MatrixOptions rule = options;
  rule.hierarchical.admissible = [](const Box& r, const Box& c) {
    return detail::diameter(r) < 1 && detail::diameter(c) < 1;
  };
  const Matrix<S> b = test::random_matrix<S>(n, 1, 1), exact = test::matrix_of(g).partialPivLu().solve(b);
  Matrix<S> y = b;
  Decomposition<S>(HMatrix<S>(tree, tree, g, rule), Factorization::lu, options).solve(y);
  EXPECT_LT(double((y - exact).norm() / exact.norm()), 1e-2);
  rule.hierarchical.admissible = [](const Box& r, const Box& c) {
    return detail::diameter(r) < 1.9 && (r.lower - c.lower).norm() + (r.upper - c.upper).norm() == 0;
  };
  EXPECT_THROW(Decomposition<S>(HMatrix<S>(tree, tree, g, rule), Factorization::lu, options), std::invalid_argument);
  // Block matrices: two trees for the same rows, a zero diagonal block, and blocks that are not square.
  const auto blocks = [&](bool same, bool diagonal) {
    BlockMatrix<S> A({n, n}, {n, n});
    A.put(0, 0, h(g));
    A.put(1, 0, HMatrix<S>(same ? tree : other, tree, g, options));
    if (diagonal) A.put(1, 1, h(g));
    return A;
  };
  EXPECT_NO_THROW(Decomposition<S>(blocks(true, true), Factorization::lu, options));
  EXPECT_THROW(Decomposition<S>(blocks(false, true), Factorization::lu, options), std::invalid_argument);
  EXPECT_THROW(Decomposition<S>(blocks(true, false), Factorization::lu, options), std::runtime_error);
  BlockMatrix<S> rectangular({n, 10}, {n, 12});
  rectangular.put(0, 0, h(g));
  EXPECT_THROW(Decomposition<S>(std::move(rectangular)), std::invalid_argument);
  // Right sides, and matrices without rows.
  const Decomposition<S> d(h(g), Factorization::ldlt, options);
  Matrix<S> few = Matrix<S>::Zero(n - 1, 1), none(n, 0);
  EXPECT_THROW(d.solve(few), std::invalid_argument);
  EXPECT_NO_THROW(d.solve(none));
  EXPECT_EQ(Decomposition<S>(HMatrix<S>()).size(), 0);
}

}  // namespace
}  // namespace fe
