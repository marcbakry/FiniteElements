// Tests of the H-matrices against their dense matrices: the blocks, every low-rank method and option, the growth of the
// memory, negligible blocks and blocks with rows of zeros; the products, the copies, the scaling, the residence, the
// files, GMRES, and the errors.

#include <atomic>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "fe/reference/warning.hpp"
#include "h_test_helpers.hpp"

namespace fe {
namespace {

using detail::HAccess;
using detail::HBlock;
using detail::HKind;
using test::distance_to;
using test::entries;
using test::h_options;
using test::matrix_of;
using test::RealOf;
using test::tolerance_for;
using test::tree_of;
using test::wave;
using C = std::complex<double>;

template <class S>
class LinalgHMatrix : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgHMatrix, test::AllScalars);

/// The kinds of the leaves, and the largest rank.
struct Census {
  Index dense = 0, low_rank = 0, zero = 0, rank = 0;
};
template <class S>
Census census(const HMatrix<S>& A) {
  Census c;
  for (const HBlock<S>* leaf : HAccess<S>::leaves(A)) {
    ++(leaf->zero() ? c.zero : leaf->kind == HKind::dense ? c.dense : c.low_rank);
    c.rank = std::max(c.rank, leaf->rank);
  }
  return c;
}

/// A matrix with rows of zeros: the double layer between the faces of a cube, zero between two points of one face.
template <class S>
auto double_layer(const test::Cube& cube) {
  return test::entries_of<S>(cube.points.cols(), cube.points.cols(), [&cube](Index i, Index j) {
    const Eigen::Vector3d d = cube.points.col(i) - cube.points.col(j);
    const double r = d.norm();
    return i == j ? C(6) : C(d.dot(cube.normals.col(j)) / (r * r * r));
  });
}

TYPED_TEST(LinalgHMatrix, Blocks) {
  // The leaves cover every entry once, and the two criteria of admissibility hold, for two clouds whose trees have
  // different depths.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(900), y = test::sphere_points(150, 0.5);
  const auto g = wave<S>(x, y, 2);
  ClusterOptions clusters;
  clusters.leaf_size = 20;
  const auto rows = tree_of<S>(x, clusters), cols = tree_of<S>(y, clusters);
  ASSERT_GT(rows->depth(), cols->depth() + 1);
  for (int rule = 0; rule < 3; ++rule) {
    MatrixOptions options = h_options(1e-3);
    if (rule == 1) options.hierarchical.eta = 0.5;
    if (rule == 2)
      options.hierarchical.admissible = [](const Box& a, const Box& b) {
        return a.lower(2) > b.upper(2) + 0.1 || b.lower(2) > a.upper(2) + 0.1;
      };
    const HMatrix<S> A(rows, cols, g, options);
    Eigen::MatrixXi covered = Eigen::MatrixXi::Zero(900, 150);
    for (const HBlock<S>* leaf : HAccess<S>::leaves(A)) {
      covered.block(leaf->i, leaf->j, leaf->m, leaf->n).array() += 1;
      if (leaf->kind == HKind::dense && !leaf->admissible) {
        EXPECT_LE(leaf->m, 20);
        EXPECT_LE(leaf->n, 20);
      }
      if (leaf->kind != HKind::low_rank) continue;
      EXPECT_TRUE(leaf->admissible);
      const IndexVector& r = detail::ClusterAccess::order(*rows);
      const IndexVector& c = detail::ClusterAccess::order(*cols);
      double low_x = 9, high_x = -9, low_y = 9, high_y = -9, nearest = 9;
      for (Index i = leaf->i; i < leaf->i + leaf->m; ++i) {
        low_x = std::min(low_x, x(2, r[i])), high_x = std::max(high_x, x(2, r[i]));
        for (Index j = leaf->j; j < leaf->j + leaf->n; ++j)
          nearest = std::min(nearest, (x.col(r[i]) - y.col(c[j])).norm());
      }
      for (Index j = leaf->j; j < leaf->j + leaf->n; ++j)
        low_y = std::min(low_y, y(2, c[j])), high_y = std::max(high_y, y(2, c[j]));
      if (rule == 2)
        EXPECT_TRUE(low_x > high_y + 0.1 || low_y > high_x + 0.1);
      else
        EXPECT_GT(nearest, 0);
    }
    EXPECT_EQ(covered.minCoeff(), 1);
    EXPECT_EQ(covered.maxCoeff(), 1);
    EXPECT_GT(census(A).low_rank, 0) << rule;
    EXPECT_LT(distance_to(entries(A), matrix_of(g)), 1e-3) << rule;
  }
}

TYPED_TEST(LinalgHMatrix, EveryMethodReachesTheTolerance) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(800);
  const test::Cube cube(12);
  struct Case {
    std::string name;
    Eigen::Matrix3Xd points;
    std::shared_ptr<const MatrixGenerator<S>> matrix;
  };
  const auto hold = [](auto g) { return std::make_shared<const decltype(g)>(std::move(g)); };
  const std::vector<Case> cases = {{"Laplace", x, hold(wave<S>(x, x, 0))},
                                   {"Helmholtz", x, hold(wave<S>(x, x, 3))},
                                   {"damped", x, hold(wave<S>(x, x, C(2, 5)))},
                                   {"double layer", cube.points, hold(double_layer<S>(cube))}};
  for (const Case& c : cases) {
    ClusterOptions clusters;
    clusters.leaf_size = 16;
    const auto tree = tree_of<S>(c.points, clusters);
    const Matrix<S> reference = matrix_of(*c.matrix);
    for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
      // The weakness of partial pivoting: it misses a part of the blocks between two faces of the cube that meet.
      if (method == LowRank::aca && c.name == "double layer") continue;
      for (const double wanted : {1e-2, 1e-6}) {
        const double tolerance = tolerance_for<S>(wanted);
        MatrixOptions options = h_options(tolerance);
        options.hierarchical.method = method;
        const HMatrix<S> A(tree, tree, *c.matrix, options);
        options.hierarchical.recompress = false;
        const HMatrix<S> B(tree, tree, *c.matrix, options);
        const double a = distance_to(entries(A), reference), b = distance_to(entries(B), reference);
        EXPECT_LT(a, 1.2 * tolerance) << c.name << ", method " << int(method);
        EXPECT_LT(b, 1.2 * tolerance) << c.name << ", method " << int(method) << ", not recompressed";
        EXPECT_LE(double(A.memory()), double(B.memory()) * 1.001) << c.name;
        EXPECT_LT(A.compression(), 1) << c.name;
        EXPECT_GT(census(A).low_rank, 10) << c.name;
      }
    }
  }
}

TYPED_TEST(LinalgHMatrix, AlmostLinearMemory) {
  using S = TypeParam;
  double before = 0;
  for (const Index n : {2000, 4000, 8000}) {
    const Eigen::Matrix3Xd x = test::sphere_points(n);
    const auto tree = tree_of<S>(x);
    const HMatrix<S> A(tree, tree, wave<S>(x, x, 1), h_options(1e-3));
    const double memory = double(A.memory());
    if (before > 0) EXPECT_LT(memory, 2.8 * before) << n;  // n log n, and 4 for a dense matrix
    EXPECT_NEAR(A.compression(), memory / (double(n) * double(n) * sizeof(S)), 1e-12);
    before = memory;
  }
  EXPECT_LT(before, 0.15 * 8000 * 8000 * sizeof(S));
}

TYPED_TEST(LinalgHMatrix, RowsOfZeros) {
  // Half of the rows are zero, and the columns see the others; then a block of zeros.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(600), y = test::sphere_points(600, 5);
  MatrixOptions options = h_options(1e-3);
  options.clusters.leaf_size = 600;
  const auto rows = tree_of<S>(x, options.clusters), cols = tree_of<S>(y, options.clusters);
  const auto half = test::entries_of<S>(
      600, 600, [&](Index i, Index j) { return i % 2 == 0 ? C(0) : C(1 / (x.col(i) - y.col(j)).norm()); });
  const auto zeros = test::entries_of<S>(600, 600, [](Index, Index) { return C(0); });
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
    options.hierarchical.method = method;
    const HMatrix<S> A(rows, cols, half, options), zero(rows, cols, zeros, options);
    EXPECT_EQ(census(A).low_rank, 1) << int(method);
    EXPECT_LT(distance_to(entries(A), matrix_of(half)), 1e-3) << int(method);
    EXPECT_EQ(zero.memory(), 0u);
    EXPECT_EQ(entries(zero), Matrix<S>(Matrix<S>::Zero(600, 600)));
  }
}

TYPED_TEST(LinalgHMatrix, PartsThatDoNotMeet) {
  // The rows and the columns have groups that see only each other, as the components of a displacement: once a group is
  // done, the last column of an ACA is zero on the others. ACA+ finds them all, whatever their number and their size.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(420), y = test::sphere_points(420, 5);
  MatrixOptions options = h_options(1e-3);
  options.clusters.leaf_size = 420;
  const auto rows = tree_of<S>(x, options.clusters), cols = tree_of<S>(y, options.clusters);
  for (const int groups : {2, 3, 5, 7})
    for (const int kind : {0, 1, 2, 3}) {
      // The members of a group are spread over the block, or one after the other; one column, or one row, in ten is
      // zero.
      const auto group = [=](Index i) { return int(kind != 1 ? i % groups : i * groups / 420); };
      const auto g = test::entries_of<S>(420, 420, [&](Index i, Index j) {
        const double size = std::pow(0.3, group(i));
        if (group(i) != group(j) || (kind == 2 && j % 10 == 9) || (kind == 3 && i % 10 == 9)) return C(0);
        return C(size / (x.col(i) - y.col(j)).norm());
      });
      for (const LowRank method : {LowRank::aca_plus, LowRank::svd}) {
        options.hierarchical.method = method;
        const HMatrix<S> A(rows, cols, g, options);
        // The criterion of ACA+ is an estimate.
        EXPECT_LT(distance_to(entries(A), matrix_of(g)), method == LowRank::svd ? 1e-3 : 2e-3)
            << groups << " groups, kind " << kind << ", method " << int(method);
      }
    }
}

TYPED_TEST(LinalgHMatrix, PartsAlikeAtFirstOrder) {
  // Two clusters so far from each other that every row of the block looks the same at first, while the details of each
  // group are its own, as for the unknowns of a system between two distant surfaces. The references may all be in one
  // group: only the entries that check the crosses see the details of the others.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(420), y = test::sphere_points(420, 5);
  MatrixOptions options = h_options(1e-3);
  options.clusters.leaf_size = 420;
  const auto rows = tree_of<S>(x, options.clusters), cols = tree_of<S>(y, options.clusters);
  for (const int groups : {2, 3, 4})
    for (const double detail_size : {0.3, 0.03}) {
      const auto g = test::entries_of<S>(420, 420, [&](Index i, Index j) {
        const Eigen::Vector3d d = x.col(i) - y.col(j);
        return C(1 + (i % groups == j % groups ? detail_size * d(i % groups % 3) * 5 / d.norm() : 0));
      });
      const HMatrix<S> A(rows, cols, g, options);
      EXPECT_LT(test::worst_block(A, matrix_of(g)), 2e-3) << groups << " groups, details of size " << detail_size;
    }
}

/// A matrix as a block, for the crosses.
template <class S>
struct WholeBlock {
  Matrix<S> a;
  void row(Index i, Vector<S>& out) const { out = a.row(i).transpose(); }
  void col(Index j, Vector<S>& out) const { out = a.col(j); }
  void entries(const IndexVector& rows, const IndexVector& cols, Matrix<S>& out) const { out = a(rows, cols); }
};

/// The relative error of ACA+ on a matrix, after the truncation.
template <class S>
double error_of_crosses(const Matrix<S>& a, double tolerance) {
  const WholeBlock<S> block{a};
  detail::LowRankFactors<S> f;
  detail::aca_plus<S>(a.rows(), a.cols(), block, tolerance / 3, std::min(a.rows(), a.cols()), f);
  detail::truncate(f, tolerance, 0);
  return double((a - f.u * f.v.adjoint()).norm() / a.norm());
}

TYPED_TEST(LinalgHMatrix, ManyParts) {
  // Up to 7 groups of the same size that see only each other, or hardly more, in blocks of any shape: the references find
  // them one after the other.
  using S = TypeParam;
  std::mt19937 random(5);
  const auto uniform = [&] { return double(random()) / 4294967296.0; };
  for (int groups = 2; groups <= 7; ++groups)
    for (int kind = 0; kind < 8; ++kind) {
      const Index m = 60 + 40 * (kind % 4), n = 300 - 30 * (kind % 4);
      const double coupling = kind < 4 ? 0 : 0.02;
      Eigen::Matrix3Xd x(3, m), y(3, n);
      for (Index i = 0; i < m; ++i) x.col(i) << uniform(), uniform(), uniform();
      for (Index j = 0; j < n; ++j) y.col(j) << 2.5 + uniform(), uniform(), uniform();
      Matrix<S> a(m, n);
      for (Index j = 0; j < n; ++j)
        for (Index i = 0; i < m; ++i) {
          const Index gi = kind % 2 ? i % groups : i * groups / m, gj = kind % 2 ? j % groups : j * groups / n;
          const double r = (x.col(i) - y.col(j)).norm();
          a(i, j) = S(RealOf<S>(gi == gj ? 1 / r : coupling * (x(gi % 3, i) - y(gj % 3, j)) / (r * r)));
        }
      for (const double tolerance : {1e-3, 1e-4})
        EXPECT_LT(error_of_crosses<S>(a, tolerance), 2 * tolerance) << groups << " groups, kind " << kind;
    }
}

TYPED_TEST(LinalgHMatrix, AFewEntriesInABlockOfZeros) {
  // The four places where ACA+ looks for an entry are zero, and the check finds the part that is not.
  using S = TypeParam;
  Matrix<S> a = Matrix<S>::Zero(200, 200);
  a.block(110, 110, 20, 20) = test::random_matrix<S>(20, 2, 1) * test::random_matrix<S>(2, 20, 2);
  EXPECT_LT(error_of_crosses<S>(a, 1e-4), 1e-4);
}

TEST(LinalgCrosses, NoiseAroundTheTolerance) {
  // A matrix of low rank, and a noise of about the tolerance. In these two cases, the check finds the rest of the block
  // too large where the references find it small enough: the approximation must go on from there, and end.
  for (const auto& [seed, level] : {std::pair<unsigned, double>{4112, 0.6}, {4318, 0.7}}) {
    std::mt19937 generator(seed);
    const auto random = [&](Index rows, Index cols) {
      Matrix<double> a(rows, cols);
      for (Index k = 0; k < a.size(); ++k) a.data()[k] = 2 * (double(generator()) / 4294967296.0) - 1;
      return a;
    };
    const Index m = 72, n = 94;
    const Matrix<double> left = random(m, 3), right = random(3, n), noise = random(m, n);
    const Matrix<double> low = left * right;
    const double tolerance = 1e-3, size = level * tolerance / 3 * low.norm() / noise.norm();
    EXPECT_LT(error_of_crosses<double>(low + size * noise, tolerance), tolerance) << seed;
  }
}

TEST(LinalgCrosses, PositionsSpreadOverABlock) {
  for (const Index n : {1, 5, 8, 9, 17, 1000})
    for (const Index count : {1, 8, 16}) {
      IndexVector at = detail::spread_positions(count, n);
      ASSERT_EQ(at.size(), std::min(count, n));
      std::sort(at.data(), at.data() + at.size());
      EXPECT_GE(at(0), 0);
      EXPECT_LT(at(at.size() - 1), n);
      for (Index k = 1; k < at.size(); ++k) EXPECT_GT(at(k), at(k - 1));  // different ones
      if (n == 1000 && count == 16) {
        for (Index k = 1; k < count; ++k) EXPECT_LT(at(k) - at(k - 1), 150);  // and no large gap
      }
    }
}

TYPED_TEST(LinalgHMatrix, RowsLikeNoReference) {
  // Rows 0 to 9 follow one vector and rows 10 to 19 another one, which is orthogonal to it; row 20 is tiny.
  using S = TypeParam;
  using Reference = detail::CrossReference<S>;
  Matrix<S> u = Matrix<S>::Zero(21, 2), w = Matrix<S>::Zero(30, 2);
  for (Index i = 0; i < 10; ++i) u(i, 0) = S(RealOf<S>(1 + i)), u(10 + i, 1) = S(RealOf<S>(5));
  u(20, 1) = S(RealOf<S>(1e-3));
  for (Index j = 0; j < 15; ++j) w(j, 0) = S(1), w(15 + j, 1) = S(1);
  if constexpr (test::is_complex<S>)  // phases, whose squares cancel
    for (Index j = 0; j < 30; ++j) w.row(j) *= std::polar(RealOf<S>(1), RealOf<S>(2 * 3.14159265358979 * double(j) / 15));
  std::vector<char> used(21, 0);
  const Reference first{3, {}}, second{12, {}};
  EXPECT_GE(detail::least_alike<S>(u, w, used, {first}), 10);
  EXPECT_LT(detail::least_alike<S>(u, w, used, {first}), 20);
  EXPECT_LT(detail::least_alike<S>(u, w, used, {second}), 10);
  EXPECT_EQ(detail::least_alike<S>(u, w, used, {first, second}), -1);
  std::fill(used.begin() + 10, used.begin() + 20, char(1));
  EXPECT_EQ(detail::least_alike<S>(u, w, used, {first}), -1);  // those that are left are alike, or tiny
  // Rows at 30 degrees are alike, and rows at 60 degrees are not.
  for (const double degrees : {30.0, 60.0}) {
    Matrix<S> two(2, 2);
    const RealOf<S> angle = RealOf<S>(degrees * 3.14159265358979 / 180);
    two << S(1), S(0), S(std::cos(angle)), S(std::sin(angle));
    EXPECT_EQ(detail::least_alike<S>(two, w, {0, 0}, {Reference{0, {}}}), degrees < 45 ? -1 : 1);
  }
}

TYPED_TEST(LinalgHMatrix, NormAndResidualsOfTheCrosses) {
  using S = TypeParam;
  const WholeBlock<S> block{test::random_matrix<S>(60, 45, 3)};
  detail::Crosses<S, WholeBlock<S>> crosses(60, 45, block);
  Vector<S> row, col;
  for (const auto& [i, j] : {std::pair<Index, Index>{3, 7}, {40, 2}, {12, 44}, {59, 0}, {20, 20}}) {
    crosses.residual_row(i, row);
    crosses.residual_col(j, col);
    EXPECT_NEAR(double(std::abs(row(j) - col(i))), 0, test::eps<S>(200));
    crosses.add(i, j, row, col);
    const Matrix<S> sum = crosses.sum().u() * crosses.sum().w().transpose();
    EXPECT_NEAR(double(crosses.norm() / sum.norm()), 1, test::eps<S>(200));
    EXPECT_LT((sum.row(i) - block.a.row(i)).norm() + (sum.col(j) - block.a.col(j)).norm(), test::eps<S>(2000));
  }
}

TYPED_TEST(LinalgHMatrix, ExactLowRank) {
  // A matrix of rank 3: its crosses are found exactly, then nothing more.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(500), y = test::sphere_points(400, 4);
  const Matrix<S> uv = test::random_matrix<S>(500, 3, 1) * test::random_matrix<S>(3, 400, 2);
  const auto g = generator<S>(500, 400, [&](IndexList r, IndexList c, MatrixOut<S> out) { out = uv(r, c); });
  MatrixOptions options = h_options(test::eps<S>(50));
  const auto rows = tree_of<S>(x), cols = tree_of<S>(y);
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
    options.hierarchical.method = method;
    const HMatrix<S> A(rows, cols, g, options);
    EXPECT_EQ(census(A).rank, 3) << int(method);
    EXPECT_LT(distance_to(entries(A), uv), test::eps<S>(100)) << int(method);
  }
}

TYPED_TEST(LinalgHMatrix, FactorsGrowByBlocks) {
  // The memory of the crosses: one block of columns at first, one more each time they are full, and never more than the
  // rank can reach. The values stay, and the factors have the size of the rank.
  using S = TypeParam;
  const Index m = 90, n = 70, block = detail::cross_block;
  const Matrix<S> u = test::random_matrix<S>(m, n, 1), w = test::random_matrix<S>(n, n, 2);
  detail::CrossSum<S> sum(m, n);
  EXPECT_EQ(sum.capacity(), block);
  for (Index k = 0; k < n; ++k) {
    sum.extend();
    sum.last_u() = u.col(k);
    sum.last_w() = w.col(k);
    EXPECT_EQ(sum.rank(), k + 1);
    EXPECT_EQ(sum.capacity(), std::min(n, (k / block + 1) * block));
    if (k == 2 * block) {
      detail::CrossSum<S> copy = sum;
      const detail::LowRankFactors<S> f = std::move(copy).factors();
      EXPECT_EQ(f.u.cols(), k + 1);
      EXPECT_EQ(f.v.cols(), k + 1);
      EXPECT_EQ(f.u, u.leftCols(k + 1));
      EXPECT_EQ(Matrix<S>(f.v.conjugate()), w.leftCols(k + 1));
    }
  }
  EXPECT_EQ(Matrix<S>(sum.u()), u);
  EXPECT_EQ(Matrix<S>(sum.w()), w);
  EXPECT_EQ(detail::CrossSum<S>(5, 1000).capacity(), 5);
}

TYPED_TEST(LinalgHMatrix, OneRowAndOneColumnPerCross) {
  // A distant block is asked for by single rows and single columns, about one of each per cross: the references of ACA+
  // cost one more of each, and those that a pivot uses are not asked for again, but replaced. A few entries check it.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(500), y = test::sphere_points(400, 4);
  const auto kernel = wave<S>(x, y, 3);
  std::vector<Index> all_rows, all_cols;  // those asked for
  Index checked = 0;
  const auto g = generator<S>(500, 400, [&](IndexList r, IndexList c, MatrixOut<S> out) {
    if (r.size() == 1)
      all_rows.push_back(r[0]);
    else if (c.size() == 1)
      all_cols.push_back(c[0]);
    else
      checked += r.size() * c.size();
    kernel.entries(r, c, out);
  });
  ClusterOptions one;  // a single block
  one.leaf_size = 500;
  const auto rows = tree_of<S>(x, one), cols = tree_of<S>(y, one);
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus}) {
    MatrixOptions options = h_options(tolerance_for<S>(1e-6), 1);
    options.hierarchical.method = method;
    options.hierarchical.recompress = false;  // the rank is the number of crosses
    all_rows.clear(), all_cols.clear(), checked = 0;
    const HMatrix<S> A(rows, cols, g, options);
    const Index rank = census(A).rank;
    // The zeros of the real part of a wave make rows that are not alike: the block seems to have several parts.
    const bool parts = !test::is_complex<S>;
    const Index side = parts ? detail::cross_check_parts : detail::cross_check;
    EXPECT_EQ(checked, method == LowRank::aca ? 0 : side * side);
    EXPECT_GT(rank, 5);
    EXPECT_LT(distance_to(entries(A), matrix_of(kernel)), 3 * tolerance_for<S>(1e-6)) << int(method);
    std::printf("method %d: %d crosses, %d rows, %d columns\n", int(method), int(rank), int(all_rows.size()),
                int(all_cols.size()));
    EXPECT_LE(Index(all_rows.size()), rank + (parts ? 3 : 1)) << int(method);
    EXPECT_LE(Index(all_cols.size()), rank + (parts ? 3 : 1)) << int(method);
    for (std::vector<Index>* asked : {&all_rows, &all_cols}) {  // none twice
      std::sort(asked->begin(), asked->end());
      EXPECT_EQ(std::adjacent_find(asked->begin(), asked->end()), asked->end()) << int(method);
    }
  }
}

TYPED_TEST(LinalgHMatrix, LargestRank) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(800);
  const auto tree = tree_of<S>(x);
  std::vector<std::string> warnings;
  std::mutex mutex;
  set_warning_handler([&](std::string_view message) {
    std::lock_guard<std::mutex> lock(mutex);
    warnings.emplace_back(message);
  });
  MatrixOptions options = h_options(1e-3);
  options.hierarchical.max_rank = 3;
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
    options.hierarchical.method = method;
    const HMatrix<S> A(tree, tree, wave<S>(x, x, 1), options);
    EXPECT_EQ(census(A).rank, 3);
    EXPECT_LT(distance_to(entries(A), matrix_of(wave<S>(x, x, 1))), 0.1);
  }
  set_warning_handler([](std::string_view message) { std::cerr << message << "\n"; });
  ASSERT_EQ(warnings.size(), 3u);  // one per matrix
  EXPECT_NE(warnings[0].find("largest rank (3)"), std::string::npos) << warnings[0];
}

/// exp(-30 r) / r, which says where it is negligible, and counts the entries asked for.
template <class S>
class Screened final : public MatrixGenerator<S> {
 public:
  explicit Screened(Eigen::Matrix3Xd x) : x_(std::move(x)) {}
  Index rows() const override { return x_.cols(); }
  Index cols() const override { return x_.cols(); }
  void entries(IndexList r, IndexList c, MatrixOut<S> out) const override {
    count += r.size() * c.size();
    for (Index j = 0; j < c.size(); ++j)
      for (Index i = 0; i < r.size(); ++i) {
        const double d = (x_.col(r[i]) - x_.col(c[j])).norm();
        out(i, j) = S(static_cast<RealOf<S>>(d == 0 ? 100.0 : std::exp(-30 * d) / d));
      }
  }
  bool negligible(const Box& a, const Box& b, double tolerance) const override {
    if (!declared) return false;
    const double d = detail::distance(a, b);
    return d > 0 && std::exp(-30 * d) / d < 100 * tolerance;
  }
  mutable std::atomic<long long> count{0};
  bool declared = true;

 private:
  Eigen::Matrix3Xd x_;
};

TYPED_TEST(LinalgHMatrix, NegligibleBlocks) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(2000);
  const auto tree = tree_of<S>(x);
  Screened<S> g(x);
  const Matrix<S> reference = matrix_of<S>(g);
  MatrixOptions options = h_options(1e-3);
  const auto build = [&](std::uint64_t& memory) {
    g.count = 0;
    const HMatrix<S> A(tree, tree, g, options);
    EXPECT_LT(distance_to(entries(A), reference), 2e-3);
    memory = A.memory();
    return g.count.load();
  };
  std::uint64_t memory = 0, less = 0, strict = 0;
  const long long some = build(less);
  options.hierarchical.negligible = 1e-9;
  const long long more = build(strict);
  g.declared = false;
  const long long all = build(memory);
  EXPECT_LT(some, more);
  EXPECT_LT(more, all);
  EXPECT_LT(less, strict);
  EXPECT_LT(double(less), 0.8 * double(memory));
}

TYPED_TEST(LinalgHMatrix, Products) {
  using S = TypeParam;
  using R = RealOf<S>;
  const Eigen::Matrix3Xd x = test::sphere_points(1100), y = test::sphere_points(700, 0.3);
  const HMatrix<S> A(tree_of<S>(x), tree_of<S>(y), wave<S>(x, y, 3), h_options(1e-3));
  const Matrix<S> a = entries(A), X = test::random_matrix<S>(700, 5, 3), Y0 = test::random_matrix<S>(1100, 5, 4);
  const S alpha = S(R(1.5)), beta = S(R(-0.5));
  Matrix<S> one = Y0, all = Y0, three = Y0;
  A.multiply(alpha, X, beta, one, 1);
  A.multiply(alpha, X, beta, three, 3);
  A.multiply(alpha, X, beta, all, 8);
  EXPECT_LT(distance_to(one, Matrix<S>(alpha * a * X + beta * Y0)), test::eps<S>(200));
  EXPECT_TRUE(test::same_results(one, all, test::eps<S>(100)));
  EXPECT_TRUE(test::same_results(one, three, test::eps<S>(100)));
  // Without reading Y, with one column, with none, and into a block of a larger matrix.
  Matrix<S> nan = Matrix<S>::Constant(1100, 5, S(std::numeric_limits<R>::quiet_NaN()));
  A.multiply(S(1), X, S(0), nan);
  EXPECT_LT(distance_to(nan, Matrix<S>(a * X)), test::eps<S>(200));
  Matrix<S> large = Matrix<S>::Zero(1200, 9);
  A.multiply(S(1), X.leftCols(1), S(1), large.block(50, 3, 1100, 1), 8);
  EXPECT_LT(distance_to(Matrix<S>(large.block(50, 3, 1100, 1)), Matrix<S>(a * X.leftCols(1))), test::eps<S>(200));
  EXPECT_EQ(large.topRows(50).norm() + large.bottomRows(50).norm() + large.leftCols(3).norm(), R(0));
  Matrix<S> none(1100, 0);
  EXPECT_NO_THROW(A.multiply(S(1), Matrix<S>(700, 0), S(0), none));

  Matrix<S> wrong(1099, 5), square(1100, 1100);
  EXPECT_THROW(A.multiply(S(1), X, S(0), wrong), std::invalid_argument);
  EXPECT_THROW(A.multiply(S(1), Matrix<S>(701, 5), S(0), one), std::invalid_argument);
  EXPECT_THROW(A.multiply(S(1), X, S(0), one, -1), std::invalid_argument);
  const HMatrix<S> Q(tree_of<S>(x), tree_of<S>(x), wave<S>(x, x, 0), h_options(1e-2));
  EXPECT_THROW(Q.multiply(S(1), square.leftCols(2), S(0), square.middleCols(1, 2)), std::invalid_argument);
}

TYPED_TEST(LinalgHMatrix, CopyScaleAndMove) {
  using S = TypeParam;
  using R = RealOf<S>;
  const test::ScratchFolder folder("hcopy");
  const Eigen::Matrix3Xd x = test::sphere_points(700);
  const auto tree = tree_of<S>(x);
  HMatrix<S> A(tree, tree, wave<S>(x, x, 2), h_options(1e-3));
  const Matrix<S> a = entries(A);
  HMatrix<S> ram = A.copy(), disk = A.copy(test::on_disk(folder.path()));
  EXPECT_TRUE(ram.in_core());
  EXPECT_FALSE(disk.in_core());
  EXPECT_EQ(folder.files(), 1);
  EXPECT_EQ(disk.memory(), A.memory());
  for (HMatrix<S>* m : {&ram, &disk}) {
    EXPECT_LT(distance_to(entries(*m), a), test::eps<S>(10));
    m->scale(S(R(2)));
    EXPECT_LT(distance_to(entries(*m), Matrix<S>(S(R(2)) * a)), test::eps<S>(10));
    m->scale(S(0));
    EXPECT_EQ(m->memory(), 0u);
    EXPECT_EQ(entries(*m).norm(), R(0));
  }
  EXPECT_TRUE(test::same_bits(entries(A), a));  // not touched
  disk = A.copy(test::on_disk(folder.path()));
  EXPECT_EQ(folder.files(), 1);
  const HMatrix<S> back = disk.copy();
  EXPECT_TRUE(back.in_core());
  EXPECT_TRUE(test::same_bits(entries(back), a));
  HMatrix<S> moved = std::move(disk);
  EXPECT_LT(distance_to(entries(moved), a), test::eps<S>(10));
  moved = HMatrix<S>();
  EXPECT_EQ(folder.files(), 0);
  EXPECT_EQ(moved.rows(), 0);
  EXPECT_EQ(moved.compression(), 0);
}

TYPED_TEST(LinalgHMatrix, Residence) {
  using S = TypeParam;
  const test::ScratchFolder folder("hresidence");
  const Eigen::Matrix3Xd x = test::sphere_points(1500);
  const auto tree = tree_of<S>(x);
  const auto g = wave<S>(x, x, 2);
  MatrixOptions options = h_options(1e-3);
  options.memory.folder = folder.path();
  const HMatrix<S> A(tree, tree, g, options);
  EXPECT_TRUE(A.in_core());
  const Matrix<S> a = entries(A), X = test::random_matrix<S>(1500, 3, 5);
  // The estimate is within 20 % of the memory: a budget between the two formats is enough, and a smaller one is not.
  options.memory.budget = A.memory() * 6 / 5;
  ASSERT_LT(options.memory.budget, detail::storage_bytes(1500, 1500, sizeof(S)));
  EXPECT_TRUE(HMatrix<S>(tree, tree, g, options).in_core());
  options.memory.budget = A.memory() * 4 / 5;
  for (const Residence residence : {Residence::automatic, Residence::out_of_core}) {
    options.memory.residence = residence;
    const HMatrix<S> B(tree, tree, g, options);
    EXPECT_FALSE(B.in_core());
    EXPECT_EQ(folder.files(), 1);
    EXPECT_EQ(B.memory(), A.memory());
    Matrix<S> Y(1500, 3), Z(1500, 3);
    A.multiply(S(1), X, S(0), Y);
    B.multiply(S(1), X, S(0), Z, 8);
    EXPECT_LT(distance_to(Z, Y), test::eps<S>(50));
    EXPECT_LT(distance_to(entries(B), a), test::eps<S>(50));
  }
  EXPECT_EQ(folder.files(), 0);
  options.memory.residence = Residence::in_core;
  EXPECT_THROW(HMatrix<S>(tree, tree, g, options), std::runtime_error);
}

TYPED_TEST(LinalgHMatrix, Threads) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(900);
  const auto tree = tree_of<S>(x);
  const auto g = wave<S>(x, x, 4);
  const Matrix<S> one = entries(HMatrix<S>(tree, tree, g, h_options(1e-3, 1)));
  EXPECT_TRUE(test::same_results(one, entries(HMatrix<S>(tree, tree, g, h_options(1e-3, 0))), test::eps<S>(100)));
}

TYPED_TEST(LinalgHMatrix, Files) {
  using S = TypeParam;
  const test::ScratchFolder folder("hfiles");
  const Eigen::Matrix3Xd x = test::sphere_points(800), y = test::sphere_points(300, 0.2);
  const auto file = folder.path() / "matrix.fe";
  const auto check = [&](const std::shared_ptr<const ClusterTree<RealOf<S>>>& rows,
                         const std::shared_ptr<const ClusterTree<RealOf<S>>>& cols, const auto& g) {
    HMatrix<S> A(rows, cols, g, h_options(1e-3));
    const Matrix<S> a = entries(A);
    A.save(file);
    const FileInfo info = file_info(file);
    EXPECT_EQ(info.kind, StoredKind::hierarchical);
    EXPECT_EQ(info.rows, A.rows());
    EXPECT_EQ(info.cols, A.cols());
    const HMatrix<S> ram = HMatrix<S>::load(file);
    EXPECT_TRUE(ram.in_core());
    EXPECT_TRUE(test::same_bits(entries(ram), a));
    HMatrix<S> disk = HMatrix<S>::load(file, test::on_disk(folder.path()));
    EXPECT_FALSE(disk.in_core());
    EXPECT_LT(distance_to(entries(disk), a), test::eps<S>(50));
    disk.save(folder.path() / "again.fe");
    EXPECT_TRUE(test::same_bits(entries(HMatrix<S>::load(folder.path() / "again.fe")), a));
    add(S(-1), ram, A);  // its trees are those of A
    EXPECT_EQ(A.memory(), 0u);
  };
  const auto tree = tree_of<S>(x);
  check(tree, tree, wave<S>(x, x, 2));
  check(tree, tree_of<S>(y), wave<S>(x, y, 2));

  EXPECT_THROW(DenseMatrix<S>::load(file), std::invalid_argument);
  using Other = std::conditional_t<std::is_same_v<S, double>, float, double>;
  EXPECT_THROW(HMatrix<Other>::load(file), std::invalid_argument);
  const auto size = std::filesystem::file_size(file);
  for (const auto cut : {size - 1, size / 2, std::uintmax_t(60)}) {
    std::filesystem::resize_file(file, cut);
    EXPECT_THROW(HMatrix<S>::load(file), std::runtime_error) << cut;
  }
  // The number of trees, just after the header, and the size of the first one.
  for (const std::streamoff at : {32, 48}) {
    HMatrix<S>(tree, tree, wave<S>(x, x, 2), h_options(1e-2)).save(file);
    {
      std::fstream damage(file, std::ios::binary | std::ios::in | std::ios::out);
      damage.seekp(at);
      damage.put(char(7));
    }
    EXPECT_THROW(HMatrix<S>::load(file), std::invalid_argument) << at;
  }
  HMatrix<S>().save(file);
  EXPECT_EQ(HMatrix<S>::load(file).rows(), 0);
}

TYPED_TEST(LinalgHMatrix, Gmres) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(600);
  const auto tree = tree_of<S>(x);
  const HMatrix<S> A(tree, tree, wave<S>(x, x, 1, 600), h_options(1e-3));
  const Matrix<S> X = test::random_matrix<S>(600, 2, 8), B = entries(A) * X;
  Matrix<S> Y = Matrix<S>::Zero(600, 2);
  GmresOptions options;
  options.tolerance = std::is_same_v<RealOf<S>, float> ? 1e-5 : 1e-10;
  for (const GmresResult& r : gmres(A, B, Y, nullptr, options)) EXPECT_TRUE(r.converged);
  EXPECT_LT(distance_to(Y, X), 10 * options.tolerance);
}

TYPED_TEST(LinalgHMatrix, SymmetricMatrix) {
  using S = TypeParam;
  const Index n = 700;
  const Eigen::Matrix3Xd x = test::sphere_points(n);
  const auto tree = tree_of<S>(x);
  // Symmetric, and not Hermitian for the complex types: a conjugate too many would show.
  std::atomic<long long> asked{0};
  const auto g = generator<S>(n, n, [&](IndexList r, IndexList c, MatrixOut<S> out) {
    asked += r.size() * c.size();
    for (Index j = 0; j < c.size(); ++j)
      for (Index i = 0; i < r.size(); ++i) {
        const double d = (x.col(r[i]) - x.col(c[j])).norm();
        const C value = std::exp(C(0, 3 * d)) / (d + 0.1);
        if constexpr (test::is_complex<S>)
          out(i, j) = S(value);
        else
          out(i, j) = S(value.real());
      }
  });
  const Matrix<S> exact = matrix_of(g);
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd})
    for (const bool on_disk : {false, true}) {
      MatrixOptions options = h_options(1e-3);
      options.hierarchical.method = method;
      if (on_disk) options.memory.residence = Residence::out_of_core;
      asked = 0;
      const HMatrix<S> plain(tree, tree, g, options);
      const long long whole = asked;
      options.hierarchical.symmetric = true;
      asked = 0;
      const HMatrix<S> A(tree, tree, g, options);
      EXPECT_LT(double(asked), 0.6 * double(whole)) << int(method);  // the diagonal blocks are whole
      const Matrix<S> a = entries(A);
      EXPECT_LT(distance_to(a, exact), 1.2e-3) << int(method);
      EXPECT_LT((a - a.transpose()).norm(), test::eps<S>(100) * a.norm()) << int(method);
      EXPECT_EQ(A.in_core(), !on_disk);
      options.threads = 1;
      EXPECT_EQ(entries(HMatrix<S>(tree, tree, g, options)), a);
    }
  // A rule of the user that only accepts the blocks of one side of the diagonal: those of the other side are cut down to
  // the leaves, and have no twin, or one of another size at the same place.
  MatrixOptions options = h_options(1e-3);
  options.hierarchical.symmetric = true;
  options.hierarchical.admissible = [](const Box& r, const Box& c) {
    const double d = detail::distance(r, c);
    return r.lower.sum() < c.lower.sum() && d > 0 && std::min(detail::diameter(r), detail::diameter(c)) <= 2 * d;
  };
  ClusterOptions leaves;
  leaves.leaf_size = 20;
  const auto fine_tree = tree_of<S>(x, leaves);
  const HMatrix<S> one_side(fine_tree, fine_tree, g, options);
  EXPECT_LT(distance_to(entries(one_side), exact), 1.2e-3);
  Index alone = 0;
  const auto leaves_of = HAccess<S>::leaves(one_side);
  for (const HBlock<S>* a : leaves_of)
    alone += std::none_of(leaves_of.begin(), leaves_of.end(), [&](const HBlock<S>* b) {
      return a->i == b->j && a->j == b->i && a->m == b->n && a->n == b->m;
    });
  EXPECT_GT(alone, 0);
  // The same clusters in two trees, and other clusters.
  options = h_options(1e-3);
  options.hierarchical.symmetric = true;
  EXPECT_LT(distance_to(entries(HMatrix<S>(tree, tree_of<S>(x), g, options)), exact), 1.2e-3);
  EXPECT_THROW(HMatrix<S>(tree, fine_tree, g, options), std::invalid_argument);
  // The warning of the largest rank counts the blocks of both sides.
  std::vector<std::string> warnings;
  set_warning_handler([&](std::string_view message) { warnings.emplace_back(message); });
  options.hierarchical.max_rank = 2;
  const HMatrix<S> limited(tree, tree, g, options);
  options.hierarchical.symmetric = false;
  const HMatrix<S> limited_too(tree, tree, g, options);
  set_warning_handler([](std::string_view message) { std::fprintf(stderr, "%s\n", std::string(message).c_str()); });
  ASSERT_EQ(warnings.size(), 2u);
  EXPECT_EQ(warnings[0], warnings[1]);
}

TYPED_TEST(LinalgHMatrix, DenseLeaves) {
  // The sparse matrix has the entries of the dense leaves at their rows and columns, zeros included, and nothing else:
  // with the low-rank blocks, it makes the whole matrix. Other trees for the rows and the columns, leaves of one index or
  // with everything, blocks that are dense because a low rank does not pay, in RAM and on disk.
  using S = TypeParam;
  test::ScratchFolder folder("dense_leaves");
  const Eigen::Matrix3Xd x = test::sphere_points(500), y = test::sphere_points(320, 0.7);
  const auto g = test::entries_of<S>(500, 320, [&](Index i, Index j) {
    const double r = (x.col(i) - y.col(j)).norm() + 0.1;
    return i % 7 == 0 ? C(0) : std::exp(C(0, 4 * r)) / r;  // zeros in every block
  });
  Index admissible = 0;
  for (const int leaf_size : {1, 10, 40, 1000}) {
    ClusterOptions clusters;
    clusters.leaf_size = leaf_size;
    const auto rows = tree_of<S>(x, clusters);
    clusters.leaf_size = std::max(1, leaf_size / 2);
    const auto cols = tree_of<S>(y, clusters);
    const HMatrix<S> H(rows, cols, g, h_options(1e-5));
    const Eigen::SparseMatrix<S> N = dense_leaves(H);
    ASSERT_EQ(N.rows(), 500);
    ASSERT_EQ(N.cols(), 320);
    EXPECT_TRUE(N.isCompressed());
    for (Index j = 0; j < N.cols(); ++j)
      for (int e = N.outerIndexPtr()[j] + 1; e < N.outerIndexPtr()[j + 1]; ++e)
        ASSERT_LT(N.innerIndexPtr()[e - 1], N.innerIndexPtr()[e]);
    const IndexVector &row = detail::ClusterAccess::order(*rows), &col = detail::ClusterAccess::order(*cols);
    Matrix<S> expected = Matrix<S>::Zero(500, 320), low_rank = expected;
    Index entries_of_leaves = 0;
    for (const HBlock<S>* b : HAccess<S>::leaves(H)) {
      const IndexVector r = row.segment(b->i, b->m), c = col.segment(b->j, b->n);
      if (b->kind == HKind::dense) {
        expected(r, c) = b->factors.u;
        entries_of_leaves += b->m * b->n;
        admissible += b->admissible;
      } else if (!b->zero()) {
        low_rank(r, c) = b->factors.u * b->factors.v.adjoint();
      }
    }
    EXPECT_EQ(N.nonZeros(), entries_of_leaves);
    EXPECT_EQ(Matrix<S>(N), expected);
    EXPECT_LT(distance_to<S>(Matrix<S>(N) + low_rank, entries(H)), test::eps<S>(100));
    if (leaf_size == 1000) EXPECT_EQ(Matrix<S>(N), matrix_of(g));
    for (const bool disk : {false, true}) {
      const HMatrix<S> K = H.copy(disk ? test::on_disk(folder.path()) : MemoryOptions{});
      const Eigen::SparseMatrix<S> M = dense_leaves(K, 8);
      EXPECT_EQ(K.in_core(), !disk);
      EXPECT_EQ(M.nonZeros(), N.nonZeros());
      EXPECT_EQ(Matrix<S>(M), expected);
    }
  }
  EXPECT_GT(admissible, 0);
  // Without dense leaf, between two distant clouds, and without entry.
  const Eigen::Matrix3Xd z = test::sphere_points(320, 10);
  const Eigen::SparseMatrix<S> none =
      dense_leaves(HMatrix<S>(tree_of<S>(x), tree_of<S>(z), wave<S>(x, z, 1), h_options(1e-3)));
  EXPECT_EQ(none.nonZeros(), 0);
  EXPECT_EQ(none.rows(), 500);
  EXPECT_EQ(dense_leaves(HMatrix<S>()).cols(), 0);
  EXPECT_THROW(dense_leaves(HMatrix<S>(), -1), std::invalid_argument);
}

TYPED_TEST(LinalgHMatrix, EmptyAndErrors) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(100);
  const auto tree = tree_of<S>(x), none = tree_of<S>(Eigen::MatrixXd(3, 0));
  const auto g = wave<S>(x, x, 0);
  const HMatrix<S> empty(tree, none, test::entries_of<S>(100, 0, [](Index, Index) { return C(0); }));
  EXPECT_EQ(empty.rows(), 100);
  EXPECT_EQ(empty.memory(), 0u);
  Matrix<S> Y = Matrix<S>::Ones(100, 2);
  empty.multiply(S(1), Matrix<S>(0, 2), S(0), Y);
  EXPECT_EQ(Y.norm(), RealOf<S>(0));

  EXPECT_THROW(HMatrix<S>(tree, nullptr, g), std::invalid_argument);
  EXPECT_THROW(HMatrix<S>(tree, none, g), std::invalid_argument);
  for (int k = 0; k < 6; ++k) {
    MatrixOptions options;
    if (k == 0) options.hierarchical.tolerance = -1;
    if (k == 1) options.hierarchical.tolerance = 1;
    if (k == 2) options.hierarchical.eta = -1;
    if (k == 3) options.hierarchical.max_rank = -1;
    if (k == 4) options.hierarchical.negligible = 2;
    if (k == 5) options.threads = -1;
    EXPECT_THROW(HMatrix<S>(tree, tree, g, options), std::invalid_argument) << k;
  }
  // A NaN in a dense block, and in a low-rank one for every method.
  const auto far = tree_of<S>(test::sphere_points(100, 10));
  const C nan(std::numeric_limits<double>::quiet_NaN());
  const auto one_bad = test::entries_of<S>(100, 100, [nan](Index i, Index j) { return i == 3 && j == 4 ? nan : C(1); });
  const auto all_bad = test::entries_of<S>(100, 100, [nan](Index, Index) { return nan; });
  EXPECT_THROW(HMatrix<S>(tree, tree, one_bad), std::invalid_argument);
  for (const LowRank method : {LowRank::aca, LowRank::aca_plus, LowRank::svd}) {
    MatrixOptions options;
    options.hierarchical.method = method;
    EXPECT_THROW(HMatrix<S>(tree, far, all_bad, options), std::invalid_argument) << int(method);
  }
}

}  // namespace
}  // namespace fe
