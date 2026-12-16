// Tests of the arithmetic of the H-matrices against dense matrices: sums and products of matrices with other blocks,
// over rectangular trees, in RAM and on disk, on any number of threads; cancellation; and H-matrices as blocks of block
// matrices.

#include <string>
#include <vector>

#include "block_test_helpers.hpp"
#include "h_test_helpers.hpp"

namespace fe {
namespace {

using detail::HAccess;
using test::distance_to;
using test::entries;
using test::h_options;
using test::RealOf;
using test::tolerance_for;
using test::tree_of;
using test::wave;

/// Clusters of at most 16 points, so that a few hundred points give low-rank blocks on several levels.
template <class S>
std::shared_ptr<const ClusterTree<RealOf<S>>> fine_tree(const Eigen::MatrixXd& x) {
  ClusterOptions options;
  options.leaf_size = 16;
  return tree_of<S>(x, options);
}

/// A factor, complex when S is: a missing conjugate shows.
template <class S>
S factor(double re, double im) {
  if constexpr (test::is_complex<S>)
    return S(static_cast<RealOf<S>>(re), static_cast<RealOf<S>>(im));
  else
    return S(re);
}

template <class S>
class LinalgHArithmetic : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgHArithmetic, test::AllScalars);

TYPED_TEST(LinalgHArithmetic, Sums) {
  // The two matrices have other blocks: those of another admissibility, so that leaves meet split blocks both ways.
  using S = TypeParam;
  using R = RealOf<S>;
  const Eigen::Matrix3Xd x = test::sphere_points(900), y = test::sphere_points(500, 0.4);
  const auto rows = fine_tree<S>(x), cols = fine_tree<S>(y);
  for (const double wanted : {1e-3, 1e-7}) {
    const double tolerance = tolerance_for<S>(wanted);
    MatrixOptions options = h_options(tolerance), strict = options;
    strict.hierarchical.eta = 0.6;
    const HMatrix<S> A(rows, cols, wave<S>(x, y, 2), options), B(rows, cols, wave<S>(x, y, 0), strict);
    ASSERT_NE(HAccess<S>::leaves(A).size(), HAccess<S>::leaves(B).size());
    const Matrix<S> a = entries(A), b = entries(B);
    for (const bool first : {true, false}) {
      const HMatrix<S>&left = first ? A : B, &right = first ? B : A;
      HMatrix<S> sum = left.copy();
      const S alpha = factor<S>(-1.5, 0.7);
      add(alpha, right, sum, options);
      const Matrix<S> expected = (first ? a : b) + alpha * (first ? b : a);
      EXPECT_LT(distance_to(entries(sum), expected), 2 * tolerance) << first;
      EXPECT_EQ(HAccess<S>::leaves(sum).size(), HAccess<S>::leaves(left).size());  // the blocks of A
      add(S(-alpha), right, sum, options);
      EXPECT_LT(distance_to(entries(sum), first ? a : b), 6 * tolerance) << first;
    }
  }
}

TYPED_TEST(LinalgHArithmetic, Cancellation) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(700);
  const auto tree = fine_tree<S>(x);
  const HMatrix<S> A(tree, tree, wave<S>(x, x, 2), h_options(1e-3));
  HMatrix<S> B = A.copy();
  add(S(-1), A, B, h_options(1e-3));
  EXPECT_EQ(B.memory(), 0u);
  EXPECT_EQ(entries(B).norm(), RealOf<S>(0));
  add(S(1), A, B, h_options(1e-3));  // from zero
  EXPECT_LT(distance_to(entries(B), entries(A)), 1e-3);
  add(S(0), A, B, h_options(1e-3));
  // Trees built in the same way are the same.
  const HMatrix<S> D(fine_tree<S>(x), fine_tree<S>(x), wave<S>(x, x, 2), h_options(1e-3));
  add(S(-1), D, B, h_options(1e-3));
  EXPECT_LT(entries(B).norm(), 1e-2 * entries(A).norm());
}

TYPED_TEST(LinalgHArithmetic, DenseAdmissibleBlocks) {
  // At the precision of S, a low rank does not pay for some admissible blocks: their sums are exact, as dense ones.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(500);
  const auto tree = fine_tree<S>(x);
  const HMatrix<S> A(tree, tree, wave<S>(x, x, 4), h_options(test::eps<S>(4)));
  int dense = 0;
  for (const detail::HBlock<S>* leaf : HAccess<S>::leaves(A))
    dense += leaf->admissible && leaf->kind == detail::HKind::dense && std::min(leaf->m, leaf->n) > 16;
  ASSERT_GT(dense, 0);
  HMatrix<S> B = A.copy();
  add(S(-1), A, B, h_options(1e-2));
  EXPECT_EQ(B.memory(), 0u);
}

/// exp(-12 r) / r, which says that it is negligible between boxes 0.5 apart.
template <class S>
class Negligible final : public MatrixGenerator<S> {
 public:
  explicit Negligible(const Eigen::Matrix3Xd& x) : g_(wave<S>(x, x, std::complex<double>(0, 12))) {}
  Index rows() const override { return g_.rows(); }
  Index cols() const override { return g_.cols(); }
  void entries(IndexList r, IndexList c, MatrixOut<S> out) const override { g_.entries(r, c, out); }
  bool negligible(const Box& a, const Box& b, double) const override { return detail::distance(a, b) > 0.5; }

 private:
  decltype(wave<S>(Eigen::Matrix3Xd(), Eigen::Matrix3Xd(), 0)) g_;
};

TYPED_TEST(LinalgHArithmetic, IntoNegligibleBlocks) {
  // Blocks that are zero, and that no criterion calls admissible, receive a sum and a product: the large ones as low-rank
  // blocks.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(900);
  const auto tree = fine_tree<S>(x);
  MatrixOptions options = h_options(1e-3), strict = options;
  strict.hierarchical.eta = 0.2;
  const HMatrix<S> A(tree, tree, Negligible<S>(x), strict), B(tree, tree, wave<S>(x, x, 1), options);
  Index largest = 0;
  for (const detail::HBlock<S>* leaf : HAccess<S>::leaves(A))
    if (leaf->zero() && !leaf->admissible) largest = std::max(largest, std::min(leaf->m, leaf->n));
  ASSERT_GT(largest, 50);
  const Matrix<S> a = entries(A), b = entries(B);
  HMatrix<S> sum = A.copy(), product = A.copy();
  add(S(1), B, sum, options);
  EXPECT_LT(distance_to(entries(sum), Matrix<S>(a + b)), 2e-3);
  EXPECT_LT(sum.compression(), 0.75);
  multiply(S(1), B, B, S(1), product, options);
  EXPECT_LT(distance_to(entries(product), Matrix<S>(a + b * b)), 5e-3);
}

TYPED_TEST(LinalgHArithmetic, GrowingBlocksOnDisk) {
  // The blocks of a coarse matrix get larger ranks: those on disk move to other places of the file.
  using S = TypeParam;
  const test::ScratchFolder folder("hgrow");
  const Eigen::Matrix3Xd x = test::sphere_points(600);
  const auto tree = fine_tree<S>(x);
  const HMatrix<S> coarse(tree, tree, wave<S>(x, x, 1), h_options(0.2)), precise(tree, tree, wave<S>(x, x, 3), h_options(1e-4));
  HMatrix<S> ram = coarse.copy(), disk = coarse.copy(test::on_disk(folder.path()));
  for (HMatrix<S>* m : {&ram, &disk}) add(S(1), precise, *m, h_options(1e-4));
  ASSERT_GT(ram.memory(), coarse.memory());
  EXPECT_EQ(ram.memory(), disk.memory());
  EXPECT_LT(distance_to(entries(disk), entries(ram)), test::eps<S>(100));
}

TYPED_TEST(LinalgHArithmetic, LargestRank) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(700);
  const auto tree = fine_tree<S>(x);
  MatrixOptions options = h_options(1e-3);
  const HMatrix<S> A(tree, tree, wave<S>(x, x, 2), options);
  options.hierarchical.max_rank = 4;
  HMatrix<S> product, sum = A.copy();
  multiply(S(1), A, A, S(0), product, options);
  add(S(1), A, sum, options);
  for (const HMatrix<S>* m : {&product, &sum}) {
    Index rank = 0;
    for (const detail::HBlock<S>* leaf : HAccess<S>::leaves(*m)) rank = std::max(rank, leaf->rank);
    EXPECT_EQ(rank, 4);
  }
}

TYPED_TEST(LinalgHArithmetic, Products) {
  // A over x, y; B over y, z; C over x, z: three trees of different depths. C is empty, or filled with other blocks.
  using S = TypeParam;
  using R = RealOf<S>;
  const Eigen::Matrix3Xd x = test::sphere_points(900), y = test::sphere_points(400, 0.3),
                         z = test::sphere_points(130, -0.4);
  const auto tx = fine_tree<S>(x), ty = fine_tree<S>(y), tz = fine_tree<S>(z);
  for (const double wanted : {1e-3, 1e-7}) {
    const double tolerance = tolerance_for<S>(wanted);
    MatrixOptions options = h_options(tolerance), strict = options;
    strict.hierarchical.eta = 0.6;
    const HMatrix<S> A(tx, ty, wave<S>(x, y, 2), options), B(ty, tz, wave<S>(y, z, 1), strict);
    const Matrix<S> a = entries(A), b = entries(B);
    HMatrix<S> D;
    const S alpha = factor<S>(1.2, -1.6);
    multiply(alpha, A, B, R(0), D, options);
    EXPECT_LT(distance_to(entries(D), Matrix<S>(alpha * a * b)), 5 * tolerance);
    HMatrix<S> E(tx, tz, wave<S>(x, z, 0), strict);
    const Matrix<S> e = entries(E);
    multiply(R(0.01), A, B, R(3), E, options);
    EXPECT_LT(distance_to(entries(E), Matrix<S>(S(R(0.01)) * a * b + S(R(3)) * e)), 5 * tolerance);
    multiply(R(1), A, B, R(0), E, options);  // beta = 0 forgets E
    EXPECT_LT(distance_to(entries(E), Matrix<S>(a * b)), 5 * tolerance);
    // The other way round, with wide blocks.
    const HMatrix<S> Bt(tz, ty, wave<S>(z, y, 1), options), At(ty, tx, wave<S>(y, x, 2), strict);
    HMatrix<S> Dt;
    multiply(alpha, Bt, At, R(0), Dt, options);
    EXPECT_LT(distance_to(entries(Dt), Matrix<S>(alpha * entries(Bt) * entries(At))), 5 * tolerance);
  }
}

TYPED_TEST(LinalgHArithmetic, LeavesOfEverySize) {
  // Leaves of 1, 10 and 200 indices: deep trees, and dense blocks larger than the low-rank ones.
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(350);
  for (const int leaf : {1, 10, 200}) {
    MatrixOptions options = h_options(1e-3);
    options.clusters.leaf_size = leaf;
    const auto tree = tree_of<S>(x, options.clusters);
    const HMatrix<S> A(tree, tree, wave<S>(x, x, 2), options);
    HMatrix<S> B;
    multiply(S(1), A, A, S(0), B, options);
    const Matrix<S> a = entries(A);
    EXPECT_LT(distance_to(entries(B), Matrix<S>(a * a)), 1e-2) << leaf;
  }
}

TYPED_TEST(LinalgHArithmetic, OutOfCoreAndThreads) {
  using S = TypeParam;
  const test::ScratchFolder folder("harithmetic");
  const Eigen::Matrix3Xd x = test::sphere_points(700);
  const auto tree = fine_tree<S>(x);
  MatrixOptions options = h_options(1e-3, 1);
  const HMatrix<S> A(tree, tree, wave<S>(x, x, 2), options);
  const auto compute = [&](const HMatrix<S>& a, const MatrixOptions& o) {
    HMatrix<S> product;
    multiply(S(1), a, a, S(0), product, o);
    add(S(-1), a, product, o);
    return product;
  };
  const Matrix<S> one = entries(compute(A, options));
  options.threads = 0;
  EXPECT_TRUE(test::same_results(one, entries(compute(A, options)), test::eps<S>(1000)));
  options.memory = test::on_disk(folder.path());
  const HMatrix<S> disk = A.copy(options.memory);
  for (const std::uint64_t budget : {std::uint64_t(0), std::uint64_t(50000)}) {  // the cache holds all, or little
    options.memory.budget = budget;
    const HMatrix<S> product = compute(disk, options);
    EXPECT_FALSE(product.in_core());
    EXPECT_EQ(folder.files(), 2);
    EXPECT_LT(distance_to(entries(product), one), test::eps<S>(1000));
  }
  options.memory.residence = Residence::in_core;
  options.memory.budget = A.memory();  // two of them do not fit
  HMatrix<S> none;
  EXPECT_THROW(multiply(S(1), A, A, S(0), none, options), std::runtime_error);
}

TYPED_TEST(LinalgHArithmetic, Errors) {
  using S = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(200), y = test::sphere_points(200, 0.1);
  const auto tx = fine_tree<S>(x), ty = fine_tree<S>(y);
  HMatrix<S> A(tx, tx, wave<S>(x, x, 0)), B(tx, ty, wave<S>(x, y, 0)), D, empty;
  EXPECT_THROW(add(S(1), A, A), std::invalid_argument);
  ClusterOptions small;
  small.leaf_size = 60;
  HMatrix<S> other(tree_of<S>(x, small), tree_of<S>(x, small), wave<S>(x, x, 0));
  EXPECT_THROW(add(S(1), A, other), std::invalid_argument);
  EXPECT_THROW(add(S(1), empty, A), std::invalid_argument);
  EXPECT_THROW(multiply(S(1), A, other, S(0), D), std::invalid_argument);
  EXPECT_THROW(multiply(S(1), A, B, S(0), A), std::invalid_argument);
  EXPECT_THROW(multiply(S(1), A, B, S(0), B), std::invalid_argument);
  EXPECT_THROW(multiply(S(1), A, A, S(0), other), std::invalid_argument);
  EXPECT_THROW(multiply(S(1), empty, A, S(0), D), std::invalid_argument);
  MatrixOptions options;
  options.hierarchical.tolerance = 2;
  EXPECT_THROW(multiply(S(1), A, A, S(0), D, options), std::invalid_argument);
  EXPECT_EQ(D.rows(), 0);
}

TYPED_TEST(LinalgHArithmetic, BlocksOfABlockMatrix) {
  using S = TypeParam;
  using R = RealOf<S>;
  const test::ScratchFolder folder("hblocks");
  const Eigen::Matrix3Xd x = test::sphere_points(400), y = test::sphere_points(150, 0.5);
  const auto tx = fine_tree<S>(x), ty = fine_tree<S>(y);
  const MatrixOptions options = h_options(1e-3);
  const auto make = [&](double k) {
    BlockMatrix<S> m({400, 150}, {400, 150});
    m.put(0, 0, HMatrix<S>(tx, tx, wave<S>(x, x, k), options));
    m.put(0, 1, HMatrix<S>(tx, ty, wave<S>(x, y, k), options));
    m.put(1, 1, DenseMatrix<S>(wave<S>(y, y, k)));
    return m;
  };
  BlockMatrix<S> A = make(1), B = make(2);
  EXPECT_EQ(A.format(0, 0), Format::hierarchical);
  EXPECT_EQ(A.hierarchical(0, 1).cols(), 150);
  EXPECT_THROW(A.hierarchical(1, 1), std::invalid_argument);
  EXPECT_THROW(A.dense(0, 0), std::invalid_argument);
  EXPECT_THROW(A.put(1, 0, HMatrix<S>(tx, tx, wave<S>(x, x, 0), options)), std::invalid_argument);
  const Matrix<S> a = entries(A), b = entries(B);
  EXPECT_LT(distance_to(Matrix<S>(a.topLeftCorner(400, 400)), test::matrix_of(wave<S>(x, x, 1))), 1e-3);
  EXPECT_EQ(a.bottomLeftCorner(150, 400).norm(), R(0));

  // Copies and files, in RAM and on disk: one scratch file per block.
  const BlockMatrix<S> disk = A.copy(test::on_disk(folder.path()));
  EXPECT_EQ(folder.files(), 3);
  EXPECT_FALSE(disk.hierarchical(0, 0).in_core());
  EXPECT_LT(distance_to(entries(disk), a), test::eps<S>(50));
  const auto file = folder.path() / "blocks.fe";
  disk.save(file);
  EXPECT_TRUE(test::same_bits(entries(BlockMatrix<S>::load(file)), a));
  {
    const BlockMatrix<S> again = BlockMatrix<S>::load(file, test::on_disk(folder.path()));
    EXPECT_FALSE(again.hierarchical(0, 1).in_core());
    EXPECT_LT(distance_to(entries(again), a), test::eps<S>(50));
  }
  MemoryOptions small;  // the blocks together, the hierarchical ones included, do not fit
  small.folder = folder.path();
  small.budget = A.hierarchical(0, 0).memory() + A.hierarchical(0, 1).memory();
  EXPECT_FALSE(BlockMatrix<S>::load(file, small).dense(1, 1).in_core());
  EXPECT_FALSE(A.copy(small).hierarchical(0, 0).in_core());

  // Sums: hierarchical with hierarchical, into a zero block, and formats or trees that do not fit.
  add(R(2), B, A, options);
  EXPECT_LT(distance_to(entries(A), Matrix<S>(a + S(R(2)) * b)), 3e-3);
  BlockMatrix<S> zero({400, 150}, {400, 150});
  add(R(-1), B, zero, options);
  EXPECT_EQ(zero.format(0, 0), Format::hierarchical);
  EXPECT_LT(distance_to(entries(zero), Matrix<S>(-b)), test::eps<S>(50));
  BlockMatrix<S> dense({400, 150}, {400, 150});
  dense.put(0, 0, DenseMatrix<S>(400, 400));
  EXPECT_THROW(add(R(1), B, dense, options), std::invalid_argument);
  BlockMatrix<S> other({400, 150}, {400, 150});
  ClusterOptions clusters;
  clusters.leaf_size = 60;
  other.put(0, 1, HMatrix<S>(tree_of<S>(x, clusters), ty, wave<S>(x, y, 0), options));
  EXPECT_THROW(add(R(1), B, other, options), std::invalid_argument);
  EXPECT_EQ(other.format(0, 0), Format::zero);  // nothing was added

  EXPECT_THROW(Decomposition<S>(std::move(B)), std::invalid_argument);
}

}  // namespace
}  // namespace fe
