// Tests of the cluster trees: every index once, sons that share the indices of their father, boxes that contain the
// supports, every rule of splitting, equal points, rules of the user, and the errors. Then the tasks that start others.

#include <atomic>
#include <numeric>
#include <set>

#include "fe/linalg/detail/tasks.hpp"
#include "h_test_helpers.hpp"

namespace fe {
namespace {

using detail::Cluster;
using detail::ClusterAccess;

/// Checks what every tree guarantees.
template <class Real>
void check_tree(const ClusterTree<Real>& tree, const Eigen::MatrixXd& x, const Eigen::VectorXd& radii, int leaf_size) {
  const std::vector<Cluster>& clusters = ClusterAccess::clusters(tree);
  const IndexVector& order = ClusterAccess::order(tree);
  ASSERT_EQ(tree.size(), x.cols());
  EXPECT_EQ(std::set<Index>(order.begin(), order.end()).size(), static_cast<std::size_t>(x.cols()));
  EXPECT_EQ(clusters[0].first, 0);
  EXPECT_EQ(clusters[0].size, x.cols());
  std::vector<int> level(clusters.size(), 1);
  int depth = 0;
  for (std::size_t k = 0; k < clusters.size(); ++k) {
    const Cluster& c = clusters[k];
    depth = std::max(depth, level[k]);
    for (Index p = c.first; p < c.first + c.size; ++p)
      for (Index a = 0; a < x.rows(); ++a) {
        EXPECT_LE(c.box.lower(a), x(a, order[p]) - radii(order[p]) + 1e-6);
        EXPECT_GE(c.box.upper(a), x(a, order[p]) + radii(order[p]) - 1e-6);
      }
    if (c.leaf()) {
      EXPECT_LE(c.size, leaf_size);
      continue;
    }
    const Cluster& a = clusters[static_cast<std::size_t>(c.sons[0])];
    const Cluster& b = clusters[static_cast<std::size_t>(c.sons[1])];
    EXPECT_GT(c.size, leaf_size);
    EXPECT_GT(a.size, 0);
    EXPECT_GT(b.size, 0);
    EXPECT_EQ(a.first, c.first);
    EXPECT_EQ(b.first, c.first + a.size);
    EXPECT_EQ(a.size + b.size, c.size);
    for (const int son : c.sons) level[static_cast<std::size_t>(son)] = level[k] + 1;
  }
  EXPECT_EQ(tree.depth(), depth);
}

template <class T>
class LinalgClusterTree : public ::testing::Test {};
using Reals = ::testing::Types<float, double>;
TYPED_TEST_SUITE(LinalgClusterTree, Reals);

TYPED_TEST(LinalgClusterTree, EverySplitting) {
  using T = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(700);
  const Eigen::VectorXd radii = Eigen::VectorXd::LinSpaced(700, 0, 0.1), none = Eigen::VectorXd::Zero(700);
  for (const Splitting splitting : {Splitting::box, Splitting::principal, Splitting::median})
    for (const int leaf_size : {1, 20, 700}) {
      ClusterOptions options;
      options.splitting = splitting;
      options.leaf_size = leaf_size;
      check_tree(ClusterTree<T>(x.cast<T>(), options), x, none, leaf_size);
      check_tree(ClusterTree<T>(x.cast<T>(), radii.cast<T>(), options), x, radii, leaf_size);
    }
  ClusterOptions median;
  median.splitting = Splitting::median;
  median.leaf_size = 44;  // 700 = 16 x 43.75: five levels of halves
  EXPECT_EQ(ClusterTree<T>(x.cast<T>(), median).depth(), 5);
  // In the plane and on a line.
  check_tree(ClusterTree<T>(x.topRows(2).cast<T>()), x.topRows(2), none, 64);
  check_tree(ClusterTree<T>(x.topRows(1).cast<T>()), x.topRows(1), none, 64);
}

TYPED_TEST(LinalgClusterTree, PrincipalAxis) {
  // A thin cloud along a diagonal: the two halves of the first split are on both sides of its middle.
  using T = TypeParam;
  const Index n = 200;
  Matrix<T> x(2, n);
  for (Index i = 0; i < n; ++i) x.col(i) << T(i % 2 ? i : -i) / T(n), T(i % 2 ? i : -i) / T(n) + T(0.01) * T(i % 3);
  ClusterOptions options;
  options.leaf_size = 120;
  for (const Splitting splitting : {Splitting::principal, Splitting::median}) {
    options.splitting = splitting;
    const ClusterTree<T> tree(x, options);
    const Cluster& first = ClusterAccess::clusters(tree)[1];
    const IndexVector& order = ClusterAccess::order(tree);
    EXPECT_EQ(first.size, 100);
    const bool odd = order[0] % 2 == 1;
    for (Index p = 1; p < first.size; ++p) EXPECT_TRUE((order[p] % 2 == 1) == odd || order[p] < 3) << order[p];
  }
}

TYPED_TEST(LinalgClusterTree, EqualPoints) {
  // Three functions at each node, and 100 of them at one place: the clusters are split by number then.
  using T = TypeParam;
  Eigen::MatrixXd x = Eigen::MatrixXd::Ones(3, 400);
  for (Index i = 0; i < 300; ++i) x.col(i) << double((i / 3) % 10), double((i / 3) / 10), 0;
  for (const Splitting splitting : {Splitting::box, Splitting::principal, Splitting::median}) {
    ClusterOptions options;
    options.splitting = splitting;
    options.leaf_size = 8;
    check_tree(ClusterTree<T>(x.cast<T>(), options), x, Eigen::VectorXd::Zero(400), 8);
  }
}

TYPED_TEST(LinalgClusterTree, RuleOfTheUser) {
  using T = TypeParam;
  const Eigen::Matrix3Xd x = test::sphere_points(300);
  ClusterOptions options;
  options.leaf_size = 10;
  // Even numbers first, then nothing more: two leaves larger than leaf_size.
  options.split = [](Eigen::Ref<IndexVector> indices) -> Index {
    if (indices.size() < 300) return 0;
    const auto second = std::stable_partition(indices.begin(), indices.end(), [](Index i) { return i % 2 == 0; });
    return second - indices.begin();
  };
  const ClusterTree<T> tree(x.cast<T>(), options);
  EXPECT_EQ(tree.depth(), 2);
  for (Index p = 0; p < 300; ++p) EXPECT_EQ(ClusterAccess::order(tree)[p] % 2 == 0, p < 150);
  options.split = [](Eigen::Ref<IndexVector> indices) { return indices.size(); };
  EXPECT_THROW(ClusterTree<T>(x.cast<T>(), options), std::invalid_argument);
  options.split = [](Eigen::Ref<IndexVector>) { return Index(-1); };
  EXPECT_THROW(ClusterTree<T>(x.cast<T>(), options), std::invalid_argument);
  options.split = [](Eigen::Ref<IndexVector> indices) {
    indices[0] = indices[1];
    return indices.size() / 2;
  };
  EXPECT_THROW(ClusterTree<T>(x.cast<T>(), options), std::invalid_argument);
}

TYPED_TEST(LinalgClusterTree, SameAndErrors) {
  using T = TypeParam;
  const Matrix<T> x = test::sphere_points(300).cast<T>();
  const ClusterTree<T> a(x), b(x);
  ClusterOptions options;
  options.leaf_size = 30;
  EXPECT_TRUE(ClusterAccess::same(a, b));
  EXPECT_FALSE(ClusterAccess::same(a, ClusterTree<T>(x, options)));
  EXPECT_FALSE(ClusterAccess::same(a, ClusterTree<T>(Matrix<T>(x.rowwise().reverse()))));
  // The same order and the same number of clusters, split at another place.
  const auto cut_at = [&](Index first) {
    ClusterOptions cut;
    cut.split = [first](Eigen::Ref<IndexVector> indices) { return indices.size() == 300 ? first : Index(0); };
    return ClusterTree<T>(x, cut);
  };
  EXPECT_TRUE(ClusterAccess::same(cut_at(100), cut_at(100)));
  EXPECT_FALSE(ClusterAccess::same(cut_at(100), cut_at(200)));
  const ClusterTree<T> empty(Matrix<T>(3, 0));
  EXPECT_EQ(empty.size(), 0);
  EXPECT_EQ(empty.depth(), 0);
  EXPECT_EQ(ClusterTree<T>(Matrix<T>(x.leftCols(1))).depth(), 1);

  options.leaf_size = 0;
  EXPECT_THROW(ClusterTree<T>(x, options), std::invalid_argument);
  EXPECT_THROW(ClusterTree<T>(x, Vector<T>(Vector<T>::Zero(299))), std::invalid_argument);
  EXPECT_THROW(ClusterTree<T>(x, Vector<T>(Vector<T>::Constant(300, T(-1)))), std::invalid_argument);
  EXPECT_THROW(ClusterTree<T>(Matrix<T>(0, 3)), std::invalid_argument);
  Matrix<T> bad = x;
  bad(1, 7) = std::numeric_limits<T>::quiet_NaN();
  EXPECT_THROW(ClusterTree<T>{bad}, std::invalid_argument);
}

// --- tasks ---

TEST(LinalgTasks, EveryTaskOnce) {
  for (const int threads : {1, 4, 0}) {
    detail::TaskQueue queue;
    std::atomic<int> leaves{0};
    std::function<void(int)> split = [&](int depth) {
      if (depth == 0)
        ++leaves;
      else
        for (int k = 0; k < 4; ++k) queue.spawn([&split, depth] { split(depth - 1); });
    };
    queue.spawn([&] { split(5); });
    queue.run(detail::worker_count(threads, "test"));
    EXPECT_EQ(leaves, 1024);
  }
  detail::TaskQueue none;
  none.run(3);
}

TEST(LinalgTasks, Exceptions) {
  for (const int threads : {1, 4}) {
    detail::TaskQueue queue;
    std::atomic<int> done{0};
    for (int k = 0; k < 100; ++k)
      queue.spawn([&, k] {
        if (k == 50) throw std::runtime_error("task 50");
        ++done;
      });
    EXPECT_THROW(queue.run(threads), std::runtime_error);
    EXPECT_LT(done, 100);
  }
}

}  // namespace
}  // namespace fe
