#pragma once
/// \file
/// Implementation of ClusterTree.

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <istream>
#include <memory>
#include <ostream>
#include <string>

#include "fe/linalg/detail/file_format.hpp"

namespace fe {
namespace detail {

inline double diameter(const Box& box) { return (box.upper - box.lower).norm(); }

/// The distance of two boxes: 0 when they meet.
inline double distance(const Box& a, const Box& b) {
  return (a.lower - b.upper).cwiseMax(b.lower - a.upper).cwiseMax(0.0).norm();
}

/// What the H-matrices need from a tree besides its public members.
struct ClusterAccess {
  template <class Real>
  static const std::vector<Cluster>& clusters(const ClusterTree<Real>& tree) {
    return tree.clusters_;
  }
  template <class Real>
  static const IndexVector& order(const ClusterTree<Real>& tree) {
    return tree.order_;
  }
  /// The size of the largest leaf.
  template <class Real>
  static Index largest_leaf(const ClusterTree<Real>& tree) {
    Index size = 0;
    for (const Cluster& c : tree.clusters_)
      if (c.leaf()) size = std::max(size, c.size);
    return size;
  }
  /// True for the same object, or a tree with the same indices in the same clusters.
  template <class Real>
  static bool same(const ClusterTree<Real>& a, const ClusterTree<Real>& b) {
    if (&a == &b) return true;
    return a.clusters_.size() == b.clusters_.size() && a.order_.size() == b.order_.size() && a.order_ == b.order_ &&
           std::equal(a.clusters_.begin(), a.clusters_.end(), b.clusters_.begin(),
                      [](const Cluster& x, const Cluster& y) { return x.size == y.size && x.sons == y.sons; });
  }

  template <class Real>
  static void save(const ClusterTree<Real>& tree, std::ostream& out) {
    const std::int64_t d = tree.clusters_.empty() ? 0 : tree.clusters_[0].box.lower.size();
    for (const std::int64_t value : {d, std::int64_t(tree.size()), std::int64_t(tree.clusters_.size())})
      write_integer(out, value);
    write_raw(out, tree.order_.data(), static_cast<std::uint64_t>(tree.size()) * sizeof(Index));
    for (const Cluster& c : tree.clusters_) {
      for (const std::int64_t value :
           {std::int64_t(c.first), std::int64_t(c.size), std::int64_t(c.sons[0]), std::int64_t(c.sons[1])})
        write_integer(out, value);
      write_raw(out, c.box.lower.data(), static_cast<std::uint64_t>(d) * sizeof(double));
      write_raw(out, c.box.upper.data(), static_cast<std::uint64_t>(d) * sizeof(double));
    }
  }
  /// Reads a tree of `size` indices; returns null for a damaged one.
  template <class Real>
  static std::shared_ptr<const ClusterTree<Real>> load(std::istream& in, Index size) {
    const std::int64_t d = read_integer(in), n = read_integer(in), count = read_integer(in);
    if (d < 0 || n != size || count < 0 || count > 2 * n + 1 || d > 1000) return nullptr;
    std::shared_ptr<ClusterTree<Real>> tree(new ClusterTree<Real>());
    tree->order_.resize(n);
    read_raw(in, tree->order_.data(), static_cast<std::uint64_t>(n) * sizeof(Index));
    std::vector<char> seen(static_cast<std::size_t>(n), 0);
    for (const Index i : tree->order_) {
      if (i < 0 || i >= n || seen[static_cast<std::size_t>(i)]) return nullptr;
      seen[static_cast<std::size_t>(i)] = 1;
    }
    tree->clusters_.resize(static_cast<std::size_t>(count));
    std::vector<int> level(static_cast<std::size_t>(count), 1);
    for (std::int64_t k = 0; k < count; ++k) {
      Cluster& c = tree->clusters_[static_cast<std::size_t>(k)];
      c.first = read_integer(in);
      c.size = read_integer(in);
      for (int& son : c.sons) {
        const std::int64_t value = read_integer(in);
        if (value >= count || (value >= 0 && value <= k)) return nullptr;
        son = static_cast<int>(value);
        if (son >= 0) level[static_cast<std::size_t>(son)] = level[static_cast<std::size_t>(k)] + 1;
      }
      if (c.first < 0 || c.size < 0 || c.first + c.size > n || (c.sons[0] < 0) != (c.sons[1] < 0)) return nullptr;
      c.box.lower.resize(d), c.box.upper.resize(d);
      read_raw(in, c.box.lower.data(), static_cast<std::uint64_t>(d) * sizeof(double));
      read_raw(in, c.box.upper.data(), static_cast<std::uint64_t>(d) * sizeof(double));
      tree->depth_ = std::max(tree->depth_, level[static_cast<std::size_t>(k)]);
    }
    return tree;
  }
};

/// Splits the indices of a cluster as the options say: the size of the first son.
inline Index split_cluster(const Matrix<double>& points, Eigen::Ref<IndexVector> indices, Splitting splitting) {
  const Index n = indices.size();
  Eigen::VectorXd key(points.cols());  // the side of a point: below or above 0
  if (splitting == Splitting::box) {
    Eigen::VectorXd low = points.col(indices[0]), high = low;
    for (const Index i : indices) low = low.cwiseMin(points.col(i)), high = high.cwiseMax(points.col(i));
    Index axis = 0;
    (high - low).maxCoeff(&axis);
    const double middle = low(axis) + (high(axis) - low(axis)) / 2;
    for (const Index i : indices) key(i) = points(axis, i) - middle;
  } else {
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(points.rows());
    for (const Index i : indices) mean += points.col(i) / double(n);
    Matrix<double> covariance = Matrix<double>::Zero(points.rows(), points.rows());
    for (const Index i : indices) covariance += (points.col(i) - mean) * (points.col(i) - mean).transpose() / double(n);
    const Eigen::SelfAdjointEigenSolver<Matrix<double>> axes(covariance);
    const Eigen::VectorXd axis = axes.eigenvectors().col(points.rows() - 1);
    for (const Index i : indices) key(i) = axis.dot(points.col(i) - mean);
  }
  if (splitting == Splitting::median) {
    std::stable_sort(indices.begin(), indices.end(), [&](Index a, Index b) { return key(a) < key(b); });
    return n / 2;
  }
  const auto second = std::stable_partition(indices.begin(), indices.end(), [&](Index i) { return key(i) <= 0; });
  const Index first = second - indices.begin();
  return first == 0 || first == n ? n / 2 : first;
}

}  // namespace detail

template <class Real>
ClusterTree<Real>::ClusterTree(Eigen::Ref<const Matrix<Real>> points, const ClusterOptions& options) {
  build(points, Vector<Real>::Zero(points.cols()), options);
}

template <class Real>
ClusterTree<Real>::ClusterTree(Eigen::Ref<const Matrix<Real>> points, Eigen::Ref<const Vector<Real>> radii,
                               const ClusterOptions& options) {
  build(points, radii, options);
}

template <class Real>
void ClusterTree<Real>::build(const Eigen::Ref<const Matrix<Real>>& points, const Vector<Real>& radii,
                              const ClusterOptions& options) {
  const std::string where = "ClusterTree";
  const Index n = points.cols();
  if (options.leaf_size < 1)
    detail::invalid_argument(where + ": ClusterOptions::leaf_size must be positive, not " +
                             std::to_string(options.leaf_size));
  if (radii.size() != n)
    detail::invalid_argument(where + ": " + std::to_string(radii.size()) + " radii for " + std::to_string(n) +
                             " points");
  if (n > 0 && points.rows() < 1) detail::invalid_argument(where + ": the points have no coordinate");
  if (!points.allFinite() || !radii.allFinite() || (n > 0 && radii.minCoeff() < Real(0)))
    detail::invalid_argument(where + ": a point or a radius is not finite, or a radius is negative");
  order_ = IndexVector::LinSpaced(n, 0, n - 1);
  if (n == 0) return;
  const Matrix<double> x = points.template cast<double>();
  const Eigen::VectorXd r = radii.template cast<double>();

  // Every cluster before its sons, in depth.
  struct Item {
    Index first, size;
    int father, son, level;
  };
  std::vector<Item> todo{{0, n, -1, 0, 1}};
  while (!todo.empty()) {
    const Item item = todo.back();
    todo.pop_back();
    const int index = static_cast<int>(clusters_.size());
    if (item.father >= 0)
      clusters_[static_cast<std::size_t>(item.father)].sons[static_cast<std::size_t>(item.son)] = index;
    depth_ = std::max(depth_, item.level);
    detail::Cluster cluster;
    cluster.first = item.first;
    cluster.size = item.size;
    Eigen::Ref<IndexVector> indices = order_.segment(item.first, item.size);
    cluster.box.lower = cluster.box.upper = x.col(indices[0]);
    for (const Index i : indices) {
      cluster.box.lower = cluster.box.lower.cwiseMin((x.col(i).array() - r(i)).matrix());
      cluster.box.upper = cluster.box.upper.cwiseMax((x.col(i).array() + r(i)).matrix());
    }
    clusters_.push_back(std::move(cluster));
    if (item.size <= options.leaf_size) continue;
    Index first = 0;
    if (options.split) {
      IndexVector before = indices;
      first = options.split(indices);
      IndexVector after = indices;
      std::sort(before.begin(), before.end());
      std::sort(after.begin(), after.end());
      if (first < 0 || first >= item.size || before != after)
        detail::invalid_argument(where + ": the rule of the user returned a first son of " + std::to_string(first) +
                                 " indices out of " + std::to_string(item.size) + ", or changed the indices");
      if (first == 0) continue;
    } else {
      first = detail::split_cluster(x, indices, options.splitting);
    }
    todo.push_back({item.first + first, item.size - first, index, 1, item.level + 1});
    todo.push_back({item.first, first, index, 0, item.level + 1});
  }
}

}  // namespace fe
