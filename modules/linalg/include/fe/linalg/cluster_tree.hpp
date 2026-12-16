#pragma once
/// \file
/// Cluster trees: the rows, or the columns, of an H-matrix grouped by position in space.

#include <Eigen/Core>

#include <array>
#include <vector>

#include "fe/linalg/generator.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

namespace detail {

/// A cluster: the indices at the positions first, ..., first + size - 1 of the order of its tree.
struct Cluster {
  Index first = 0, size = 0;
  std::array<int, 2> sons = {-1, -1};
  Box box;  ///< contains the supports of the indices
  bool leaf() const noexcept { return sons[0] < 0; }
};

struct ClusterAccess;

}  // namespace detail

/// A binary tree of clusters of indices (rows or columns). Index i has a point and a radius, the half-size of its
/// support, so that the box of a cluster contains the supports of its indices. Clusters are split as `options` says,
/// and when that leaves a son empty (equal points), in two halves. Immutable, move-only, shared by the matrices that
/// use it through a shared pointer.
template <class Real>
class ClusterTree {
 public:
  /// points: d x n, one column per index, d = 1, 2 or 3 (or more); the supports are reduced to points. Throws
  /// std::invalid_argument for points that are not finite, a leaf size below 1, and a rule of the user that loses an
  /// index or returns a wrong size.
  explicit ClusterTree(Eigen::Ref<const Matrix<Real>> points, const ClusterOptions& options = {});
  /// The same with the radii of the supports, n values that are not negative.
  ClusterTree(Eigen::Ref<const Matrix<Real>> points, Eigen::Ref<const Vector<Real>> radii,
              const ClusterOptions& options = {});

  ClusterTree(ClusterTree&&) noexcept = default;
  ClusterTree& operator=(ClusterTree&&) noexcept = default;
  ClusterTree(const ClusterTree&) = delete;
  ClusterTree& operator=(const ClusterTree&) = delete;
  ~ClusterTree() = default;

  /// The number of indices.
  Index size() const noexcept { return order_.size(); }
  /// The number of levels: 1 for a single cluster.
  int depth() const noexcept { return depth_; }

 private:
  friend struct detail::ClusterAccess;
  ClusterTree() = default;
  void build(const Eigen::Ref<const Matrix<Real>>& points, const Vector<Real>& radii, const ClusterOptions& options);

  IndexVector order_;                      ///< the index at each position
  std::vector<detail::Cluster> clusters_;  ///< the root first, every cluster before its sons
  int depth_ = 0;
};

}  // namespace fe

#include "fe/linalg/detail/cluster_tree_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_CLUSTER_TREE(T) extern template class ClusterTree<T>;
FE_FOR_EACH_SCALAR(FE_DECLARE_CLUSTER_TREE)
#undef FE_DECLARE_CLUSTER_TREE
}  // namespace fe
#endif
