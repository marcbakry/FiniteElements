#pragma once
/// \file
/// The cells of an interface close to a point, without looking at all of them: a binary tree of the balls of the cells.

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#include "fe/bem/detail/cell_geometry.hpp"

namespace fe::detail {

/// A cell, and the distance from a point to its ball: negative inside it.
template <class T>
struct CellDistance {
  Index cell;
  T distance;
};

template <class T, int SpaceDim>
class CellTree {
  using Point = Eigen::Matrix<T, SpaceDim, 1>;

 public:
  CellTree() = default;
  /// Keeps the balls.
  explicit CellTree(CellBalls<T, SpaceDim> balls) : balls_(std::move(balls)) {
    order_.resize(static_cast<std::size_t>(balls_.radius.size()));
    std::iota(order_.begin(), order_.end(), Index(0));
    if (!order_.empty()) split(0, order_.size());
  }
  const CellBalls<T, SpaceDim>& balls() const noexcept { return balls_; }
  T distance(Index cell, const Point& x) const { return (balls_.centre.col(cell) - x).norm() - balls_.radius(cell); }

  /// The cells whose ball is closer to x than `reach` times their diameter, in increasing order.
  std::vector<CellDistance<T>> within(const Point& x, T reach) const {
    std::vector<CellDistance<T>> found;
    if (!nodes_.empty()) visit(0, x, reach, found);
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.cell < b.cell; });
    return found;
  }

 private:
  /// The cells order_[first], ..., order_[last - 1]: a ball that contains their balls, and their largest diameter. The
  /// first child is the next node.
  struct Node {
    std::size_t first, last, second_child = 0;
    Point centre;
    T radius = 0, diameter = 0;
  };
  static constexpr std::size_t leaf = 8;

  std::size_t split(std::size_t first, std::size_t last) {
    Node node{first, last, 0, Point::Zero(), 0, 0};
    Point low = balls_.centre.col(order_[first]), high = low;
    for (std::size_t k = first; k < last; ++k) {
      low = low.cwiseMin(balls_.centre.col(order_[k]));
      high = high.cwiseMax(balls_.centre.col(order_[k]));
    }
    node.centre = (low + high) / 2;
    for (std::size_t k = first; k < last; ++k) {
      node.radius =
          std::max(node.radius, (balls_.centre.col(order_[k]) - node.centre).norm() + balls_.radius(order_[k]));
      node.diameter = std::max(node.diameter, balls_.diameter(order_[k]));
    }
    const std::size_t index = nodes_.size();
    nodes_.push_back(node);
    if (last - first <= leaf) return index;
    Index axis = 0;
    (high - low).maxCoeff(&axis);
    const std::size_t middle = (first + last) / 2;
    const auto at = [this](std::size_t k) { return order_.begin() + static_cast<std::ptrdiff_t>(k); };
    std::nth_element(at(first), at(middle), at(last), [&](Index a, Index b) {
      return balls_.centre(axis, a) < balls_.centre(axis, b) ||
             (balls_.centre(axis, a) == balls_.centre(axis, b) && a < b);
    });
    split(first, middle);
    const std::size_t second = split(middle, last);
    nodes_[index].second_child = second;
    return index;
  }

  void visit(std::size_t index, const Point& x, T reach, std::vector<CellDistance<T>>& found) const {
    const Node& node = nodes_[index];
    if ((node.centre - x).norm() - node.radius >= reach * node.diameter) return;
    if (node.second_child != 0) {
      visit(index + 1, x, reach, found);
      visit(node.second_child, x, reach, found);
      return;
    }
    for (std::size_t k = node.first; k < node.last; ++k) {
      const T d = distance(order_[k], x);
      if (d < reach * balls_.diameter(order_[k])) found.push_back({order_[k], d});
    }
  }

  CellBalls<T, SpaceDim> balls_;
  std::vector<Index> order_;
  std::vector<Node> nodes_;
};

}  // namespace fe::detail
