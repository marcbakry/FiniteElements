#pragma once
/// \file
/// Common types: indices, points, matrices and polynomial orders.

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <initializer_list>

#include "fe/reference/config.hpp"

namespace fe {

/// Global numbers of vertices and degrees of freedom.
using Index = std::int64_t;

/// Points, one column per point: Dim x n.
template <class T, int Dim>
using PointMatrix = Eigen::Matrix<T, Dim, Eigen::Dynamic>;

/// Read-only view on points (a PointMatrix, an Eigen::Map, a block of columns, ...).
template <class T, int Dim>
using PointsIn = Eigen::Ref<const PointMatrix<T, Dim>>;

/// Dense matrix.
template <class T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

/// Dense column vector.
template <class T>
using Vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;

/// Writable view on storage allocated by the caller (a Matrix, a block of columns, an Eigen::Map, ...).
template <class T>
using MatrixOut = Eigen::Ref<Matrix<T>>;

/// Read-only list of local indices. It points into data kept alive by the library.
class Indices {
 public:
  constexpr Indices() noexcept = default;
  /// View on `size` integers starting at `data`.
  constexpr Indices(const int* data, int size) noexcept : data_(data), size_(size) {}
  constexpr const int* begin() const noexcept { return data_; }
  constexpr const int* end() const noexcept { return data_ + size_; }
  constexpr int size() const noexcept { return size_; }
  /// Index i (unchecked).
  constexpr int operator[](int i) const noexcept { return data_[i]; }

 private:
  const int* data_ = nullptr;
  int size_ = 0;
};

/// Polynomial orders, one per direction.
class Orders {
 public:
  /// Same order in every direction (implicit on purpose).
  Orders(int order) noexcept : values_{order, order, order}, size_(1) {}
  /// One order per direction (quadrangle and hexahedron). Throws std::invalid_argument unless 1 to 3 orders are
  /// given.
  Orders(std::initializer_list<int> per_direction);

  /// Order in a direction. An order given once applies to every direction.
  int operator[](int direction) const noexcept {
    FE_ASSERT(direction >= 0 && direction < 3 && (size_ == 1 || direction < size_));
    return size_ == 1 ? values_[0] : values_[direction];
  }
  /// Number of orders given: 1 when the same order applies to every direction.
  int size() const noexcept { return size_; }
  /// True if every direction has the same order.
  bool isotropic() const noexcept {
    for (int d = 1; d < size_; ++d)
      if (values_[d] != values_[0]) return false;
    return true;
  }

  /// Same orders, given in the same way.
  friend bool operator==(const Orders& a, const Orders& b) noexcept {
    if (a.size_ != b.size_) return false;
    for (int d = 0; d < a.size_; ++d)
      if (a.values_[d] != b.values_[d]) return false;
    return true;
  }
  friend bool operator!=(const Orders& a, const Orders& b) noexcept { return !(a == b); }

 private:
  std::array<int, 3> values_;
  int size_;
};

inline Orders::Orders(std::initializer_list<int> per_direction)
    : values_{0, 0, 0}, size_(static_cast<int>(per_direction.size())) {
  if (size_ < 1 || size_ > 3) detail::invalid_argument("Orders: give 1 to 3 orders, one per direction");
  int d = 0;
  for (int value : per_direction) values_[d++] = value;
}

}  // namespace fe
