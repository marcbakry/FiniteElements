#pragma once
/// \file
/// Internal: bases of the elements of a space tabulated at the points of quadrature rules, shared by every CellValues of
/// the space.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>

#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"
#include "fe/reference/quadrature.hpp"

namespace fe::detail {

/// What is tabulated for an element of module 1.
enum class BasisQuantity : std::uint8_t {
  value,       ///< values: size x (value_size n)
  derivative,  ///< scalar families: gradients, size x (Dim n); H(div): divergences, size x n; H(curl): curls, size x n
               ///< (Dim = 2) or size x (3 n) (Dim = 3)
  hessian      ///< scalar families: Hessians, size x (Dim^2 n)
};
constexpr int num_basis_quantities = 3;

/// Columns per point of a quantity.
template <int Dim>
constexpr int basis_width(Family family, BasisQuantity quantity) noexcept {
  switch (quantity) {
    case BasisQuantity::value:
      return is_scalar(family) ? 1 : Dim;
    case BasisQuantity::derivative:
      return is_scalar(family) ? Dim : (is_hdiv(family) || Dim == 2 ? 1 : 3);
    default:
      return Dim * Dim;
  }
}

/// Evaluates a quantity of an element (an element of a space, or the geometric element of a kind of cells) at
/// reference points: out is size x (basis_width n). The element must have been built as the class of its family.
template <class T, int Dim>
void evaluate_basis(const FiniteElement<T, Dim>& element, BasisQuantity quantity, PointsIn<T, Dim> xi, MatrixOut<T> out) {
  const Family family = element.family();
  if (is_scalar(family)) {
    const auto& scalar = static_cast<const ScalarElement<T, Dim>&>(element);
    if (quantity == BasisQuantity::value)
      scalar.bf(xi, out);
    else if (quantity == BasisQuantity::derivative)
      scalar.grad_bf(xi, out);
    else
      scalar.hessian_bf(xi, out);
  } else if constexpr (Dim == 2 || Dim == 3) {
    FE_ASSERT(quantity != BasisQuantity::hessian);
    if (is_hdiv(family)) {
      const auto& hdiv = static_cast<const HdivElement<T, Dim>&>(element);
      if (quantity == BasisQuantity::value)
        hdiv.bf(xi, out);
      else
        hdiv.div_bf(xi, out);
    } else {
      const auto& hcurl = static_cast<const HcurlElement<T, Dim>&>(element);
      if (quantity == BasisQuantity::value)
        hcurl.bf(xi, out);
      else
        hcurl.curl_bf(xi, out);
    }
  }
}

/// Tables of elements at the points of quadrature rules, computed on first use and kept: rules on the shape of the
/// element, rules on one of its facets seen in one orientation, and points that a caller names by an id. A rule of module 0 never changes and lives until
/// the end of the program, and an element lives as long as its space (or its mesh), so their addresses identify them.
/// Thread-safe; the tables never move.
template <class T, int Dim>
class BasisTables {
 public:
  /// Quantity of `element` at the points of `rule`: size x (basis_width rule.size()).
  const Matrix<T>& get(const FiniteElement<T, Dim>& element, BasisQuantity quantity,
                       const QuadratureRule<T, Dim>& rule) const {
    return find(Key{&element, &rule, -1, 0, quantity}, element, rule.points());
  }
  /// Quantity of `element` at the points of `rule` placed on facet `facet` of its shape, the facet seen in orientation
  /// `orientation`; xi holds these points in the coordinates of the element (used only to compute the table).
  const Matrix<T>& get(const FiniteElement<T, Dim>& element, BasisQuantity quantity,
                       const QuadratureRule<T, Dim - 1>& rule, int facet, int orientation, PointsIn<T, Dim> xi) const {
    return find(Key{&element, &rule, facet, orientation, quantity}, element, xi);
  }
  /// Quantity of `element` at reference points that the caller names by `id` (CellValues::reinit with
  /// detail::KeptPoints); xi holds these points (used only to compute the table).
  const Matrix<T>& get(const FiniteElement<T, Dim>& element, BasisQuantity quantity, std::uint64_t id,
                       PointsIn<T, Dim> xi) const {
    return find(Key{&element, nullptr, -1, 0, quantity, id}, element, xi);
  }

 private:
  struct Key {
    const void* element;
    const void* rule;
    int facet;  ///< -1 for a rule on the shape of the element
    int orientation;
    BasisQuantity quantity;
    std::uint64_t id = 0;  ///< the id of kept points, with no rule; 0 otherwise
    friend bool operator==(const Key& a, const Key& b) noexcept {
      return a.element == b.element && a.rule == b.rule && a.facet == b.facet && a.orientation == b.orientation &&
             a.quantity == b.quantity && a.id == b.id;
    }
  };
  struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
      std::size_t h = std::hash<const void*>()(key.element) * 0x9e3779b97f4a7c15ULL;
      h = (h ^ std::hash<const void*>()(key.rule)) * 0x9e3779b97f4a7c15ULL;
      h = (h ^ std::hash<std::uint64_t>()(key.id)) * 0x9e3779b97f4a7c15ULL;
      return h ^ static_cast<std::size_t>(((key.facet + 1) * 64 + key.orientation) * num_basis_quantities +
                                          static_cast<int>(key.quantity));
    }
  };

  const Matrix<T>& find(const Key& key, const FiniteElement<T, Dim>& element, PointsIn<T, Dim> xi) const {
    {
      std::shared_lock<std::shared_mutex> lock(mutex_);
      const auto found = tables_.find(key);
      if (found != tables_.end()) return *found->second;
    }
    auto table = std::make_unique<Matrix<T>>(element.size(), basis_width<Dim>(element.family(), key.quantity) * xi.cols());
    evaluate_basis<T, Dim>(element, key.quantity, xi, *table);
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return *tables_.emplace(key, std::move(table)).first->second;  // keeps the first one if another thread was faster
  }

  mutable std::shared_mutex mutex_;
  mutable std::unordered_map<Key, std::unique_ptr<const Matrix<T>>, KeyHash> tables_;
};

}  // namespace fe::detail
