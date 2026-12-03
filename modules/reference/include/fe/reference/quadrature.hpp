#pragma once
/// \file
/// Quadrature rules on the reference elements.
///
/// - Line, quadrangle, hexahedron: tensor products of 1D Gauss-Legendre or Gauss-Lobatto rules, with an order per
///   direction; tabulated up to 21 (Gauss-Legendre) or 22 (Gauss-Lobatto) points, computed above.
/// - Triangle, tetrahedron: fully symmetric rules with positive weights and interior points (Worku, Hicken and Zingg)
///   up to order 40; above, collapsed Gauss-Jacobi rules, which are not symmetric.
/// - Prism: product of the triangle rule and a Gauss-Legendre rule in z.
/// - Pyramid: collapsed rule, Gauss-Legendre in the base directions and Gauss-Jacobi in z; it is not symmetric.
///
/// The order of a rule is its degree of exactness. Rules are built once, owned by a cache and returned by reference.

#include <array>

#include "fe/reference/config.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/reference/types.hpp"

namespace fe {

/// Families of quadrature rules.
enum class QuadratureFamily : std::uint8_t {
  gauss_legendre,  ///< every shape (symmetric rules on simplices)
  gauss_lobatto    ///< point, line, quadrangle, hexahedron only (not on simplices, prisms and pyramids)
};

namespace detail {
template <class T, int Dim>
struct QuadratureFactory;
}

/// Quadrature rule: immutable, owned by a cache, never copied. The weights sum to the measure of the shape.
template <class T, int Dim>
class QuadratureRule {
 public:
  QuadratureRule(const QuadratureRule&) = delete;
  QuadratureRule& operator=(const QuadratureRule&) = delete;

  /// Shape the rule integrates over.
  Shape shape() const noexcept { return shape_; }
  QuadratureFamily family() const noexcept { return family_; }
  /// Degree of exactness, per direction: at least the requested order.
  const Orders& orders() const noexcept { return orders_; }
  /// True if the rule is invariant under the symmetries of its shape; false for the collapsed simplex rules (above
  /// order 40), for prism rules above order 40, for pyramid rules and for tensor rules with different orders per
  /// direction.
  bool symmetric() const noexcept { return symmetric_; }
  /// Number of points, = weights().size().
  int size() const noexcept { return static_cast<int>(weights_.size()); }
  /// Points, Dim x size().
  const PointMatrix<T, Dim>& points() const noexcept { return points_; }
  const Vector<T>& weights() const noexcept { return weights_; }
  /// Tensor-product rules (line, quadrangle, hexahedron): the 1D rule in direction d. Throws std::invalid_argument
  /// for the other rules.
  const QuadratureRule<T, 1>& factor(int d) const;

 private:
  QuadratureRule() = default;
  friend struct detail::QuadratureFactory<T, Dim>;

  Shape shape_ = Shape::point;
  QuadratureFamily family_ = QuadratureFamily::gauss_legendre;
  Orders orders_ = 0;
  bool symmetric_ = true;
  PointMatrix<T, Dim> points_;
  Vector<T> weights_;
  std::array<const QuadratureRule<T, 1>*, 3> factors_{};
};

/// Rule on a reference element, exact up to `orders` (one per direction on the line, the quadrangle and the
/// hexahedron). Throws std::invalid_argument if dimension(shape) != Dim, for a negative order, for different orders
/// per direction on a shape other than the line, the quadrangle and the hexahedron, or for Gauss-Lobatto on a
/// simplex, a prism or a pyramid.
template <class T, int Dim>
const QuadratureRule<T, Dim>& quadrature(Shape shape, Orders orders,
                                         QuadratureFamily family = QuadratureFamily::gauss_legendre);

/// Rule on sub-entity (entity_dim, index) of `parent`: points in the parent's coordinates, weights scaled by the
/// measure of the sub-entity, so that they sum to that measure. shape() is the shape of the sub-entity.
template <class T, int Dim>
const QuadratureRule<T, Dim>& entity_quadrature(Shape parent, int entity_dim, int index, Orders orders,
                                                QuadratureFamily family = QuadratureFamily::gauss_legendre);

}  // namespace fe

#include "fe/reference/detail/quadrature_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_QUADRATURE(T, Dim)                                                                         \
  extern template class QuadratureRule<T, Dim>;                                                            \
  extern template const QuadratureRule<T, Dim>& quadrature<T, Dim>(Shape, Orders, QuadratureFamily); \
  extern template const QuadratureRule<T, Dim>& entity_quadrature<T, Dim>(Shape, int, int, Orders, QuadratureFamily);
FE_FOR_EACH_SCALAR_AND_DIM(FE_DECLARE_QUADRATURE)
#undef FE_DECLARE_QUADRATURE
}  // namespace fe
#endif
