#pragma once
/// \file
/// Orientation of the sub-entities shared by several cells.
///
/// The orientation index of a sub-entity is computed from the global numbers of its vertices, given in the
/// sub-entity's local order (the order of ReferenceElement::entity_vertices). Orientation 0 means that the local
/// order is the one every cell sharing the sub-entity agrees on:
/// - edge: 0 if the start vertex has the smaller global number, 1 otherwise;
/// - triangle: 0 to 5, the rank (in lexicographic order) of the permutation that sorts the global numbers of the
///   local vertices, 0 if they are already sorted;
/// - quadrangle: 2r + s, where r is the local position (0 to 3) of the vertex with the smallest global number, and
///   s = 0 if, of its two neighbours, the one that follows it in local order has the smaller global number, s = 1
///   otherwise.

#include "fe/reference/reference_element.hpp"

namespace fe {

/// Number of orientations of a shape, the order of its symmetry group: 1 (point), 2 (line), 6 (triangle),
/// 8 (quadrangle), 24 (tetrahedron), 48 (hexahedron), 12 (prism) or 8 (pyramid).
constexpr int num_orientations(Shape entity) noexcept {
  switch (entity) {
    case Shape::point:
      return 1;
    case Shape::line:
      return 2;
    case Shape::triangle:
      return 6;
    case Shape::quadrangle:
    case Shape::pyramid:
      return 8;
    case Shape::prism:
      return 12;
    case Shape::tetrahedron:
      return 24;
    default:
      return 48;
  }
}

/// Orientation index of a sub-entity from the global numbers of its vertices, given in the sub-entity's local
/// order. Defined for the shapes that can be shared: point, line, triangle and quadrangle. Throws
/// std::invalid_argument for other shapes, or if two vertices have the same global number.
int orientation(Shape entity, const Index* global_vertices);

/// Affine map of the sub-entity's reference element for an orientation index. It maps the reference coordinates of
/// a point, in the cell's local vertex order, to its reference coordinates in the order every cell agrees on; it is
/// the identity for orientation 0. Throws std::invalid_argument if dimension(entity) != EDim or the index is out of
/// range.
template <class T, int EDim>
const AffineMap<T, EDim, EDim>& orientation_map(Shape entity, int orientation);

}  // namespace fe

#include "fe/reference/detail/orientation_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_ORIENTATION_MAP(T)                                                  \
  extern template const AffineMap<T, 0, 0>& orientation_map<T, 0>(Shape, int); \
  extern template const AffineMap<T, 1, 1>& orientation_map<T, 1>(Shape, int); \
  extern template const AffineMap<T, 2, 2>& orientation_map<T, 2>(Shape, int);
FE_FOR_EACH_SCALAR(FE_DECLARE_ORIENTATION_MAP)
#undef FE_DECLARE_ORIENTATION_MAP
}  // namespace fe
#endif
