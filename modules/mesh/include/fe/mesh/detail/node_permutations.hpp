#pragma once
/// \file
/// Internal: permutations of the nodes of an element under the symmetries of its reference element.

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "fe/elements/scalar_element.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe::detail {

/// Nodes of an element moved by an affine map of its reference element onto itself (a symmetry): new node k is the
/// old node at map(point k), permutation[k]. Throws std::logic_error if the points of the element are not symmetric.
template <class T, int D>
std::vector<int> map_permutation(const ScalarElement<T, D>& element, const AffineMap<T, D, D>& map) {
  std::vector<int> permutation(static_cast<std::size_t>(element.size()), 0);
  if constexpr (D > 0) {
    const PointMatrix<T, D>& points = element.dof_points();
    std::vector<char> taken(permutation.size(), 0);
    for (Eigen::Index k = 0; k < points.cols(); ++k) {
      const Eigen::Matrix<T, D, 1> target = map.origin + map.jacobian * points.col(k);
      Eigen::Index nearest = 0;
      (points.colwise() - target).colwise().squaredNorm().minCoeff(&nearest);
      if (taken[static_cast<std::size_t>(nearest)])
        throw std::logic_error("fe internal error: the points of the element are not symmetric");
      taken[static_cast<std::size_t>(nearest)] = 1;
      permutation[static_cast<std::size_t>(k)] = static_cast<int>(nearest);
    }
  } else {
    (void)map;
  }
  return permutation;
}

/// Inverse of an affine map of a reference element onto itself.
template <class T, int D>
AffineMap<T, D, D> inverse(const AffineMap<T, D, D>& map) {
  AffineMap<T, D, D> out;
  if constexpr (D > 0) {
    out.jacobian = map.jacobian.inverse();
    out.origin = -(out.jacobian * map.origin);
  }
  return out;
}

/// Nodes of an element reversed by a reflection of its reference element that keeps vertex 0 where it can: simplices
/// swap vertices 1 and 2, lines, quadrangles and hexahedra map x to 1 - x, prisms and pyramids swap x and y. The permutation of
/// Mesh::reverse_orientation. A point has no orientation (identity).
template <class T, int D>
std::vector<int> reflection_permutation(const ScalarElement<T, D>& element) {
  if constexpr (D == 0) {
    return std::vector<int>(static_cast<std::size_t>(element.size()), 0);
  } else {
    std::vector<int> image;
    switch (element.shape()) {
      case Shape::line:
        image = {1, 0};
        break;
      case Shape::triangle:
        image = {0, 2, 1};
        break;
      case Shape::quadrangle:
        image = {1, 0, 3, 2};
        break;
      case Shape::tetrahedron:
        image = {0, 2, 1, 3};
        break;
      case Shape::prism:
        image = {0, 2, 1, 3, 5, 4};
        break;
      case Shape::pyramid:
        image = {0, 3, 2, 1, 4};
        break;
      default:
        image = {1, 0, 3, 2, 5, 4, 7, 6};
        break;
    }
    const ReferenceElement<T, D>& reference = reference_element<T, D>(element.shape());
    int s = 0;
    while (s < reference.num_symmetries() && !std::equal(image.begin(), image.end(), reference.symmetry(s).begin()))
      ++s;
    if (s == reference.num_symmetries()) throw std::logic_error("fe internal error: no reflection found");
    return map_permutation(element, reference.symmetry_map(s));
  }
}

}  // namespace fe::detail
