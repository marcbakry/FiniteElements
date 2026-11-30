#pragma once
/// \file
/// Internal: definitions of the orientation templates (included by orientation.hpp).

#include <cstddef>
#include <string>
#include <vector>

#include "fe/reference/detail/topology.hpp"

namespace fe {

template <class T, int EDim>
const AffineMap<T, EDim, EDim>& orientation_map(Shape entity, int orientation) {
  static_assert(EDim >= 0 && EDim <= 2, "orientation_map: only points, lines, triangles and quadrangles are oriented");
  if (dimension(entity) != EDim)
    detail::invalid_argument("orientation_map: the " + std::string(detail::name(entity)) + " does not have dimension " +
                             std::to_string(EDim));
  if (orientation < 0 || orientation >= num_orientations(entity))
    detail::invalid_argument("orientation_map: the " + std::string(detail::name(entity)) + " has no orientation " +
                             std::to_string(orientation));

  using Maps = std::vector<AffineMap<T, EDim, EDim>>;
  // Maps of the simplex of dimension EDim and, in 2D, of the quadrangle: M(vertex j) = vertex image[j].
  const auto build = [](Shape shape) {
    Maps maps(static_cast<std::size_t>(num_orientations(shape)));
    const int* coordinates = detail::vertex_coordinates(shape);
    const int* axes = detail::axis_vertices(shape);
    const auto vertex = [coordinates](int v) {
      Eigen::Matrix<T, EDim, 1> x;
      for (int i = 0; i < EDim; ++i) x(i) = static_cast<T>(coordinates[EDim * v + i]);
      return x;
    };
    for (std::size_t o = 0; o < maps.size(); ++o) {
      const int* image = detail::orientation_images(shape, static_cast<int>(o));
      maps[o].origin = vertex(image[0]);
      if constexpr (EDim > 0)
        for (int a = 0; a < EDim; ++a) maps[o].jacobian.col(a) = vertex(image[axes[a]]) - maps[o].origin;
    }
    return maps;
  };
  static const Maps simplex = build(EDim == 0 ? Shape::point : (EDim == 1 ? Shape::line : Shape::triangle));
  if (is_simplex(entity)) return simplex[static_cast<std::size_t>(orientation)];
  static const Maps quadrangle = build(Shape::quadrangle);
  return quadrangle[static_cast<std::size_t>(orientation)];
}

}  // namespace fe
