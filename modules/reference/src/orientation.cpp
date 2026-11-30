#include "fe/reference/orientation.hpp"

#include <algorithm>
#include <array>
#include <string>

#include "fe/reference/detail/topology.hpp"

namespace fe {
namespace {

/// Rank of a permutation of 0..n-1 in lexicographic order (Lehmer code).
int permutation_rank(const int* p, int n) {
  int rank = 0;
  for (int i = 0; i < n; ++i) {
    int smaller = 0;
    for (int j = i + 1; j < n; ++j)
      if (p[j] < p[i]) ++smaller;
    rank = rank * (n - i) + smaller;
  }
  return rank;
}

}  // namespace

int orientation(Shape entity, const Index* global_vertices) {
  if (entity == Shape::tetrahedron || entity == Shape::hexahedron)
    detail::invalid_argument(std::string("orientation: the ") + detail::name(entity) +
                             " is not a shared sub-entity; only points, lines, triangles and quadrangles are oriented");
  const int n = num_vertices(entity);
  const Index* g = global_vertices;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (g[i] == g[j]) detail::invalid_argument("orientation: two vertices have the same global number");

  switch (entity) {
    case Shape::point:
      return 0;
    case Shape::line:
      return g[1] < g[0] ? 1 : 0;
    case Shape::triangle: {
      std::array<int, 3> p{0, 1, 2};
      std::sort(p.begin(), p.end(), [g](int a, int b) { return g[a] < g[b]; });
      return permutation_rank(p.data(), 3);
    }
    default: {  // quadrangle
      const int r = static_cast<int>(std::min_element(g, g + 4) - g);
      const int s = g[(r + 1) % 4] < g[(r + 3) % 4] ? 0 : 1;
      return 2 * r + s;
    }
  }
}

namespace detail {

const int* orientation_images(Shape entity, int orientation) noexcept {
  static const std::array<int, 1> point{0};
  static const std::array<std::array<int, 2>, 2> line{{{0, 1}, {1, 0}}};
  // Orientation r: the r-th permutation p in lexicographic order lists the local vertices by increasing global
  // number, so local vertex p[k] has canonical position k.
  static const std::array<std::array<int, 3>, 6> triangle = [] {
    std::array<std::array<int, 3>, 6> images{};
    std::array<int, 3> p{0, 1, 2};
    int r = 0;
    do {
      for (int k = 0; k < 3; ++k) images[r][p[k]] = k;
      ++r;
    } while (std::next_permutation(p.begin(), p.end()));
    return images;
  }();
  // Orientation 2r + s: the canonical order starts at local vertex r and goes to its next (s = 0) or previous
  // (s = 1) neighbour.
  static const std::array<std::array<int, 4>, 8> quadrangle = [] {
    std::array<std::array<int, 4>, 8> images{};
    for (int r = 0; r < 4; ++r)
      for (int s = 0; s < 2; ++s) {
        const std::array<int, 4> order{r, (r + (s == 0 ? 1 : 3)) % 4, (r + 2) % 4, (r + (s == 0 ? 3 : 1)) % 4};
        for (int k = 0; k < 4; ++k) images[2 * r + s][order[k]] = k;
      }
    return images;
  }();

  if (orientation < 0 || orientation >= num_orientations(entity)) return nullptr;
  switch (entity) {
    case Shape::point:
      return point.data();
    case Shape::line:
      return line[orientation].data();
    case Shape::triangle:
      return triangle[orientation].data();
    case Shape::quadrangle:
      return quadrangle[orientation].data();
    default:
      return nullptr;
  }
}

}  // namespace detail
}  // namespace fe
