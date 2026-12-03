#include "fe/reference/detail/topology.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <vector>

namespace fe::detail {
namespace {

using Lists = std::vector<std::vector<int>>;

/// Tables of one shape. EntityTable points into the vectors, which are never moved once built.
struct ShapeData {
  std::array<std::vector<Shape>, 4> shapes;
  std::array<std::vector<int>, 4> offsets;
  std::array<std::vector<int>, 4> vertices;
  std::array<EntityTable, 4> tables{};
  std::vector<int> coordinates;  // num_vertices x dimension
  std::vector<int> axes;         // dimension
  std::vector<int> symmetries;   // num_symmetries x num_vertices
  int num_symmetries = 0;
};

/// Sub-entities of dimension dim, as local vertex lists (numbering and orientation of the project 0 spec).
Lists sub_entities(Shape shape, int dim) {
  const int nv = num_vertices(shape);
  if (dim == 0) {
    Lists vertices(nv);
    for (int v = 0; v < nv; ++v) vertices[v] = {v};
    return vertices;
  }
  if (dim == dimension(shape)) {
    std::vector<int> all(nv);
    std::iota(all.begin(), all.end(), 0);
    return {all};
  }
  switch (shape) {
    case Shape::triangle:
      return {{1, 2}, {0, 2}, {0, 1}};
    case Shape::quadrangle:
      return {{0, 1}, {3, 2}, {0, 3}, {1, 2}};
    case Shape::tetrahedron:
      if (dim == 1) return {{2, 3}, {1, 3}, {1, 2}, {0, 3}, {0, 2}, {0, 1}};
      return {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    case Shape::hexahedron:
      if (dim == 1)
        return {{0, 1}, {3, 2}, {4, 5}, {7, 6}, {0, 3}, {1, 2}, {4, 7}, {5, 6}, {0, 4}, {1, 5}, {3, 7}, {2, 6}};
      return {{0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    case Shape::prism:
      if (dim == 1) return {{1, 2}, {0, 2}, {0, 1}, {4, 5}, {3, 5}, {3, 4}, {0, 3}, {1, 4}, {2, 5}};
      return {{0, 1, 2}, {3, 4, 5}, {1, 2, 5, 4}, {0, 2, 5, 3}, {0, 1, 4, 3}};
    case Shape::pyramid:
      if (dim == 1) return {{0, 1}, {3, 2}, {0, 3}, {1, 2}, {0, 4}, {1, 4}, {2, 4}, {3, 4}};
      return {{0, 1, 2, 3}, {0, 1, 4}, {3, 2, 4}, {0, 3, 4}, {1, 2, 4}};
    default:
      return {};
  }
}

/// Shape of a sub-entity from its dimension and number of vertices.
Shape entity_shape(int dim, int count) {
  switch (dim) {
    case 0:
      return Shape::point;
    case 1:
      return Shape::line;
    case 2:
      return count == 3 ? Shape::triangle : Shape::quadrangle;
    default:
      return count == 4 ? Shape::tetrahedron : Shape::hexahedron;
  }
}

std::vector<int> coordinates(Shape shape) {
  switch (shape) {
    case Shape::point:
      return {};
    case Shape::line:
      return {0, 1};
    case Shape::triangle:
      return {0, 0, 1, 0, 0, 1};
    case Shape::quadrangle:
      return {0, 0, 1, 0, 1, 1, 0, 1};
    case Shape::tetrahedron:
      return {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    case Shape::prism:
      return {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1};
    case Shape::pyramid:
      return {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1};
    default:
      return {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
  }
}

std::vector<int> axes(Shape shape) {
  switch (shape) {
    case Shape::point:
      return {};
    case Shape::line:
      return {1};
    case Shape::triangle:
      return {1, 2};
    case Shape::quadrangle:
      return {1, 3};
    case Shape::tetrahedron:
    case Shape::prism:
      return {1, 2, 3};
    default:  // hexahedron, pyramid
      return {1, 3, 4};
  }
}

/// True if the vertex permutation p maps every edge of the shape onto an edge. For a polyhedron, these are the
/// combinatorial symmetries, and on the prism and the pyramid they are all affine.
bool preserves_edges(const ShapeData& data, const std::vector<int>& p) {
  const EntityTable& edges = data.tables[1];
  for (int e = 0; e < edges.count; ++e) {
    const int a = p[edges.vertices[2 * e]];
    const int b = p[edges.vertices[2 * e + 1]];
    bool found = false;
    for (int f = 0; f < edges.count && !found; ++f) {
      const int c = edges.vertices[2 * f];
      const int d = edges.vertices[2 * f + 1];
      found = (a == c && b == d) || (a == d && b == c);
    }
    if (!found) return false;
  }
  return true;
}

/// Symmetry group as vertex permutations. Simplices: every permutation, in lexicographic order. Quadrangle and
/// hexahedron: the maps y_i = x_sigma(i) (or 1 - x_sigma(i) for flipped axes), ordered by the axis permutation
/// sigma (lexicographic) and then by the flip mask. Prism and pyramid: the permutations that map edges onto edges,
/// in lexicographic order (12 on the prism, 8 on the pyramid, which keep the apex).
void build_symmetries(Shape shape, ShapeData& data) {
  const int nv = num_vertices(shape);
  const int dim = dimension(shape);
  if (shape == Shape::prism || shape == Shape::pyramid) {
    std::vector<int> p(nv);
    std::iota(p.begin(), p.end(), 0);
    do {
      if (preserves_edges(data, p)) data.symmetries.insert(data.symmetries.end(), p.begin(), p.end());
    } while (std::next_permutation(p.begin(), p.end()));
  } else if (is_simplex(shape)) {
    std::vector<int> p(nv);
    std::iota(p.begin(), p.end(), 0);
    do {
      data.symmetries.insert(data.symmetries.end(), p.begin(), p.end());
    } while (std::next_permutation(p.begin(), p.end()));
  } else {
    std::vector<int> sigma(dim);
    std::iota(sigma.begin(), sigma.end(), 0);
    do {
      for (int mask = 0; mask < (1 << dim); ++mask) {
        for (int v = 0; v < nv; ++v) {
          std::array<int, 3> y{};
          for (int i = 0; i < dim; ++i) y[i] = data.coordinates[dim * v + sigma[i]] ^ ((mask >> i) & 1);
          int image = -1;
          for (int w = 0; w < nv && image < 0; ++w)
            if (std::equal(y.begin(), y.begin() + dim, data.coordinates.begin() + dim * w)) image = w;
          data.symmetries.push_back(image);
        }
      }
    } while (std::next_permutation(sigma.begin(), sigma.end()));
  }
  data.num_symmetries = static_cast<int>(data.symmetries.size()) / nv;
}

void build(Shape shape, ShapeData& data) {
  const int dim = dimension(shape);
  data.coordinates = coordinates(shape);
  data.axes = axes(shape);
  for (int d = 0; d <= dim; ++d) {
    const Lists lists = sub_entities(shape, d);
    data.offsets[d].push_back(0);
    for (const std::vector<int>& list : lists) {
      data.shapes[d].push_back(d == dim ? shape : entity_shape(d, static_cast<int>(list.size())));
      data.vertices[d].insert(data.vertices[d].end(), list.begin(), list.end());
      data.offsets[d].push_back(static_cast<int>(data.vertices[d].size()));
    }
    data.tables[d] = EntityTable{static_cast<int>(lists.size()), data.shapes[d].data(), data.offsets[d].data(),
                                 data.vertices[d].data()};
  }
  build_symmetries(shape, data);
}

const ShapeData& data(Shape shape) {
  static std::array<ShapeData, num_shapes> all;
  static const bool built = [] {
    for (int s = 0; s < num_shapes; ++s) build(static_cast<Shape>(s), all[s]);
    return true;
  }();
  (void)built;
  return all[static_cast<int>(shape)];
}

}  // namespace

const EntityTable& entities(Shape shape, int entity_dim) noexcept {
  static const EntityTable empty{0, nullptr, nullptr, nullptr};
  if (entity_dim < 0 || entity_dim > dimension(shape)) return empty;
  return data(shape).tables[entity_dim];
}

const int* vertex_coordinates(Shape shape) noexcept { return data(shape).coordinates.data(); }

const int* axis_vertices(Shape shape) noexcept { return data(shape).axes.data(); }

int num_symmetries(Shape shape) noexcept { return data(shape).num_symmetries; }

const int* symmetry(Shape shape, int s) noexcept {
  const ShapeData& d = data(shape);
  if (s < 0 || s >= d.num_symmetries) return nullptr;
  return d.symmetries.data() + static_cast<std::size_t>(s) * num_vertices(shape);
}

long double measure(Shape shape) noexcept {
  switch (shape) {
    case Shape::triangle:
      return 0.5L;
    case Shape::tetrahedron:
      return 1.0L / 6.0L;
    case Shape::prism:
      return 0.5L;
    case Shape::pyramid:
      return 1.0L / 3.0L;
    default:
      return 1.0L;
  }
}

}  // namespace fe::detail
