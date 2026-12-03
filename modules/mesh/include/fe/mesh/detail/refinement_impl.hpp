#pragma once
/// \file
/// Internal: refinement of meshes (included by fe/mesh/refinement.hpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/mesh/operations.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe {
namespace detail {

template <int Dim>
std::vector<AffineMap<double, Dim, Dim>> child_maps(Shape shape, int variant);

/// Children of the prism: the 4 children of the triangle (2D maps) times the two halves along z. Children of the
/// pyramid: the 4 half-size pyramids on the corners of the base, the half-size pyramid at the top, the upside-down
/// pyramid between them (base: the middles of the edges to the apex, apex: the centre of the base), then the 4
/// tetrahedra around the centre of the base, between two corner pyramids. Every child is positively oriented.
inline std::vector<AffineMap<double, 3, 3>> prism_pyramid_children(Shape shape) {
  using P = Eigen::Vector3d;
  using Map = AffineMap<double, 3, 3>;
  std::vector<Map> maps;
  if (shape == Shape::prism) {
    for (int half = 0; half < 2; ++half)
      for (const AffineMap<double, 2, 2>& triangle : child_maps<2>(Shape::triangle, 0)) {
        Map map;
        map.origin = P(triangle.origin(0), triangle.origin(1), 0.5 * half);
        map.jacobian.setZero();
        map.jacobian.topLeftCorner<2, 2>() = triangle.jacobian;
        map.jacobian(2, 2) = 0.5;
        maps.push_back(map);
      }
    return maps;
  }
  // Pyramid with base (b0, b1, b2, b3) and apex a: origin b0, axes b1 - b0, b3 - b0 and a - b0.
  const auto pyramid = [](const P& b0, const P& b1, const P& b3, const P& a) {
    Map map;
    map.origin = b0;
    map.jacobian.col(0) = b1 - b0;
    map.jacobian.col(1) = b3 - b0;
    map.jacobian.col(2) = a - b0;
    return map;
  };
  const auto tetrahedron = [](const P& v0, const P& v1, const P& v2, const P& v3) {
    Map map;
    map.origin = v0;
    map.jacobian.col(0) = v1 - v0;
    map.jacobian.col(1) = v2 - v0;
    map.jacobian.col(2) = v3 - v0;
    if (map.jacobian.determinant() < 0) map.jacobian.col(1).swap(map.jacobian.col(2));
    return map;
  };
  const P v0(0, 0, 0), v1(1, 0, 0), v3(0, 1, 0);
  const P m01(0.5, 0, 0), m12(1, 0.5, 0), m23(0.5, 1, 0), m03(0, 0.5, 0), c(0.5, 0.5, 0);
  const P a0(0, 0, 0.5), a1(0.5, 0, 0.5), a2(0.5, 0.5, 0.5), a3(0, 0.5, 0.5), apex(0, 0, 1);
  maps = {pyramid(v0, m01, m03, a0), pyramid(m01, v1, c, a1), pyramid(c, m12, m23, a2), pyramid(m03, c, v3, a3),
          pyramid(a0, a1, a3, apex), pyramid(a0, a3, a1, c)};
  maps.push_back(tetrahedron(m01, c, a0, a1));
  maps.push_back(tetrahedron(m12, c, a1, a2));
  maps.push_back(tetrahedron(m23, c, a2, a3));
  maps.push_back(tetrahedron(m03, c, a3, a0));
  return maps;
}

/// Children of the reference element of a shape (dimension 1 or more): the affine maps from the reference element of
/// each child to that of the parent, every child positively oriented. Tetrahedra: variant 0, 1 or 2 cuts the inner
/// octahedron along the diagonal between the middles of edges (0, 1) and (2, 3), (0, 2) and (1, 3), or (0, 3) and
/// (1, 2). Prisms and pyramids: see prism_pyramid_children.
template <int Dim>
std::vector<AffineMap<double, Dim, Dim>> child_maps(Shape shape, int variant) {
  using P = Eigen::Matrix<double, Dim, 1>;
  using Map = AffineMap<double, Dim, Dim>;
  std::vector<Map> maps;
  if constexpr (Dim == 3)
    if (shape == Shape::prism || shape == Shape::pyramid) return prism_pyramid_children(shape);
  if (is_tensor(shape)) {
    for (int k = 0; k < (1 << Dim); ++k) {
      Map map;
      for (int a = 0; a < Dim; ++a) map.origin(a) = 0.5 * ((k >> a) & 1);
      map.jacobian = 0.5 * Eigen::Matrix<double, Dim, Dim>::Identity();
      maps.push_back(map);
    }
    return maps;
  }
  // The simplex with these vertices, its last two vertices swapped if needed to be positively oriented
  const auto simplex = [](const std::array<P, Dim + 1>& v) {
    Map map;
    map.origin = v[0];
    for (int a = 0; a < Dim; ++a) map.jacobian.col(a) = v[static_cast<std::size_t>(a) + 1] - v[0];
    if constexpr (Dim >= 2)
      if (map.jacobian.determinant() < 0) map.jacobian.col(Dim - 2).swap(map.jacobian.col(Dim - 1));
    return map;
  };
  if constexpr (Dim == 2) {
    const P v0(0, 0), v1(1, 0), v2(0, 1);
    const P m01 = (v0 + v1) / 2, m12 = (v1 + v2) / 2, m02 = (v0 + v2) / 2;
    maps = {simplex({v0, m01, m02}), simplex({m01, v1, m12}), simplex({m02, m12, v2}), simplex({m12, m02, m01})};
  } else if constexpr (Dim == 3) {
    const P v0(0, 0, 0), v1(1, 0, 0), v2(0, 1, 0), v3(0, 0, 1);
    const P m01 = (v0 + v1) / 2, m02 = (v0 + v2) / 2, m03 = (v0 + v3) / 2;
    const P m12 = (v1 + v2) / 2, m13 = (v1 + v3) / 2, m23 = (v2 + v3) / 2;
    maps = {simplex({v0, m01, m02, m03}), simplex({m01, v1, m12, m13}), simplex({m02, m12, v2, m23}),
            simplex({m03, m13, m23, v3})};
    // Inner octahedron: the 4 tetrahedra around the diagonal, with the cycle of the 4 other middles
    std::array<P, 2> axis;
    std::array<P, 4> cycle;
    switch (variant) {
      case 0:
        axis = {m01, m23};
        cycle = {m02, m03, m13, m12};
        break;
      case 1:
        axis = {m02, m13};
        cycle = {m01, m03, m23, m12};
        break;
      default:
        axis = {m03, m12};
        cycle = {m01, m02, m23, m13};
        break;
    }
    for (std::size_t i = 0; i < 4; ++i) maps.push_back(simplex({axis[0], axis[1], cycle[i], cycle[(i + 1) % 4]}));
  } else {
    (void)variant;
    (void)simplex;
  }
  return maps;
}

/// Smallest sub-entity of a reference element that contains a point: its dimension, its local number and the
/// coordinates of the point in the reference element of the sub-entity.
struct Location {
  int dim = 0;
  int index = 0;
  std::array<double, 3> coordinates{0, 0, 0};
};

template <int EDim, int Dim>
void local_coordinates(const ReferenceElement<double, Dim>& reference, int index, const Eigen::Matrix<double, Dim, 1>& xi,
                       std::array<double, 3>& out) {
  const AffineMap<double, Dim, EDim>& map = reference.template entity_map<EDim>(index);
  const Eigen::Matrix<double, EDim, 1> eta =
      (map.jacobian.transpose() * map.jacobian).inverse() * (map.jacobian.transpose() * (xi - map.origin));
  for (int a = 0; a < EDim; ++a) out[static_cast<std::size_t>(a)] = eta(a);
}

/// True if the point is in the closure of sub-entity index of dimension EDim (then out holds its local coordinates).
template <int EDim, int Dim>
bool on_entity(const ReferenceElement<double, Dim>& reference, int index, const Eigen::Matrix<double, Dim, 1>& xi,
               double tol, std::array<double, 3>& out) {
  local_coordinates<EDim>(reference, index, xi, out);
  Eigen::Matrix<double, EDim, 1> eta;
  for (int a = 0; a < EDim; ++a) eta(a) = out[static_cast<std::size_t>(a)];
  const AffineMap<double, Dim, EDim>& map = reference.template entity_map<EDim>(index);
  return (map.origin + map.jacobian * eta - xi).norm() <= tol &&
         reference_element<double, EDim>(reference.entity_shape(EDim, index)).contains(eta, tol);
}

template <int Dim>
Location locate(Shape shape, const Eigen::Matrix<double, Dim, 1>& xi) {
  constexpr double tol = 1e-10;
  const ReferenceElement<double, Dim>& reference = reference_element<double, Dim>(shape);
  const int nv = num_vertices(shape);
  // Vertices of the smallest sub-entity that contains the point
  unsigned mask = 0;
  Location location;
  if (shape == Shape::prism || shape == Shape::pyramid) {
    // The first sub-entity, by increasing dimension, whose closure contains the point.
    if constexpr (Dim == 3) {
      for (int d = 0; d < Dim; ++d)
        for (int i = 0; i < reference.num_entities(d); ++i) {
          const bool on = d == 0   ? (xi - reference.vertices().col(i)).norm() <= tol
                          : d == 1 ? on_entity<1>(reference, i, xi, tol, location.coordinates)
                                   : on_entity<2>(reference, i, xi, tol, location.coordinates);
          if (on) {
            location.dim = d;
            location.index = i;
            return location;
          }
        }
    }
    location.dim = Dim;
    for (int a = 0; a < Dim; ++a) location.coordinates[static_cast<std::size_t>(a)] = xi(a);
    return location;
  }
  if (is_tensor(shape)) {
    for (int a = 0; a < Dim; ++a) location.dim += std::abs(xi(a)) > tol && std::abs(xi(a) - 1) > tol;
    for (int v = 0; v < nv; ++v) {
      bool inside = true;
      for (int a = 0; a < Dim; ++a) {
        const double corner = reference.vertices()(a, v);
        if (std::abs(xi(a)) <= tol)
          inside = inside && corner == 0;
        else if (std::abs(xi(a) - 1) <= tol)
          inside = inside && corner == 1;
      }
      if (inside) mask |= 1u << v;
    }
  } else {
    // Barycentric coordinates in the reference simplex (vertex 0 at the origin, vertex a + 1 at the unit vector a)
    location.dim = -1;
    for (int v = 0; v <= Dim; ++v)
      if ((v == 0 ? 1 - xi.sum() : xi(v - 1)) > tol) {
        mask |= 1u << v;
        ++location.dim;
      }
  }
  if (location.dim == Dim) {
    for (int a = 0; a < Dim; ++a) location.coordinates[static_cast<std::size_t>(a)] = xi(a);
    return location;
  }
  for (int i = 0; i < reference.num_entities(location.dim); ++i) {
    unsigned entity = 0;
    for (int v : reference.entity_vertices(location.dim, i)) entity |= 1u << v;
    if (entity == mask) {
      location.index = i;
      break;
    }
  }
  if (location.dim == 1) {
    local_coordinates<1>(reference, location.index, xi, location.coordinates);
  } else if (location.dim == 2) {
    if constexpr (Dim >= 3) local_coordinates<2>(reference, location.index, xi, location.coordinates);
  }
  return location;
}


// --- affine maps between reference elements of any dimensions ---

/// Affine map y = origin + jacobian x between reference coordinates, of any dimensions.
struct Affine {
  Eigen::VectorXd origin;
  Eigen::MatrixXd jacobian;

  Eigen::VectorXd operator()(const Eigen::VectorXd& x) const { return origin + jacobian * x; }
  /// The map x -> (*this)(first(x)).
  Affine after(const Affine& first) const { return Affine{origin + jacobian * first.origin, jacobian * first.jacobian}; }
};

inline Affine identity_map(int n) { return Affine{Eigen::VectorXd::Zero(n), Eigen::MatrixXd::Identity(n, n)}; }

template <int Out, int In>
Affine to_affine(const AffineMap<double, Out, In>& map) {
  return Affine{Eigen::VectorXd(map.origin), Eigen::MatrixXd(map.jacobian)};
}

/// Inverse of an injective map on its image (least squares elsewhere).
inline Affine left_inverse(const Affine& map) {
  if (map.jacobian.cols() == 0) return Affine{Eigen::VectorXd(0), Eigen::MatrixXd(0, map.jacobian.rows())};
  const Eigen::MatrixXd pseudo = (map.jacobian.transpose() * map.jacobian).inverse() * map.jacobian.transpose();
  return Affine{-pseudo * map.origin, pseudo};
}

/// Inverse of an invertible map.
inline Affine inverse_map(const Affine& map) {
  if (map.jacobian.cols() == 0) return map;
  const Eigen::MatrixXd inverse = map.jacobian.inverse();
  return Affine{-inverse * map.origin, inverse};
}

/// Ratio of the measure of the image of the reference element to its own measure (1 for a point).
inline double scale(const Affine& map) {
  if (map.jacobian.cols() == 0) return 1;
  return std::sqrt(std::abs((map.jacobian.transpose() * map.jacobian).determinant()));
}

/// Number of levels between an entity of a shape and an entity inside it, from the map of the inner one into it: the
/// halvings along its most refined direction, or for triangles, whose children are not similar to their parent, the
/// halvings of the area divided by 2.
inline int depth_of(Shape shape, const Affine& inner) {
  if (inner.jacobian.cols() == 0) return 0;
  if (shape == Shape::triangle) return static_cast<int>(std::lround(-std::log2(std::abs(inner.jacobian.determinant())) / 2));
  double smallest = inner.jacobian.col(0).norm();
  for (Eigen::Index j = 1; j < inner.jacobian.cols(); ++j) smallest = std::min(smallest, inner.jacobian.col(j).norm());
  return static_cast<int>(std::lround(-std::log2(smallest)));
}

/// Vertices of the reference element of a shape, one per column.
inline Eigen::MatrixXd reference_vertices(Shape shape) {
  switch (dimension(shape)) {
    case 0:
      return Eigen::MatrixXd::Zero(0, 1);
    case 1:
      return reference_element<double, 1>(shape).vertices();
    case 2:
      return reference_element<double, 2>(shape).vertices();
    default:
      return reference_element<double, 3>(shape).vertices();
  }
}

/// True if a point is in the reference element of a shape, up to the tolerance.
inline bool in_reference(Shape shape, const Eigen::VectorXd& x, double tolerance) {
  switch (dimension(shape)) {
    case 0:
      return true;
    case 1:
      return reference_element<double, 1>(shape).contains(Eigen::Matrix<double, 1, 1>(x(0)), tolerance);
    case 2:
      return reference_element<double, 2>(shape).contains(Eigen::Vector2d(x(0), x(1)), tolerance);
    default:
      return reference_element<double, 3>(shape).contains(Eigen::Vector3d(x(0), x(1), x(2)), tolerance);
  }
}

/// True if the image of the reference element of `inner` lies in that of `outer` (both mapped into one frame).
inline bool contains(Shape outer_shape, const Affine& outer, Shape inner_shape, const Affine& inner) {
  constexpr double tolerance = 1e-9;
  const Affine back = left_inverse(outer);
  const Eigen::MatrixXd vertices = reference_vertices(inner_shape);
  for (Eigen::Index j = 0; j < vertices.cols(); ++j) {
    const Eigen::VectorXd x = inner(vertices.col(j));
    const Eigen::VectorXd eta = back(x);
    if ((outer(eta) - x).norm() > tolerance || !in_reference(outer_shape, eta, tolerance)) return false;
  }
  return true;
}

/// Map from the local coordinates of an entity (in the order of its vertices in a cell, or in a listed order) to its
/// coordinates in its reference orientation.
inline Affine orientation_affine(Shape shape, int orientation) {
  switch (dimension(shape)) {
    case 1:
      return to_affine(orientation_map<double, 1>(shape, orientation));
    case 2:
      return to_affine(orientation_map<double, 2>(shape, orientation));
    default:
      return identity_map(0);
  }
}

/// Shape of an entity of dimension 0 to 2 from its number of vertices.
inline Shape entity_shape_of(int dim, Index count) {
  if (dim == 0) return Shape::point;
  if (dim == 1) return Shape::line;
  return count == 3 ? Shape::triangle : Shape::quadrangle;
}

/// Map from the coordinates of a facet in the listed order of its vertices to its reference orientation.
inline Affine listed_to_reference(int dim, const std::array<Index, 4>& vertices) {
  const auto count = std::find(vertices.begin(), vertices.end(), Index(-1)) - vertices.begin();
  const Shape shape = entity_shape_of(dim, count);
  return orientation_affine(shape, fe::orientation(shape, vertices.data()));
}

/// Map from the reference orientation of sub-entity (d, i) of a cell to the reference coordinates of the cell.
template <class T, int Dim, int SpaceDim>
Affine entity_frame(const Mesh<T, Dim, SpaceDim>& mesh, Index cell, int d, int i) {
  const ReferenceElement<double, Dim>& reference = reference_element<double, Dim>(mesh.cell_shape(cell));
  if (d == Dim) return identity_map(Dim);
  if (d == 0) return Affine{Eigen::VectorXd(reference.vertices().col(i)), Eigen::MatrixXd(Dim, 0)};
  Affine local;
  if (d == 1) {
    if constexpr (Dim >= 2) local = to_affine(reference.template entity_map<1>(i));
  } else {
    if constexpr (Dim >= 3) local = to_affine(reference.template entity_map<2>(i));
  }
  const int orientation = mesh.cell_entity_orientations(cell, d)[i];
  return local.after(inverse_map(orientation_affine(reference.entity_shape(d, i), orientation)));
}

/// Vertices of facet `facet` of a cell, as node numbers in its local order.
template <class T, int Dim, int SpaceDim>
std::array<Index, 4> facet_vertices(const Mesh<T, Dim, SpaceDim>& mesh, Index cell, int facet) {
  std::array<Index, 4> out{{-1, -1, -1, -1}};
  const ReferenceElement<double, Dim>& reference = reference_element<double, Dim>(mesh.cell_shape(cell));
  const ScalarElement<T, Dim>& element = mesh.cell_element(cell);
  const Span<Index> nodes = mesh.cell_nodes(cell);
  std::size_t k = 0;
  for (int v : reference.entity_vertices(Dim - 1, facet)) out[k++] = nodes[element.entity_dofs(0, v)[0]];
  return out;
}

// --- entities inside coarser entities (non-conforming meshes) ---

/// Where an entity of a non-conforming mesh lies inside a coarser entity: that entity (dimension and number) and the
/// map from the reference orientation of the entity to that of the coarser one.
struct Container {
  int dim = 0;
  Index entity = 0;
  Affine map;
};

/// Containers of the vertices, edges and faces (index: dimension), by entity number: for each entity of the fine side
/// of a hanging facet that is not an entity of the coarse side, the coarsest entity that contains it.
using Containers = std::array<std::unordered_map<Index, Container>, 3>;

template <class T, int Dim, int SpaceDim>
Containers find_containers(const Mesh<T, Dim, SpaceDim>& mesh) {
  Containers out;
  if constexpr (Dim >= 2) {
    const std::vector<HangingFacet>& hanging = MeshAccess::hanging(mesh);
    if (hanging.empty()) return out;
    constexpr int F = Dim - 1;
    const auto facets = entities_by_vertices(mesh, F);
    const auto find = [&facets](const std::array<Index, 4>& vertices) {
      EntityKey key;
      key.vertices = sorted_vertices(vertices);
      const auto found = facets.find(key);
      return found == facets.end() ? Index(-1) : found->second;
    };
    for (const HangingFacet& facet : hanging) {
      const Index coarse = find(facet.coarse);
      const Index fine = find(facet.fine);
      if (coarse < 0 || fine < 0) continue;
      const CellEntity C = mesh.entity_cells(F, coarse)[0];
      const CellEntity c = mesh.entity_cells(F, fine)[0];
      const Affine stored{Eigen::Map<const Eigen::VectorXd>(facet.origin.data(), F),
                    Eigen::Map<const Eigen::MatrixXd>(facet.jacobian.data(), F, F)};
      // Reference coordinates of the fine cell (on its facet) -> those of the coarse cell
      const Affine psi = entity_frame(mesh, C.cell, F, C.entity)
                             .after(listed_to_reference(F, facet.coarse))
                             .after(stored)
                             .after(inverse_map(listed_to_reference(F, facet.fine)))
                             .after(left_inverse(entity_frame(mesh, c.cell, F, c.entity)));
      const ReferenceElement<double, Dim>& reference = reference_element<double, Dim>(mesh.cell_shape(c.cell));
      unsigned in_facet = 0;
      for (int v : reference.entity_vertices(F, c.entity)) in_facet |= 1u << v;
      for (int d = 0; d <= F; ++d)
        for (int i = 0; i < reference.num_entities(d); ++i) {
          unsigned vertices = 0;
          for (int v : reference.entity_vertices(d, i)) vertices |= 1u << v;
          if ((vertices & ~in_facet) != 0) continue;
          const Index y = mesh.cell_entities(c.cell, d)[i];
          auto& level = out[static_cast<std::size_t>(d)];
          if (level.count(y) > 0) continue;
          const Affine frame = psi.after(entity_frame(mesh, c.cell, d, i));
          const Eigen::VectorXd center = frame(reference_vertices(reference.entity_shape(d, i)).rowwise().mean());
          const Location location = locate<Dim>(mesh.cell_shape(C.cell), Eigen::Matrix<double, Dim, 1>(center));
          if (location.dim >= Dim) continue;
          const Index Y = mesh.cell_entities(C.cell, location.dim)[location.index];
          if (location.dim == d && Y == y) continue;
          level.emplace(y, Container{location.dim, Y,
                                     left_inverse(entity_frame(mesh, C.cell, location.dim, location.index)).after(frame)});
        }
    }
    // Chains (an edge on half of a coarse edge, itself on a coarser one): the coarsest container
    for (auto& level : out)
      for (auto& entry : level) {
        Container& container = entry.second;
        for (int step = 0; step < 64; ++step) {
          const auto& next_level = out[static_cast<std::size_t>(container.dim)];
          const auto next = next_level.find(container.entity);
          if (next == next_level.end()) break;
          container = Container{next->second.dim, next->second.entity, next->second.map.after(container.map)};
        }
      }
  }
  return out;
}

/// Place of a point of a cell: the entity of the topology that contains it (the smallest one, then the coarsest
/// entity in which that one lies) and its coordinates in the reference orientation of that entity.
struct Place {
  int dim = 0;
  Index entity = 0;
  std::array<double, 3> coordinates{{0, 0, 0}};
};

template <class T, int Dim, int SpaceDim>
Place place(const Mesh<T, Dim, SpaceDim>& mesh, Index cell, const Eigen::Matrix<double, Dim, 1>& xi,
            const Containers& containers) {
  const Location location = locate<Dim>(mesh.cell_shape(cell), xi);
  Place out{location.dim, cell, location.coordinates};
  if (location.dim == Dim) return out;
  out.entity = mesh.cell_entities(cell, location.dim)[location.index];
  const int orientation = mesh.cell_entity_orientations(cell, location.dim)[location.index];
  const Shape shape = reference_element<double, Dim>(mesh.cell_shape(cell)).entity_shape(location.dim, location.index);
  std::array<double, 3>& c = out.coordinates;
  if (location.dim == 1) {
    const AffineMap<double, 1, 1>& map = orientation_map<double, 1>(shape, orientation);
    c[0] = map.origin(0) + map.jacobian(0, 0) * c[0];
  } else if (location.dim == 2) {
    const AffineMap<double, 2, 2>& map = orientation_map<double, 2>(shape, orientation);
    const Eigen::Vector2d eta = map.origin + map.jacobian * Eigen::Vector2d(c[0], c[1]);
    c[0] = eta(0);
    c[1] = eta(1);
  }
  const auto& level = containers[static_cast<std::size_t>(location.dim)];
  if (level.empty()) return out;
  const auto found = level.find(out.entity);
  if (found == level.end()) return out;
  Eigen::VectorXd x(location.dim);
  for (int a = 0; a < location.dim; ++a) x(a) = c[static_cast<std::size_t>(a)];
  const Eigen::VectorXd y = found->second.map(x);
  out.dim = found->second.dim;
  out.entity = found->second.entity;
  c = {{0, 0, 0}};
  for (int a = 0; a < out.dim; ++a) c[static_cast<std::size_t>(a)] = y(a);
  return out;
}

/// Key of a point: its place, the coordinates rounded to 2^-40, so that the cells that share an entity find the same
/// key.
struct NodeKey {
  int dim;
  Index entity;
  std::array<long long, 3> coordinates;

  friend bool operator==(const NodeKey& a, const NodeKey& b) noexcept {
    return a.dim == b.dim && a.entity == b.entity && a.coordinates == b.coordinates;
  }
};
struct NodeKeyHash {
  std::size_t operator()(const NodeKey& key) const noexcept {
    std::size_t h = std::hash<long long>()(key.entity) * 31u + static_cast<std::size_t>(key.dim);
    for (long long c : key.coordinates) h = h * 1000003u ^ std::hash<long long>()(c);
    return h;
  }
};

inline NodeKey node_key(const Place& place) {
  NodeKey key{place.dim, place.entity, {{0, 0, 0}}};
  for (std::size_t a = 0; a < 3; ++a) key.coordinates[a] = std::llround(place.coordinates[a] * 1099511627776.0);
  return key;
}

/// Adds cells to the marked ones until refining them makes no facet, and in 3D no edge, hang more than `limit` levels
/// deeper than its pieces; deeper levels left by the source are not made deeper.
template <class T, int Dim, int SpaceDim>
void balance(const Mesh<T, Dim, SpaceDim>& mesh, const Containers& containers, int limit, std::vector<char>& marked) {
  if constexpr (Dim >= 2) {
    constexpr int F = Dim - 1;
    constexpr int lowest = Dim == 3 ? 1 : F;  // edges and faces in 3D, edges in 2D
    struct Piece {
      Index entity;
      int depth;
    };
    // The pieces of each entity (the entities of its dimension strictly inside it), and the reverse
    std::array<std::vector<std::vector<Piece>>, 3> pieces;
    std::array<std::vector<std::vector<Index>>, 3> coarser;
    for (int d = lowest; d <= F; ++d) {
      const auto ud = static_cast<std::size_t>(d);
      pieces[ud].resize(static_cast<std::size_t>(mesh.num_entities(d)));
      coarser[ud].resize(static_cast<std::size_t>(mesh.num_entities(d)));
      std::map<std::pair<int, Index>, std::vector<std::pair<Index, const Affine*>>> groups;
      for (const auto& [y, container] : containers[ud]) groups[{container.dim, container.entity}].emplace_back(y, &container.map);
      const Affine identity = identity_map(d);
      for (auto& [frame, members] : groups) {
        if (frame.first == d) members.emplace_back(frame.second, &identity);
        for (const auto& [phi, phi_map] : members)
          for (const auto& [psi, psi_map] : members) {
            if (phi == psi || scale(*phi_map) < 1.5 * scale(*psi_map)) continue;
            const Shape outer = entity_shape_of(d, mesh.entity_vertices(d, phi).size());
            if (!contains(outer, *phi_map, entity_shape_of(d, mesh.entity_vertices(d, psi).size()), *psi_map)) continue;
            const int depth = depth_of(outer, left_inverse(*phi_map).after(*psi_map));
            pieces[ud][static_cast<std::size_t>(phi)].push_back(Piece{psi, depth});
            coarser[ud][static_cast<std::size_t>(psi)].push_back(phi);
          }
      }
    }
    std::vector<Index> queue;
    for (Index c = 0; c < mesh.num_cells(); ++c)
      if (marked[static_cast<std::size_t>(c)]) queue.push_back(c);
    const auto split = [&](int d, Index e) {
      for (const CellEntity& owner : mesh.entity_cells(d, e))
        if (marked[static_cast<std::size_t>(owner.cell)]) return true;
      return false;
    };
    // Entity (d, e), if a cell that is not refined keeps it: the depth of what lies on it after the refinement
    const auto check = [&](int d, Index e) {
      bool kept = false;
      for (const CellEntity& owner : mesh.entity_cells(d, e)) kept = kept || !marked[static_cast<std::size_t>(owner.cell)];
      if (!kept) return;
      int before = 0;
      int after = split(d, e) ? 1 : 0;
      for (const Piece& piece : pieces[static_cast<std::size_t>(d)][static_cast<std::size_t>(e)]) {
        before = std::max(before, piece.depth);
        after = std::max(after, piece.depth + (split(d, piece.entity) ? 1 : 0));
      }
      if (after <= limit || after <= before) return;
      for (const CellEntity& owner : mesh.entity_cells(d, e))
        if (!marked[static_cast<std::size_t>(owner.cell)]) {
          marked[static_cast<std::size_t>(owner.cell)] = 1;
          queue.push_back(owner.cell);
        }
    };
    while (!queue.empty()) {
      const Index c = queue.back();
      queue.pop_back();
      for (int d = lowest; d <= F; ++d)
        for (Index e : mesh.cell_entities(c, d)) {
          check(d, e);
          for (Index outer : coarser[static_cast<std::size_t>(d)][static_cast<std::size_t>(e)]) check(d, outer);
        }
    }
  } else {
    (void)mesh;
    (void)containers;
    (void)limit;
    (void)marked;
  }
}

/// Hanging facets of a refined mesh: the facets of `result` grouped by the coarsest facet of the source that contains
/// them, and in each group the pairs in which one facet strictly contains the other. child[n]: map of new cell n in
/// its parent, null if it is its parent.
template <class T, int Dim, int SpaceDim>
std::vector<HangingFacet> hanging_facets(const Mesh<T, Dim, SpaceDim>& source, const Containers& containers,
                                         const std::vector<char>& marked, const Mesh<T, Dim, SpaceDim>& result,
                                         const std::vector<Index>& parent,
                                         const std::vector<const AffineMap<double, Dim, Dim>*>& child) {
  std::vector<HangingFacet> out;
  if constexpr (Dim >= 2) {
    using Xi = Eigen::Matrix<double, Dim, 1>;
    constexpr int F = Dim - 1;
    const auto& lifted = containers[static_cast<std::size_t>(F)];
    // Source facets where the result may hang: those of refined and kept cells, and those of hanging facets
    std::vector<char> candidate(static_cast<std::size_t>(source.num_entities(F)), 0);
    const auto frame = [&lifted](Index f) {
      const auto found = lifted.find(f);
      return found != lifted.end() && found->second.dim == F ? found->second.entity : f;
    };
    bool any = false;
    for (Index f = 0; f < source.num_entities(F); ++f) {
      bool refined = false;
      bool kept = false;
      for (const CellEntity& owner : source.entity_cells(F, f))
        (marked[static_cast<std::size_t>(owner.cell)] ? refined : kept) = true;
      if (refined && kept) {
        candidate[static_cast<std::size_t>(frame(f))] = 1;
        any = true;
      }
    }
    for (const auto& entry : lifted)
      if (entry.second.dim == F) {
        candidate[static_cast<std::size_t>(entry.second.entity)] = 1;
        any = true;
      }
    if (!any) return out;

    struct Member {
      Index facet;
      Index cell;
      int local;
      Shape shape;
      Affine map;  ///< local coordinates of the facet in `cell` -> reference orientation of the source facet
    };
    std::unordered_map<Index, std::vector<Member>> groups;
    for (Index phi = 0; phi < result.num_entities(F); ++phi) {
      const CellEntity owner = result.entity_cells(F, phi)[0];
      const Index p = parent[static_cast<std::size_t>(owner.cell)];
      const ReferenceElement<double, Dim>& reference = reference_element<double, Dim>(result.cell_shape(owner.cell));
      Affine to_parent = identity_map(Dim);
      int index = owner.entity;
      if (const AffineMap<double, Dim, Dim>* map = child[static_cast<std::size_t>(owner.cell)]) {
        Xi center = Xi::Zero();
        int count = 0;
        for (int v : reference.entity_vertices(F, owner.entity)) {
          center += reference.vertices().col(v);
          ++count;
        }
        const Location location = locate<Dim>(source.cell_shape(p), Xi(map->origin + map->jacobian * (center / count)));
        if (location.dim != F) continue;  // inside the parent
        index = location.index;
        to_parent = to_affine(*map);
      }
      const Index facet = source.cell_entities(p, F)[index];
      const auto found = lifted.find(facet);
      const bool inside = found != lifted.end() && found->second.dim == F;
      const Index coarse = inside ? found->second.entity : facet;
      if (!candidate[static_cast<std::size_t>(coarse)]) continue;
      Affine map = left_inverse(entity_frame(source, p, F, index))
                       .after(to_parent)
                       .after(to_affine(reference.template entity_map<F>(owner.entity)));
      if (inside) map = found->second.map.after(map);
      groups[coarse].push_back(Member{phi, owner.cell, owner.entity, reference.entity_shape(F, owner.entity), std::move(map)});
    }
    for (const auto& group : groups) {
      const std::vector<Member>& members = group.second;
      if (members.size() < 2) continue;
      for (const Member& coarse : members)
        for (const Member& fine : members) {
          if (coarse.facet == fine.facet || scale(coarse.map) < 1.5 * scale(fine.map) ||
              !contains(coarse.shape, coarse.map, fine.shape, fine.map))
            continue;
          const Affine relative = left_inverse(coarse.map).after(fine.map);
          HangingFacet facet;
          facet.coarse = facet_vertices(result, coarse.cell, coarse.local);
          facet.fine = facet_vertices(result, fine.cell, fine.local);
          facet.depth = depth_of(coarse.shape, relative);
          for (int a = 0; a < F; ++a) {
            facet.origin[static_cast<std::size_t>(a)] = relative.origin(a);
            for (int b = 0; b < F; ++b) facet.jacobian[static_cast<std::size_t>(a + F * b)] = relative.jacobian(a, b);
          }
          out.push_back(facet);
        }
    }
  } else {
    (void)source;
    (void)containers;
    (void)marked;
    (void)result;
    (void)parent;
    (void)child;
  }
  return out;
}

// --- pieces of a cell ---

/// Ways of cutting a cell (the patterns of Refiner::split):
/// - 0, 1, 2: its 2^Dim children (tetrahedra: inner octahedron cut along the diagonal of that variant of child_maps);
/// - bisected + mask (triangles): newest-vertex bisection, bit e of the mask set if local edge e is split (edge 0, the
///   refinement edge opposite vertex 0, is split whenever another one is);
/// - fan + mask (quadrangles): triangles around the middle, one per piece of the boundary, bit e set if local edge e is
///   split.
constexpr int bisected = 8;
constexpr int fan = 16;

/// Kind and map in the parent of each piece of a cell.
template <int Dim>
struct Pieces {
  std::vector<ElementKey> keys;
  std::vector<AffineMap<double, Dim, Dim>> maps;
};

/// Map of the triangle (a, b, c) of the reference coordinates of a parent.
inline AffineMap<double, 2, 2> triangle_map(const Eigen::Vector2d& a, const Eigen::Vector2d& b, const Eigen::Vector2d& c) {
  AffineMap<double, 2, 2> map;
  map.origin = a;
  map.jacobian.col(0) = b - a;
  map.jacobian.col(1) = c - a;
  return map;
}

/// Kind of the triangles that close a quadrangle: Lagrange, of its largest order, with the nodes of triangles.
inline ElementKey fan_key(const ElementKey& quadrangle) {
  const int order = std::max(quadrangle.orders[0], quadrangle.orders[1]);
  return normalize(ElementKey{Family::Lagrange, Shape::triangle, order, {}});
}

template <int Dim>
Pieces<Dim> pieces_of(const ElementKey& key, int pattern) {
  Pieces<Dim> out;
  if (pattern < bisected) {
    out.maps = child_maps<Dim>(key.shape, pattern);
    out.keys.assign(out.maps.size(), key);
    // Pyramids: the last 4 children are tetrahedra, Lagrange of the same order.
    if (key.shape == Shape::pyramid)
      for (std::size_t k = 6; k < out.keys.size(); ++k)
        out.keys[k] = normalize(ElementKey{Family::Lagrange, Shape::tetrahedron, key.orders, {}});
    return out;
  }
  if constexpr (Dim == 2) {
    using P = Eigen::Vector2d;
    const int mask = pattern & (fan - 1);
    if (pattern < fan) {
      // Bisection of the triangle (a, b, c) at the middle m of its refinement edge (b, c): (m, a, b) and (m, c, a),
      // the new node becoming vertex 0. The first child is bisected along edge 2 of the parent, the second along edge 1.
      const P v0(0, 0), v1(1, 0), v2(0, 1), m(0.5, 0.5), m01(0.5, 0), m02(0, 0.5);
      if (mask & 4) {
        out.maps.push_back(triangle_map(m01, m, v0));
        out.maps.push_back(triangle_map(m01, v1, m));
      } else {
        out.maps.push_back(triangle_map(m, v0, v1));
      }
      if (mask & 2) {
        out.maps.push_back(triangle_map(m02, m, v2));
        out.maps.push_back(triangle_map(m02, v0, m));
      } else {
        out.maps.push_back(triangle_map(m, v2, v0));
      }
      out.keys.assign(out.maps.size(), key);
    } else {
      // The boundary of the quadrangle counterclockwise: edges 0 (v0 -> v1), 3 (v1 -> v2), 1 (v2 -> v3) and 2 (v3 -> v0);
      // the middle is vertex 0 of each triangle, whose refinement edge is a piece of the boundary
      const std::array<P, 4> corners{{P(0, 0), P(1, 0), P(1, 1), P(0, 1)}};
      const std::array<int, 4> sides{{0, 3, 1, 2}};
      const P middle(0.5, 0.5);
      for (std::size_t s = 0; s < 4; ++s) {
        const P& a = corners[s];
        const P& b = corners[(s + 1) % 4];
        if (mask & (1 << sides[s])) {
          const P half = (a + b) / 2;
          out.maps.push_back(triangle_map(middle, a, half));
          out.maps.push_back(triangle_map(middle, half, b));
        } else {
          out.maps.push_back(triangle_map(middle, a, b));
        }
      }
      out.keys.assign(out.maps.size(), fan_key(key));
    }
  }
  return out;
}

/// Builds a refined mesh: each source cell, in order, kept or replaced by pieces whose nodes are placed by the map of
/// the cell and shared through their place in the source (see place).
template <class T, int Dim, int SpaceDim>
class Refiner {
 public:
  using Xi = Eigen::Matrix<double, Dim, 1>;
  using ChildMap = AffineMap<double, Dim, Dim>;

  Refiner(const Mesh<T, Dim, SpaceDim>& mesh, const Containers& containers) : mesh_(mesh), containers_(containers) {
    const Index n = mesh.num_cells();
    kind_of_.resize(static_cast<std::size_t>(n));
    for (Index c = 0; c < n; ++c) {
      const ElementKey& key = mesh.cell_key(c);
      std::size_t k = 0;
      while (k < kinds_.size() && kinds_[k].key != key) ++k;
      kind_of_[static_cast<std::size_t>(c)] = static_cast<int>(k);
      if (k == kinds_.size()) kinds_.push_back(Kind{key, c, {}});
    }
    // The nodes of the source, by place (the nodes hanging on a coarse entity are found at their place in it)
    for (Index c = 0; c < n; ++c) {
      const std::vector<Xi>& dofs = dof_points(mesh.cell_key(c));
      const Span<Index> nodes = mesh.cell_nodes(c);
      for (std::size_t j = 0; j < dofs.size(); ++j)
        node_of_.emplace(node_key(place(mesh, c, dofs[j], containers)), nodes[static_cast<Index>(j)]);
    }
  }
  Refiner(const Refiner&) = delete;
  Refiner& operator=(const Refiner&) = delete;

  /// Keeps a cell as it is.
  void keep(Index c) {
    const Span<Index> nodes = mesh_.cell_nodes(c);
    cells_.add(mesh_.cell_key(c), nodes.begin(), nodes.end(), mesh_.colors(Dim)[static_cast<std::size_t>(c)]);
    out_.parent.push_back(c);
    out_.child.push_back(AffineMap<T, Dim, Dim>{Eigen::Matrix<T, Dim, 1>::Zero(), Eigen::Matrix<T, Dim, Dim>::Identity()});
    child_.push_back(nullptr);
  }

  /// Replaces a cell by its pieces of a pattern (cached per kind of cells and pattern).
  void split(Index c, int pattern) {
    const int kind = kind_of_[static_cast<std::size_t>(c)];
    auto found = cuttings_.find({kind, pattern});
    if (found == cuttings_.end())
      found = cuttings_.emplace(std::make_pair(kind, pattern), make_cutting(kind, pieces_of<Dim>(kinds_[static_cast<std::size_t>(kind)].key, pattern))).first;
    emit(c, found->second);
  }

  /// Replaces a cell by given pieces.
  void split(Index c, Pieces<Dim> pieces) {
    extra_.push_back(make_cutting(kind_of_[static_cast<std::size_t>(c)], std::move(pieces)));
    emit(c, extra_.back());
  }

  /// Pattern of the 2^Dim children of a cell: for a tetrahedron, the shortest of the 3 diagonals of its inner
  /// octahedron, measured between the images of the middles of opposite edges; 0 otherwise.
  int children_pattern(Index c) {
    if constexpr (Dim == 3) {
      if (mesh_.cell_shape(c) != Shape::tetrahedron) return 0;
      Kind& kind = kinds_[static_cast<std::size_t>(kind_of_[static_cast<std::size_t>(c)])];
      if (kind.middles.size() == 0) {
        static constexpr int ends[6][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}, {0, 3}, {1, 2}};
        const PointMatrix<T, 3>& corners = reference_element<T, 3>(Shape::tetrahedron).vertices();
        PointMatrix<T, 3> middles(3, 6);
        for (int m = 0; m < 6; ++m) middles.col(m) = (corners.col(ends[m][0]) + corners.col(ends[m][1])) / T(2);
        kind.middles = mesh_.cell_element(c).bf(middles);
      }
      const Span<Index> source = mesh_.cell_nodes(c);
      X_.resize(SpaceDim, source.size());
      for (Index k = 0; k < source.size(); ++k) X_.col(k) = mesh_.nodes().col(source[k]);
      const Matrix<T> middles = X_ * kind.middles;
      int cut = 0;
      T shortest = (middles.col(0) - middles.col(1)).norm();
      for (int v = 1; v < 3; ++v) {
        const T length = (middles.col(2 * v) - middles.col(2 * v + 1)).norm();
        if (length < shortest) {
          shortest = length;
          cut = v;
        }
      }
      return cut;
    } else {
      (void)c;
      return 0;
    }
  }

  /// The refined mesh, its colours and names, and the hierarchy.
  Refinement<T, Dim, SpaceDim> finish() {
    const Index num_source = mesh_.num_nodes();
    const auto num_new = static_cast<Index>(created_.size() / SpaceDim);
    PointMatrix<T, SpaceDim> all(SpaceDim, static_cast<Eigen::Index>(num_source + num_new));
    all.leftCols(num_source) = mesh_.nodes();
    for (Index i = 0; i < num_new; ++i)
      for (int a = 0; a < SpaceDim; ++a) all(a, num_source + i) = created_[static_cast<std::size_t>(i * SpaceDim + a)];
    Refinement<T, Dim, SpaceDim> out = std::move(out_);
    out.mesh = Mesh<T, Dim, SpaceDim>(std::move(all));
    add_new_cells(out.mesh, cells_, {});

    // Colours: those of the source nodes; the edges and faces in a coloured source edge or face take its colour
    {
      Eigen::Ref<Eigen::VectorXi> to = out.mesh.colors(0);
      const std::vector<int>& from = mesh_.colors(0);
      for (Index i = 0; i < num_source; ++i) to[i] = from[static_cast<std::size_t>(i)];
    }
    for (int d = 1; d < Dim; ++d) {
      const std::vector<int>& from = mesh_.colors(d);
      if (!any_color(from)) continue;
      Eigen::Ref<Eigen::VectorXi> to = out.mesh.colors(d);
      for (Index e = 0; e < out.mesh.num_entities(d); ++e) {
        const CellEntity owner = out.mesh.entity_cells(d, e)[0];
        const Index c = out.parent[static_cast<std::size_t>(owner.cell)];
        const ReferenceElement<double, Dim>& own = reference_element<double, Dim>(out.mesh.cell_shape(owner.cell));
        Xi center = Xi::Zero();
        int count = 0;
        for (int v : own.entity_vertices(d, owner.entity)) {
          center += own.vertices().col(v);
          ++count;
        }
        center /= count;
        if (const ChildMap* map = child_[static_cast<std::size_t>(owner.cell)]) center = map->origin + map->jacobian * center;
        const Location location = locate<Dim>(mesh_.cell_shape(c), center);
        if (location.dim == d) to[e] = from[static_cast<std::size_t>(mesh_.cell_entities(c, d)[location.index])];
      }
    }
    for (int d = 0; d <= Dim; ++d) out.mesh.color_names(d) = mesh_.color_names(d);
    return out;
  }

  /// Map of each new cell in its parent, null for a kept cell (valid while the refiner lives).
  const std::vector<const ChildMap*>& maps() const noexcept { return child_; }

 private:
  struct Kind {
    ElementKey key;
    Index first;        ///< a cell of this kind
    Matrix<T> middles;  ///< tetrahedra: basis at the middles of the edges (0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)
  };
  /// The pieces of a cell, the reference points of their nodes in the parent (piece after piece) and the basis of the
  /// parent there.
  struct Cutting {
    Pieces<Dim> pieces;
    std::vector<std::size_t> offsets;
    std::vector<Xi> points;
    Matrix<T> basis;
  };

  const std::vector<Xi>& dof_points(const ElementKey& key) {
    auto found = dofs_.find(key);
    if (found == dofs_.end()) {
      const ScalarElement<double, Dim> element(key);
      std::vector<Xi> points;
      for (Eigen::Index j = 0; j < element.dof_points().cols(); ++j) points.push_back(element.dof_points().col(j));
      found = dofs_.emplace(key, std::move(points)).first;
    }
    return found->second;
  }

  Cutting make_cutting(int kind, Pieces<Dim> pieces) {
    Cutting cutting{std::move(pieces), {0}, {}, {}};
    for (std::size_t k = 0; k < cutting.pieces.maps.size(); ++k) {
      const ChildMap& map = cutting.pieces.maps[k];
      for (const Xi& dof : dof_points(cutting.pieces.keys[k])) cutting.points.push_back(map.origin + map.jacobian * dof);
      cutting.offsets.push_back(cutting.points.size());
    }
    PointMatrix<T, Dim> points(Dim, static_cast<Eigen::Index>(cutting.points.size()));
    for (std::size_t p = 0; p < cutting.points.size(); ++p)
      points.col(static_cast<Eigen::Index>(p)) = cutting.points[p].template cast<T>();
    cutting.basis = mesh_.cell_element(kinds_[static_cast<std::size_t>(kind)].first).bf(points);
    return cutting;
  }

  /// Adds the pieces of a cell, their new nodes placed by its map.
  void emit(Index c, const Cutting& cutting) {
    const Span<Index> source = mesh_.cell_nodes(c);
    X_.resize(SpaceDim, source.size());
    for (Index k = 0; k < source.size(); ++k) X_.col(k) = mesh_.nodes().col(source[k]);
    x_ = X_ * cutting.basis;
    const Index first_new = mesh_.num_nodes();
    for (std::size_t k = 0; k < cutting.pieces.maps.size(); ++k) {
      nodes_.clear();
      for (std::size_t p = cutting.offsets[k]; p < cutting.offsets[k + 1]; ++p) {
        const auto inserted = node_of_.try_emplace(node_key(place(mesh_, c, cutting.points[p], containers_)),
                                                   first_new + static_cast<Index>(created_.size() / SpaceDim));
        if (inserted.second)
          for (int a = 0; a < SpaceDim; ++a) created_.push_back(x_(a, static_cast<Eigen::Index>(p)));
        nodes_.push_back(inserted.first->second);
      }
      cells_.add(cutting.pieces.keys[k], nodes_.begin(), nodes_.end(), mesh_.colors(Dim)[static_cast<std::size_t>(c)]);
      const ChildMap& map = cutting.pieces.maps[k];
      out_.parent.push_back(c);
      out_.child.push_back(AffineMap<T, Dim, Dim>{map.origin.template cast<T>(), map.jacobian.template cast<T>()});
      child_.push_back(&map);
    }
  }

  const Mesh<T, Dim, SpaceDim>& mesh_;
  const Containers& containers_;
  std::vector<Kind> kinds_;
  std::vector<int> kind_of_;
  std::unordered_map<ElementKey, std::vector<Xi>> dofs_;
  std::map<std::pair<int, int>, Cutting> cuttings_;  // node-based: the maps of the pieces stay in place
  std::deque<Cutting> extra_;                         // likewise, for the pieces given cell by cell
  std::unordered_map<NodeKey, Index, NodeKeyHash> node_of_;
  std::vector<T> created_;  ///< coordinates of the new nodes
  NewCells cells_;
  Refinement<T, Dim, SpaceDim> out_;
  std::vector<const ChildMap*> child_;
  Matrix<T> X_, x_;
  std::vector<Index> nodes_;
};

/// Refinement of the marked cells into the 2^Dim children of refine(mesh), the other cells kept; the hanging facets
/// of the result are recorded.
template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine_marked(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<char>& marked,
                                           const Containers& containers) {
  if constexpr (Dim == 0) {
    (void)marked;
    (void)containers;
    Refinement<T, Dim, SpaceDim> out;
    out.mesh = mesh.clone();
    out.parent.resize(static_cast<std::size_t>(mesh.num_cells()));
    std::iota(out.parent.begin(), out.parent.end(), Index(0));
    out.child.assign(static_cast<std::size_t>(mesh.num_cells()), AffineMap<T, 0, 0>{});
    return out;
  } else {
    Refiner<T, Dim, SpaceDim> refiner(mesh, containers);
    for (Index c = 0; c < mesh.num_cells(); ++c)
      if (marked[static_cast<std::size_t>(c)])
        refiner.split(c, refiner.children_pattern(c));
      else
        refiner.keep(c);
    Refinement<T, Dim, SpaceDim> out = refiner.finish();
    std::vector<HangingFacet> hanging = hanging_facets(mesh, containers, marked, out.mesh, out.parent, refiner.maps());
    if (!hanging.empty()) MeshAccess::set_hanging(out.mesh, std::move(hanging));
    return out;
  }
}

// --- conforming refinement of tetrahedra (Arnold, Mukherjee and Pouly, SIAM J. Sci. Comput. 22, 2000) ---

/// A tetrahedron during bisection: its source cell; its vertices, in an order positively oriented in the source cell,
/// as vertex numbers (the source nodes, then the new middles) and as reference points of the source cell; its marks in
/// local numbers (the refinement edge, the marked edge of the face opposite each vertex, the flag); its children.
struct MarkedTetrahedron {
  Index source = 0;
  std::array<Index, 4> v{};
  std::array<Eigen::Vector3d, 4> xi{};
  std::array<int, 2> refinement{};
  std::array<std::array<int, 2>, 4> faces{};
  bool flag = false;
  std::array<int, 2> children{{-1, -1}};
};

/// An edge by its two vertex numbers, the smaller first.
using EdgeVertices = std::pair<Index, Index>;
struct EdgeVerticesHash {
  std::size_t operator()(const EdgeVertices& e) const noexcept {
    return std::hash<long long>()(static_cast<long long>(e.first) * 1000003LL ^ static_cast<long long>(e.second));
  }
};
inline EdgeVertices edge_of(Index a, Index b) { return a < b ? EdgeVertices{a, b} : EdgeVertices{b, a}; }

/// The local edges of a tetrahedron.
constexpr int tetrahedron_edges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

inline bool same_edge(const std::array<int, 2>& e, int i, int j) {
  return (e[0] == i && e[1] == j) || (e[0] == j && e[1] == i);
}

/// Initial marking of a tetrahedron whose vertices are nodes: the edges strictly ordered by length, then by their node
/// numbers (the smaller pair first), the largest edge as refinement edge and the largest edge of each face as its
/// marked edge, no flag. The same order everywhere makes the marks of a shared face agree.
template <class T, int SpaceDim>
void initial_marks(const PointMatrix<T, SpaceDim>& nodes, MarkedTetrahedron& t) {
  struct Candidate {
    T length;
    EdgeVertices ends;
    std::array<int, 2> local;
  };
  const auto candidate = [&](int i, int j) {
    return Candidate{(nodes.col(t.v[static_cast<std::size_t>(i)]) - nodes.col(t.v[static_cast<std::size_t>(j)])).norm(),
                     edge_of(t.v[static_cast<std::size_t>(i)], t.v[static_cast<std::size_t>(j)]), {{i, j}}};
  };
  const auto better = [](const Candidate& a, const Candidate& b) {
    return a.length > b.length || (a.length == b.length && a.ends < b.ends);
  };
  Candidate best = candidate(0, 1);
  for (const auto& e : tetrahedron_edges) {
    const Candidate c = candidate(e[0], e[1]);
    if (better(c, best)) best = c;
  }
  t.refinement = best.local;
  for (int k = 0; k < 4; ++k) {
    bool first = true;
    Candidate face{};
    for (const auto& e : tetrahedron_edges) {
      if (e[0] == k || e[1] == k) continue;
      const Candidate c = candidate(e[0], e[1]);
      if (first || better(c, face)) face = c;
      first = false;
    }
    t.faces[static_cast<std::size_t>(k)] = face.local;
  }
  t.flag = false;
}

/// Marks of a tetrahedron from those stored in the mesh; false if they do not fit its vertices.
inline bool stored_marks(const TetrahedronMarks& marks, MarkedTetrahedron& t) {
  const auto local = [&t](Index node) {
    for (int k = 0; k < 4; ++k)
      if (t.v[static_cast<std::size_t>(k)] == node) return k;
    return -1;
  };
  const int r0 = local(marks.refinement[0]), r1 = local(marks.refinement[1]);
  if (r0 < 0 || r1 < 0 || r0 == r1) return false;
  t.refinement = {{r0, r1}};
  for (std::size_t j = 0; j < 4; ++j) {
    const int k = local(marks.vertices[j]);
    const int e0 = local(marks.faces[j][0]), e1 = local(marks.faces[j][1]);
    if (k < 0 || e0 < 0 || e1 < 0 || e0 == e1 || e0 == k || e1 == k) return false;
    t.faces[static_cast<std::size_t>(k)] = {{e0, e1}};
  }
  // The refinement edge is the marked edge of the two faces that contain it
  for (int k = 0; k < 4; ++k)
    if (k != r0 && k != r1 && !same_edge(t.faces[static_cast<std::size_t>(k)], r0, r1)) return false;
  t.flag = marks.flag;
  return true;
}

/// True if a marked tetrahedron is planar (its marked edges in one face): with a and b the ends of the refinement edge,
/// the faces opposite b and a mark (a, x) and (b, x) for the same vertex x, returned in `common`.
inline bool planar(const MarkedTetrahedron& t, int& common) {
  const int a = t.refinement[0], b = t.refinement[1];
  for (int x = 0; x < 4; ++x)
    if (x != a && x != b && same_edge(t.faces[static_cast<std::size_t>(b)], a, x) &&
        same_edge(t.faces[static_cast<std::size_t>(a)], b, x)) {
      common = x;
      return true;
    }
  return false;
}

/// BisectTet: the two children of a marked tetrahedron, cut at the middle m (vertex number and reference point) of its
/// refinement edge (a, b), the first keeping the end with the smaller vertex number. Each child takes the place of the
/// parent in its vertex order, m replacing the end it does not keep, so it stays positively oriented. Its marks: the
/// face it inherits keeps its marked edge, which is its refinement edge; its two cut faces mark the edge opposite m;
/// the new face (m, c, d) marks (m, x) if the parent is planar and flagged, (c, d) otherwise; the flag is set if and
/// only if the parent is planar and not flagged.
inline std::array<MarkedTetrahedron, 2> bisect(const MarkedTetrahedron& t, Index m, const Eigen::Vector3d& xm) {
  int a = t.refinement[0], b = t.refinement[1];
  if (t.v[static_cast<std::size_t>(a)] > t.v[static_cast<std::size_t>(b)]) std::swap(a, b);
  int c = -1, d = -1;
  for (int k = 0; k < 4; ++k)
    if (k != a && k != b) (c < 0 ? c : d) = k;
  int x = -1;
  const bool is_planar = planar(t, x);
  const bool flagged = is_planar && t.flag;
  const auto ua = static_cast<std::size_t>(a), ub = static_cast<std::size_t>(b);
  const auto uc = static_cast<std::size_t>(c), ud = static_cast<std::size_t>(d);
  std::array<MarkedTetrahedron, 2> out{{t, t}};
  for (MarkedTetrahedron& child : out) {
    child.flag = is_planar && !t.flag;
    child.children = {{-1, -1}};
  }
  MarkedTetrahedron& first = out[0];  // keeps a; m in the place of b
  first.v[ub] = m;
  first.xi[ub] = xm;
  first.refinement = t.faces[ub];  // inherited face (a, c, d)
  first.faces[ua] = flagged ? std::array<int, 2>{{b, x}} : std::array<int, 2>{{c, d}};  // new face (m, c, d)
  first.faces[uc] = {{a, d}};  // cut face (a, m, d)
  first.faces[ud] = {{a, c}};  // cut face (a, m, c)
  MarkedTetrahedron& second = out[1];  // keeps b; m in the place of a
  second.v[ua] = m;
  second.xi[ua] = xm;
  second.refinement = t.faces[ua];  // inherited face (b, c, d)
  second.faces[ub] = flagged ? std::array<int, 2>{{a, x}} : std::array<int, 2>{{c, d}};  // new face (m, c, d)
  second.faces[uc] = {{b, d}};  // cut face (m, b, d)
  second.faces[ud] = {{b, c}};  // cut face (m, b, c)
  return out;
}

/// Conforming refinement of a mesh of tetrahedra (LocalRefine of Arnold, Mukherjee and Pouly): the listed tetrahedra
/// are bisected 3 times, then every tetrahedron with a split edge is bisected, until none is left. The marks come from
/// the mesh, or from the initial marking if a tetrahedron has none or the stored ones disagree on a face.
template <class T, int SpaceDim>
Refinement<T, 3, SpaceDim> refine_tetrahedra(const Mesh<T, 3, SpaceDim>& mesh, const std::vector<char>& marked) {
  const Index n = mesh.num_cells();
  for (Index c = 0; c < n; ++c)
    if (marked[static_cast<std::size_t>(c)] && mesh.cell_shape(c) != Shape::tetrahedron)
      invalid_argument("refine: conforming refinement of hexahedra is not available (use Conformity::non_conforming)");

  // The tetrahedra of the source with their marks
  std::map<std::array<Index, 4>, const TetrahedronMarks*> stored;
  for (const TetrahedronMarks& marks : MeshAccess::marks(mesh)) {
    std::array<Index, 4> key = marks.vertices;
    std::sort(key.begin(), key.end());
    stored.emplace(key, &marks);
  }
  const ReferenceElement<double, 3>& reference = reference_element<double, 3>(Shape::tetrahedron);
  std::vector<MarkedTetrahedron> tets;
  std::vector<int> root(static_cast<std::size_t>(n), -1);
  bool complete = true;
  for (Index c = 0; c < n; ++c) {
    if (mesh.cell_shape(c) != Shape::tetrahedron) continue;
    MarkedTetrahedron t;
    t.source = c;
    const ScalarElement<T, 3>& element = mesh.cell_element(c);
    const Span<Index> nodes = mesh.cell_nodes(c);
    for (int k = 0; k < 4; ++k) {
      t.v[static_cast<std::size_t>(k)] = nodes[element.entity_dofs(0, k)[0]];
      t.xi[static_cast<std::size_t>(k)] = reference.vertices().col(k);
    }
    std::array<Index, 4> key = t.v;
    std::sort(key.begin(), key.end());
    const auto found = stored.find(key);
    if (found == stored.end() || !stored_marks(*found->second, t)) complete = false;
    root[static_cast<std::size_t>(c)] = static_cast<int>(tets.size());
    tets.push_back(t);
  }
  if (complete) {  // the marks of a shared face must agree
    std::map<std::array<Index, 3>, EdgeVertices> face_marks;
    for (const MarkedTetrahedron& t : tets) {
      for (int k = 0; k < 4 && complete; ++k) {
        std::array<Index, 3> face{};
        std::size_t j = 0;
        for (int i = 0; i < 4; ++i)
          if (i != k) face[j++] = t.v[static_cast<std::size_t>(i)];
        std::sort(face.begin(), face.end());
        const auto& e = t.faces[static_cast<std::size_t>(k)];
        const EdgeVertices mark = edge_of(t.v[static_cast<std::size_t>(e[0])], t.v[static_cast<std::size_t>(e[1])]);
        const auto inserted = face_marks.emplace(face, mark);
        complete = inserted.second || inserted.first->second == mark;
      }
    }
  }
  if (!complete)
    for (MarkedTetrahedron& t : tets) initial_marks(mesh.nodes(), t);

  // Bisection: the middles get vertex numbers after the nodes, by place (as the nodes of the result)
  const Containers none;
  std::unordered_map<NodeKey, Index, NodeKeyHash> middle_of;
  Index next_vertex = mesh.num_nodes();
  std::unordered_map<EdgeVertices, Index, EdgeVerticesHash> split;  // the middle of each split edge
  std::unordered_map<EdgeVertices, std::vector<int>, EdgeVerticesHash> on_edge;  // the tetrahedra on each edge
  std::vector<int> queue;
  const auto attach = [&](int i) {
    for (const auto& e : tetrahedron_edges)
      on_edge[edge_of(tets[static_cast<std::size_t>(i)].v[static_cast<std::size_t>(e[0])],
                      tets[static_cast<std::size_t>(i)].v[static_cast<std::size_t>(e[1])])]
          .push_back(i);
  };
  for (int i = 0; i < static_cast<int>(tets.size()); ++i) attach(i);
  const std::size_t limit = 1000 * tets.size() + 1000;
  const auto bisect_one = [&](int i) {
    const MarkedTetrahedron t = tets[static_cast<std::size_t>(i)];  // a copy: tets grows
    const auto a = static_cast<std::size_t>(t.refinement[0]), b = static_cast<std::size_t>(t.refinement[1]);
    const Eigen::Vector3d xm = (t.xi[a] + t.xi[b]) / 2;
    const Index m = middle_of.try_emplace(node_key(place(mesh, t.source, xm, none)), next_vertex).first->second;
    if (m == next_vertex) ++next_vertex;
    const EdgeVertices edge = edge_of(t.v[a], t.v[b]);
    const bool fresh = split.emplace(edge, m).second;
    const std::array<MarkedTetrahedron, 2> children = bisect(t, m, xm);
    for (std::size_t k = 0; k < 2; ++k) {
      const auto child = static_cast<int>(tets.size());
      tets[static_cast<std::size_t>(i)].children[k] = child;
      tets.push_back(children[k]);
      attach(child);
      queue.push_back(child);
    }
    if (tets.size() > limit) throw std::logic_error("fe internal error: refine: the bisection of the tetrahedra does not end");
    if (fresh)
      for (int j : on_edge[edge])
        if (tets[static_cast<std::size_t>(j)].children[0] < 0) queue.push_back(j);
  };
  const auto has_split_edge = [&](int i) {
    const MarkedTetrahedron& t = tets[static_cast<std::size_t>(i)];
    for (const auto& e : tetrahedron_edges)
      if (split.count(edge_of(t.v[static_cast<std::size_t>(e[0])], t.v[static_cast<std::size_t>(e[1])])) > 0) return true;
    return false;
  };
  // The listed tetrahedra: 3 generations, which split their 6 edges
  for (Index c = 0; c < n; ++c) {
    if (!marked[static_cast<std::size_t>(c)]) continue;
    std::vector<int> generation{root[static_cast<std::size_t>(c)]};
    for (int level = 0; level < 3; ++level) {
      std::vector<int> next;
      for (int i : generation) {
        if (tets[static_cast<std::size_t>(i)].children[0] < 0) bisect_one(i);
        for (int child : tets[static_cast<std::size_t>(i)].children) next.push_back(child);
      }
      generation = std::move(next);
    }
  }
  // RefineToConformity: every tetrahedron with a split edge
  while (!queue.empty()) {
    const int i = queue.back();
    queue.pop_back();
    if (tets[static_cast<std::size_t>(i)].children[0] < 0 && has_split_edge(i)) bisect_one(i);
  }
  for (Index c = 0; c < n; ++c) {
    if (mesh.cell_shape(c) != Shape::hexahedron) continue;
    const ScalarElement<T, 3>& element = mesh.cell_element(c);
    const Span<Index> nodes = mesh.cell_nodes(c);
    for (int e = 0; e < 12; ++e) {
      const Indices ends = reference_element<double, 3>(Shape::hexahedron).entity_vertices(1, e);
      if (split.count(edge_of(nodes[element.entity_dofs(0, ends[0])[0]], nodes[element.entity_dofs(0, ends[1])[0]])) > 0)
        invalid_argument("refine: the conforming refinement of the tetrahedra reaches hexahedron " + std::to_string(c) +
                         " (use Conformity::non_conforming)");
    }
  }

  // The result: each source tetrahedron replaced by its leaves, in depth-first order
  Refiner<T, 3, SpaceDim> refiner(mesh, none);
  std::vector<int> made;  // the marked tetrahedron of each new cell, -1 for other cells
  for (Index c = 0; c < n; ++c) {
    const int r = root[static_cast<std::size_t>(c)];
    if (r < 0 || tets[static_cast<std::size_t>(r)].children[0] < 0) {
      refiner.keep(c);
      made.push_back(r);
      continue;
    }
    Pieces<3> pieces;
    std::vector<int> stack{r};
    while (!stack.empty()) {
      const int i = stack.back();
      stack.pop_back();
      const MarkedTetrahedron& t = tets[static_cast<std::size_t>(i)];
      if (t.children[0] >= 0) {
        stack.push_back(t.children[1]);
        stack.push_back(t.children[0]);
        continue;
      }
      AffineMap<double, 3, 3> map;
      map.origin = t.xi[0];
      for (int a = 0; a < 3; ++a) map.jacobian.col(a) = t.xi[static_cast<std::size_t>(a) + 1] - t.xi[0];
      pieces.maps.push_back(map);
      pieces.keys.push_back(mesh.cell_key(c));
      made.push_back(i);
    }
    refiner.split(c, std::move(pieces));
  }
  Refinement<T, 3, SpaceDim> out = refiner.finish();
  std::vector<TetrahedronMarks> marks;
  for (Index k = 0; k < out.mesh.num_cells(); ++k) {
    const int i = made[static_cast<std::size_t>(k)];
    if (i < 0) continue;
    const MarkedTetrahedron& t = tets[static_cast<std::size_t>(i)];
    const ScalarElement<T, 3>& element = out.mesh.cell_element(k);
    const Span<Index> nodes = out.mesh.cell_nodes(k);
    TetrahedronMarks record;
    for (int v = 0; v < 4; ++v) record.vertices[static_cast<std::size_t>(v)] = nodes[element.entity_dofs(0, v)[0]];
    const auto node = [&record](int local) { return record.vertices[static_cast<std::size_t>(local)]; };
    record.refinement = {{node(t.refinement[0]), node(t.refinement[1])}};
    for (std::size_t f = 0; f < 4; ++f) record.faces[f] = {{node(t.faces[f][0]), node(t.faces[f][1])}};
    record.flag = t.flag;
    marks.push_back(record);
  }
  MeshAccess::set_marks(out.mesh, std::move(marks));
  return out;
}

/// Conforming refinement of the marked cells: lines are halved; triangles are bisected (newest-vertex bisection, the
/// refinement edge opposite vertex 0) and quadrangles split into 4 or closed by triangles; tetrahedra are bisected
/// (Arnold, Mukherjee and Pouly).
template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine_conforming(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<char>& marked) {
  if (!mesh.conforming())
    invalid_argument("refine: conforming refinement of a mesh with hanging facets (use Conformity::non_conforming)");
  const Containers none;
  if constexpr (Dim <= 1) {
    return refine_marked(mesh, marked, none);
  } else if constexpr (Dim == 3) {
    return refine_tetrahedra(mesh, marked);
  } else {
    // Edges to split: those of the marked cells; then, as long as a triangle has a split edge, its refinement edge
    // (edge 0, opposite vertex 0). Quadrangles stop the spreading: they are closed by triangles.
    std::vector<char> split(static_cast<std::size_t>(mesh.num_entities(1)), 0);
    std::vector<Index> queue;
    const auto mark = [&](Index e) {
      if (split[static_cast<std::size_t>(e)]) return;
      split[static_cast<std::size_t>(e)] = 1;
      queue.push_back(e);
    };
    for (Index c = 0; c < mesh.num_cells(); ++c)
      if (marked[static_cast<std::size_t>(c)])
        for (Index e : mesh.cell_entities(c, 1)) mark(e);
    while (!queue.empty()) {
      const Index e = queue.back();
      queue.pop_back();
      for (const CellEntity& owner : mesh.entity_cells(1, e))
        if (mesh.cell_shape(owner.cell) == Shape::triangle) mark(mesh.cell_entities(owner.cell, 1)[0]);
    }
    Refiner<T, Dim, SpaceDim> refiner(mesh, none);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const Span<Index> edges = mesh.cell_entities(c, 1);
      int mask = 0;
      for (Index k = 0; k < edges.size(); ++k)
        if (split[static_cast<std::size_t>(edges[k])]) mask |= 1 << k;
      if (mask == 0)
        refiner.keep(c);
      else if (mesh.cell_shape(c) == Shape::triangle)
        refiner.split(c, bisected + mask);
      else if (marked[static_cast<std::size_t>(c)] || mask == 15)
        refiner.split(c, 0);  // every edge split: the 4 children
      else
        refiner.split(c, fan + mask);
    }
    return refiner.finish();
  }
}

}  // namespace detail

template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine(const Mesh<T, Dim, SpaceDim>& mesh) {
  const std::vector<char> marked(static_cast<std::size_t>(mesh.num_cells()), 1);
  return detail::refine_marked(mesh, marked, detail::find_containers(mesh));
}

template <class T, int Dim, int SpaceDim>
Refinement<T, Dim, SpaceDim> refine(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells,
                                    Conformity conformity, int max_level_difference) {
  for (Index c = 0; c < mesh.num_cells(); ++c)
    if (mesh.cell_shape(c) == Shape::prism || mesh.cell_shape(c) == Shape::pyramid)
      detail::invalid_argument("refine: local refinement does not support prisms and pyramids, and cell " +
                               std::to_string(c) + " is a " + detail::name(mesh.cell_shape(c)) +
                               " (refine(mesh) refines them all)");
  std::vector<char> marked(static_cast<std::size_t>(mesh.num_cells()), 0);
  for (Index c : cells) {
    if (c < 0 || c >= mesh.num_cells())
      detail::invalid_argument("refine: cell " + std::to_string(c) + " does not exist (" +
                               std::to_string(mesh.num_cells()) + " cells)");
    marked[static_cast<std::size_t>(c)] = 1;
  }
  if (conformity == Conformity::conforming) return detail::refine_conforming(mesh, marked);
  const detail::Containers containers = detail::find_containers(mesh);
  if (max_level_difference >= 0) detail::balance(mesh, containers, max_level_difference, marked);
  return detail::refine_marked(mesh, marked, containers);
}

template <class T, int Dim, int SpaceDim>
Index label_longest_edges(Mesh<T, Dim, SpaceDim>& mesh) {
  if constexpr (Dim != 2) {
    (void)mesh;
    return 0;
  } else {
    // The triangles to turn by 1 and by 2 places, and for each kind the permutation of its nodes for both turns
    const auto kinds = static_cast<std::size_t>(detail::MeshAccess::num_kinds(mesh));
    std::array<std::vector<Index>, 2> turned;
    std::array<std::vector<std::vector<int>>, 2> permutations{
        {std::vector<std::vector<int>>(kinds), std::vector<std::vector<int>>(kinds)}};
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (mesh.cell_shape(c) != Shape::triangle) continue;
      const ScalarElement<T, 2>& element = mesh.cell_element(c);
      const Span<Index> nodes = mesh.cell_nodes(c);
      std::array<Index, 3> vertex{};
      for (int v = 0; v < 3; ++v) vertex[static_cast<std::size_t>(v)] = nodes[element.entity_dofs(0, v)[0]];
      // Edge k is opposite vertex k: the longest one, ties broken by the smallest node numbers
      int longest = 0;
      T best = T(-1);
      std::array<Index, 2> best_ends{};
      for (int k = 0; k < 3; ++k) {
        std::array<Index, 2> ends{
            {vertex[static_cast<std::size_t>((k + 1) % 3)], vertex[static_cast<std::size_t>((k + 2) % 3)]}};
        if (ends[0] > ends[1]) std::swap(ends[0], ends[1]);
        const T length = (mesh.nodes().col(ends[0]) - mesh.nodes().col(ends[1])).norm();
        if (length > best || (length == best && ends < best_ends)) {
          best = length;
          best_ends = ends;
          longest = k;
        }
      }
      if (longest == 0) continue;
      const auto turn = static_cast<std::size_t>(longest - 1);
      turned[turn].push_back(c);
      std::vector<int>& permutation = permutations[turn][static_cast<std::size_t>(detail::MeshAccess::kind(mesh, c))];
      if (permutation.empty()) {
        // New vertex j is old vertex j + longest (modulo 3): the map of the new reference triangle onto the old one
        const PointMatrix<T, 2>& corners = reference_element<T, 2>(Shape::triangle).vertices();
        AffineMap<T, 2, 2> map;
        map.origin = corners.col(longest);
        map.jacobian.col(0) = corners.col((longest + 1) % 3) - corners.col(longest);
        map.jacobian.col(1) = corners.col((longest + 2) % 3) - corners.col(longest);
        permutation = detail::map_permutation(element, map);
      }
    }
    for (std::size_t t = 0; t < 2; ++t)
      if (!turned[t].empty()) detail::MeshAccess::permute_cell_nodes(mesh, turned[t], permutations[t]);
    return static_cast<Index>(turned[0].size() + turned[1].size());
  }
}

}  // namespace fe
