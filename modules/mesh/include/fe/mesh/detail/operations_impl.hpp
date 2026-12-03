#pragma once
/// \file
/// Internal: the functions that build meshes from meshes (included by fe/mesh/operations.hpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/mesh/detail/node_permutations.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

/// Cells being built from the nodes of a source: the kind, the source nodes and the colour of each cell.
struct NewCells {
  std::vector<ElementKey> keys;
  std::vector<Index> offsets{0};
  std::vector<Index> nodes;
  std::vector<int> colors;

  Index size() const noexcept { return static_cast<Index>(keys.size()); }
  template <class It>
  void add(const ElementKey& key, It first, It last, int color) {
    keys.push_back(key);
    nodes.insert(nodes.end(), first, last);
    offsets.push_back(static_cast<Index>(nodes.size()));
    colors.push_back(color);
  }
};

/// Key of the point element.
inline ElementKey point_key() {
  return normalize(ElementKey{Family::Lagrange, Shape::point, 1, ElementOptions{NodeFamily::equispaced, PolynomialSpace::tensor}});
}

/// Adds the cells to a mesh, in their order, node k of a cell becoming number[k] (or k if number is empty); the runs
/// of cells of one kind are added together.
template <class T, int Dim, int SpaceDim>
void add_new_cells(Mesh<T, Dim, SpaceDim>& mesh, const NewCells& cells, const std::vector<Index>& number) {
  Index first = 0;
  while (first < cells.size()) {
    const ElementKey& key = cells.keys[static_cast<std::size_t>(first)];
    Index last = first + 1;
    while (last < cells.size() && cells.keys[static_cast<std::size_t>(last)] == key) ++last;
    const Index rows = cells.offsets[static_cast<std::size_t>(first) + 1] - cells.offsets[static_cast<std::size_t>(first)];
    IndexMatrix matrix(rows, last - first);
    for (Index c = first; c < last; ++c)
      for (Index k = 0; k < rows; ++k) {
        const Index node = cells.nodes[static_cast<std::size_t>(cells.offsets[static_cast<std::size_t>(c)] + k)];
        matrix(k, c - first) = number.empty() ? node : number[static_cast<std::size_t>(node)];
      }
    const std::vector<int> colors(cells.colors.begin() + first, cells.colors.begin() + last);
    mesh.add_cells(key, matrix, colors);
    first = last;
  }
}

/// The mesh of the cells, made of the source nodes they use, in increasing order; link_node receives the source
/// number of each node.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> mesh_of_cells(const PointMatrix<T, SpaceDim>& source_nodes, const NewCells& cells,
                                     std::vector<Index>& link_node) {
  const auto n = static_cast<Index>(source_nodes.cols());
  std::vector<char> used(static_cast<std::size_t>(n), 0);
  for (Index node : cells.nodes) used[static_cast<std::size_t>(node)] = 1;
  std::vector<Index> number(static_cast<std::size_t>(n), -1);
  link_node.clear();
  for (Index i = 0; i < n; ++i)
    if (used[static_cast<std::size_t>(i)]) {
      number[static_cast<std::size_t>(i)] = static_cast<Index>(link_node.size());
      link_node.push_back(i);
    }
  PointMatrix<T, SpaceDim> nodes(SpaceDim, static_cast<Eigen::Index>(link_node.size()));
  for (std::size_t j = 0; j < link_node.size(); ++j) nodes.col(static_cast<Eigen::Index>(j)) = source_nodes.col(link_node[j]);
  Mesh<T, Dim, SpaceDim> mesh(std::move(nodes));
  add_new_cells(mesh, cells, number);
  return mesh;
}

/// Colour of entity (d, e) of a mesh: its own, or that of its node for a vertex.
template <class T, int Dim, int SpaceDim>
int entity_color(const Mesh<T, Dim, SpaceDim>& mesh, int d, Index e) {
  if (d == 0 && Dim > 0) return mesh.colors(0)[static_cast<std::size_t>(mesh.vertex_node(e))];
  return mesh.colors(d)[static_cast<std::size_t>(e)];
}

/// Key of an entity from the node numbers of its vertices, mapped through `number` if given.
inline EntityKey entity_key(const Index* vertices, std::size_t n, const std::vector<Index>* number = nullptr) {
  EntityKey key;
  for (std::size_t k = 0; k < n; ++k)
    key.vertices[k] = number ? (*number)[static_cast<std::size_t>(vertices[k])] : vertices[k];
  std::sort(key.vertices.begin(), key.vertices.begin() + static_cast<std::ptrdiff_t>(n));
  return key;
}

/// Entities of dimension d of a mesh by their vertices.
template <class T, int Dim, int SpaceDim>
std::unordered_map<EntityKey, Index, EntityKeyHash> entities_by_vertices(const Mesh<T, Dim, SpaceDim>& mesh, int d) {
  std::unordered_map<EntityKey, Index, EntityKeyHash> map;
  map.reserve(static_cast<std::size_t>(mesh.num_entities(d)));
  for (Index e = 0; e < mesh.num_entities(d); ++e) {
    const Span<Index> vertices = mesh.entity_vertices(d, e);
    map.emplace(entity_key(vertices.begin(), static_cast<std::size_t>(vertices.size())), e);
  }
  return map;
}

/// Number in the new mesh of each source node (-1 if absent), from the source number of each new node.
inline std::vector<Index> new_numbers(const std::vector<Index>& link_node, Index num_source_nodes) {
  std::vector<Index> number(static_cast<std::size_t>(num_source_nodes), -1);
  for (std::size_t i = 0; i < link_node.size(); ++i) number[static_cast<std::size_t>(link_node[i])] = static_cast<Index>(i);
  return number;
}

/// Vertices of a facet sorted, the unused slots (-1) last.
inline std::array<Index, 4> sorted_vertices(std::array<Index, 4> vertices) {
  const auto n = std::find(vertices.begin(), vertices.end(), Index(-1)) - vertices.begin();
  std::sort(vertices.begin(), vertices.begin() + n);
  return vertices;
}

/// Adds to `mesh` the hanging facets of a source mesh that still apply: their vertices renamed by `rename` (source
/// node -> node of `mesh`, or -1 if absent), when both facets are facets of `mesh`; duplicates are skipped.
template <class T, int Dim, int SpaceDim, class Rename>
void keep_hanging(Mesh<T, Dim, SpaceDim>& mesh, const std::vector<HangingFacet>& source, Rename rename) {
  if constexpr (Dim >= 2) {
    if (source.empty()) return;
    const auto facets = entities_by_vertices(mesh, Dim - 1);
    std::vector<HangingFacet> kept = MeshAccess::hanging(mesh);
    std::set<std::pair<std::array<Index, 4>, std::array<Index, 4>>> seen;
    for (const HangingFacet& facet : kept) seen.emplace(sorted_vertices(facet.coarse), sorted_vertices(facet.fine));
    const auto present = [&](std::array<Index, 4>& vertices) {
      for (Index& v : vertices) {
        if (v < 0) break;
        v = rename(v);
        if (v < 0) return false;
      }
      EntityKey key;
      key.vertices = sorted_vertices(vertices);
      return facets.count(key) > 0;
    };
    for (HangingFacet facet : source)
      if (present(facet.coarse) && present(facet.fine) &&
          seen.emplace(sorted_vertices(facet.coarse), sorted_vertices(facet.fine)).second)
        kept.push_back(facet);
    MeshAccess::set_hanging(mesh, std::move(kept));
  } else {
    (void)mesh;
    (void)source;
    (void)rename;
  }
}

/// Adds to `mesh` the marks of the tetrahedra of a source mesh (for conforming refinement) that are still cells: their
/// nodes renamed by `rename` (source node -> node of `mesh`, or -1 if absent); duplicates are skipped.
template <class T, int Dim, int SpaceDim, class Rename>
void keep_marks(Mesh<T, Dim, SpaceDim>& mesh, const std::vector<TetrahedronMarks>& source, Rename rename) {
  if constexpr (Dim == 3) {
    if (source.empty()) return;
    const auto sorted = [](std::array<Index, 4> vertices) {
      std::sort(vertices.begin(), vertices.end());
      return vertices;
    };
    std::set<std::array<Index, 4>> tetrahedra;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      if (mesh.cell_shape(c) != Shape::tetrahedron) continue;
      const Span<Index> nodes = mesh.cell_nodes(c);
      const ScalarElement<T, Dim>& element = mesh.cell_element(c);
      std::array<Index, 4> vertices{};
      for (int v = 0; v < 4; ++v) vertices[static_cast<std::size_t>(v)] = nodes[element.entity_dofs(0, v)[0]];
      tetrahedra.insert(sorted(vertices));
    }
    std::vector<TetrahedronMarks> kept = MeshAccess::marks(mesh);
    std::set<std::array<Index, 4>> seen;
    for (const TetrahedronMarks& marks : kept) seen.insert(sorted(marks.vertices));
    const auto renamed = [&rename](Index* first, Index* last) {
      for (Index* v = first; v != last; ++v) {
        *v = rename(*v);
        if (*v < 0) return false;
      }
      return true;
    };
    for (TetrahedronMarks marks : source) {
      bool present = renamed(marks.vertices.data(), marks.vertices.data() + 4) &&
                     renamed(marks.refinement.data(), marks.refinement.data() + 2);
      for (auto& edge : marks.faces) present = present && renamed(edge.data(), edge.data() + 2);
      if (present && tetrahedra.count(sorted(marks.vertices)) > 0 && seen.insert(sorted(marks.vertices)).second)
        kept.push_back(marks);
    }
    MeshAccess::set_marks(mesh, std::move(kept));
  } else {
    (void)mesh;
    (void)source;
    (void)rename;
  }
}

/// True if some entity of dimension d has a colour.
inline bool any_color(const std::vector<int>& colors) {
  return std::any_of(colors.begin(), colors.end(), [](int c) { return c != no_color; });
}

/// Colours of the nodes, edges and faces of a mesh made of entities of a source: node i is source node link_node[i],
/// and an edge or a face is the source entity with the same vertices. The names of every dimension are copied.
template <class T, int Dim, int SpaceDim, int SDim, int SSpaceDim>
void inherit_colors(Mesh<T, Dim, SpaceDim>& mesh, const Mesh<T, SDim, SSpaceDim>& source,
                    const std::vector<Index>& link_node) {
  if constexpr (Dim >= 1 && SDim >= 1) {
    const std::vector<int>& from = source.colors(0);
    Eigen::Ref<Eigen::VectorXi> to = mesh.colors(0);
    for (Index i = 0; i < mesh.num_nodes(); ++i)
      to[i] = from[static_cast<std::size_t>(link_node[static_cast<std::size_t>(i)])];
  }
  for (int d = 1; d < Dim; ++d) {
    const std::vector<int>& from = source.colors(d);
    if (!any_color(from)) continue;
    std::unordered_map<EntityKey, int, EntityKeyHash> colored;
    for (Index e = 0; e < source.num_entities(d); ++e) {
      if (from[static_cast<std::size_t>(e)] == no_color) continue;
      const Span<Index> vertices = source.entity_vertices(d, e);
      colored.emplace(entity_key(vertices.begin(), static_cast<std::size_t>(vertices.size())), from[static_cast<std::size_t>(e)]);
    }
    Eigen::Ref<Eigen::VectorXi> to = mesh.colors(d);
    for (Index e = 0; e < mesh.num_entities(d); ++e) {
      const Span<Index> vertices = mesh.entity_vertices(d, e);
      const auto found = colored.find(entity_key(vertices.begin(), static_cast<std::size_t>(vertices.size()), &link_node));
      if (found != colored.end()) to[e] = found->second;
    }
  }
  for (int d = 0; d <= Dim; ++d) mesh.color_names(d) = source.color_names(d);
}

/// Hash of the cells of a grid.
struct GridCellHash {
  std::size_t operator()(const std::array<long long, 3>& cell) const noexcept {
    std::size_t h = 0;
    for (long long c : cell) h = h * 1000003u ^ std::hash<long long>()(c);
    return h;
  }
};

/// Points in a grid of cells of side h: finds the points close to a point.
template <class T, int SpaceDim>
class PointGrid {
 public:
  using Point = Eigen::Matrix<T, SpaceDim, 1>;

  PointGrid(T h, const Point& origin) : h_(h), origin_(origin) {}

  void insert(const Point& x, Index id) {
    std::array<T, 3> coordinates{T(0), T(0), T(0)};
    for (int a = 0; a < SpaceDim; ++a) coordinates[static_cast<std::size_t>(a)] = x(a);
    cells_[cell(x)].push_back({id, coordinates});
  }

  /// Calls f(id, distance) for each point within h of x.
  template <class F>
  void near(const Point& x, F&& f) const {
    const std::array<long long, 3> center = cell(x);
    std::array<long long, 3> c = center;
    const long long reach[3] = {1, SpaceDim >= 2 ? 1 : 0, SpaceDim >= 3 ? 1 : 0};
    for (long long i = -reach[0]; i <= reach[0]; ++i)
      for (long long j = -reach[1]; j <= reach[1]; ++j)
        for (long long k = -reach[2]; k <= reach[2]; ++k) {
          c = {center[0] + i, center[1] + j, center[2] + k};
          const auto found = cells_.find(c);
          if (found == cells_.end()) continue;
          for (const Entry& entry : found->second) {
            T squared = T(0);
            for (int a = 0; a < SpaceDim; ++a) {
              const T delta = entry.coordinates[static_cast<std::size_t>(a)] - x(a);
              squared += delta * delta;
            }
            const T distance = std::sqrt(squared);
            if (distance <= h_) f(entry.id, distance);
          }
        }
  }

 private:
  struct Entry {
    Index id;
    std::array<T, 3> coordinates;
  };
  std::array<long long, 3> cell(const Point& x) const {
    std::array<long long, 3> c{0, 0, 0};
    for (int a = 0; a < SpaceDim; ++a) c[static_cast<std::size_t>(a)] = static_cast<long long>(std::floor((x(a) - origin_(a)) / h_));
    return c;
  }

  T h_;
  Point origin_;
  std::unordered_map<std::array<long long, 3>, std::vector<Entry>, GridCellHash> cells_;
};

/// Distance below which two nodes are the same: tolerance (at least 16 machine epsilons) times the diagonal of the box;
/// 1 when the box is a point or empty (every node is then at the same place).
template <class T, int SpaceDim>
T merge_distance(const Eigen::AlignedBox<T, SpaceDim>& box, T tolerance) {
  const T relative = std::max(tolerance, T(16) * std::numeric_limits<T>::epsilon());
  const T diagonal = box.isEmpty() ? T(0) : box.diagonal().norm();
  const T h = relative * diagonal;
  return h > T(0) ? h : T(1);
}

/// Sorted vertex nodes of a cell (unused slots -1).
using CellVertices = std::array<Index, 8>;
struct CellVerticesHash {
  std::size_t operator()(const CellVertices& v) const noexcept {
    std::size_t h = 0;
    for (Index i : v) h = h * 1000003u ^ std::hash<Index>()(i);
    return h;
  }
};

/// Merges colour c into target: a colour wins over no_color; of two different colours, the target is kept and the
/// conflict counted.
inline void merge_color(int& target, int c, Index& conflicts) {
  if (c == no_color) return;
  if (target == no_color)
    target = c;
  else if (target != c)
    ++conflicts;
}

/// Hanging edges of the hanging faces of a volume mesh: each edge of a fine face that lies on an edge of its coarse
/// face (and is not that edge), with its ends as listed vertices and the map of the line from one to the other.
/// Duplicates are left to keep_hanging.
inline std::vector<HangingFacet> hanging_edges(const std::vector<HangingFacet>& faces) {
  using Point = std::array<double, 2>;
  const auto count = [](const std::array<Index, 4>& list) {
    return static_cast<int>(std::find(list.begin(), list.end(), Index(-1)) - list.begin());
  };
  const auto corners = [](int n) {  // reference vertices of the triangle or the square, in their order
    return n == 3 ? std::array<Point, 4>{{{0, 0}, {1, 0}, {0, 1}, {0, 0}}}
                  : std::array<Point, 4>{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
  };
  constexpr double tol = 1e-9;
  std::vector<HangingFacet> out;
  for (const HangingFacet& face : faces) {
    const int nc = count(face.coarse);
    const int nf = count(face.fine);
    const std::array<Point, 4> coarse = corners(nc);
    const std::array<Point, 4> listed = corners(nf);
    std::array<Point, 4> fine{};  // the vertices of the fine face in the coordinates of the coarse one
    for (int k = 0; k < nf; ++k) {
      const Point& z = listed[static_cast<std::size_t>(k)];
      for (int a = 0; a < 2; ++a)
        fine[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] =
            face.origin[static_cast<std::size_t>(a)] + face.jacobian[static_cast<std::size_t>(a)] * z[0] +
            face.jacobian[static_cast<std::size_t>(a + 2)] * z[1];
    }
    for (int p = 0; p < nc; ++p) {
      const Point& from = coarse[static_cast<std::size_t>(p)];
      const Point& to = coarse[static_cast<std::size_t>((p + 1) % nc)];
      const Point d{to[0] - from[0], to[1] - from[1]};
      const double length2 = d[0] * d[0] + d[1] * d[1];
      const auto along = [&](const Point& z, double& s) {  // true if z is on the coarse edge, at from + s d
        s = ((z[0] - from[0]) * d[0] + (z[1] - from[1]) * d[1]) / length2;
        const double r0 = z[0] - from[0] - s * d[0];
        const double r1 = z[1] - from[1] - s * d[1];
        return std::abs(r0) <= tol && std::abs(r1) <= tol && s >= -tol && s <= 1 + tol;
      };
      for (int i = 0; i < nf; ++i) {
        const int j = (i + 1) % nf;
        double si = 0;
        double sj = 0;
        if (!along(fine[static_cast<std::size_t>(i)], si) || !along(fine[static_cast<std::size_t>(j)], sj)) continue;
        if (std::abs(std::abs(sj - si) - 1) <= tol) continue;  // the coarse edge itself
        HangingFacet edge;
        edge.coarse = {{face.coarse[static_cast<std::size_t>(p)], face.coarse[static_cast<std::size_t>((p + 1) % nc)], -1, -1}};
        edge.fine = {{face.fine[static_cast<std::size_t>(i)], face.fine[static_cast<std::size_t>(j)], -1, -1}};
        edge.origin = {{si, 0}};
        edge.jacobian = {{sj - si, 0, 0, 0}};
        edge.depth = static_cast<int>(std::lround(-std::log2(std::abs(sj - si))));
        out.push_back(edge);
      }
    }
  }
  return out;
}

}  // namespace detail

// --- boundary ---

template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim - 1, SpaceDim> boundary(const Mesh<T, Dim, SpaceDim>& mesh) {
  static_assert(Dim >= 1, "boundary: the cells must have dimension 1 or more");
  constexpr int F = Dim - 1;
  detail::NewCells cells;
  MeshLink link;
  std::unordered_map<ElementKey, std::vector<int>> reversals;  // facet element -> nodes of the reversed facet
  std::vector<Jacobian<T, SpaceDim, Dim>> J;
  std::vector<Index> nodes, theirs;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> facets = mesh.cell_entities(c, F);
    int sign = 0;  // orientation of the cell (Dim = SpaceDim), computed when needed
    for (Index k = 0; k < facets.size(); ++k) {
      const Index f = facets[k];
      if (mesh.neighbours(c, static_cast<int>(k)).size() != 0) continue;  // shared or hanging
      const Span<Index> cell_nodes = mesh.cell_nodes(c);
      const ScalarElement<T, Dim>& element = mesh.cell_element(c);
      nodes.clear();
      ElementKey key = detail::point_key();
      if constexpr (F == 0) {
        nodes.push_back(cell_nodes[element.entity_dofs(0, static_cast<int>(k))[0]]);
      } else {
        const Trace& trace = element.trace(F, static_cast<int>(k));
        key = normalize(trace.element);
        for (int dof : trace.dofs) nodes.push_back(cell_nodes[dof]);
        // The facet keeps the order of its local vertices if that order is outward in the reference element.
        const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element.shape());
        bool reverse = reference.facet_normal(static_cast<int>(k)).dot(reference.outward_normal(static_cast<int>(k))) < T(0);
        if constexpr (Dim == SpaceDim) {
          if (sign == 0) {
            mesh.jacobians(c, reference.centroid(), J);
            sign = J[0].determinant() < T(0) ? -1 : 1;
          }
          if (sign < 0) reverse = !reverse;
        }
        if (reverse) {
          auto found = reversals.find(key);
          if (found == reversals.end())
            found = reversals.emplace(key, detail::reflection_permutation(ScalarElement<T, F>(key))).first;
          theirs = nodes;
          for (std::size_t j = 0; j < nodes.size(); ++j) nodes[j] = theirs[static_cast<std::size_t>(found->second[j])];
        }
      }
      cells.add(key, nodes.begin(), nodes.end(), detail::entity_color(mesh, F, f));
      link.cell.push_back(c);
      link.entity.push_back(static_cast<int>(k));
    }
  }
  Mesh<T, F, SpaceDim> result = detail::mesh_of_cells<T, F, SpaceDim>(mesh.nodes(), cells, link.node);
  detail::inherit_colors(result, mesh, link.node);
  // Where a hanging face meets the boundary, the edges of the fine faces on a coarse edge hang on it
  if constexpr (Dim == 3) {
    const std::vector<detail::HangingFacet>& faces = detail::MeshAccess::hanging(mesh);
    if (!faces.empty()) {
      std::vector<Index> number(static_cast<std::size_t>(mesh.num_nodes()), -1);
      for (std::size_t i = 0; i < link.node.size(); ++i) number[static_cast<std::size_t>(link.node[i])] = static_cast<Index>(i);
      detail::keep_hanging(result, detail::hanging_edges(faces), [&number](Index i) { return number[static_cast<std::size_t>(i)]; });
    }
  }
  return DerivedMesh<T, F, SpaceDim>{std::move(result), std::move(link)};
}

// --- entities ---

template <int EDim, class T, int Dim, int SpaceDim>
DerivedMesh<T, EDim, SpaceDim> entities(const Mesh<T, Dim, SpaceDim>& mesh, bool all_nodes) {
  static_assert(0 <= EDim && EDim < Dim, "entities: the entities must have a dimension from 0 to Dim - 1");
  detail::NewCells cells;
  MeshLink link;
  if constexpr (EDim == 0) {
    const ElementKey point = detail::point_key();
    const std::vector<int>& node_colors = mesh.colors(0);
    if (all_nodes) {
      const Index n = mesh.num_nodes();
      link.cell.assign(static_cast<std::size_t>(n), -1);
      link.entity.assign(static_cast<std::size_t>(n), -1);
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        const Span<Index> nodes = mesh.cell_nodes(c);
        for (Index k = 0; k < nodes.size(); ++k)
          if (link.cell[static_cast<std::size_t>(nodes[k])] < 0) {
            link.cell[static_cast<std::size_t>(nodes[k])] = c;
            link.entity[static_cast<std::size_t>(nodes[k])] = static_cast<int>(k);
          }
      }
      for (Index i = 0; i < n; ++i) cells.add(point, &i, &i + 1, node_colors[static_cast<std::size_t>(i)]);
    } else {
      for (Index v = 0; v < mesh.num_vertices(); ++v) {
        const Index node = mesh.vertex_node(v);
        const CellEntity owner = mesh.entity_cells(0, v)[0];
        cells.add(point, &node, &node + 1, node_colors[static_cast<std::size_t>(node)]);
        link.cell.push_back(owner.cell);
        link.entity.push_back(owner.entity);
      }
    }
  } else {
    // Nodes of the trace of a cell in the reference orientation of the entity, per trace element and orientation
    struct Reorientation {
      ElementKey key;
      int orientation;
      std::vector<int> permutation;
    };
    std::vector<Reorientation> reorientations;
    std::vector<Index> nodes;
    const std::vector<int>& colors = mesh.colors(EDim);
    for (Index e = 0; e < mesh.num_entities(EDim); ++e) {
      const CellEntity owner = mesh.entity_cells(EDim, e)[0];
      const Trace& trace = mesh.cell_element(owner.cell).trace(EDim, owner.entity);
      const ElementKey key = normalize(trace.element);
      const int orientation = mesh.cell_entity_orientations(owner.cell, EDim)[owner.entity];
      std::size_t r = 0;
      while (r < reorientations.size() && !(reorientations[r].key == key && reorientations[r].orientation == orientation)) ++r;
      if (r == reorientations.size()) {
        // The map of the orientation takes local coordinates to the reference ones: new node k is the trace node at
        // the local coordinates of point k.
        const AffineMap<T, EDim, EDim>& to_reference = orientation_map<T, EDim>(key.shape, orientation);
        reorientations.push_back(
            {key, orientation, detail::map_permutation(ScalarElement<T, EDim>(key), detail::inverse(to_reference))});
      }
      const Span<Index> cell_nodes = mesh.cell_nodes(owner.cell);
      nodes.clear();
      for (int j : reorientations[r].permutation) nodes.push_back(cell_nodes[trace.dofs[static_cast<std::size_t>(j)]]);
      cells.add(key, nodes.begin(), nodes.end(), colors[static_cast<std::size_t>(e)]);
      link.cell.push_back(owner.cell);
      link.entity.push_back(owner.entity);
    }
  }
  Mesh<T, EDim, SpaceDim> result = detail::mesh_of_cells<T, EDim, SpaceDim>(mesh.nodes(), cells, link.node);
  detail::inherit_colors(result, mesh, link.node);
  return DerivedMesh<T, EDim, SpaceDim>{std::move(result), std::move(link)};
}

// --- submeshes ---

template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> submesh(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells) {
  std::vector<char> listed(static_cast<std::size_t>(mesh.num_cells()), 0);
  for (Index c : cells) {
    if (c < 0 || c >= mesh.num_cells())
      detail::invalid_argument("submesh: cell " + std::to_string(c) + " out of range (the mesh has " +
                               std::to_string(mesh.num_cells()) + " cells)");
    if (listed[static_cast<std::size_t>(c)]) detail::invalid_argument("submesh: cell " + std::to_string(c) + " listed twice");
    listed[static_cast<std::size_t>(c)] = 1;
  }
  detail::NewCells list;
  const std::vector<int>& colors = mesh.colors(Dim);
  for (Index c : cells) {
    const Span<Index> nodes = mesh.cell_nodes(c);
    list.add(mesh.cell_key(c), nodes.begin(), nodes.end(), colors[static_cast<std::size_t>(c)]);
  }
  MeshLink link;
  link.cell = cells;
  Mesh<T, Dim, SpaceDim> result = detail::mesh_of_cells<T, Dim, SpaceDim>(mesh.nodes(), list, link.node);
  detail::inherit_colors(result, mesh, link.node);
  const std::vector<Index> number = detail::new_numbers(link.node, mesh.num_nodes());
  detail::keep_hanging(result, detail::MeshAccess::hanging(mesh), [&number](Index i) { return number[static_cast<std::size_t>(i)]; });
  detail::keep_marks(result, detail::MeshAccess::marks(mesh), [&number](Index i) { return number[static_cast<std::size_t>(i)]; });
  return DerivedMesh<T, Dim, SpaceDim>{std::move(result), std::move(link)};
}

template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> submesh_of_colors(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<int>& colors) {
  const std::vector<int>& cell_colors = mesh.colors(Dim);
  std::vector<Index> cells;
  for (Index c = 0; c < mesh.num_cells(); ++c)
    if (std::find(colors.begin(), colors.end(), cell_colors[static_cast<std::size_t>(c)]) != colors.end()) cells.push_back(c);
  return submesh(mesh, cells);
}

// --- concatenation ---

template <class T, int Dim, int SpaceDim>
DerivedMesh<T, Dim, SpaceDim> concatenate(std::initializer_list<const Mesh<T, Dim, SpaceDim>*> meshes, T tolerance) {
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  const std::vector<const Mesh<T, Dim, SpaceDim>*> list(meshes.begin(), meshes.end());
  for (std::size_t m = 0; m < list.size(); ++m)
    if (list[m] == nullptr) detail::invalid_argument("concatenate: mesh " + std::to_string(m) + " is a null pointer");
  // Global numbers of the source nodes: those of each mesh after those of the previous ones
  std::vector<Index> offset(list.size() + 1, 0);
  for (std::size_t m = 0; m < list.size(); ++m) offset[m + 1] = offset[m] + list[m]->num_nodes();
  const Index total = offset.back();

  // Each node merges into the first node within the distance (representative[g] <= g)
  std::vector<Index> representative(static_cast<std::size_t>(total));
  std::iota(representative.begin(), representative.end(), Index(0));
  if (tolerance >= T(0) && total > 0) {
    Eigen::AlignedBox<T, SpaceDim> box;
    box.setEmpty();
    for (const auto* mesh : list) box.extend(mesh->bounding_box());
    const T h = detail::merge_distance(box, tolerance);
    detail::PointGrid<T, SpaceDim> grid(h, box.min());
    for (std::size_t m = 0; m < list.size(); ++m)
      for (Index i = 0; i < list[m]->num_nodes(); ++i) {
        const Index g = offset[m] + i;
        const Point x = list[m]->nodes().col(i);
        Index first = -1;
        grid.near(x, [&first](Index r, T) {
          if (first < 0 || r < first) first = r;
        });
        if (first >= 0)
          representative[static_cast<std::size_t>(g)] = first;
        else
          grid.insert(x, g);
      }
  }
  // New nodes: the representatives, in increasing order
  MeshLink link;
  std::vector<Index> number(static_cast<std::size_t>(total));
  for (Index g = 0; g < total; ++g) {
    const Index r = representative[static_cast<std::size_t>(g)];
    if (r == g) {
      number[static_cast<std::size_t>(g)] = static_cast<Index>(link.node.size());
      link.node.push_back(g);
    } else {
      number[static_cast<std::size_t>(g)] = number[static_cast<std::size_t>(r)];
    }
  }
  PointMatrix<T, SpaceDim> nodes(SpaceDim, static_cast<Eigen::Index>(link.node.size()));
  for (std::size_t m = 0; m < list.size(); ++m)
    for (Index i = 0; i < list[m]->num_nodes(); ++i) {
      const Index g = offset[m] + i;
      if (representative[static_cast<std::size_t>(g)] == g) nodes.col(number[static_cast<std::size_t>(g)]) = list[m]->nodes().col(i);
    }
  Mesh<T, Dim, SpaceDim> result(std::move(nodes));

  // Cells, mesh after mesh
  detail::NewCells cells;
  std::vector<Index> global;
  for (std::size_t m = 0; m < list.size(); ++m) {
    const Mesh<T, Dim, SpaceDim>& mesh = *list[m];
    const std::vector<int>& colors = mesh.colors(Dim);
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const Span<Index> cell_nodes = mesh.cell_nodes(c);
      global.clear();
      for (Index node : cell_nodes) global.push_back(offset[m] + node);
      const ScalarElement<T, Dim>& element = mesh.cell_element(c);
      const int nv = fe::num_vertices(element.shape());
      for (int v = 0; v < nv; ++v)
        for (int w = 0; w < v; ++w)
          if (number[static_cast<std::size_t>(global[static_cast<std::size_t>(element.entity_dofs(0, v)[0])])] ==
              number[static_cast<std::size_t>(global[static_cast<std::size_t>(element.entity_dofs(0, w)[0])])])
            detail::invalid_argument("concatenate: two vertices of cell " + std::to_string(c) + " of mesh " +
                                     std::to_string(m) + " are closer than the tolerance");
      cells.add(mesh.cell_key(c), global.begin(), global.end(), colors[static_cast<std::size_t>(c)]);
      link.mesh.push_back(static_cast<int>(m));
      link.cell.push_back(c);
    }
  }
  detail::add_new_cells(result, cells, number);

  // Colours of the nodes, edges and faces, and names: the first colour wins
  Index conflicts = 0;
  if constexpr (Dim >= 1) {
    Eigen::Ref<Eigen::VectorXi> to = result.colors(0);
    for (std::size_t m = 0; m < list.size(); ++m) {
      const std::vector<int>& from = list[m]->colors(0);
      for (Index i = 0; i < list[m]->num_nodes(); ++i)
        detail::merge_color(to[number[static_cast<std::size_t>(offset[m] + i)]], from[static_cast<std::size_t>(i)], conflicts);
    }
  }
  for (int d = 1; d < Dim; ++d) {
    bool colored = false;
    for (const auto* mesh : list) colored = colored || detail::any_color(mesh->colors(d));
    if (!colored) continue;
    const auto entities = detail::entities_by_vertices(result, d);
    Eigen::Ref<Eigen::VectorXi> to = result.colors(d);
    for (std::size_t m = 0; m < list.size(); ++m) {
      const Mesh<T, Dim, SpaceDim>& mesh = *list[m];
      const std::vector<int>& from = mesh.colors(d);
      for (Index e = 0; e < mesh.num_entities(d); ++e) {
        if (from[static_cast<std::size_t>(e)] == no_color) continue;
        detail::EntityKey key;
        const Span<Index> vertices = mesh.entity_vertices(d, e);
        for (Index k = 0; k < vertices.size(); ++k)
          key.vertices[static_cast<std::size_t>(k)] = number[static_cast<std::size_t>(offset[m] + vertices[k])];
        std::sort(key.vertices.begin(), key.vertices.begin() + vertices.size());
        const auto found = entities.find(key);
        if (found != entities.end()) detail::merge_color(to[found->second], from[static_cast<std::size_t>(e)], conflicts);
      }
    }
  }
  for (int d = 0; d <= Dim; ++d)
    for (const auto* mesh : list)
      for (const auto& [color, name] : mesh->color_names(d)) {
        const auto inserted = result.color_names(d).emplace(color, name);
        if (!inserted.second && inserted.first->second != name) ++conflicts;
      }
  if (conflicts > 0)
    warn("concatenate: " + std::to_string(conflicts) +
         " merged entities or names differ between the meshes: those of the first mesh are kept");
  for (std::size_t m = 0; m < list.size(); ++m) {
    const auto rename = [&](Index i) { return number[static_cast<std::size_t>(offset[m] + i)]; };
    detail::keep_hanging(result, detail::MeshAccess::hanging(*list[m]), rename);
    detail::keep_marks(result, detail::MeshAccess::marks(*list[m]), rename);
  }
  return DerivedMesh<T, Dim, SpaceDim>{std::move(result), std::move(link)};
}

// --- intersection ---

template <class T, int Dim, int SpaceDim>
MeshIntersection<T, Dim, SpaceDim> intersect(const Mesh<T, Dim, SpaceDim>& a, const Mesh<T, Dim, SpaceDim>& b,
                                             T tolerance) {
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  Eigen::AlignedBox<T, SpaceDim> box = a.bounding_box();
  box.extend(b.bounding_box());
  const T h = detail::merge_distance(box, tolerance);
  // The node of b at the place of each node of a, or -1
  detail::PointGrid<T, SpaceDim> grid(h, box.isEmpty() ? Point::Zero().eval() : box.min());
  for (Index i = 0; i < b.num_nodes(); ++i) grid.insert(b.nodes().col(i), i);
  std::vector<Index> match(static_cast<std::size_t>(a.num_nodes()), -1);
  for (Index i = 0; i < a.num_nodes(); ++i) {
    T best = std::numeric_limits<T>::infinity();
    grid.near(a.nodes().col(i), [&](Index j, T distance) {
      if (distance < best) {
        best = distance;
        match[static_cast<std::size_t>(i)] = j;
      }
    });
  }
  // Cells of b by their vertices
  const auto vertices_of = [](const auto& mesh, Index c, const std::vector<Index>* number, detail::CellVertices& out) {
    out.fill(-1);
    const ScalarElement<T, Dim>& element = mesh.cell_element(c);
    const Span<Index> nodes = mesh.cell_nodes(c);
    const int nv = fe::num_vertices(element.shape());
    for (int v = 0; v < nv; ++v) {
      const Index node = nodes[element.entity_dofs(0, v)[0]];
      out[static_cast<std::size_t>(v)] = number ? (*number)[static_cast<std::size_t>(node)] : node;
      if (out[static_cast<std::size_t>(v)] < 0) return false;
    }
    std::sort(out.begin(), out.begin() + nv);
    return true;
  };
  std::unordered_map<detail::CellVertices, Index, detail::CellVerticesHash> b_cells;
  detail::CellVertices key;
  for (Index c = 0; c < b.num_cells(); ++c)
    if (vertices_of(b, c, nullptr, key)) b_cells.emplace(key, c);
  // Common cells, in the order of a
  detail::NewCells cells;
  MeshLink link_a, link_b;
  const std::vector<int>& colors = a.colors(Dim);
  for (Index c = 0; c < a.num_cells(); ++c) {
    if (!vertices_of(a, c, &match, key)) continue;
    const auto found = b_cells.find(key);
    if (found == b_cells.end()) continue;
    const Span<Index> nodes = a.cell_nodes(c);
    cells.add(a.cell_key(c), nodes.begin(), nodes.end(), colors[static_cast<std::size_t>(c)]);
    link_a.cell.push_back(c);
    link_b.cell.push_back(found->second);
  }
  Mesh<T, Dim, SpaceDim> result = detail::mesh_of_cells<T, Dim, SpaceDim>(a.nodes(), cells, link_a.node);
  for (Index node : link_a.node) link_b.node.push_back(match[static_cast<std::size_t>(node)]);
  detail::inherit_colors(result, a, link_a.node);
  const std::vector<Index> number = detail::new_numbers(link_a.node, a.num_nodes());
  detail::keep_hanging(result, detail::MeshAccess::hanging(a), [&number](Index i) { return number[static_cast<std::size_t>(i)]; });
  detail::keep_marks(result, detail::MeshAccess::marks(a), [&number](Index i) { return number[static_cast<std::size_t>(i)]; });
  return MeshIntersection<T, Dim, SpaceDim>{std::move(result), std::move(link_a), std::move(link_b)};
}

// --- extrusion ---

template <int NewSpaceDim, class T, int Dim, int SpaceDim>
Mesh<T, Dim + 1, NewSpaceDim> extrude(const Mesh<T, Dim, SpaceDim>& mesh,
                                      const Eigen::Matrix<T, NewSpaceDim, 1>& direction, int layers, int order) {
  static_assert(Dim <= 2, "extrude: the cells must have dimension 0, 1 or 2");
  static_assert(SpaceDim <= NewSpaceDim && Dim + 1 <= NewSpaceDim && NewSpaceDim <= 3,
                "extrude: the new space must contain the old one and the new cells");
  constexpr int NewDim = Dim + 1;
  if (layers < 1) detail::invalid_argument("extrude: " + std::to_string(layers) + " layers (at least 1 is needed)");
  if (order < 1) detail::invalid_argument("extrude: order " + std::to_string(order) + " along the direction (at least 1)");
  if (!(direction.norm() > T(0))) detail::invalid_argument("extrude: the direction is zero");

  // Kinds of cells: the extruded element, and for each of its nodes the node of the source cell and the level in the
  // layer
  struct Kind {
    ElementKey source;
    ElementKey key;
    std::vector<int> source_node;
    std::vector<int> level;
  };
  std::vector<Kind> kinds;
  std::vector<int> kind_of(static_cast<std::size_t>(mesh.num_cells()));
  std::vector<T> levels;  // positions of the levels in a layer, from 0 to 1
  const T tolerance = T(1e-5);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const ElementKey& source_key = mesh.cell_key(c);
    std::size_t k = 0;
    while (k < kinds.size() && kinds[k].source != source_key) ++k;
    kind_of[static_cast<std::size_t>(c)] = static_cast<int>(k);
    if (k < kinds.size()) continue;
    if (source_key.shape == Shape::triangle) {
      if (source_key.orders[0] != order)
        detail::invalid_argument("extrude: a prism has a single order, and the triangles have order " +
                                 std::to_string(source_key.orders[0]) + " but the order along the direction is " +
                                 std::to_string(order));
      if (!detail::MeshAccess::hanging(mesh).empty())
        detail::invalid_argument("extrude: triangles with hanging edges would give prisms with hanging faces, which "
                                 "are not supported");
    }
    if (source_key.family == Family::Serendipity && source_key.orders[0] >= 2)
      detail::invalid_argument("extrude: serendipity cells of order 2 or more have no extruded element");
    Orders orders(order);
    Shape shape = Shape::line;
    if constexpr (Dim == 1) {
      orders = Orders{source_key.orders[0], order};
      shape = Shape::quadrangle;
    } else if constexpr (Dim == 2) {
      if (source_key.shape == Shape::triangle) {
        orders = Orders(order);
        shape = Shape::prism;
      } else {
        orders = Orders{source_key.orders[0], source_key.orders[1], order};
        shape = Shape::hexahedron;
      }
    }
    Kind kind{source_key, normalize(ElementKey{Family::Lagrange, shape, orders, source_key.options}), {}, {}};
    const ScalarElement<T, NewDim> element(kind.key);
    const PointMatrix<T, NewDim>& points = element.dof_points();
    // Levels of the element along the new direction (its last reference coordinate)
    std::vector<T> own;
    for (Eigen::Index j = 0; j < points.cols(); ++j) own.push_back(points(NewDim - 1, j));
    std::sort(own.begin(), own.end());
    own.erase(std::unique(own.begin(), own.end(), [tolerance](T x, T y) { return std::abs(x - y) < tolerance; }), own.end());
    if (static_cast<int>(own.size()) != order + 1) throw std::logic_error("fe internal error: extrude: levels");
    if (levels.empty()) {
      levels = own;
    } else {
      for (int m = 0; m <= order; ++m)
        if (std::abs(levels[static_cast<std::size_t>(m)] - own[static_cast<std::size_t>(m)]) > tolerance)
          detail::invalid_argument("extrude: the cells place their nodes differently along the direction (different "
                                   "node families)");
    }
    const ScalarElement<T, Dim>& source = mesh.cell_element(c);
    for (Eigen::Index j = 0; j < points.cols(); ++j) {
      int level = 0;
      while (std::abs(levels[static_cast<std::size_t>(level)] - points(NewDim - 1, j)) > tolerance) ++level;
      int node = 0;
      if constexpr (Dim > 0) {
        Eigen::Index nearest = 0;
        const T distance = (source.dof_points().colwise() - points.col(j).template head<Dim>()).colwise().norm().minCoeff(&nearest);
        if (distance > tolerance) throw std::logic_error("fe internal error: extrude: nodes");
        node = static_cast<int>(nearest);
      }
      kind.source_node.push_back(node);
      kind.level.push_back(level);
    }
    kinds.push_back(std::move(kind));
  }
  if (levels.empty()) {  // no cell: the equispaced levels
    for (int m = 0; m <= order; ++m) levels.push_back(T(m) / T(order));
  }

  // Nodes: the source nodes at each level, level after level
  const Index ns = mesh.num_nodes();
  const Index num_levels = Index(layers) * order + 1;
  PointMatrix<T, NewSpaceDim> nodes(NewSpaceDim, static_cast<Eigen::Index>(num_levels * ns));
  for (Index l = 0; l < num_levels; ++l) {
    const Index layer = std::min<Index>(l / order, layers - 1);
    const Index m = l - layer * order;
    const T t = (T(layer) + levels[static_cast<std::size_t>(m)]) / T(layers);
    for (Index i = 0; i < ns; ++i) {
      Eigen::Matrix<T, NewSpaceDim, 1> x = t * direction;
      x.template head<SpaceDim>() += mesh.nodes().col(i);
      nodes.col(l * ns + i) = x;
    }
  }
  Mesh<T, NewDim, NewSpaceDim> result(std::move(nodes));

  // Cells, layer after layer
  detail::NewCells cells;
  std::vector<Index> cell_nodes;
  const std::vector<int>& cell_colors = mesh.colors(Dim);
  for (int layer = 0; layer < layers; ++layer)
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const Kind& kind = kinds[static_cast<std::size_t>(kind_of[static_cast<std::size_t>(c)])];
      const Span<Index> source = mesh.cell_nodes(c);
      cell_nodes.clear();
      for (std::size_t j = 0; j < kind.level.size(); ++j)
        cell_nodes.push_back((Index(layer) * order + kind.level[j]) * ns + source[kind.source_node[j]]);
      cells.add(kind.key, cell_nodes.begin(), cell_nodes.end(), cell_colors[static_cast<std::size_t>(c)]);
    }
  detail::add_new_cells(result, cells, {});

  // Colours: the nodes of the first level, then the entities swept by coloured source edges and vertices
  {
    Eigen::Ref<Eigen::VectorXi> to = result.colors(0);
    if constexpr (Dim >= 1) {
      const std::vector<int>& from = mesh.colors(0);
      for (Index i = 0; i < ns; ++i) to[i] = from[static_cast<std::size_t>(i)];
    } else {
      for (Index c = 0; c < mesh.num_cells(); ++c) {
        const Index node = mesh.cell_nodes(c)[0];
        if (to[node] == no_color) to[node] = cell_colors[static_cast<std::size_t>(c)];
      }
    }
  }
  if constexpr (Dim >= 1) {
    for (int d = 0; d < Dim; ++d) {
      // Coloured source entities of dimension d: their vertex nodes and colour
      std::vector<std::pair<std::vector<Index>, int>> swept;
      const Index count = d == 0 ? mesh.num_vertices() : mesh.num_entities(d);
      for (Index e = 0; e < count; ++e) {
        const int color = detail::entity_color(mesh, d, e);
        if (color == no_color) continue;
        if (d == 0) {
          swept.push_back({{mesh.vertex_node(e)}, color});
        } else {
          const Span<Index> vertices = mesh.entity_vertices(d, e);
          swept.push_back({std::vector<Index>(vertices.begin(), vertices.end()), color});
        }
      }
      if (swept.empty()) continue;
      const auto entities = detail::entities_by_vertices(result, d + 1);
      Eigen::Ref<Eigen::VectorXi> to = result.colors(d + 1);
      for (const auto& [vertices, color] : swept)
        for (int layer = 0; layer < layers; ++layer) {
          detail::EntityKey key;
          std::size_t k = 0;
          for (Index v : vertices) {
            key.vertices[k++] = Index(layer) * order * ns + v;
            key.vertices[k++] = (Index(layer) + 1) * order * ns + v;
          }
          std::sort(key.vertices.begin(), key.vertices.begin() + static_cast<std::ptrdiff_t>(k));
          const auto found = entities.find(key);
          if (found != entities.end()) to[found->second] = color;
        }
    }
  }
  result.color_names(0) = mesh.color_names(0);
  for (int d = 0; d <= Dim; ++d) result.color_names(d + 1) = mesh.color_names(d);

  // Hanging edges of a surface become hanging faces, layer after layer: the face swept by edge (a, b) is the
  // quadrangle (a, b, b', a') of the layer, its first coordinate along the edge and its second along the direction
  if constexpr (Dim == 2) {
    const std::vector<detail::HangingFacet>& source = detail::MeshAccess::hanging(mesh);
    if (!source.empty()) {
      std::vector<detail::HangingFacet> swept;
      const auto sweep = [](const std::array<Index, 4>& edge, Index bottom, Index top) {
        return std::array<Index, 4>{{edge[0] + bottom, edge[1] + bottom, edge[1] + top, edge[0] + top}};
      };
      for (int layer = 0; layer < layers; ++layer) {
        const Index bottom = Index(layer) * order * ns;
        const Index top = (Index(layer) + 1) * order * ns;
        for (const detail::HangingFacet& edge : source) {
          detail::HangingFacet face;
          face.coarse = sweep(edge.coarse, bottom, top);
          face.fine = sweep(edge.fine, bottom, top);
          face.depth = edge.depth;
          face.origin = {{edge.origin[0], 0}};
          face.jacobian = {{edge.jacobian[0], 0, 0, 1}};
          swept.push_back(face);
        }
      }
      detail::MeshAccess::set_hanging(result, std::move(swept));
    }
  }
  return result;
}

// --- points of a cell of boundary() or entities() in its source cell ---

template <class T, int Dim, int EDim, int SpaceDim>
AffineMap<T, Dim, EDim> source_map(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived,
                                   Index cell, Index source_cell) {
  static_assert(EDim < Dim, "source_map: the new cells must have a lower dimension than the source cells");
  using Point = Eigen::Matrix<T, Dim, 1>;
  const Mesh<T, EDim, SpaceDim>& mesh = derived.mesh;
  const std::string where = "source_map: ";
  if (cell < 0 || cell >= mesh.num_cells())
    detail::invalid_argument(where + "cell " + std::to_string(cell) + " does not exist (" +
                             std::to_string(mesh.num_cells()) + " cells)");
  if (source_cell < 0) {
    if (static_cast<std::size_t>(cell) >= derived.link.cell.size())
      detail::invalid_argument(where + "the link of the mesh gives no source cell for cell " + std::to_string(cell));
    source_cell = derived.link.cell[static_cast<std::size_t>(cell)];
  }
  if (source_cell < 0 || source_cell >= source.num_cells())
    detail::invalid_argument(where + "cell " + std::to_string(source_cell) + " of the source does not exist (" +
                             std::to_string(source.num_cells()) + " cells)");

  // The vertices of the new cell (its node for a point cell), as nodes of the source
  const ScalarElement<T, EDim>& element = mesh.cell_element(cell);
  const Shape shape = element.shape();
  const int count = num_vertices(shape);
  const Span<Index> nodes = mesh.cell_nodes(cell);
  std::array<Index, 4> vertex{{-1, -1, -1, -1}};
  for (int v = 0; v < count; ++v) {
    const Index node = nodes[element.entity_dofs(0, v)[0]];
    const Index linked =
        static_cast<std::size_t>(node) < derived.link.node.size() ? derived.link.node[static_cast<std::size_t>(node)] : -1;
    if (linked < 0 || linked >= source.num_nodes())
      detail::invalid_argument(where + "the link of the mesh does not give the source node of its node " +
                               std::to_string(node));
    vertex[static_cast<std::size_t>(v)] = linked;
  }

  // The source cell: the local number of a node, the vertices of the cell at given nodes, its sub-entities
  const ScalarElement<T, Dim>& source_element = source.cell_element(source_cell);
  const Span<Index> source_nodes = source.cell_nodes(source_cell);
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(source_element.shape());
  const int source_vertices = num_vertices(source_element.shape());
  const auto local_node = [&source_nodes](Index node) {
    for (Index k = 0; k < source_nodes.size(); ++k)
      if (source_nodes[k] == node) return static_cast<int>(k);
    return -1;
  };
  const auto vertex_mask = [&](const std::array<Index, 4>& list, int n) {  // 0 if one is not a vertex
    unsigned mask = 0;
    for (int j = 0; j < n; ++j) {
      const int local = local_node(list[static_cast<std::size_t>(j)]);
      bool found = false;
      for (int w = 0; w < source_vertices && local >= 0; ++w)
        if (source_element.entity_dofs(0, w)[0] == local) {
          mask |= 1u << w;
          found = true;
        }
      if (!found) return 0u;
    }
    return mask;
  };
  const auto is_entity = [&reference](int d, unsigned mask) {
    for (int i = 0; i < reference.num_entities(d); ++i) {
      unsigned entity = 0;
      for (int w : reference.entity_vertices(d, i)) entity |= 1u << w;
      if (entity == mask) return true;
    }
    return false;
  };

  // A sub-entity of the source cell: the reference points of its vertices give the map (of its node, for a point)
  std::array<Point, 4> images{};
  bool inside = true;
  for (int v = 0; v < count && inside; ++v) {
    const int local = local_node(vertex[static_cast<std::size_t>(v)]);
    inside = local >= 0;
    if (inside) images[static_cast<std::size_t>(v)] = source_element.dof_points().col(local);
  }
  if (inside && (EDim == 0 || is_entity(EDim, vertex_mask(vertex, count))))
    return detail::map_through_vertices<T, Dim, EDim>(images, shape);

  // A fine facet on the coarse facet of a hanging facet: new cell -> fine facet in its listed order -> coarse facet in
  // its listed order (the recorded map) -> source cell
  if constexpr (EDim == Dim - 1 && Dim >= 2) {
    const std::array<Index, 4> key = detail::sorted_vertices(vertex);
    for (const detail::HangingFacet& facet : detail::MeshAccess::hanging(source)) {
      if (detail::sorted_vertices(facet.fine) != key) continue;
      const auto n = static_cast<int>(std::find(facet.coarse.begin(), facet.coarse.end(), Index(-1)) - facet.coarse.begin());
      if (!is_entity(EDim, vertex_mask(facet.coarse, n))) continue;
      std::array<Point, 4> coarse{};
      for (int j = 0; j < n; ++j)
        coarse[static_cast<std::size_t>(j)] = source_element.dof_points().col(local_node(facet.coarse[static_cast<std::size_t>(j)]));
      const Shape coarse_shape = n == 2 ? Shape::line : n == 3 ? Shape::triangle : Shape::quadrangle;
      const AffineMap<T, Dim, EDim> in_cell = detail::map_through_vertices<T, Dim, EDim>(coarse, coarse_shape);
      Eigen::Matrix<T, EDim, 1> origin;
      Eigen::Matrix<T, EDim, EDim> jacobian;
      for (int a = 0; a < EDim; ++a) {
        origin(a) = static_cast<T>(facet.origin[static_cast<std::size_t>(a)]);
        for (int b = 0; b < EDim; ++b) jacobian(a, b) = static_cast<T>(facet.jacobian[static_cast<std::size_t>(a + EDim * b)]);
      }
      const PointMatrix<T, EDim>& corners = reference_element<T, EDim>(shape).vertices();
      std::array<Eigen::Matrix<T, EDim, 1>, 4> listed{};
      for (int v = 0; v < count; ++v) {
        const auto j = std::find(facet.fine.begin(), facet.fine.end(), vertex[static_cast<std::size_t>(v)]) - facet.fine.begin();
        listed[static_cast<std::size_t>(v)] = corners.col(j);
      }
      const AffineMap<T, EDim, EDim> in_fine = detail::map_through_vertices<T, EDim, EDim>(listed, shape);
      AffineMap<T, Dim, EDim> map;
      map.jacobian = in_cell.jacobian * jacobian * in_fine.jacobian;
      map.origin = in_cell.origin + in_cell.jacobian * (origin + jacobian * in_fine.origin);
      return map;
    }
  }
  detail::invalid_argument(where + "cell " + std::to_string(source_cell) + " of the source does not contain cell " +
                           std::to_string(cell));
}

template <class T, int Dim, int EDim, int SpaceDim>
void source_points(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived, Index cell,
                   detail::NonDeduced<PointsIn<T, EDim>> eta, detail::NonDeduced<MatrixOut<T>> xi, Index source_cell) {
  const AffineMap<T, Dim, EDim> map = source_map(source, derived, cell, source_cell);
  FE_ASSERT(xi.rows() == Dim && xi.cols() == eta.cols());
  if constexpr (EDim == 0)
    xi = map.origin.replicate(1, eta.cols());
  else
    xi = (map.jacobian * eta).colwise() + map.origin;
}

template <class T, int Dim, int EDim, int SpaceDim>
PointMatrix<T, Dim> source_points(const Mesh<T, Dim, SpaceDim>& source, const DerivedMesh<T, EDim, SpaceDim>& derived,
                                  Index cell, detail::NonDeduced<PointsIn<T, EDim>> eta, Index source_cell) {
  const AffineMap<T, Dim, EDim> map = source_map(source, derived, cell, source_cell);
  if constexpr (EDim == 0)
    return map.origin.replicate(1, eta.cols());
  else
    return (map.jacobian * eta).colwise() + map.origin;
}

}  // namespace fe
