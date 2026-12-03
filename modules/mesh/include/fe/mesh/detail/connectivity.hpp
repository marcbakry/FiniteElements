#pragma once
/// \file
/// Internal: connectivity, colours and topology of a mesh. They depend neither on the scalar type nor on the space
/// dimension, so they are compiled once in the library.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "fe/elements/family.hpp"
#include "fe/mesh/types.hpp"

namespace fe::detail {

/// Increasing node numbers of the vertices of an entity, unused slots set to -1: identifies an edge or a face
/// whatever its orientation.
struct EntityKey {
  std::array<Index, 4> vertices{{-1, -1, -1, -1}};

  friend bool operator==(const EntityKey& a, const EntityKey& b) noexcept { return a.vertices == b.vertices; }
};

/// Hash of an EntityKey.
struct EntityKeyHash {
  std::size_t operator()(const EntityKey& key) const noexcept;
};

/// Colours of edges or faces given by their vertices, waiting for the topology.
using KeyedColors = std::unordered_map<EntityKey, int, EntityKeyHash>;

/// A fine facet that covers part of a coarse facet, in a non-conforming mesh (only refinement makes them). The
/// vertices of each facet are node numbers listed in an order of the reference element of its shape (unused slots
/// -1); the affine map takes the reference coordinates of a point of the fine facet, in its listed order, to its
/// reference coordinates in the coarse facet, in its listed order. The relation therefore does not depend on the order
/// of the nodes in the cells, and renumbering the nodes only renames the vertices.
struct HangingFacet {
  std::array<Index, 4> coarse{{-1, -1, -1, -1}};
  std::array<Index, 4> fine{{-1, -1, -1, -1}};
  int depth = 1;                                 ///< number of refinement levels between the two facets
  std::array<double, 2> origin{{0, 0}};          ///< first Dim - 1 values used
  std::array<double, 4> jacobian{{0, 0, 0, 0}};  ///< (Dim - 1) x (Dim - 1), column after column
};

/// Marks of a tetrahedron for conforming refinement (Arnold, Mukherjee and Pouly): its refinement edge, the marked edge
/// of the face opposite each of its vertices, and its flag. They are given by node numbers, so that they do not depend
/// on the order of the nodes in the cell, and renumbering the nodes only renames them.
struct TetrahedronMarks {
  std::array<Index, 4> vertices{{-1, -1, -1, -1}};
  std::array<Index, 2> refinement{{-1, -1}};
  std::array<std::array<Index, 2>, 4> faces{};  ///< faces[k]: marked edge of the face opposite vertices[k]
  bool flag = false;
};

/// Cells of one kind: the element of module 1 that defines their geometry.
struct CellKind {
  ElementKey key;                 ///< normalised key
  int num_nodes = 0;              ///< nodes per cell
  std::vector<int> vertex_nodes;  ///< local node of each vertex (its DOF in the element)
};

/// Global numbering of the sub-entities of every dimension, built from the connectivity only. For each dimension d
/// from 0 to dim (d = dim: the cells themselves, which also holds for d = 0 in a mesh of points):
/// - cell_offsets[d][c] to cell_offsets[d][c + 1]: slots of the sub-entities of dimension d of cell c, in the local
///   order of module 0, in cell_entities[d] (global numbers) and cell_orientations[d] (fe::orientation);
/// - entity_offsets[d][e] to entity_offsets[d][e + 1]: vertices of entity e in entity_vertices[d] (node numbers,
///   increasing);
/// - cell_list_offsets[d][e] to cell_list_offsets[d][e + 1]: cells containing entity e, in entity_cells[d].
/// Entities are numbered in order of first appearance, cell after cell, in local order.
struct Topology {
  int dim = 0;
  std::vector<Index> vertex_nodes;  ///< node of each vertex, in order of first appearance
  std::array<std::vector<Index>, 4> cell_offsets;
  std::array<std::vector<Index>, 4> cell_entities;
  std::array<std::vector<std::uint8_t>, 4> cell_orientations;
  std::array<std::vector<Index>, 4> entity_offsets;
  std::array<std::vector<Index>, 4> entity_vertices;
  std::array<std::vector<Index>, 4> cell_list_offsets;
  std::array<std::vector<CellEntity>, 4> entity_cells;
  /// For each slot of cell_entities[dim - 1] (a facet of a cell), the cells on the other side of the facet.
  std::vector<Index> neighbour_offsets;
  std::vector<CellEntity> neighbours;
  /// For each facet (entity of dimension dim - 1), the position in the hanging facets of the record whose fine facet it
  /// is, -1 if none; empty in a conforming mesh.
  std::vector<Index> hanging_records;
  /// Colours of the edges and faces (dimensions 1 to dim - 1); the other dimensions are empty.
  std::array<std::vector<int>, 4> colors;

  /// Number of entities of dimension d.
  Index num_entities(int d) const noexcept {
    return static_cast<Index>(entity_offsets[static_cast<std::size_t>(d)].size()) - 1;
  }
};

/// Builds the topology of cells given by their kinds and their nodes (cell c: cell_nodes[cell_offsets[c]] to
/// cell_nodes[cell_offsets[c + 1] - 1]). The colours of `pending` are given to the entities they name and removed;
/// `unmatched` receives the number of those that name no entity (they are dropped too). Across a hanging facet whose
/// two facets exist, the neighbours are the cells of the other facet.
Topology build_topology(int dim, const std::vector<CellKind>& kinds, const std::vector<int>& cell_kinds,
                        const std::vector<Index>& cell_offsets, const std::vector<Index>& cell_nodes,
                        std::array<KeyedColors, 4>& pending, Index& unmatched,
                        const std::vector<HangingFacet>& hanging);

/// Connectivity of a mesh: its cells, their colours and those of the nodes, edges and faces, and the topology,
/// built on first use (thread-safe).
class Connectivity {
 public:
  Connectivity(int dim, Index num_nodes);
  /// Deep copy (Mesh::clone).
  Connectivity(const Connectivity& other);
  Connectivity(Connectivity&& other) noexcept;
  Connectivity& operator=(Connectivity&& other) noexcept;
  Connectivity& operator=(const Connectivity&) = delete;
  ~Connectivity() = default;

  int dim() const noexcept { return dim_; }
  Index num_nodes() const noexcept { return num_nodes_; }
  Index num_cells() const noexcept { return static_cast<Index>(cell_kinds_.size()); }

  // --- cells ---

  /// Index of a kind of cells (normalised key), or -1.
  int find_kind(const ElementKey& key) const noexcept;
  const CellKind& kind(int k) const { return kinds_[static_cast<std::size_t>(k)]; }
  /// Throws std::invalid_argument unless the cells (`rows` nodes per cell, column j at data + j * stride) and their
  /// colours (one per cell, or none) can be added.
  void check_cells(const CellKind& kind, const Index* data, Index rows, Index cols, Index stride,
                   const std::vector<int>& colors) const;
  /// Appends cells checked by check_cells; adds `kind` if it is new. The colours of the edges and faces are kept.
  void add_cells(const CellKind& kind, const Index* data, Index cols, Index stride, const std::vector<int>& colors);
  /// Reorders the nodes of the listed cells: new node k of a cell of kind q is its old node permutations[q][k]. The
  /// colours of the edges and faces are kept.
  void permute_cell_nodes(const std::vector<Index>& cells, const std::vector<std::vector<int>>& permutations);
  /// Throws std::invalid_argument unless 0 <= cell < num_cells().
  void check_cell(Index cell, const char* where) const;
  int cell_kind(Index cell) const noexcept { return cell_kinds_[static_cast<std::size_t>(cell)]; }
  Span<Index> cell_nodes(Index cell) const noexcept {
    const Index first = cell_offsets_[static_cast<std::size_t>(cell)];
    return Span<Index>(cell_nodes_.data() + first, cell_offsets_[static_cast<std::size_t>(cell) + 1] - first);
  }

  // --- colours (d = dim: cells; d = 0 < dim: nodes; otherwise edges and faces, which needs the topology) ---

  /// Throws std::invalid_argument unless 0 <= d <= dim.
  void check_dim(int d, const char* where) const;
  std::vector<int>& colors(int d);
  const std::vector<int>& colors(int d) const;
  std::map<int, std::string>& color_names(int d);
  const std::map<int, std::string>& color_names(int d) const;

  // --- topology ---

  const Topology& topology() const;
  /// Renumbers the nodes: node i becomes new_number[i], or disappears if new_number[i] < 0 (no cell may use it).
  void renumber_nodes(const std::vector<Index>& new_number, Index new_count);

  // --- hanging facets (non-conforming meshes) ---

  const std::vector<HangingFacet>& hanging() const noexcept { return hanging_; }
  /// Replaces the hanging facets; the topology is rebuilt on next use, since the neighbours depend on them.
  void set_hanging(std::vector<HangingFacet> hanging);

  // --- marks of the tetrahedra for conforming refinement ---

  const std::vector<TetrahedronMarks>& marks() const noexcept { return marks_; }
  void set_marks(std::vector<TetrahedronMarks> marks) noexcept { marks_ = std::move(marks); }

 private:
  Topology& mutable_topology();
  /// Discards the topology after saving the colours of its edges and faces.
  void discard_topology();

  int dim_;
  Index num_nodes_;
  std::vector<CellKind> kinds_;
  std::vector<int> cell_kinds_;
  std::vector<Index> cell_offsets_;  ///< num_cells() + 1 values (empty when there is no cell)
  std::vector<Index> cell_nodes_;
  std::vector<int> cell_colors_;
  std::vector<int> node_colors_;
  std::array<std::map<int, std::string>, 4> color_names_;
  std::vector<HangingFacet> hanging_;
  std::vector<TetrahedronMarks> marks_;
  // Built on first use under the lock, then published through built_.
  mutable std::mutex mutex_;
  mutable std::unique_ptr<Topology> topology_;
  mutable std::atomic<const Topology*> built_{nullptr};
  mutable std::array<KeyedColors, 4> pending_colors_;
};

}  // namespace fe::detail
