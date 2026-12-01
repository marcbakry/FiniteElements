// Connectivity of a mesh: cells, colours and the lazily built topology.

#include "fe/mesh/detail/connectivity.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include "fe/reference/shape.hpp"
#include "fe/reference/warning.hpp"

namespace fe::detail {
namespace {

std::size_t at(Index i) noexcept { return static_cast<std::size_t>(i); }

}  // namespace

Connectivity::Connectivity(int dim, Index num_nodes)
    : dim_(dim), num_nodes_(num_nodes), node_colors_(at(num_nodes), no_color) {}

Connectivity::Connectivity(const Connectivity& other)
    : dim_(other.dim_),
      num_nodes_(other.num_nodes_),
      kinds_(other.kinds_),
      cell_kinds_(other.cell_kinds_),
      cell_offsets_(other.cell_offsets_),
      cell_nodes_(other.cell_nodes_),
      cell_colors_(other.cell_colors_),
      node_colors_(other.node_colors_),
      color_names_(other.color_names_),
      hanging_(other.hanging_),
      marks_(other.marks_) {
  // The topology of `other` may be under construction by another thread: copy it under its lock.
  std::lock_guard<std::mutex> lock(other.mutex_);
  pending_colors_ = other.pending_colors_;
  if (other.topology_) {
    topology_ = std::make_unique<Topology>(*other.topology_);
    built_.store(topology_.get(), std::memory_order_release);
  }
}

Connectivity::Connectivity(Connectivity&& other) noexcept
    : dim_(other.dim_),
      num_nodes_(other.num_nodes_),
      kinds_(std::move(other.kinds_)),
      cell_kinds_(std::move(other.cell_kinds_)),
      cell_offsets_(std::move(other.cell_offsets_)),
      cell_nodes_(std::move(other.cell_nodes_)),
      cell_colors_(std::move(other.cell_colors_)),
      node_colors_(std::move(other.node_colors_)),
      color_names_(std::move(other.color_names_)),
      hanging_(std::move(other.hanging_)),
      marks_(std::move(other.marks_)),
      topology_(std::move(other.topology_)),
      pending_colors_(std::move(other.pending_colors_)) {
  built_.store(topology_.get(), std::memory_order_release);
  other.built_.store(nullptr, std::memory_order_release);
  other.num_nodes_ = 0;
}

Connectivity& Connectivity::operator=(Connectivity&& other) noexcept {
  if (this == &other) return *this;
  dim_ = other.dim_;
  num_nodes_ = other.num_nodes_;
  kinds_ = std::move(other.kinds_);
  cell_kinds_ = std::move(other.cell_kinds_);
  cell_offsets_ = std::move(other.cell_offsets_);
  cell_nodes_ = std::move(other.cell_nodes_);
  cell_colors_ = std::move(other.cell_colors_);
  node_colors_ = std::move(other.node_colors_);
  color_names_ = std::move(other.color_names_);
  hanging_ = std::move(other.hanging_);
  marks_ = std::move(other.marks_);
  topology_ = std::move(other.topology_);
  pending_colors_ = std::move(other.pending_colors_);
  built_.store(topology_.get(), std::memory_order_release);
  other.built_.store(nullptr, std::memory_order_release);
  other.num_nodes_ = 0;
  return *this;
}

// --- cells ---

int Connectivity::find_kind(const ElementKey& key) const noexcept {
  for (std::size_t k = 0; k < kinds_.size(); ++k)
    if (kinds_[k].key == key) return static_cast<int>(k);
  return -1;
}

void Connectivity::check_cells(const CellKind& kind, const Index* data, Index rows, Index cols, Index stride,
                               const std::vector<int>& colors) const {
  const std::string where = "Mesh::add_cells: ";
  if (rows != kind.num_nodes)
    invalid_argument(where + "a " + name(kind.key.shape) + " of this order has " + std::to_string(kind.num_nodes) +
                     " nodes, but the cells have " + std::to_string(rows));
  if (!colors.empty() && static_cast<Index>(colors.size()) != cols)
    invalid_argument(where + "give one colour per cell (" + std::to_string(cols) + "), or none");
  for (Index j = 0; j < cols; ++j) {
    const Index* cell = data + j * stride;
    for (Index i = 0; i < rows; ++i)
      if (cell[i] < 0 || cell[i] >= num_nodes_)
        invalid_argument(where + "node " + std::to_string(cell[i]) + " of column " + std::to_string(j) +
                         " is not a node of the mesh (" + std::to_string(num_nodes_) + " nodes)");
    const std::size_t nv = kind.vertex_nodes.size();
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t b = a + 1; b < nv; ++b)
        if (cell[kind.vertex_nodes[a]] == cell[kind.vertex_nodes[b]])
          invalid_argument(where + "two vertices of column " + std::to_string(j) + " are node " +
                           std::to_string(cell[kind.vertex_nodes[a]]));
  }
}

void Connectivity::add_cells(const CellKind& kind, const Index* data, Index cols, Index stride,
                             const std::vector<int>& colors) {
  discard_topology();
  int k = find_kind(kind.key);
  if (k < 0) {
    kinds_.push_back(kind);
    k = static_cast<int>(kinds_.size()) - 1;
  }
  const auto rows = static_cast<Index>(kind.num_nodes);
  if (cell_offsets_.empty()) cell_offsets_.push_back(0);
  // Geometric growth: meshes built from many small runs of cells (alternating kinds) stay linear
  const std::size_t needed = cell_nodes_.size() + at(rows * cols);
  if (needed > cell_nodes_.capacity()) cell_nodes_.reserve(std::max(needed, 2 * cell_nodes_.capacity()));
  for (Index j = 0; j < cols; ++j) {
    const Index* cell = data + j * stride;
    cell_nodes_.insert(cell_nodes_.end(), cell, cell + rows);
    cell_offsets_.push_back(static_cast<Index>(cell_nodes_.size()));
    cell_kinds_.push_back(k);
    cell_colors_.push_back(colors.empty() ? no_color : colors[at(j)]);
  }
}

void Connectivity::permute_cell_nodes(const std::vector<Index>& cells,
                                      const std::vector<std::vector<int>>& permutations) {
  if (cells.empty()) return;
  discard_topology();
  std::vector<Index> old;
  for (Index cell : cells) {
    const std::vector<int>& permutation = permutations[static_cast<std::size_t>(cell_kinds_[at(cell)])];
    Index* nodes = cell_nodes_.data() + cell_offsets_[at(cell)];
    old.assign(nodes, nodes + (cell_offsets_[at(cell) + 1] - cell_offsets_[at(cell)]));
    for (std::size_t k = 0; k < permutation.size(); ++k) nodes[k] = old[static_cast<std::size_t>(permutation[k])];
  }
}

void Connectivity::check_cell(Index cell, const char* where) const {
  if (cell < 0 || cell >= num_cells())
    invalid_argument(std::string(where) + ": cell " + std::to_string(cell) + " does not exist (" +
                     std::to_string(num_cells()) + " cells)");
}

// --- colours ---

void Connectivity::check_dim(int d, const char* where) const {
  if (d < 0 || d > dim_)
    invalid_argument(std::string(where) + ": dimension " + std::to_string(d) + " is not between 0 and " +
                     std::to_string(dim_));
}

std::vector<int>& Connectivity::colors(int d) {
  check_dim(d, "Mesh::colors");
  if (d == dim_) return cell_colors_;
  if (d == 0) return node_colors_;
  return mutable_topology().colors[static_cast<std::size_t>(d)];
}

const std::vector<int>& Connectivity::colors(int d) const {
  check_dim(d, "Mesh::colors");
  if (d == dim_) return cell_colors_;
  if (d == 0) return node_colors_;
  return topology().colors[static_cast<std::size_t>(d)];
}

std::map<int, std::string>& Connectivity::color_names(int d) {
  check_dim(d, "Mesh::color_names");
  return color_names_[static_cast<std::size_t>(d)];
}

const std::map<int, std::string>& Connectivity::color_names(int d) const {
  check_dim(d, "Mesh::color_names");
  return color_names_[static_cast<std::size_t>(d)];
}

// --- topology ---

const Topology& Connectivity::topology() const {
  if (const Topology* built = built_.load(std::memory_order_acquire)) return *built;
  Index unmatched = 0;
  const Topology* result = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    result = built_.load(std::memory_order_relaxed);
    if (!result) {
      topology_ = std::make_unique<Topology>(
          build_topology(dim_, kinds_, cell_kinds_, cell_offsets_, cell_nodes_, pending_colors_, unmatched, hanging_));
      result = topology_.get();
      built_.store(result, std::memory_order_release);
    }
  }
  // Outside the lock: the warning handler may use the mesh.
  if (unmatched > 0)
    warn("mesh: " + std::to_string(unmatched) +
         " coloured edges or faces are not edges or faces of the cells; their colours are ignored");
  return *result;
}

Topology& Connectivity::mutable_topology() {
  topology();
  return *topology_;
}

void Connectivity::discard_topology() {
  if (!topology_) return;
  const Topology& t = *topology_;
  for (int d = 1; d < dim_; ++d) {
    const auto ud = static_cast<std::size_t>(d);
    const std::vector<int>& colors = t.colors[ud];
    for (std::size_t e = 0; e < colors.size(); ++e) {
      if (colors[e] == no_color) continue;
      EntityKey key;
      const Index first = t.entity_offsets[ud][e];
      const Index last = t.entity_offsets[ud][e + 1];
      std::copy(t.entity_vertices[ud].begin() + first, t.entity_vertices[ud].begin() + last, key.vertices.begin());
      pending_colors_[ud][key] = colors[e];
    }
  }
  built_.store(nullptr, std::memory_order_release);
  topology_.reset();
}

void Connectivity::renumber_nodes(const std::vector<Index>& new_number, Index new_count) {
  discard_topology();
  for (Index& node : cell_nodes_) node = new_number[at(node)];
  for (KeyedColors& colors : pending_colors_) {
    KeyedColors renumbered;
    for (const auto& [key, color] : colors) {
      EntityKey new_key;
      bool kept = true;
      for (std::size_t k = 0; k < key.vertices.size() && key.vertices[k] >= 0; ++k) {
        new_key.vertices[k] = new_number[at(key.vertices[k])];
        kept = kept && new_key.vertices[k] >= 0;
      }
      const auto n = static_cast<std::ptrdiff_t>(std::count_if(key.vertices.begin(), key.vertices.end(),
                                                                [](Index v) { return v >= 0; }));
      std::sort(new_key.vertices.begin(), new_key.vertices.begin() + n);
      if (kept) renumbered[new_key] = color;
    }
    colors = std::move(renumbered);
  }
  // Hanging facets: their vertices renamed, dropped if a vertex disappears
  std::vector<HangingFacet> hanging;
  const auto rename = [&new_number](std::array<Index, 4>& vertices) {
    for (Index& v : vertices) {
      if (v < 0) break;
      v = new_number[at(v)];
      if (v < 0) return false;
    }
    return true;
  };
  for (HangingFacet facet : hanging_)
    if (rename(facet.coarse) && rename(facet.fine)) hanging.push_back(facet);
  hanging_ = std::move(hanging);
  // Marks of the tetrahedra: renamed, dropped if a vertex disappears
  std::vector<TetrahedronMarks> marks;
  const auto rename_all = [&new_number](Index* first, Index* last) {
    for (Index* v = first; v != last; ++v) {
      *v = new_number[at(*v)];
      if (*v < 0) return false;
    }
    return true;
  };
  for (TetrahedronMarks tetrahedron : marks_) {
    bool kept = rename_all(tetrahedron.vertices.data(), tetrahedron.vertices.data() + 4) &&
                rename_all(tetrahedron.refinement.data(), tetrahedron.refinement.data() + 2);
    for (auto& edge : tetrahedron.faces) kept = kept && rename_all(edge.data(), edge.data() + 2);
    if (kept) marks.push_back(tetrahedron);
  }
  marks_ = std::move(marks);
  std::vector<int> node_colors(at(new_count), no_color);
  for (std::size_t i = 0; i < new_number.size() && i < node_colors_.size(); ++i)
    if (new_number[i] >= 0) node_colors[at(new_number[i])] = node_colors_[i];
  node_colors_ = std::move(node_colors);
  num_nodes_ = new_count;
}

void Connectivity::set_hanging(std::vector<HangingFacet> hanging) {
  discard_topology();
  hanging_ = std::move(hanging);
}

}  // namespace fe::detail
