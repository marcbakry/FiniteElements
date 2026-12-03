// Topology of a mesh: global numbering of the vertices, edges, faces and cells, built from the connectivity only.

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <utility>

#include "fe/mesh/detail/connectivity.hpp"
#include "fe/reference/detail/topology.hpp"
#include "fe/reference/orientation.hpp"

namespace fe::detail {
namespace {

/// Finaliser of splitmix64: spreads the bits of x.
std::uint64_t mix(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

std::size_t at(Index i) noexcept { return static_cast<std::size_t>(i); }

/// Fills the list of the cells of each entity of dimension d from cell_entities[d] (counting sort).
void list_cells(Topology& t, int d, Index num_cells) {
  const auto ud = static_cast<std::size_t>(d);
  const Index num_entities = t.num_entities(d);
  std::vector<Index>& offsets = t.cell_list_offsets[ud];
  offsets.assign(at(num_entities) + 1, 0);
  for (Index e : t.cell_entities[ud]) ++offsets[at(e) + 1];
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  std::vector<Index> next(offsets.begin(), offsets.end() - 1);
  t.entity_cells[ud].resize(t.cell_entities[ud].size());
  for (Index c = 0; c < num_cells; ++c) {
    const Index first = t.cell_offsets[ud][at(c)];
    for (Index s = first; s < t.cell_offsets[ud][at(c) + 1]; ++s) {
      const Index e = t.cell_entities[ud][at(s)];
      t.entity_cells[ud][at(next[at(e)]++)] = CellEntity{c, static_cast<int>(s - first)};
    }
  }
}

}  // namespace

std::size_t EntityKeyHash::operator()(const EntityKey& key) const noexcept {
  std::uint64_t h = 0;
  for (Index v : key.vertices) h = mix(h ^ static_cast<std::uint64_t>(v));
  return static_cast<std::size_t>(h);
}

Topology build_topology(int dim, const std::vector<CellKind>& kinds, const std::vector<int>& cell_kinds,
                        const std::vector<Index>& cell_offsets, const std::vector<Index>& cell_nodes,
                        std::array<KeyedColors, 4>& pending, Index& unmatched,
                        const std::vector<HangingFacet>& hanging) {
  Topology t;
  t.dim = dim;
  unmatched = 0;
  const auto num_cells = static_cast<Index>(cell_kinds.size());
  const auto kind_of = [&](Index c) -> const CellKind& { return kinds[static_cast<std::size_t>(cell_kinds[at(c)])]; };
  // Node of local vertex v of cell c.
  const auto vertex = [&](Index c, int v) {
    return cell_nodes[at(cell_offsets[at(c)]) + static_cast<std::size_t>(kind_of(c).vertex_nodes[static_cast<std::size_t>(v)])];
  };

  // Vertices, in order of first appearance.
  Index max_node = -1;
  for (Index node : cell_nodes) max_node = std::max(max_node, node);
  std::vector<Index> node_vertex(at(max_node + 1), -1);
  for (Index c = 0; c < num_cells; ++c) {
    const int nv = fe::num_vertices(kind_of(c).key.shape);
    for (int v = 0; v < nv; ++v) {
      const Index node = vertex(c, v);
      if (node_vertex[at(node)] < 0) {
        node_vertex[at(node)] = static_cast<Index>(t.vertex_nodes.size());
        t.vertex_nodes.push_back(node);
      }
    }
  }

  std::unordered_map<EntityKey, Index, EntityKeyHash> facet_ids;  // facets by their vertices, if some facet hangs
  for (int d = 0; d <= dim; ++d) {
    const auto ud = static_cast<std::size_t>(d);
    std::vector<Index>& offsets = t.cell_offsets[ud];
    std::vector<Index>& entities = t.cell_entities[ud];
    std::vector<std::uint8_t>& orientations = t.cell_orientations[ud];
    std::vector<Index>& entity_offsets = t.entity_offsets[ud];
    std::vector<Index>& entity_vertices = t.entity_vertices[ud];
    offsets.reserve(at(num_cells) + 1);
    offsets.push_back(0);
    entity_offsets.push_back(0);

    if (d == dim) {
      // The cells themselves; their vertices, sorted.
      for (Index c = 0; c < num_cells; ++c) {
        entities.push_back(c);
        orientations.push_back(0);
        offsets.push_back(c + 1);
        const int nv = fe::num_vertices(kind_of(c).key.shape);
        const auto first = entity_vertices.size();
        for (int v = 0; v < nv; ++v) entity_vertices.push_back(vertex(c, v));
        std::sort(entity_vertices.begin() + static_cast<std::ptrdiff_t>(first), entity_vertices.end());
        entity_offsets.push_back(static_cast<Index>(entity_vertices.size()));
      }
    } else if (d == 0) {
      for (Index c = 0; c < num_cells; ++c) {
        const int nv = fe::num_vertices(kind_of(c).key.shape);
        for (int v = 0; v < nv; ++v) {
          entities.push_back(node_vertex[at(vertex(c, v))]);
          orientations.push_back(0);
        }
        offsets.push_back(static_cast<Index>(entities.size()));
      }
      for (std::size_t v = 0; v < t.vertex_nodes.size(); ++v) {
        entity_vertices.push_back(t.vertex_nodes[v]);
        entity_offsets.push_back(static_cast<Index>(v + 1));
      }
    } else {
      // Edges and faces, identified by their sorted vertices.
      std::unordered_map<EntityKey, Index, EntityKeyHash> ids;
      for (Index c = 0; c < num_cells; ++c) {
        const fe::detail::EntityTable& table = fe::detail::entities(kind_of(c).key.shape, d);
        for (int i = 0; i < table.count; ++i) {
          const int first = table.offsets[i];
          const int n = table.offsets[i + 1] - first;
          Index global[4] = {-1, -1, -1, -1};
          for (int k = 0; k < n; ++k) global[k] = vertex(c, table.vertices[first + k]);
          EntityKey key;
          std::copy(global, global + n, key.vertices.begin());
          std::sort(key.vertices.begin(), key.vertices.begin() + n);
          const auto inserted = ids.try_emplace(key, static_cast<Index>(entity_offsets.size()) - 1);
          if (inserted.second) {
            entity_vertices.insert(entity_vertices.end(), key.vertices.begin(), key.vertices.begin() + n);
            entity_offsets.push_back(static_cast<Index>(entity_vertices.size()));
          }
          entities.push_back(inserted.first->second);
          orientations.push_back(static_cast<std::uint8_t>(fe::orientation(table.shapes[i], global)));
        }
        offsets.push_back(static_cast<Index>(entities.size()));
      }
      // Colours waiting for these entities.
      std::vector<int>& colors = t.colors[ud];
      colors.assign(at(t.num_entities(d)), no_color);
      for (const auto& [key, color] : pending[ud]) {
        const auto found = ids.find(key);
        if (found == ids.end())
          ++unmatched;
        else
          colors[at(found->second)] = color;
      }
      if (d == dim - 1 && !hanging.empty()) facet_ids = std::move(ids);
    }
    pending[ud].clear();
    list_cells(t, d, num_cells);
  }

  // Cells on the other side of each facet: those that share it, then, across a hanging facet, the cells of the
  // facets on its other side.
  if (dim >= 1) {
    const auto uf = static_cast<std::size_t>(dim - 1);
    std::vector<std::pair<Index, Index>> pairs;  // (facet, facet on the other side of a hanging facet)
    const auto find = [&facet_ids](const std::array<Index, 4>& vertices) {
      EntityKey key;
      std::size_t n = 0;
      while (n < vertices.size() && vertices[n] >= 0) {
        key.vertices[n] = vertices[n];
        ++n;
      }
      std::sort(key.vertices.begin(), key.vertices.begin() + static_cast<std::ptrdiff_t>(n));
      const auto found = facet_ids.find(key);
      return found == facet_ids.end() ? Index(-1) : found->second;
    };
    if (!hanging.empty()) t.hanging_records.assign(at(t.num_entities(dim - 1)), -1);
    for (std::size_t r = 0; r < hanging.size(); ++r) {
      const HangingFacet& facet = hanging[r];
      const Index coarse = find(facet.coarse);
      const Index fine = find(facet.fine);
      if (coarse < 0 || fine < 0) continue;
      pairs.emplace_back(coarse, fine);
      pairs.emplace_back(fine, coarse);
      if (t.hanging_records[at(fine)] < 0) t.hanging_records[at(fine)] = static_cast<Index>(r);
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    t.neighbour_offsets.reserve(t.cell_entities[uf].size() + 1);
    t.neighbour_offsets.push_back(0);
    for (Index c = 0; c < num_cells; ++c) {
      const Index first = t.cell_offsets[uf][at(c)];
      for (Index s = first; s < t.cell_offsets[uf][at(c) + 1]; ++s) {
        const Index e = t.cell_entities[uf][at(s)];
        const auto local = static_cast<int>(s - first);
        for (Index k = t.cell_list_offsets[uf][at(e)]; k < t.cell_list_offsets[uf][at(e) + 1]; ++k) {
          const CellEntity& other = t.entity_cells[uf][at(k)];
          if (other.cell != c || other.entity != local) t.neighbours.push_back(other);
        }
        auto pair = std::lower_bound(pairs.begin(), pairs.end(), std::make_pair(e, Index(-1)));
        for (; pair != pairs.end() && pair->first == e; ++pair)
          for (Index k = t.cell_list_offsets[uf][at(pair->second)]; k < t.cell_list_offsets[uf][at(pair->second) + 1]; ++k)
            t.neighbours.push_back(t.entity_cells[uf][at(k)]);
        t.neighbour_offsets.push_back(static_cast<Index>(t.neighbours.size()));
      }
    }
  }
  return t;
}

}  // namespace fe::detail
