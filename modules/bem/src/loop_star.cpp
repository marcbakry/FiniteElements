// The loops, the stars and the global loops of a surface (loop_star.hpp), from the graph of its cells and edges.
//
// An RT_0 function without flux through the boundary is a flow from cell to cell across the inside edges.
// - The star of a cell is the flow out of it. The stars of a part add up to zero, and all of them but one are
//   independent. The flows orthogonal to the stars are those without divergence.
// - A spanning tree of the cells (per part) leaves edges out, the cotree. Each edge of the cotree closes one cycle of
//   cells through the tree, and these cycles are a basis of the flows without divergence: such a flow is given by its
//   values on the cotree.
// - The loop of a vertex has the value +1 or -1 on the edges that end at the vertex. On the cotree, the loops are
//   therefore the incidence matrix of a graph between the vertices. The edges of a spanning forest of this graph give
//   its independent rows: the loops take the place of their cycles in the basis, and the cycles of the other edges of
//   the cotree are the global loops.
// The vertices of the boundary have no loop: they are one node of the graph, the ground. The loops of a closed part,
// which the ground does not reach, add up to zero, and one of them is left out. The genus and the holes are never
// computed.
#include "fe/bem/loop_star.hpp"

#include <numeric>

namespace fe::detail {
namespace {

std::size_t at(Index i) { return static_cast<std::size_t>(i); }

/// A partition of 0, ..., n - 1, whose sets are joined two by two. A set is known by one of its members, its root.
class DisjointSets {
 public:
  explicit DisjointSets(std::size_t n) : parent_(n) { std::iota(parent_.begin(), parent_.end(), std::size_t(0)); }
  std::size_t root(std::size_t i) {
    while (parent_[i] != i) i = parent_[i] = parent_[parent_[i]];  // halves the path on the way
    return i;
  }
  /// Joins the sets of i and j; false if they are the same already.
  bool join(std::size_t i, std::size_t j) {
    i = root(i);
    j = root(j);
    parent_[j] = i;
    return i != j;
  }

 private:
  std::vector<std::size_t> parent_;
};

/// The columns of a matrix of +1 and -1, one function after the other.
struct Columns {
  std::vector<Eigen::Triplet<int>> entries;
  Index count = 0;
  void add(std::size_t edge, Index function, int sign) {
    entries.emplace_back(static_cast<int>(edge), static_cast<int>(function), sign);
  }
  Eigen::SparseMatrix<int> matrix(std::size_t num_edges) const {
    Eigen::SparseMatrix<int> result(static_cast<Index>(num_edges), count);
    result.setFromTriplets(entries.begin(), entries.end());
    return result;
  }
};

/// The spanning trees of the cells, one per part, each in breadth from its first cell so that the cycles are short.
struct CellTrees {
  std::vector<Index> up;       ///< the edge of each cell to its parent; -1 for the first cell of a part
  std::vector<int> depth;      ///< the number of edges to the first cell
  std::vector<char> has_edge;  ///< whether an edge is in a tree

  explicit CellTrees(const SurfaceGraph& surface)
      : up(surface.cells.size(), -1), depth(surface.cells.size(), -1), has_edge(surface.edges.size(), 0) {
    std::vector<std::size_t> queue;
    for (std::size_t first = 0; first < surface.cells.size(); ++first) {
      if (depth[first] >= 0) continue;
      depth[first] = 0;
      queue.assign(1, first);
      for (std::size_t q = 0; q < queue.size(); ++q) {
        const std::size_t c = queue[q];
        for (const Index e : surface.cells[c]) {
          if (e < 0 || !surface.edges[at(e)].inside()) continue;
          const std::size_t next = at(surface.edges[at(e)].across(static_cast<Index>(c)));
          if (depth[next] >= 0) continue;
          depth[next] = depth[c] + 1;
          up[next] = e;
          has_edge[at(e)] = 1;
          queue.push_back(next);
        }
      }
    }
  }
};

/// The flow along the cycle that edge e closes in the tree: from its first cell to the second one across it, then back
/// through the tree.
void add_cycle(const SurfaceGraph& surface, const CellTrees& trees, std::size_t e, Columns& globals) {
  const Index f = globals.count++;
  globals.add(e, f, surface.edges[e].outflow);
  Index from = surface.edges[e].cell[1], to = surface.edges[e].cell[0];
  while (from != to) {
    // The deeper of the two ends goes up: the flow leaves `from`, and enters `to`.
    const bool leaves = trees.depth[at(from)] >= trees.depth[at(to)];
    Index& c = leaves ? from : to;
    const std::size_t up = at(trees.up[at(c)]);
    const int out = surface.edges[up].outflow_of(c);
    globals.add(up, f, leaves ? out : -out);
    c = surface.edges[up].across(c);
  }
}

}  // namespace

LoopStar<int> loop_star(const SurfaceGraph& surface) {
  const std::size_t num_edges = surface.edges.size();
  Columns loops, stars, globals;

  const CellTrees trees(surface);
  for (std::size_t c = 0; c < surface.cells.size(); ++c) {
    if (trees.up[c] < 0) continue;  // one star less per part
    for (const Index e : surface.cells[c])
      if (e >= 0 && surface.edges[at(e)].inside())
        stars.add(at(e), stars.count, surface.edges[at(e)].outflow_of(static_cast<Index>(c)));
    ++stars.count;
  }

  // The nodes of the graph of the loops: the ends of the edges (2 e + k for end k of edge e), joined around each vertex
  // from cell to cell. Parts of the surface that touch at a vertex only stay apart. The boundary edges join the ground.
  const std::size_t ground = 2 * num_edges;
  DisjointSets sets(ground + 1);
  for (const std::array<Index, 4>& cell : surface.cells)
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; j < i; ++j)
        for (std::size_t k = 0; k < 4 && cell[i] >= 0 && cell[j] >= 0; ++k)
          if (surface.edges[at(cell[i])].vertex[k / 2] == surface.edges[at(cell[j])].vertex[k % 2])
            sets.join(2 * at(cell[i]) + k / 2, 2 * at(cell[j]) + k % 2);
  for (std::size_t e = 0; e < num_edges; ++e)
    if (!surface.edges[e].inside()) {
      sets.join(ground, 2 * e);
      sets.join(ground, 2 * e + 1);
    }
  std::vector<std::size_t> node(ground + 1);
  for (std::size_t end = 0; end <= ground; ++end) node[end] = sets.root(end);

  // The cotree: an edge that joins two sets of nodes is in the spanning forest; any other one gives a global loop.
  for (std::size_t e = 0; e < num_edges; ++e)
    if (surface.edges[e].inside() && !trees.has_edge[e] && !sets.join(node[2 * e], node[2 * e + 1]))
      add_cycle(surface, trees, e, globals);

  // The loops: one per node, except the ground and the root of each set that the ground does not reach. The flow
  // counterclockwise around the end of an edge leaves its first cell; around its start, it enters this cell.
  std::vector<Index> number(ground + 1, -1);
  for (std::size_t end = 0; end < ground; ++end) {
    const std::size_t n = node[end];
    if (n == node[ground] || (n == sets.root(n) && n != sets.root(ground))) continue;
    if (number[n] < 0) number[n] = loops.count++;
    const int outflow = surface.edges[end / 2].outflow;
    loops.add(end / 2, number[n], end % 2 == 1 ? outflow : -outflow);
  }
  return {loops.matrix(num_edges), stars.matrix(num_edges), globals.matrix(num_edges)};
}

}  // namespace fe::detail
