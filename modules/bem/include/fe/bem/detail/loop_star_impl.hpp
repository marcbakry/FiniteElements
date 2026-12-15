#pragma once
/// \file
/// Implementation of loop_star: reads the cells and the edges of the surface from the space, for the algorithm compiled
/// in src/loop_star.cpp.

#include <array>
#include <string>
#include <vector>

#include "fe/bem/loop_star.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/space/cell_values.hpp"

namespace fe {
namespace detail {

/// An edge of a surface, with its RT_0 function.
struct SurfaceEdge {
  std::array<Index, 2> vertex{-1, -1};  ///< its ends, as the first cell runs (counterclockwise seen from its normal)
  std::array<Index, 2> cell{-1, -1};    ///< its cells; the second one is -1 on the boundary
  int outflow = 0;                      ///< the flux of its function out of the first cell: +1 or -1
  bool inside() const noexcept { return cell[1] >= 0; }
  /// The flux of its function out of one of its cells.
  int outflow_of(Index c) const noexcept { return c == cell[0] ? outflow : -outflow; }
  /// The cell on the other side of one of its cells.
  Index across(Index c) const noexcept { return c == cell[0] ? cell[1] : cell[0]; }
};

/// The edges of a surface, numbered like their RT_0 functions, and the edges of each cell: 3, or 4 (-1: none).
struct SurfaceGraph {
  std::vector<SurfaceEdge> edges;
  std::vector<std::array<Index, 4>> cells;
};

/// The decomposition of the functions of the edges of a surface (src/loop_star.cpp).
LoopStar<int> loop_star(const SurfaceGraph& surface);

}  // namespace detail

template <class T>
LoopStar<T> loop_star(const FunctionSpace<T, 2, 3>& rt0) {
  const Mesh<T, 2, 3>& mesh = rt0.mesh();
  if (rt0.family() != Family::RT || rt0.orders()[0] != 0)
    detail::invalid_argument(std::string("loop_star: the space is ") + detail::name(rt0.family()) + " of order " +
                             std::to_string(rt0.orders()[0]) + ", and only RT 0 has a decomposition");
  if (rt0.options().broken) detail::invalid_argument("loop_star: the space is broken");
  if (!mesh.conforming()) detail::invalid_argument("loop_star: the mesh has hanging edges");

  detail::SurfaceGraph surface;
  surface.edges.resize(static_cast<std::size_t>(rt0.num_dofs()));
  surface.cells.assign(static_cast<std::size_t>(mesh.num_cells()), {-1, -1, -1, -1});
  CellValues<T, 2, 3> values(rt0);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const ReferenceElement<T, 2>& reference = reference_element<T, 2>(mesh.cell_shape(c));
    const Span<Index> vertices = mesh.cell_entities(c, 0);
    values.reinit(c, quadrature<T, 2>(mesh.cell_shape(c), 0));
    const auto divergence = values.div_bf()[0];
    for (int i = 0; i < values.size(); ++i) {  // function i of the cell is that of its edge i
      const Index e = values.dofs()[i];
      surface.cells[static_cast<std::size_t>(c)][static_cast<std::size_t>(i)] = e;
      detail::SurfaceEdge& edge = surface.edges[static_cast<std::size_t>(e)];
      if (edge.cell[0] >= 0) {
        edge.cell[1] = c;
        continue;
      }
      // The vertices of the cell go round it: an edge joins a vertex to the next one, or the other way round.
      int a = reference.entity_vertices(1, i)[0], b = reference.entity_vertices(1, i)[1];
      if (b != (a + 1) % static_cast<int>(vertices.size())) std::swap(a, b);
      // The flux of the function out of the cell, +1 or -1, is the integral of its divergence, which has one sign.
      edge = {{vertices[a], vertices[b]}, {c, -1}, divergence(i) > T(0) ? 1 : -1};
    }
  }
  const LoopStar<int> found = detail::loop_star(surface);
  return {found.loops.template cast<T>(), found.stars.template cast<T>(), found.globals.template cast<T>()};
}

}  // namespace fe
