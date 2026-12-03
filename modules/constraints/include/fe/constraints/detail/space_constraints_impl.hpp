#pragma once
/// \file
/// Implementation of space_constraints.hpp.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

/// The checks of both versions of constrain_trace, made before any constraint is added, and the warning for the colours
/// that no facet has.
template <class T, int Dim, int SpaceDim>
void check_trace(const AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                 const std::vector<int>& colors, Index first) {
  const Family family = space.family();
  if (family == Family::DG || family == Family::DG_points)
    invalid_argument(std::string("constrain_trace: ") + name(family) +
                     " has no trace; its boundary conditions are weak, in the forms");
  if (first < 0 || first > constraints.num_dofs() - space.num_dofs())
    invalid_argument("constrain_trace: the " + std::to_string(space.num_dofs()) + " DOFs of the space from unknown " +
                     std::to_string(first) + " do not fit in the " + std::to_string(constraints.num_dofs()) +
                     " unknowns of the constraints");
  if (colors.empty()) return;
  // The colours of dimension 0 are those of the nodes.
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const std::vector<int>& facet_colors = mesh.colors(Dim - 1);
  std::vector<char> found(colors.size(), 0);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const int color = facet_colors[static_cast<std::size_t>(Dim == 1 ? mesh.vertex_node(f) : f)];
    for (std::size_t k = 0; k < colors.size(); ++k)
      if (colors[k] == color) found[k] = 1;
  }
  for (std::size_t k = 0; k < colors.size(); ++k)
    if (!found[k]) warn("constrain_trace: no facet has the colour " + std::to_string(colors[k]));
}

}  // namespace detail

template <class T, int Dim, int SpaceDim, class F, class>
void constrain_trace(AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                     const std::vector<int>& colors, Index first) {
  detail::check_trace(constraints, space, colors, first);
  // The DOFs of the trace, in a vector of the whole space, as module 3 writes them.
  Vector<T> u = Vector<T>::Zero(space.num_dofs());
  if (detail::is_hdiv(space.family()))
    detail::interpolate_boundary_flux("constrain_trace", space, f, u, colors);
  else
    interpolate_boundary(space, f, u, colors);
  for (const Index j : space.boundary_dofs(colors)) constraints.constrain(first + j, u(j));
}

template <class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                     const std::vector<int>& colors, Index first) {
  detail::check_trace(constraints, space, colors, first);
  for (const Index j : space.boundary_dofs(colors)) constraints.constrain(first + j);
}

}  // namespace fe
