#pragma once
/// \file
/// Implementation of space_constraints.hpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

/// Throws if the DOFs of the space, from unknown `first`, do not fit in the unknowns of the constraints.
template <class T, int Dim, int SpaceDim>
void check_block(const char* function, const AffineConstraints<T>& constraints,
                 const FunctionSpace<T, Dim, SpaceDim>& space, Index first) {
  if (first < 0 || first > constraints.num_dofs() - space.num_dofs())
    invalid_argument(std::string(function) + ": the " + std::to_string(space.num_dofs()) +
                     " DOFs of the space from unknown " + std::to_string(first) + " do not fit in the " +
                     std::to_string(constraints.num_dofs()) + " unknowns of the constraints");
}

/// Warns for each of the colours that no facet has.
template <class T, int Dim, int SpaceDim>
void warn_missing_colors(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space,
                         const std::vector<int>& colors) {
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
    if (!found[k]) warn(std::string(function) + ": no facet has the colour " + std::to_string(colors[k]));
}

/// The checks of both versions of constrain_trace, made before any constraint is added, and the warning for the colours
/// that no facet has.
template <class T, int Dim, int SpaceDim>
void check_trace(const AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                 const std::vector<int>& colors, Index first) {
  const Family family = space.family();
  if (family == Family::DG || family == Family::DG_points)
    invalid_argument(std::string("constrain_trace: ") + name(family) +
                     " has no trace; its boundary conditions are weak, in the forms");
  check_block("constrain_trace", constraints, space, first);
  warn_missing_colors("constrain_trace", space, colors);
}

/// A point, as "(x, y)", for messages.
template <class Derived>
std::string point_text(const Eigen::MatrixBase<Derived>& x) {
  std::ostringstream text;
  text << '(';
  for (Eigen::Index a = 0; a < x.size(); ++a) text << (a > 0 ? ", " : "") << x(a);
  text << ')';
  return text.str();
}

/// The partner of each source DOF for constrain_periodic: the target DOF whose point lies at the image of the point of
/// the source, within `tolerance`. Throws std::invalid_argument, before anything is constrained, if a source has no
/// partner or several, if two sources have the same partner, or if some targets are no partner (the DOFs of the two
/// sides do not match). The targets are sorted along the axis where their points spread most, so that each source
/// looks only at the targets whose coordinate on that axis is within the tolerance.
template <class T, int SpaceDim>
std::vector<Index> periodic_partners(const PointMatrix<T, SpaceDim>& points, const std::vector<Index>& sources,
                                     const std::vector<Index>& targets, const Matrix<T>& images, T tolerance) {
  const auto column = [&points](Index dof) { return points.col(dof); };
  int axis = 0;
  if (!targets.empty()) {
    Eigen::Matrix<T, SpaceDim, 1> low = column(targets[0]), high = low;
    for (const Index t : targets) {
      low = low.cwiseMin(column(t));
      high = high.cwiseMax(column(t));
    }
    (high - low).maxCoeff(&axis);
  }
  std::vector<Index> order = targets;
  std::sort(order.begin(), order.end(), [&](Index a, Index b) {
    return points(axis, a) < points(axis, b) || (points(axis, a) == points(axis, b) && a < b);
  });

  std::vector<Index> partners(sources.size(), -1);
  for (std::size_t s = 0; s < sources.size(); ++s) {
    const auto image = images.col(static_cast<Eigen::Index>(s));
    const T low = image(axis) - tolerance;
    auto k = std::lower_bound(order.begin(), order.end(), low, [&](Index t, T value) { return points(axis, t) < value; });
    std::vector<Index> found;
    for (; k != order.end() && points(axis, *k) <= image(axis) + tolerance; ++k)
      if ((column(*k) - image).norm() <= tolerance) found.push_back(*k);
    const std::string where =
        "constrain_periodic: DOF " + std::to_string(sources[s]) + " at " + point_text(column(sources[s]));
    if (found.empty()) {
      std::ostringstream text;
      text << where << " has no partner: no DOF of the target colours lies at its image " << point_text(image);
      if (targets.empty()) {
        text << " (the target colours have no DOF)";
      } else {
        T nearest = std::numeric_limits<T>::infinity();
        for (const Index t : targets) nearest = std::min(nearest, T((column(t) - image).norm()));
        text << "; the nearest is at distance " << nearest;
      }
      invalid_argument(text.str());
    }
    if (found.size() > 1)
      invalid_argument(where + " has several partners at its image " + point_text(image) + ": DOFs " +
                       std::to_string(found[0]) + " and " + std::to_string(found[1]));
    partners[s] = found[0];
  }

  // One-to-one: two sources never share a partner, and every target is one.
  std::vector<std::pair<Index, std::size_t>> taken(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) taken[s] = {partners[s], s};
  std::sort(taken.begin(), taken.end());
  for (std::size_t s = 1; s < taken.size(); ++s)
    if (taken[s].first == taken[s - 1].first)
      invalid_argument("constrain_periodic: DOFs " + std::to_string(sources[taken[s - 1].second]) + " and " +
                       std::to_string(sources[taken[s].second]) + " have the same partner " +
                       std::to_string(taken[s].first) + ": the transform is not one-to-one on these DOFs");
  if (targets.size() != sources.size())
    invalid_argument("constrain_periodic: the colours have " + std::to_string(sources.size()) +
                     " DOFs and the target colours " + std::to_string(targets.size()) +
                     ", so some DOFs of the target colours are no image: the DOFs of the two sides do not match");
  return partners;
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

template <class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                        const std::vector<int>& colors, const std::vector<int>& target_colors, Transform&& transform,
                        detail::NoDeduction<T> factor, Index first) {
  if (!detail::is_h1(space.family()))
    detail::invalid_argument(std::string("constrain_periodic: ") + detail::name(space.family()) +
                             " is not a scalar point family (Lagrange or Serendipity)");
  detail::check_block("constrain_periodic", constraints, space, first);
  detail::warn_missing_colors("constrain_periodic", space, colors);
  detail::warn_missing_colors("constrain_periodic", space, target_colors);
  const std::vector<Index> sources = space.boundary_dofs(colors);
  const std::vector<Index> targets = space.boundary_dofs(target_colors);
  const PointMatrix<T, SpaceDim> points = space.dof_points();

  // The images of the points of the sources, matched within a tolerance relative to the size of the mesh.
  PointMatrix<T, SpaceDim> x(SpaceDim, static_cast<Eigen::Index>(sources.size()));
  for (std::size_t s = 0; s < sources.size(); ++s) x.col(static_cast<Eigen::Index>(s)) = points.col(sources[s]);
  Matrix<T> images(SpaceDim, x.cols());
  const PointsIn<T, SpaceDim> in(x);
  MatrixOut<T> out(images);
  transform(in, out);
  const PointMatrix<T, SpaceDim>& nodes = space.mesh().nodes();
  const T diagonal = nodes.cols() > 0 ? T((nodes.rowwise().maxCoeff() - nodes.rowwise().minCoeff()).norm()) : T(0);
  const std::vector<Index> partners = detail::periodic_partners(
      points, sources, targets, images, T(std::sqrt(std::numeric_limits<T>::epsilon())) * diagonal);

  for (std::size_t s = 0; s < sources.size(); ++s) {
    const Index j = sources[s], k = partners[s];
    if (j != k)
      constraints.constrain(first + j, {{first + k, factor}});
    else if (factor != T(1))
      constraints.constrain(first + j);  // x_j = factor x_j with factor != 1: x_j = 0
  }
}

}  // namespace fe
