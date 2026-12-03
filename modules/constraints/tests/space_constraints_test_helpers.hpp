#pragma once
// Helpers of the tests of the constraints of a space (module 4, phases 3 and 4): coloured boxes, the values of closed
// constraints, the capture of warnings, and the projection of a function under constraints. The meshes come from the
// tests of modules 2 and 3.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>

#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "constraints_test_helpers.hpp"
#include "fe/constraints/space_constraints.hpp"
#include "fe/reference/warning.hpp"
#include "space_test_helpers.hpp"

namespace fe::test {

/// Centre of facet f of a mesh: the mean of its vertices.
template <class T, int Dim, int SpaceDim>
Eigen::Matrix<T, SpaceDim, 1> facet_centre(const Mesh<T, Dim, SpaceDim>& mesh, Index f) {
  const Span<Index> vertices = mesh.entity_vertices(Dim - 1, f);
  Eigen::Matrix<T, SpaceDim, 1> centre = Eigen::Matrix<T, SpaceDim, 1>::Zero();
  for (Index k = 0; k < vertices.size(); ++k) centre += mesh.nodes().col(vertices[k]);
  return centre / T(vertices.size());
}

/// Colours the facets on the sides of the box [0, size(0)] x ... (the first Dim coordinates): 1 + 2a on the side
/// x_a = 0, 2 + 2a on the side x_a = size(a). With wall > 0, the interior facets on the plane x_0 = wall_x get the
/// colour `wall`. The other facets keep fe::no_color.
template <class T, int Dim, int SpaceDim>
void colour_box(Mesh<T, Dim, SpaceDim>& mesh, const std::array<T, Dim>& size, int wall = 0, T wall_x = 0) {
  const T eps = T(1e-3);
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(Dim - 1);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const Eigen::Matrix<T, SpaceDim, 1> centre = facet_centre(mesh, f);
    for (int a = 0; a < Dim; ++a) {
      if (std::abs(centre(a)) < eps) colors(f) = 1 + 2 * a;
      if (std::abs(centre(a) - size[static_cast<std::size_t>(a)]) < eps) colors(f) = 2 + 2 * a;
    }
    if (wall > 0 && std::abs(centre(0) - wall_x) < eps && mesh.entity_cells(Dim - 1, f).size() > 1) colors(f) = wall;
  }
}

/// The constrained unknowns of closed constraints made of Dirichlet lines, with their values.
template <class T>
std::map<Index, T> constrained_values(const AffineConstraints<T>& constraints) {
  const Matrix<T> g = expand(constraints, Matrix<T>::Zero(static_cast<Index>(constraints.free_dofs().size()), 1));
  std::map<Index, T> out;
  for (Index i = 0; i < constraints.num_dofs(); ++i)
    if (constraints.is_constrained(i)) out.emplace(i, g(i, 0));
  return out;
}

/// Captures the warnings while it lives, then restores a handler that prints them.
struct WarningCapture {
  std::vector<std::string> messages;
  WarningCapture() {
    set_warning_handler([this](std::string_view message) { messages.emplace_back(message); });
  }
  ~WarningCapture() {
    set_warning_handler([](std::string_view message) { std::cerr << "fe warning: " << message << '\n'; });
  }
  WarningCapture(const WarningCapture&) = delete;
  WarningCapture& operator=(const WarningCapture&) = delete;
};

/// Mass matrix of a space and load vector of a function u (value_size() components), with a rule of order `order`.
template <class T, int Dim, int SpaceDim, class F>
std::pair<Matrix<T>, Vector<T>> mass_system(const FunctionSpace<T, Dim, SpaceDim>& space, const F& u, int order) {
  const Index n = space.num_dofs();
  std::pair<Matrix<T>, Vector<T>> system(Matrix<T>::Zero(n, n), Vector<T>::Zero(n));
  CellValues<T, Dim, SpaceDim> values(space);
  Matrix<T> u_q;
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(space.mesh().cell_shape(c), order));
    const Span<Index> dofs = values.dofs();
    const VectorView<T> w = values.weights();
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    u_q.resize(space.value_size(), values.num_points());
    u(values.points(), u_q);
    for (int q = 0; q < values.num_points(); ++q) {
      const auto psi = bf[q];
      for (int i = 0; i < values.size(); ++i) {
        system.second(dofs[i]) += w(q) * psi.row(i).dot(u_q.col(q));
        for (int j = 0; j < values.size(); ++j) system.first(dofs[i], dofs[j]) += w(q) * psi.row(i).dot(psi.row(j));
      }
    }
  }
  return system;
}

/// The solution of the mass system of u under the constraints (closed), by the reduction.
template <class T, int Dim, int SpaceDim, class F>
Matrix<T> projection(const AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, const F& u,
                     int order) {
  const std::pair<Matrix<T>, Vector<T>> system = mass_system(space, u, order);
  const Matrix<T> reduced = reduce(constraints, system.first);
  const Matrix<T> rhs = reduce_rhs(constraints, system.first, system.second);
  const Matrix<T> solution = reduced.ldlt().solve(rhs);
  return expand(constraints, solution);
}

}  // namespace fe::test
