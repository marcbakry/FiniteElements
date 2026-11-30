#pragma once
// Internal to the library: tools to build the master data of the elements, in long double.

#include <Eigen/Dense>

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "fe/elements/detail/element_data.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe::detail {

using R = long double;
template <int Dim>
using RPoint = Eigen::Matrix<R, Dim, 1>;
using RMatrix = Matrix<R>;

/// Internal inconsistency: a bug, not a user error.
[[noreturn]] inline void internal_error(const std::string& message) { throw std::logic_error("fe internal error: " + message); }

/// 1D nodes of a family on [0, 1], in increasing order: degree + 1 points.
std::vector<R> nodes_1d(NodeFamily family, int degree);

/// Sub-entity (dimension, index) of a reference element with exactly these local vertices, in any order.
std::array<int, 2> find_entity(Shape shape, std::vector<int> vertices);

/// Orders per direction of a normalised key (the single order repeated).
inline std::array<int, 3> orders_of(const ElementKey& key) {
  std::array<int, 3> p{key.orders[0], key.orders[0], key.orders[0]};
  for (int d = 0; d < key.orders.size(); ++d) p[static_cast<std::size_t>(d)] = key.orders[d];
  return p;
}

/// Orders object for a sub-entity of dimension dim from orders per direction.
inline Orders make_orders(int dim, const std::array<int, 3>& p) {
  bool same = true;
  for (int d = 1; d < dim; ++d) same = same && p[static_cast<std::size_t>(d)] == p[0];
  if (same || dim <= 1) return Orders(p[0]);
  return dim == 2 ? Orders{p[0], p[1]} : Orders{p[0], p[1], p[2]};
}

/// Collects the DOFs of an element: each DOF is a functional sum_t coefficient_t . u(point_t). DOFs must be added
/// sub-entity after sub-entity (vertices, edges, faces, interior).
template <int Dim>
struct DofBuilder {
  struct Term {
    int point;
    std::array<R, 3> coefficient;
  };
  struct Dof {
    int entity_dim, entity_index;
    RPoint<Dim> localisation, direction;
    std::vector<Term> terms;
  };

  std::vector<RPoint<Dim>> points;
  std::vector<Dof> dofs;

  int add_point(const RPoint<Dim>& x) {
    points.push_back(x);
    return static_cast<int>(points.size()) - 1;
  }

  /// Point DOF: u(x) (scalar) or u(x) . direction (vector).
  void point(int entity_dim, int entity_index, const RPoint<Dim>& x, const RPoint<Dim>& direction, bool vector) {
    Term t{add_point(x), {1, 0, 0}};
    if (vector)
      for (int a = 0; a < Dim; ++a) t.coefficient[static_cast<std::size_t>(a)] = direction(a);
    dofs.push_back(Dof{entity_dim, entity_index, x, direction, {t}});
  }

  void add(int entity_dim, int entity_index, const RPoint<Dim>& localisation, const RPoint<Dim>& direction,
           std::vector<Term> terms) {
    dofs.push_back(Dof{entity_dim, entity_index, localisation, direction, std::move(terms)});
  }

  /// Fills size, entity_dofs, dof_points, dof_directions, interpolation_points and interpolation_matrix.
  void finish(ElementData<R, Dim>& data, int value_size) const {
    const auto& reference = reference_element<R, Dim>(data.key.shape);
    data.size = static_cast<int>(dofs.size());
    data.value_size = value_size;
    for (int d = 0; d <= Dim; ++d) data.entity_dofs[static_cast<std::size_t>(d)].assign(static_cast<std::size_t>(reference.num_entities(d)), {});
    data.dof_points.resize(Dim, data.size);
    data.dof_directions.resize(Dim, data.size);
    std::array<int, 2> previous{0, 0};
    for (int i = 0; i < data.size; ++i) {
      const Dof& dof = dofs[static_cast<std::size_t>(i)];
      const std::array<int, 2> owner{dof.entity_dim, dof.entity_index};
      if (owner < previous) internal_error("DOFs are not grouped by sub-entity");
      previous = owner;
      data.entity_dofs[static_cast<std::size_t>(dof.entity_dim)][static_cast<std::size_t>(dof.entity_index)].push_back(i);
      data.dof_points.col(i) = dof.localisation;
      data.dof_directions.col(i) = dof.direction;
    }
    const Eigen::Index m = static_cast<Eigen::Index>(points.size());
    data.interpolation_points.resize(Dim, m);
    for (Eigen::Index q = 0; q < m; ++q) data.interpolation_points.col(q) = points[static_cast<std::size_t>(q)];
    data.interpolation_matrix = RMatrix::Zero(data.size, value_size * m);
    for (int i = 0; i < data.size; ++i)
      for (const Term& t : dofs[static_cast<std::size_t>(i)].terms)
        for (int c = 0; c < value_size; ++c)
          data.interpolation_matrix(i, value_size * t.point + c) += t.coefficient[static_cast<std::size_t>(c)];
  }
};

/// Key of the trace of an element on sub-entity (d, i); false if the family has no trace there.
template <int Dim>
bool trace_key(const ElementKey& key, int d, int i, ElementKey& trace);

/// Builders of the families: they fill everything but the traces and the transformations.
template <int Dim>
ElementData<R, Dim> build_scalar(const ElementKey& key);
template <int Dim>
ElementData<R, Dim> build_vector(const ElementKey& key);

/// Basis dual to the DOFs of data, as combinations of its kernel functions: sets data.coefficients.
template <int Dim>
void solve_dual(ElementData<R, Dim>& data);

}  // namespace fe::detail
