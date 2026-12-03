#pragma once
/// \file
/// How the DOFs of a mesh entity see a cell (internal): the points of a sub-entity of the reference element moved to the
/// orientation of the mesh entity, and the pull-backs of the trace data.

#include <cmath>
#include <vector>

#include <Eigen/Dense>

#include "fe/elements/family.hpp"
#include "fe/mesh/geometry.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/reference_element.hpp"

namespace fe {
namespace detail {

/// The DOFs of a mesh entity are those of its trace element in the entity's reference orientation (module 1,
/// FiniteElement::dof_transformation). With (A, b) the orientation map of module 0, which takes the coordinates zeta of
/// the sub-entity in the cell to the coordinates A zeta + b of the mesh entity, the trace DOF placed at eta sees the
/// cell at zeta = A^-1 (eta - b), and the trace data are pulled back by that map: functions as they are, densities
/// (normal traces, tangential traces on edges) times det A^-1, 1-forms on faces through A^-T.
template <class T, int Dim>
struct Reorientation {
  /// Reference point of the cell on the sub-entity xi -> point_map xi + shift: the point where the mesh DOF that the
  /// cell's own DOF puts at xi sees the cell.
  Eigen::Matrix<T, Dim, Dim> point_map = Eigen::Matrix<T, Dim, Dim>::Identity();
  Eigen::Matrix<T, Dim, 1> shift = Eigen::Matrix<T, Dim, 1>::Zero();
  /// det A^-1: the factor of the densities.
  T determinant = T(1);
  /// (J A^-1 J^+)^T, J the jacobian of the facet map of the sub-entity: the pull-back of a reference vector whose
  /// tangential components on a face are a 1-form.
  Eigen::Matrix<T, Dim, Dim> one_form = Eigen::Matrix<T, Dim, Dim>::Identity();
};

template <class T, int Dim, int EDim>
Reorientation<T, Dim> reorientation_of(Shape shape, int index, int orientation) {
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(shape);
  const AffineMap<T, Dim, EDim>& entity = reference.template entity_map<EDim>(index);
  const AffineMap<T, EDim, EDim>& map = orientation_map<T, EDim>(reference.entity_shape(EDim, index), orientation);
  const Eigen::Matrix<T, EDim, EDim> inverse = map.jacobian.inverse();
  // Left inverse of the facet map on the sub-entity: zeta = J^+ (xi - origin).
  const Eigen::Matrix<T, EDim, Dim> left_inverse =
      (entity.jacobian.transpose() * entity.jacobian).inverse() * entity.jacobian.transpose();
  Reorientation<T, Dim> result;
  result.point_map = entity.jacobian * inverse * left_inverse;
  result.shift = entity.origin - result.point_map * entity.origin - entity.jacobian * (inverse * map.origin);
  result.determinant = inverse.determinant();
  result.one_form = result.point_map.transpose();
  return result;
}

/// Reorientation of sub-entity (dim, index), 0 < dim < Dim, of the reference element of `shape` for one orientation of
/// the mesh entity.
template <class T, int Dim>
Reorientation<T, Dim> reorientation(Shape shape, int dim, int index, int orientation) {
  if constexpr (Dim == 1) {
    // A line has no sub-entity of dimension between 0 and 1.
    (void)shape;
    (void)dim;
    (void)index;
    (void)orientation;
    return Reorientation<T, Dim>{};
  } else if constexpr (Dim == 2) {
    (void)dim;
    return reorientation_of<T, Dim, 1>(shape, index, orientation);
  } else {
    return dim == 2 ? reorientation_of<T, Dim, 2>(shape, index, orientation)
                    : reorientation_of<T, Dim, 1>(shape, index, orientation);
  }
}

/// Form of the trace data of a family on sub-entities of dimension `dim` (0 < dim < Dim), as module 1 transforms them:
/// 0 for functions (H1), 2 for the tangential traces of H(curl) on faces, 1 otherwise (densities).
inline int trace_form(Family family, int dim) noexcept {
  return is_h1(family) ? 0 : (is_hcurl(family) && dim == 2 ? 2 : 1);
}

/// Interpolation points read by some rows of an interpolation matrix (value_size columns per point), increasing.
template <class T, class Rows>
std::vector<int> read_points(const Matrix<T>& I, int value_size, const Rows& rows) {
  std::vector<int> points;
  const Eigen::Index count = I.cols() / value_size;
  for (Eigen::Index p = 0; p < count; ++p) {
    const auto columns = I.middleCols(p * value_size, value_size);
    for (const int r : rows) {
      if ((columns.row(r).array() != T(0)).any()) {
        points.push_back(static_cast<int>(p));
        break;
      }
    }
  }
  return points;
}

/// For each point of `points` (read_points of `rows`), the position in `rows` of the single row that reads it, -1 if
/// several rows read it.
template <class T, class Rows>
std::vector<int> point_readers(const Matrix<T>& I, int value_size, const Rows& rows, const std::vector<int>& points) {
  std::vector<int> readers(points.size(), -1);
  for (std::size_t s = 0; s < points.size(); ++s) {
    const auto columns = I.middleCols(Eigen::Index(points[s]) * value_size, value_size);
    int count = 0;
    for (int a = 0; a < static_cast<int>(rows.size()); ++a) {
      if ((columns.row(rows[a]).array() == T(0)).all()) continue;
      readers[s] = a;
      ++count;
    }
    if (count != 1) readers[s] = -1;
  }
  return readers;
}

/// Length or area element: det J (signed) on plane and volume cells, |J| on wires, |J0 x J1| on surfaces.
template <class T, int SpaceDim, int Dim>
T jacobian_measure(const Jacobian<T, SpaceDim, Dim>& J) {
  if constexpr (Dim == SpaceDim)
    return J.determinant();
  else if constexpr (Dim == 1)
    return J.norm();
  else
    return J.col(0).cross(J.col(1)).norm();
}

/// Physical values at n points (value size x n) pulled back to the reference cell through a map, with the Jacobians J
/// at the points: identity (copied), l2_piola (u_ref = g u), covariant Piola (u_ref = J^T u), contravariant Piola
/// (u_ref = det J J^-1 u on plane and volume cells, g (J^T J)^-1 J^T u on surfaces and wires: the tangential part).
template <class T, int Dim, int SpaceDim>
void pull_back(MapType map, const std::vector<Jacobian<T, SpaceDim, Dim>>& J, const Matrix<T>& physical,
               Matrix<T>& reference) {
  const Eigen::Index n = physical.cols();
  if (map == MapType::identity) {
    reference = physical;
    return;
  }
  if (map == MapType::l2_piola) {
    reference.resize(1, n);
    for (Eigen::Index q = 0; q < n; ++q)
      reference(0, q) = jacobian_measure<T, SpaceDim, Dim>(J[static_cast<std::size_t>(q)]) * physical(0, q);
    return;
  }
  reference.resize(Dim, n);
  for (Eigen::Index q = 0; q < n; ++q) {
    const Jacobian<T, SpaceDim, Dim>& j = J[static_cast<std::size_t>(q)];
    const Eigen::Matrix<T, SpaceDim, 1> u = physical.col(q);
    if (map == MapType::covariant_piola) {
      reference.col(q).noalias() = j.transpose() * u;
    } else if constexpr (Dim == SpaceDim) {
      reference.col(q).noalias() = (j.determinant() * j.inverse()) * u;
    } else {
      const Eigen::Matrix<T, Dim, Dim> metric = j.transpose() * j;
      reference.col(q).noalias() = (std::sqrt(metric.determinant()) * metric.inverse()) * (j.transpose() * u);
    }
  }
}

}  // namespace detail
}  // namespace fe
