#pragma once
/// \file
/// Implementation of operations.hpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fe/space/detail/reorientation.hpp"

namespace fe {
namespace detail {

/// True if the rows of I outside `owned` read none of the given points.
template <class T>
bool read_only_by(const Matrix<T>& I, int value_size, Indices owned, const std::vector<int>& points) {
  for (Eigen::Index r = 0; r < I.rows(); ++r) {
    if (std::find(owned.begin(), owned.end(), static_cast<int>(r)) != owned.end()) continue;
    for (const int p : points)
      if ((I.block(r, Eigen::Index(p) * value_size, 1, value_size).array() != T(0)).any()) return false;
  }
  return true;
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

/// Interpolation into a space and values at the nodes (internal; precompiled for the spaces of FE_FOR_EACH_SPACE).
/// One object per call: it keeps work buffers and what it learns about the elements.
///
/// A cell computes the DOFs of module 1: interpolation_matrix() times the values at interpolation_points(), pulled
/// back to the reference cell. On a sub-entity whose functions are recombined by a dense block, it computes instead the
/// DOFs of the mesh entity: the points of the sub-entity move to where the trace element puts them in the orientation
/// of the mesh entity (Reorientation), and their pulled-back values go through the orientation map (densities times
/// det A^-1, 1-forms on faces through A^-T). The rows of the sub-entity then give the global DOFs (function a of the
/// recombined set is global DOF a), in every cell with the same points. Signs apply to the rows of signed
/// permutations; the permutations are in cell_dofs. H(div) spaces on a surface: the two cells of an edge measure the
/// flux of f through their own conormals, which differ where the surface folds, so the DOFs of an edge are the mean of
/// its cells.
template <class T, int Dim, int SpaceDim>
class Interpolation {
 public:
  explicit Interpolation(const FunctionSpace<T, Dim, SpaceDim>& space) : space_(&space) {}

  /// interpolate.
  void all(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u);
  /// interpolate_boundary.
  void boundary(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u, const std::vector<int>& colors);
  /// node_values.
  static Matrix<T> node_values(const FunctionSpace<T, Dim, SpaceDim>& space, Eigen::Ref<const Vector<T>> u);

 private:
  static constexpr int max_orientations = 8;

  /// Rows of the interpolation matrix for the trace on one facet, and the points they read.
  struct FacetRows {
    const std::vector<int>* rows = nullptr;  ///< trace(Dim - 1, facet).dofs, kept alive by the element
    std::vector<int> points;                 ///< interpolation points read by the rows, increasing
    std::vector<int> position;               ///< position[p]: index of point p in `points`, -1 if not read
    Matrix<T> matrix;                        ///< the rows of I, restricted to the columns of `points`
  };
  /// What the interpolation learns about the element of one shape.
  struct ShapeData {
    const FiniteElement<T, Dim>* element = nullptr;
    /// Interpolation points read by the DOFs of each sub-entity, [dim][index] for 0 < dim < Dim.
    std::array<std::vector<std::vector<int>>, Dim + 1> entity_points;
    /// [dim][index * max_orientations + orientation], computed on first use.
    std::array<std::vector<std::optional<Reorientation<T, Dim>>>, Dim + 1> reorientations;
    /// Per facet, computed on first use.
    std::vector<std::optional<FacetRows>> facets;
  };
  /// A point moved to the orientation of a mesh entity, whose pulled-back value then goes through the orientation map.
  struct Moved {
    Eigen::Index column;
    const Reorientation<T, Dim>* reorientation;
    int form;
  };

  static void check_size(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space, Eigen::Index size);
  /// True if the DOFs of a facet are the mean of its cells: H(div) on a surface, not broken.
  bool averaged() const noexcept {
    return Dim < SpaceDim && is_hdiv(space_->family()) && !space_->options().broken;
  }
  ShapeData& shape_data(Index cell);
  const Reorientation<T, Dim>& reorientation(ShapeData& data, int dim, int index, int orientation);
  const FacetRows& facet_rows(ShapeData& data, int facet);
  /// Values of f pulled back to the reference cell (value_size of the element x n): at every interpolation point, or at
  /// the points of `rows` only; and signs_, the sign of each row of the element.
  const Matrix<T>& evaluate(Index cell, ShapeData& data, const FacetRows* rows, const PointFunction<T, SpaceDim>& f);
  const Matrix<T>& pull_back(Index cell);

  const FunctionSpace<T, Dim, SpaceDim>* space_;
  std::array<ShapeData, num_shapes> shapes_;
  // Work buffers, reused from cell to cell. x_ is a Matrix<T>: a PointMatrix<T, 1> is a row vector, which a
  // MatrixOut<T> cannot view.
  PointMatrix<T, Dim> xi_;
  Matrix<T> x_, physical_, reference_;
  std::vector<Jacobian<T, SpaceDim, Dim>> jacobians_;
  std::vector<signed char> signs_;
  std::vector<Moved> moved_;
  Vector<T> dofs_;
};

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::check_size(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space,
                                                 Eigen::Index size) {
  if (size != space.num_dofs())
    invalid_argument(std::string(function) + ": u has " + std::to_string(size) + " entries, the space has " +
                     std::to_string(space.num_dofs()) + " DOFs");
}

template <class T, int Dim, int SpaceDim>
typename Interpolation<T, Dim, SpaceDim>::ShapeData& Interpolation<T, Dim, SpaceDim>::shape_data(Index cell) {
  const FiniteElement<T, Dim>& element = space_->element_of(cell);
  ShapeData& data = shapes_[static_cast<std::size_t>(element.shape())];
  if (data.element != nullptr) return data;
  data.element = &element;
  const Matrix<T>& I = element.interpolation_matrix();
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element.shape());
  for (int d = 1; d < Dim; ++d) {
    const auto count = static_cast<std::size_t>(reference.num_entities(d));
    auto& points = data.entity_points[static_cast<std::size_t>(d)];
    points.resize(count);
    for (std::size_t k = 0; k < count; ++k)
      points[k] = read_points(I, element.value_size(), element.entity_dofs(d, static_cast<int>(k)));
    data.reorientations[static_cast<std::size_t>(d)].resize(count * max_orientations);
  }
  data.facets.resize(static_cast<std::size_t>(reference.num_entities(Dim - 1)));
  return data;
}

template <class T, int Dim, int SpaceDim>
const Reorientation<T, Dim>& Interpolation<T, Dim, SpaceDim>::reorientation(ShapeData& data, int dim, int index,
                                                                            int orientation) {
  std::optional<Reorientation<T, Dim>>& slot =
      data.reorientations[static_cast<std::size_t>(dim)][static_cast<std::size_t>(index * max_orientations + orientation)];
  if (!slot) {
    // Moving the points of the sub-entity changes only its own DOFs.
    FE_ASSERT(read_only_by(data.element->interpolation_matrix(), data.element->value_size(),
                           data.element->entity_dofs(dim, index),
                           data.entity_points[static_cast<std::size_t>(dim)][static_cast<std::size_t>(index)]));
    slot = detail::reorientation<T, Dim>(data.element->shape(), dim, index, orientation);
  }
  return *slot;
}

template <class T, int Dim, int SpaceDim>
const typename Interpolation<T, Dim, SpaceDim>::FacetRows& Interpolation<T, Dim, SpaceDim>::facet_rows(ShapeData& data,
                                                                                                       int facet) {
  std::optional<FacetRows>& slot = data.facets[static_cast<std::size_t>(facet)];
  if (slot) return *slot;
  const FiniteElement<T, Dim>& element = *data.element;
  const Matrix<T>& I = element.interpolation_matrix();
  const int value_size = element.value_size();
  FacetRows result;
  result.rows = &element.trace(Dim - 1, facet).dofs;
  const std::vector<int>& rows = *result.rows;
  result.points = read_points(I, value_size, rows);
  result.position.assign(static_cast<std::size_t>(element.interpolation_points().cols()), -1);
  result.matrix.resize(static_cast<Eigen::Index>(rows.size()),
                       static_cast<Eigen::Index>(value_size * result.points.size()));
  for (std::size_t j = 0; j < result.points.size(); ++j) {
    const int p = result.points[j];
    result.position[static_cast<std::size_t>(p)] = static_cast<int>(j);
    for (std::size_t r = 0; r < rows.size(); ++r)
      result.matrix.block(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(j) * value_size, 1, value_size) =
          I.block(rows[r], Eigen::Index(p) * value_size, 1, value_size);
  }
  slot = std::move(result);
  return *slot;
}

template <class T, int Dim, int SpaceDim>
const Matrix<T>& Interpolation<T, Dim, SpaceDim>::evaluate(Index cell, ShapeData& data, const FacetRows* rows,
                                                           const PointFunction<T, SpaceDim>& f) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  const FiniteElement<T, Dim>& element = *data.element;
  const PointMatrix<T, Dim>& X = element.interpolation_points();
  if (rows == nullptr) {
    xi_ = X;
  } else {
    xi_.resize(Dim, static_cast<Eigen::Index>(rows->points.size()));
    for (std::size_t j = 0; j < rows->points.size(); ++j)
      xi_.col(static_cast<Eigen::Index>(j)) = X.col(rows->points[j]);
  }
  const Eigen::Index n = xi_.cols();

  // Signs of the rows, and the points of the sub-entities recombined by a dense block, moved to the orientation of
  // the mesh entity.
  signs_.assign(static_cast<std::size_t>(element.size()), 1);
  moved_.clear();
  space.for_each_transform(
      cell, [this](int row) { signs_[static_cast<std::size_t>(row)] = -1; },
      [&](int d, int k, int orientation, Indices, const EntityTransform<T>&) {
        const Reorientation<T, Dim>& r = reorientation(data, d, k, orientation);
        const int form = trace_form(space.family(), d);
        for (const int p : data.entity_points[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)]) {
          const Eigen::Index j = rows == nullptr ? p : rows->position[static_cast<std::size_t>(p)];
          if (j < 0) continue;
          const Eigen::Matrix<T, Dim, 1> moved = r.point_map * xi_.col(j) + r.shift;
          xi_.col(j) = moved;
          if (form != 0) moved_.push_back(Moved{j, &r, form});
        }
      });

  x_.resize(SpaceDim, n);
  space.mesh().map(cell, xi_, x_);
  physical_.resize(space.value_size(), n);
  f(x_, physical_);
  const Matrix<T>& values = pull_back(cell);
  // From the orientation of the sub-entity in the cell to that of the mesh entity (forms 1 and 2: vector families,
  // whose values are in reference_).
  for (const Moved& m : moved_) {
    if (m.form == 1) {
      reference_.col(m.column) *= m.reorientation->determinant;
    } else {
      const Eigen::Matrix<T, Dim, 1> v = m.reorientation->one_form * reference_.col(m.column);
      reference_.col(m.column) = v;
    }
  }
  return values;
}

template <class T, int Dim, int SpaceDim>
const Matrix<T>& Interpolation<T, Dim, SpaceDim>::pull_back(Index cell) {
  const MapType map = space_->map_type();
  if (map == MapType::identity) return physical_;
  space_->mesh().jacobians(cell, xi_, jacobians_);
  const Eigen::Index n = xi_.cols();
  if (map == MapType::l2_piola) {
    // u = u_ref / g.
    reference_.resize(1, n);
    for (Eigen::Index q = 0; q < n; ++q)
      reference_(0, q) = jacobian_measure<T, SpaceDim, Dim>(jacobians_[static_cast<std::size_t>(q)]) * physical_(0, q);
    return reference_;
  }
  reference_.resize(Dim, n);
  Eigen::Map<PointMatrix<T, Dim>> out(reference_.data(), Dim, n);
  const Eigen::Map<const PointMatrix<T, SpaceDim>> u(physical_.data(), SpaceDim, n);
  for (Eigen::Index q = 0; q < n; ++q) {
    const Jacobian<T, SpaceDim, Dim>& J = jacobians_[static_cast<std::size_t>(q)];
    if (map == MapType::covariant_piola) {
      // u = J^+T u_ref, so u_ref = J^T u.
      out.col(q).noalias() = J.transpose() * u.col(q);
    } else if constexpr (Dim == SpaceDim) {
      // u = J u_ref / det J, so u_ref = det J J^-1 u.
      out.col(q).noalias() = (J.determinant() * J.inverse()) * u.col(q);
    } else {
      // u = J u_ref / g with g = sqrt(det J^T J), so u_ref = g (J^T J)^-1 J^T u (the tangential part of u).
      const Eigen::Matrix<T, Dim, Dim> metric = J.transpose() * J;
      out.col(q).noalias() = (std::sqrt(metric.determinant()) * metric.inverse()) * (J.transpose() * u.col(q));
    }
  }
  return reference_;
}

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::all(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  check_size("interpolate", space, u.size());
  // Averaged: the sum over the cells of each DOF, then divided by their number (at most 2).
  const bool average = averaged();
  std::vector<unsigned char> count;
  if (average) {
    u.setZero();
    count.assign(static_cast<std::size_t>(u.size()), 0);
  }
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    ShapeData& data = shape_data(c);
    const Matrix<T>& values = evaluate(c, data, nullptr, f);
    dofs_.noalias() = data.element->interpolation_matrix() * Eigen::Map<const Vector<T>>(values.data(), values.size());
    const Span<Index> dofs = space.cell_dofs(c);
    for (Index i = 0; i < dofs.size(); ++i) {
      const T value = T(signs_[static_cast<std::size_t>(i)]) * dofs_(i);
      if (average) {
        u(dofs[i]) += value;
        ++count[static_cast<std::size_t>(dofs[i])];
      } else {
        u(dofs[i]) = value;
      }
    }
  }
  if (average)
    for (Index j = 0; j < u.size(); ++j)
      if (count[static_cast<std::size_t>(j)] > 1) u(j) /= T(count[static_cast<std::size_t>(j)]);
}

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::boundary(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u,
                                               const std::vector<int>& colors) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  check_size("interpolate_boundary", space, u.size());
  if (space.family() == Family::DG || space.family() == Family::DG_points) return;
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const bool average = averaged();
  for (const Index facet : space.selected_facets(colors)) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, facet);
    // The cells of a facet share the DOFs of its trace, except in a broken space; averaged, every cell contributes
    // (the trace of an H(div) facet holds its own DOFs only).
    const Index sides = space.options().broken || average ? cells.size() : 1;
    const T weight = average ? T(1) / T(sides) : T(1);
    for (Index s = 0; s < sides; ++s) {
      const CellEntity& side = cells[s];
      ShapeData& data = shape_data(side.cell);
      const FacetRows& rows = facet_rows(data, side.entity);
      const Matrix<T>& values = evaluate(side.cell, data, &rows, f);
      dofs_.noalias() = rows.matrix * Eigen::Map<const Vector<T>>(values.data(), values.size());
      const Span<Index> dofs = space.cell_dofs(side.cell);
      for (std::size_t r = 0; r < rows.rows->size(); ++r) {
        const int i = (*rows.rows)[r];
        const T value = weight * T(signs_[static_cast<std::size_t>(i)]) * dofs_(static_cast<Eigen::Index>(r));
        if (average && s > 0)
          u(dofs[i]) += value;
        else
          u(dofs[i]) = value;
      }
    }
  }
}

template <class T, int Dim, int SpaceDim>
Matrix<T> Interpolation<T, Dim, SpaceDim>::node_values(const FunctionSpace<T, Dim, SpaceDim>& space,
                                                       Eigen::Ref<const Vector<T>> u) {
  check_size("node_values", space, u.size());
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  Matrix<T> result = Matrix<T>::Zero(space.value_size(), mesh.num_nodes());
  std::vector<int> count(static_cast<std::size_t>(mesh.num_nodes()), 0);
  CellValues<T, Dim, SpaceDim> values(space);
  Vector<T> local;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    // The nodes of the cell are the points of its geometric element, in the order of cell_nodes.
    values.reinit(c, mesh.cell_element(c).dof_points());
    const Span<Index> dofs = values.dofs();
    local.resize(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(dofs[i]);
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    const Span<Index> nodes = mesh.cell_nodes(c);
    for (int q = 0; q < bf.size(); ++q) {
      result.col(nodes[q]).noalias() += bf[q].transpose() * local;
      ++count[static_cast<std::size_t>(nodes[q])];
    }
  }
  for (Index k = 0; k < mesh.num_nodes(); ++k)
    if (count[static_cast<std::size_t>(k)] > 1) result.col(k) /= T(count[static_cast<std::size_t>(k)]);
  return result;
}

}  // namespace detail

template <class T, int Dim, int SpaceDim, class F>
void interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f, detail::NonDeduced<Eigen::Ref<Vector<T>>> u) {
  // Any callable, functions included, through one object whose address the precompiled code keeps.
  auto call = [&f](PointsIn<T, SpaceDim> x, MatrixOut<T> values) { f(x, values); };
  detail::Interpolation<T, Dim, SpaceDim>(space).all(detail::PointFunction<T, SpaceDim>(call), u);
}

template <class T, int Dim, int SpaceDim, class F>
Vector<T> interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f) {
  Vector<T> u(space.num_dofs());
  interpolate(space, std::forward<F>(f), u);
  return u;
}

template <class T, int Dim, int SpaceDim, class F>
void interpolate_boundary(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                          detail::NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors) {
  auto call = [&f](PointsIn<T, SpaceDim> x, MatrixOut<T> values) { f(x, values); };
  detail::Interpolation<T, Dim, SpaceDim>(space).boundary(detail::PointFunction<T, SpaceDim>(call), u, colors);
}

template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> u) {
  return detail::Interpolation<T, Dim, SpaceDim>::node_values(space, u);
}

}  // namespace fe
