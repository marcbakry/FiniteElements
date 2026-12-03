#pragma once
/// \file
/// Implementation of operations.hpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fe/elements/derivative_matrix.hpp"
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
  /// interpolate_boundary_flux: g gives the scalar flux of an H(div) function, and the DOFs are those of sigma = g n.
  void boundary_flux(const char* function, const PointFunction<T, SpaceDim>& g, Eigen::Ref<Vector<T>> u,
                     const std::vector<int>& colors);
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
    /// Interpolation points read by the DOFs of each sub-entity, [dim][index] for 0 < dim < Dim, and the DOF of the
    /// sub-entity that reads each of them (its position among the owned DOFs, -1 if several read it).
    std::array<std::vector<std::vector<int>>, Dim + 1> entity_points, entity_readers;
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
  /// The DOFs of the traces on the given facets (interpolate_boundary), from the values of f or, if `flux`, from the
  /// scalar flux that f gives.
  void facets(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u, const std::vector<Index>& facets,
              bool flux);
  /// The rows `rows` of the interpolation matrix of an element, on the points they read.
  static FacetRows make_rows(const FiniteElement<T, Dim>& element, const std::vector<int>& rows);
  /// Sets the DOFs of entity (dim, index) of a cell, which owns them, from f; marks them in `set`.
  void evaluate_entity(Index cell, int dim, int index, const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u,
                       std::vector<char>& set);
  /// Values of f pulled back to the reference cell (value_size of the element x n): at every interpolation point, or at
  /// the points of `rows` only; and signs_, the sign of each row of the element. If flux_facet_ >= 0, f gives the
  /// scalar flux g (1 x n) and the values are those of g n, n the unit normal pointing out of the cell through its
  /// facet flux_facet_ (the conormal on a surface).
  const Matrix<T>& evaluate(Index cell, ShapeData& data, const FacetRows* rows, const PointFunction<T, SpaceDim>& f);
  const Matrix<T>& pull_back(Index cell);

  const FunctionSpace<T, Dim, SpaceDim>* space_;
  std::array<ShapeData, num_shapes> shapes_;
  // Work buffers, reused from cell to cell. x_ is a Matrix<T>: a PointMatrix<T, 1> is a row vector, which a
  // MatrixOut<T> cannot view.
  PointMatrix<T, Dim> xi_;
  Matrix<T> x_, physical_, reference_, flux_;
  std::vector<Jacobian<T, SpaceDim, Dim>> jacobians_, inverses_;
  int flux_facet_ = -1;
  std::vector<signed char> signs_;
  std::vector<Moved> moved_;
  Vector<T> dofs_;
  std::vector<Index> own_;  // SpaceAccess::own_rows of the current cell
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
    auto& readers = data.entity_readers[static_cast<std::size_t>(d)];
    points.resize(count);
    readers.resize(count);
    for (std::size_t k = 0; k < count; ++k) {
      const Indices owned = element.entity_dofs(d, static_cast<int>(k));
      points[k] = read_points(I, element.value_size(), owned);
      readers[k] = point_readers(I, element.value_size(), owned, points[k]);
    }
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
typename Interpolation<T, Dim, SpaceDim>::FacetRows Interpolation<T, Dim, SpaceDim>::make_rows(
    const FiniteElement<T, Dim>& element, const std::vector<int>& rows) {
  const Matrix<T>& I = element.interpolation_matrix();
  const int value_size = element.value_size();
  FacetRows result;
  result.rows = &rows;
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
  return result;
}

template <class T, int Dim, int SpaceDim>
const typename Interpolation<T, Dim, SpaceDim>::FacetRows& Interpolation<T, Dim, SpaceDim>::facet_rows(ShapeData& data,
                                                                                                       int facet) {
  std::optional<FacetRows>& slot = data.facets[static_cast<std::size_t>(facet)];
  if (!slot) slot = make_rows(*data.element, data.element->trace(Dim - 1, facet).dofs);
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

  // Signs of the rows, and the points of the sub-entities recombined by a dense block (the target points on a
  // converted edge), moved to the orientation of the mesh entity.
  signs_.assign(static_cast<std::size_t>(element.size()), 1);
  moved_.clear();
  space.for_each_transform(
      cell, [this](int row) { signs_[static_cast<std::size_t>(row)] = -1; },
      [&](int d, int k, int orientation, Indices, const EntityTransform<T>& t) {
        const Reorientation<T, Dim>& r = reorientation(data, d, k, orientation);
        const int form = trace_form(space.family(), d);
        const std::vector<int>& points = data.entity_points[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)];
        const std::vector<int>& readers = data.entity_readers[static_cast<std::size_t>(d)][static_cast<std::size_t>(k)];
        for (std::size_t s = 0; s < points.size(); ++s) {
          const int p = points[s];
          const Eigen::Index j = rows == nullptr ? p : rows->position[static_cast<std::size_t>(p)];
          if (j < 0) continue;
          const Eigen::Matrix<T, Dim, 1> own = t.points.size() == 0 ? Eigen::Matrix<T, Dim, 1>(xi_.col(j))
                                                                     : Eigen::Matrix<T, Dim, 1>(t.points.col(readers[s]));
          xi_.col(j) = r.point_map * own + r.shift;
          if (form != 0) moved_.push_back(Moved{j, &r, form});
        }
      });

  x_.resize(SpaceDim, n);
  space.mesh().map(cell, xi_, x_);
  physical_.resize(space.value_size(), n);
  if (flux_facet_ < 0) {
    f(x_, physical_);
  } else {
    // sigma = g n: the moved points stay on the facet, whose outward normal is J^+T times that of the reference cell.
    flux_.resize(1, n);
    f(x_, flux_);
    space.mesh().jacobians(cell, xi_, jacobians_);
    inverse_transposes(jacobians_, inverses_);
    const Eigen::Matrix<T, Dim, 1>& normal = reference_element<T, Dim>(element.shape()).outward_normal(flux_facet_);
    for (Eigen::Index q = 0; q < n; ++q)
      physical_.col(q) = flux_(0, q) * (inverses_[static_cast<std::size_t>(q)] * normal).normalized();
  }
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
  detail::pull_back<T, Dim, SpaceDim>(map, jacobians_, physical_, reference_);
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
    // The functions of the hanging sub-entities are no global functions: their DOFs follow from the others.
    space.for_each_own(c, [&](int i, Index dof) {
      const T value = T(signs_[static_cast<std::size_t>(i)]) * dofs_(i);
      if (average) {
        u(dof) += value;
        ++count[static_cast<std::size_t>(dof)];
      } else {
        u(dof) = value;
      }
    });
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
  facets(f, u, space.selected_facets(colors), false);
}

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::boundary_flux(const char* function, const PointFunction<T, SpaceDim>& g,
                                                    Eigen::Ref<Vector<T>> u, const std::vector<int>& colors) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  FE_ASSERT(is_hdiv(space.family()));
  check_size(function, space, u.size());
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const std::vector<Index> selected = space.selected_facets(colors);
  // Every facet is checked before any DOF is written. On a boundary facet, the normal pointing out of its cell points
  // out of the domain; inside the mesh, the side of a facet is not defined.
  for (const Index facet : selected) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, facet);
    if (cells.size() != 1 || mesh.neighbours(cells[0].cell, cells[0].entity).size() != 0)
      invalid_argument(std::string(function) + ": the facet " + std::to_string(facet) + " (colour " +
                       std::to_string(mesh.colors(Dim - 1)[static_cast<std::size_t>(facet)]) +
                       ") is inside the mesh, where the direction of the normal of a flux is not defined");
  }
  facets(g, u, selected, true);
}

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::facets(const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u,
                                             const std::vector<Index>& selected, bool flux) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const bool average = averaged();
  // Hanging facets: a DOF whose function reaches a selected facet only through a hanging function of the facet is set
  // afterwards from its own entity, if no selected facet sets it.
  const bool hanging = !space.constraint_of_.empty();
  std::vector<char> set(hanging ? static_cast<std::size_t>(u.size()) : 0, 0);
  std::vector<Index> pending;
  for (const Index facet : selected) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, facet);
    // The cells of a facet share the DOFs of its trace, except in a broken space; averaged, every cell contributes
    // (the trace of an H(div) facet holds its own DOFs only).
    const Index sides = space.options().broken || average ? cells.size() : 1;
    const T weight = average ? T(1) / T(sides) : T(1);
    for (Index s = 0; s < sides; ++s) {
      const CellEntity& side = cells[s];
      ShapeData& data = shape_data(side.cell);
      const FacetRows& rows = facet_rows(data, side.entity);
      flux_facet_ = flux ? side.entity : -1;
      const Matrix<T>& values = evaluate(side.cell, data, &rows, f);
      dofs_.noalias() = rows.matrix * Eigen::Map<const Vector<T>>(values.data(), values.size());
      SpaceAccess::own_rows(space, side.cell, own_);
      const CellConstraint<T>* constraint = space.constraint(side.cell);
      for (std::size_t r = 0; r < rows.rows->size(); ++r) {
        const int i = (*rows.rows)[r];
        const Index dof = own_[static_cast<std::size_t>(i)];
        if (dof < 0) {
          for (std::size_t j = 0; j < constraint->dofs.size(); ++j)
            for (int k = constraint->offsets[j]; k < constraint->offsets[j + 1]; ++k)
              if (constraint->functions[static_cast<std::size_t>(k)] == i) pending.push_back(constraint->dofs[j]);
          continue;
        }
        const T value = weight * T(signs_[static_cast<std::size_t>(i)]) * dofs_(static_cast<Eigen::Index>(r));
        if (average && s > 0)
          u(dof) += value;
        else
          u(dof) = value;
        if (hanging) set[static_cast<std::size_t>(dof)] = 1;
      }
    }
  }
  flux_facet_ = -1;
  // A flux is given on boundary facets only, which hang on no facet: their H(div) DOFs (facets and cells only) are
  // never hanging, so nothing is pending.
  FE_ASSERT(!flux || pending.empty());
  for (const Index dof : pending) {
    if (set[static_cast<std::size_t>(dof)]) continue;
    const auto [d, e] = space.dof_entity(dof);
    if (d == Dim) {
      evaluate_entity(e, d, 0, f, u, set);
    } else {
      const CellEntity& first = mesh.entity_cells(d, e)[0];
      evaluate_entity(first.cell, d, first.entity, f, u, set);
    }
  }
}

template <class T, int Dim, int SpaceDim>
void Interpolation<T, Dim, SpaceDim>::evaluate_entity(Index cell, int dim, int index,
                                                      const PointFunction<T, SpaceDim>& f, Eigen::Ref<Vector<T>> u,
                                                      std::vector<char>& set) {
  ShapeData& data = shape_data(cell);
  const Indices owned = data.element->entity_dofs(dim, index);
  const std::vector<int> list(owned.begin(), owned.end());
  const FacetRows rows = make_rows(*data.element, list);
  const Matrix<T>& values = evaluate(cell, data, &rows, f);
  dofs_.noalias() = rows.matrix * Eigen::Map<const Vector<T>>(values.data(), values.size());
  SpaceAccess::own_rows(*space_, cell, own_);
  for (std::size_t r = 0; r < list.size(); ++r) {
    const auto i = static_cast<std::size_t>(list[r]);
    FE_ASSERT(own_[i] >= 0);
    u(own_[i]) = T(signs_[i]) * dofs_(static_cast<Eigen::Index>(r));
    set[static_cast<std::size_t>(own_[i])] = 1;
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

template <class T, int Dim, int SpaceDim, class F>
void detail::interpolate_boundary_flux(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space, F&& g,
                                       NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors) {
  auto call = [&g](PointsIn<T, SpaceDim> x, MatrixOut<T> values) { g(x, values); };
  Interpolation<T, Dim, SpaceDim>(space).boundary_flux(function, PointFunction<T, SpaceDim>(call), u, colors);
}

template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> u) {
  return detail::Interpolation<T, Dim, SpaceDim>::node_values(space, u);
}

// --- derivative and trace matrices ---

namespace detail {

/// The L2 families.
constexpr bool is_dg_family(Family f) noexcept { return f == Family::DG || f == Family::DG_points; }

/// True if every DOF of the space belongs to one cell: broken spaces and the L2 families.
template <class T, int Dim, int SpaceDim>
bool cellwise(const FunctionSpace<T, Dim, SpaceDim>& space) noexcept {
  return space.options().broken || is_dg_family(space.family());
}

/// Access of the derivative and trace matrices to the orientation transforms of a space (internal).
struct SpaceAccess {
  /// True if some cell of the space has signs or dense blocks.
  template <class T, int Dim, int SpaceDim>
  static bool transformed(const FunctionSpace<T, Dim, SpaceDim>& space) noexcept {
    return space.transformed_;
  }

  /// Applies the transform of a cell to the rows of m, one row per function of its element, as CellValues applies it to
  /// its values: the closure corrections (sub-entities of higher dimension first), the signs, the dense blocks. Row i
  /// then holds the global function cell_dofs(cell)[i] in the reference functions that the rows held.
  template <class T, int Dim, int SpaceDim>
  static void transform_rows(const FunctionSpace<T, Dim, SpaceDim>& space, Index cell, Matrix<T>& m) {
    space.transform_rows(cell, m);
  }

  /// Replaces the rows of m, one per function of the element of a cell after transform_rows, by the rows of the global
  /// functions of the cell, one per cell_dofs(cell): changes nothing outside the cells with hanging sub-entities.
  template <class T, int Dim, int SpaceDim>
  static void constrain_rows(const FunctionSpace<T, Dim, SpaceDim>& space, Index cell, Matrix<T>& m) {
    space.constrain_rows(cell, m);
  }

  /// rows[i]: the global DOF of function i of the element of a cell, after the transforms; -1 for the functions of its
  /// hanging sub-entities, which are no global function.
  template <class T, int Dim, int SpaceDim>
  static void own_rows(const FunctionSpace<T, Dim, SpaceDim>& space, Index cell, std::vector<Index>& rows) {
    rows.assign(static_cast<std::size_t>(space.element_of(cell).size()), -1);
    space.for_each_own(cell, [&rows](int i, Index dof) { rows[static_cast<std::size_t>(i)] = dof; });
  }
};

/// Replaces y (one row per function of a cell of `space`) by T^-T y, T being the transform of the cell
/// (SpaceAccess::transform_rows). T is the identity outside the rows and the columns that it touches: only that block is
/// factored.
template <class T, int Dim, int SpaceDim>
void solve_transposed(const FunctionSpace<T, Dim, SpaceDim>& space, Index cell, Matrix<T>& y) {
  if (!SpaceAccess::transformed(space)) return;
  const Eigen::Index n = y.rows();
  Matrix<T> t = Matrix<T>::Identity(n, n);
  SpaceAccess::transform_rows(space, cell, t);
  std::vector<Eigen::Index> touched;
  for (Eigen::Index i = 0; i < n; ++i) {
    bool identity = t(i, i) == T(1);
    for (Eigen::Index j = 0; j < n && identity; ++j) identity = j == i || (t(i, j) == T(0) && t(j, i) == T(0));
    if (!identity) touched.push_back(i);
  }
  if (touched.empty()) return;
  const auto k = static_cast<Eigen::Index>(touched.size());
  Matrix<T> block(k, k), rows(k, y.cols());
  for (Eigen::Index a = 0; a < k; ++a) {
    rows.row(a) = y.row(touched[static_cast<std::size_t>(a)]);
    for (Eigen::Index b = 0; b < k; ++b)
      block(a, b) = t(touched[static_cast<std::size_t>(a)], touched[static_cast<std::size_t>(b)]);
  }
  rows = block.transpose().partialPivLu().solve(rows).eval();
  for (Eigen::Index a = 0; a < k; ++a) y.row(touched[static_cast<std::size_t>(a)]) = rows.row(a);
}

/// Adds the rows of a local matrix whose global row (rows[i]) is not done yet, then marks them done; the columns are
/// the global columns `columns`. The entries below 100 epsilon times the largest entry of their row are dropped.
template <class T>
void add_rows(const Matrix<T>& local, Span<Index> rows, Span<Index> columns, std::vector<bool>& done,
              std::vector<Eigen::Triplet<T>>& entries) {
  using std::abs;
  using StorageIndex = typename Eigen::SparseMatrix<T>::StorageIndex;
  for (Eigen::Index i = 0; i < local.rows(); ++i) {
    if (rows[i] < 0) continue;  // a hanging function
    const auto row = static_cast<std::size_t>(rows[i]);
    if (done[row]) continue;
    done[row] = true;
    const T limit = T(100) * std::numeric_limits<T>::epsilon() * local.row(i).cwiseAbs().maxCoeff();
    for (Eigen::Index j = 0; j < local.cols(); ++j)
      if (abs(local(i, j)) > limit)
        entries.emplace_back(static_cast<StorageIndex>(rows[i]), static_cast<StorageIndex>(columns[j]), local(i, j));
  }
}

/// True if every row of `rows` is done (or no global DOF, -1).
inline bool all_done(Span<Index> rows, const std::vector<bool>& done) {
  return std::all_of(rows.begin(), rows.end(), [&done](Index i) { return i < 0 || done[static_cast<std::size_t>(i)]; });
}

/// Checks the spaces of derivative_matrix (see there).
template <class T, int Dim, int SpaceDim>
void check_derivative(const FunctionSpace<T, Dim, SpaceDim>& from, const FunctionSpace<T, Dim, SpaceDim>& to) {
  const std::string where = "derivative_matrix: ";
  if (&from.mesh() != &to.mesh()) invalid_argument(where + "the two spaces are not on the same mesh");
  const Family a = from.family(), b = to.family();
  const bool l2 = is_dg_family(b);
  const bool listed = Dim >= 2 && ((is_h1(a) && is_hcurl(b)) || (Dim == 2 && is_h1(a) && is_hdiv(b)) ||
                                   (Dim == 2 && is_hcurl(a) && l2) || (Dim == 3 && is_hcurl(a) && is_hdiv(b)) ||
                                   (is_hdiv(a) && l2));
  if (!listed)
    invalid_argument(where + "no derivative from " + name(a) + " to " + name(b) + " on cells of dimension " +
                     std::to_string(Dim) +
                     " (the pairs: H1 to H(curl), H1 to H(div) in 2D, H(curl) to L2 in 2D, H(curl) to H(div) in 3D, "
                     "H(div) to L2)");
  if (l2 && !to.options().l2_piola)
    invalid_argument(where + "the derivative is in " + name(b) +
                     " with the l2_piola map only (SpaceOptions::l2_piola)");
  if (cellwise(from) && !cellwise(to))
    invalid_argument(where + "the derivative of a broken space is not in a space with shared DOFs: make the " + name(b) +
                     " space broken");
}

/// Matrix of module 1 between the elements of a cell: d(phi_j) = sum_i D(i, j) chi_i. The caller has checked the pair.
template <class T, int Dim>
Matrix<T> reference_derivative(const FiniteElement<T, Dim>& from, const FiniteElement<T, Dim>& to) {
  if constexpr (Dim == 1) {
    (void)from;
    (void)to;
    return Matrix<T>();
  } else {
    if (is_scalar(from.family())) {
      const auto& scalar = static_cast<const ScalarElement<T, Dim>&>(from);
      if constexpr (Dim == 2) {
        if (is_hdiv(to.family())) return fe::derivative_matrix(scalar, static_cast<const HdivElement<T, 2>&>(to));
      }
      return fe::derivative_matrix(scalar, static_cast<const HcurlElement<T, Dim>&>(to));
    }
    if (is_hcurl(from.family())) {
      const auto& hcurl = static_cast<const HcurlElement<T, Dim>&>(from);
      if constexpr (Dim == 2)
        return fe::derivative_matrix(hcurl, static_cast<const ScalarElement<T, 2>&>(to));
      else
        return fe::derivative_matrix(hcurl, static_cast<const HdivElement<T, 3>&>(to));
    }
    return fe::derivative_matrix(static_cast<const HdivElement<T, Dim>&>(from),
                                 static_cast<const ScalarElement<T, Dim>&>(to));
  }
}

/// The traces of trace_matrix.
enum class TraceKind : std::uint8_t { value, normal, tangential };

/// The trace between the families of two spaces (see trace_matrix); throws for the other pairs.
template <class T, int Dim, int EDim, int SpaceDim>
TraceKind trace_kind(const FunctionSpace<T, Dim, SpaceDim>& space, const FunctionSpace<T, EDim, SpaceDim>& trace) {
  const std::string where = "trace_matrix: ";
  const Family a = space.family(), b = trace.family();
  const bool l2 = is_dg_family(b), piola = trace.options().l2_piola;
  const std::string l2_space = " (DG or DG_points with SpaceOptions::l2_piola)";
  TraceKind kind = TraceKind::value;
  if (is_h1(a) || is_dg_family(a)) {
    if (space.options().l2_piola) invalid_argument(where + "no trace of " + name(a) + " with the l2_piola map");
    if (!is_h1(b) && !l2)
      invalid_argument(where + "the trace of " + name(a) + " is scalar: it is in H1 or L2, not in " + name(b));
    if (piola) invalid_argument(where + "the trace of " + name(a) + " is in " + name(b) + " without the l2_piola map");
  } else if (is_hdiv(a)) {
    if constexpr (EDim != Dim - 1) {
      invalid_argument(where + "the normal component of " + name(a) + " is a trace on the facets (EDim = Dim - 1) only");
    } else {
      if (!l2 || !piola)
        invalid_argument(where + "the normal component of " + name(a) + " is in L2" + l2_space + ", not in " + name(b) +
                         (l2 ? " without l2_piola" : ""));
      kind = TraceKind::normal;
    }
  } else {
    if constexpr (EDim == 2) {
      if (!is_hcurl(b))
        invalid_argument(where + "the tangential components of " + name(a) + " on faces are in H(curl), not in " +
                         name(b));
    } else {
      if (!l2 || !piola)
        invalid_argument(where + "the tangential component of " + name(a) + " on edges is in L2" + l2_space +
                         ", not in " + name(b) + (l2 ? " without l2_piola" : ""));
    }
    kind = TraceKind::tangential;
  }
  if (cellwise(space) && !cellwise(trace))
    invalid_argument(where + "the trace of a broken or DG space is not continuous: make the " + name(b) +
                     " space broken");
  return kind;
}

/// The traces of the reference functions of an element on the cells of a derived mesh, xi = A eta + b (source_map),
/// in the DOFs of the trace element: R(i, k) = l_i(gamma phi_k). With map(eta) = A eta + b:
/// - value: gamma phi = phi o map;
/// - normal: gamma v = N . v o map, N the normal of the facet out of the reference cell whose length is the measure of
///   A (|A e0|, or |A e0 x A e1|): (v . m) g = N . v_ref o map for the contravariant Piola map (Nanson), with g the
///   measure of the cell of the trace and m the unit normal out of the cell (times the sign of det J on plane and
///   volume cells, which the caller applies);
/// - tangential: gamma u = A^T u o map, the covariant components along the tangents of the cell of the trace.
/// One matrix per element, trace element and map, kept; the containment of the traces in the trace element is checked
/// once, at points of a quadrature rule.
template <class T, int Dim, int EDim>
class ReferenceTraces {
 public:
  explicit ReferenceTraces(TraceKind kind) : kind_(kind) {}

  const Matrix<T>& get(const FiniteElement<T, Dim>& element, const FiniteElement<T, EDim>& target,
                       const AffineMap<T, Dim, EDim>& map, Index cell) {
    using std::abs;
    const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
    for (const Entry& entry : entries_) {
      if (entry.element != &element || entry.target != &target) continue;
      if ((entry.map.origin - map.origin).cwiseAbs().maxCoeff() <= tolerance &&
          (entry.map.jacobian - map.jacobian).cwiseAbs().maxCoeff() <= tolerance)
        return entry.matrix;
    }
    Entry& entry = entries_.emplace_back();
    entry.element = &element;
    entry.target = &target;
    entry.map = map;
    entry.matrix = target.interpolation_matrix() * traces(element, map, target.interpolation_points()).transpose();
    // Containment: the trace element reproduces the traces at the points of a rule of a higher order.
    int order = 2;
    for (int a = 0; a < element.orders().size(); ++a) order += element.orders()[a];
    for (int a = 0; a < target.orders().size(); ++a) order += target.orders()[a];
    const QuadratureRule<T, EDim>& rule = quadrature<T, EDim>(target.shape(), Orders(2 * order));
    const Matrix<T> exact = traces(element, map, rule.points());
    Matrix<T> basis(target.size(), target.value_size() * rule.size());
    evaluate_basis<T, EDim>(target, BasisQuantity::value, rule.points(), basis);
    const T error = (exact - entry.matrix.transpose() * basis).cwiseAbs().maxCoeff();
    if (error > tolerance * std::max(T(1), exact.cwiseAbs().maxCoeff())) {
      const std::string message = std::string("trace_matrix: cell ") + std::to_string(cell) + ": the trace of " +
                                  name(element.family()) + " on the " + name(element.shape()) +
                                  " is not contained in " + name(target.family()) + " on the " +
                                  name(target.shape()) + " of these orders";
      entries_.pop_back();
      invalid_argument(message);
    }
    return entry.matrix;
  }

 private:
  struct Entry {
    const FiniteElement<T, Dim>* element = nullptr;
    const FiniteElement<T, EDim>* target = nullptr;
    AffineMap<T, Dim, EDim> map;
    Matrix<T> matrix;
  };

  /// The traces of the functions of the element at points eta of the cell of the trace: size x (width m), width the
  /// value size of the trace element.
  Matrix<T> traces(const FiniteElement<T, Dim>& element, const AffineMap<T, Dim, EDim>& map,
                   PointsIn<T, EDim> eta) const {
    const Eigen::Index m = eta.cols();
    const PointMatrix<T, Dim> xi = (map.jacobian * eta).colwise() + map.origin;
    Matrix<T> values(element.size(), element.value_size() * m);
    evaluate_basis<T, Dim>(element, BasisQuantity::value, xi, values);
    if (kind_ == TraceKind::value) return values;
    if (kind_ == TraceKind::tangential) {
      Matrix<T> out(element.size(), EDim * m);
      for (Eigen::Index q = 0; q < m; ++q) out.middleCols(EDim * q, EDim) = values.middleCols(Dim * q, Dim) * map.jacobian;
      return out;
    }
    Eigen::Matrix<T, Dim, 1> normal = Eigen::Matrix<T, Dim, 1>::Zero();
    if constexpr (Dim == 2 && EDim == 1)
      normal << map.jacobian(1, 0), -map.jacobian(0, 0);
    else if constexpr (Dim == 3 && EDim == 2)
      normal = map.jacobian.col(0).cross(map.jacobian.col(1));
    // The reference cells are convex: the normal points out if it points away from the centroid.
    if (normal.dot(map.origin - reference_element<T, Dim>(element.shape()).centroid()) < T(0)) normal = -normal;
    Matrix<T> out(element.size(), m);
    for (Eigen::Index q = 0; q < m; ++q) out.col(q) = values.middleCols(Dim * q, Dim) * normal;
    return out;
  }

  TraceKind kind_;
  std::deque<Entry> entries_;  // a deque: the matrices returned stay where they are
};

}  // namespace detail

template <class T, int Dim, int SpaceDim>
Eigen::SparseMatrix<T> derivative_matrix(const FunctionSpace<T, Dim, SpaceDim>& from,
                                         const FunctionSpace<T, Dim, SpaceDim>& to) {
  detail::check_derivative(from, to);
  const Mesh<T, Dim, SpaceDim>& mesh = from.mesh();
  std::array<std::optional<Matrix<T>>, detail::num_shapes> reference;  // module 1, per shape
  std::vector<bool> done(static_cast<std::size_t>(to.num_dofs()), false);
  std::vector<Eigen::Triplet<T>> entries;
  Matrix<T> local;
  std::vector<Index> own;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    // The rows of the functions of `to` that are global functions; on a hanging facet, the columns of the global
    // functions of `from` on the cell.
    detail::SpaceAccess::own_rows(to, c, own);
    const Span<Index> rows(own.data(), static_cast<Index>(own.size()));
    if (detail::all_done(rows, done)) continue;
    std::optional<Matrix<T>>& D = reference[static_cast<std::size_t>(mesh.cell_shape(c))];
    if (!D) D = detail::reference_derivative<T, Dim>(from.element(c), to.element(c));
    // D_K = T_to^-T D T_from^T, T the transforms of the cell: the rows of D^T through T_from (and the rows of the hanging
    // constraints), then T_to^-T.
    local = D->transpose();
    detail::SpaceAccess::transform_rows(from, c, local);
    detail::SpaceAccess::constrain_rows(from, c, local);
    local.transposeInPlace();
    detail::solve_transposed(to, c, local);
    detail::add_rows(local, rows, from.cell_dofs(c), done, entries);
  }
  Eigen::SparseMatrix<T> result(to.num_dofs(), from.num_dofs());
  result.setFromTriplets(entries.begin(), entries.end());
  return result;
}

template <class T, int Dim, int EDim, int SpaceDim>
Eigen::SparseMatrix<T> trace_matrix(const FunctionSpace<T, Dim, SpaceDim>& space,
                                    const FunctionSpace<T, EDim, SpaceDim>& trace,
                                    const DerivedMesh<T, EDim, SpaceDim>& derived) {
  static_assert(1 <= EDim && EDim < Dim, "trace_matrix: the cells of the trace need a dimension from 1 to Dim - 1");
  if (&trace.mesh() != &derived.mesh)
    detail::invalid_argument("trace_matrix: the trace space is not on the mesh of `derived` (derived.mesh)");
  const detail::TraceKind kind = detail::trace_kind(space, trace);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  detail::ReferenceTraces<T, Dim, EDim> traces(kind);
  std::vector<bool> done(static_cast<std::size_t>(trace.num_dofs()), false);
  std::vector<Eigen::Triplet<T>> entries;
  std::vector<Jacobian<T, SpaceDim, Dim>> J;
  Matrix<T> local;
  std::vector<Index> own;
  for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
    detail::SpaceAccess::own_rows(trace, c, own);
    const Span<Index> rows(own.data(), static_cast<Index>(own.size()));
    if (detail::all_done(rows, done)) continue;
    const AffineMap<T, Dim, EDim> map = source_map(mesh, derived, c);  // checks the link
    const Index cell = derived.link.cell[static_cast<std::size_t>(c)];
    // R_c = T_c^-T R T_K^T: the rows of R^T through the transform of the source cell, then that of the cell of the
    // trace.
    local = traces.get(space.element(cell), trace.element(c), map, c).transpose();
    if constexpr (Dim == SpaceDim) {
      // The contravariant Piola map divides by the signed det J: the flux out of a cell of negative det J changes sign.
      if (kind == detail::TraceKind::normal) {
        const PointMatrix<T, Dim> centroid = reference_element<T, Dim>(mesh.cell_shape(cell)).centroid();
        mesh.jacobians(cell, centroid, J);
        if (J[0].determinant() < T(0)) local *= T(-1);
      }
    }
    detail::SpaceAccess::transform_rows(space, cell, local);
    detail::SpaceAccess::constrain_rows(space, cell, local);
    local.transposeInPlace();
    detail::solve_transposed(trace, c, local);
    detail::add_rows(local, rows, space.cell_dofs(cell), done, entries);
  }
  Eigen::SparseMatrix<T> result(trace.num_dofs(), space.num_dofs());
  result.setFromTriplets(entries.begin(), entries.end());
  return result;
}

}  // namespace fe
