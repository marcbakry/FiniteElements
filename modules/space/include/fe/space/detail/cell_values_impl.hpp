#pragma once
/// \file
/// Implementation of cell_values.hpp.

#include <algorithm>
#include <cmath>
#include <string>

namespace fe {

// --- placing the points ---

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit(Index cell, const QuadratureRule<T, Dim>& rule) {
  space_->check_cell(cell, "CellValues::reinit");
  const Shape shape = space_->mesh().cell_shape(cell);
  if (rule.shape() != shape)
    detail::invalid_argument(std::string("CellValues::reinit: the rule is on a ") + detail::name(rule.shape()) +
                             " and cell " + std::to_string(cell) + " is a " + detail::name(shape));
  start(cell);
  rule_ = &rule;
  n_ = rule.size();
  Memo& memo = memo_[static_cast<std::size_t>(shape_)];
  if (memo.rule != &rule) memo = Memo{&rule, {}};
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit(Index cell, PointsIn<T, Dim> xi) {
  space_->check_cell(cell, "CellValues::reinit");
  start(cell);
  n_ = static_cast<int>(xi.cols());
  Eigen::Map<PointMatrix<T, Dim>>(take(xi_, Dim * xi.cols()), Dim, xi.cols()) = xi;
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit(Index cell, const detail::KeptPoints<T, Dim>& points) {
  space_->check_cell(cell, "CellValues::reinit");
  if (points.id == 0 || points.points == nullptr)
    detail::invalid_argument("CellValues::reinit: kept points need an id other than 0 and their points");
  start(cell);
  kept_ = points.points;
  kept_id_ = points.id;
  n_ = static_cast<int>(points.points->cols());
  KeptMemo& memo = kept_memo_[static_cast<std::size_t>(shape_)];
  if (memo.id != points.id) memo = KeptMemo{points.id, nullptr, {}, {}};
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule) {
  const Shape shape = check_facet(cell, facet);
  if (rule.shape() != shape)
    detail::invalid_argument(std::string("CellValues::reinit: the rule is on a ") + detail::name(rule.shape()) +
                             " and facet " + std::to_string(facet) + " of cell " + std::to_string(cell) + " is a " +
                             detail::name(shape));
  start(cell);
  place_facet(facet, rule.points());
  facet_rule_ = &rule;
  std::vector<FacetMemo>& memos = facet_memo_[static_cast<std::size_t>(shape_)];
  if (memos.empty())
    memos.resize(static_cast<std::size_t>(reference_element<T, Dim>(shape_).num_entities(Dim - 1) * max_orientations));
  FacetMemo& memo = facet_memo();
  if (memo.rule != &rule) {
    memo = FacetMemo{};
    memo.rule = &rule;
  }
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit(Index cell, int facet, PointsIn<T, Dim - 1> eta) {
  check_facet(cell, facet);
  start(cell);
  place_facet(facet, eta);
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit_across(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule) {
  const Shape shape = check_facet(cell, facet);
  if (rule.shape() != shape)
    detail::invalid_argument(std::string("CellValues::reinit_across: the rule is on a ") + detail::name(rule.shape()) +
                             " and facet " + std::to_string(facet) + " of cell " + std::to_string(cell) + " is a " +
                             detail::name(shape));
  bool conforming = false;
  const CellEntity other = across(cell, facet, conforming);
  if (conforming) {
    reinit(other.cell, other.entity, rule);
    return;
  }
  start(other.cell);
  place_across(cell, facet, other, rule.points());
  across_rule_ = &rule;
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::reinit_across(Index cell, int facet, PointsIn<T, Dim - 1> eta) {
  check_facet(cell, facet);
  bool conforming = false;
  const CellEntity other = across(cell, facet, conforming);
  if (conforming) {
    reinit(other.cell, other.entity, eta);
    return;
  }
  start(other.cell);
  place_across(cell, facet, other, eta);
}

template <class T, int Dim, int SpaceDim>
CellEntity CellValues<T, Dim, SpaceDim>::across(Index cell, int facet, bool& conforming) const {
  const Mesh<T, Dim, SpaceDim>& mesh = space_->mesh();
  const Span<CellEntity> cells = mesh.neighbours(cell, facet);
  const std::string where =
      "CellValues::reinit_across: facet " + std::to_string(facet) + " of cell " + std::to_string(cell);
  if (cells.size() == 0) detail::invalid_argument(where + " is on the boundary (no cell across)");
  if (cells.size() > 1)
    detail::invalid_argument(where + " has " + std::to_string(cells.size()) +
                             " cells across: the coarse side of a hanging facet (use its fine sides) or a junction");
  const Index own = mesh.cell_entities(cell, Dim - 1)[facet];
  conforming = mesh.cell_entities(cells[0].cell, Dim - 1)[cells[0].entity] == own;
  if (!conforming && mesh.entity_cells(Dim - 1, own).size() > 1)
    detail::invalid_argument(where + " is a hanging facet at a junction");
  return cells[0];
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::place_across(Index cell, int facet, const CellEntity& coarse,
                                                PointsIn<T, Dim - 1> eta) {
  // eta is in the orientation of the fine facet: zeta = A^-1 (eta - b) in the orientation of the facet in the fine
  // cell, which the map of module 2 takes to the reference cell of the coarse cell.
  const Mesh<T, Dim, SpaceDim>& mesh = space_->mesh();
  facet_ = coarse.entity;
  n_ = static_cast<int>(eta.cols());
  if constexpr (Dim > 1) {
    const AffineMap<T, Dim, Dim - 1> map = mesh.hanging_map(cell, facet);
    const Shape shape = reference_element<T, Dim>(mesh.cell_shape(cell)).entity_shape(Dim - 1, facet);
    const AffineMap<T, Dim - 1, Dim - 1>& o =
        orientation_map<T, Dim - 1>(shape, mesh.cell_entity_orientations(cell, Dim - 1)[facet]);
    orientation_ = mesh.cell_entity_orientations(coarse.cell, Dim - 1)[coarse.entity];
    facet_jacobian_ = map.jacobian * o.jacobian.inverse();
    const Eigen::Matrix<T, Dim, 1> origin = map.origin - facet_jacobian_ * o.origin;
    Eigen::Map<PointMatrix<T, Dim>> xi(take(xi_, Dim * eta.cols()), Dim, eta.cols());
    xi = origin.replicate(1, eta.cols());
    xi.noalias() += facet_jacobian_ * eta;
  } else {
    (void)cell;
    (void)facet;
    (void)mesh;
  }
}

template <class T, int Dim, int SpaceDim>
Shape CellValues<T, Dim, SpaceDim>::check_facet(Index cell, int facet) const {
  space_->check_cell(cell, "CellValues::reinit");
  const Shape shape = space_->mesh().cell_shape(cell);
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(shape);
  const int facets = reference.num_entities(Dim - 1);
  if (facet < 0 || facet >= facets)
    detail::invalid_argument("CellValues::reinit: cell " + std::to_string(cell) + " (a " + detail::name(shape) +
                             ") has no facet " + std::to_string(facet) + " (" + std::to_string(facets) + " facets)");
  return reference.entity_shape(Dim - 1, facet);
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::place_facet(int facet, PointsIn<T, Dim - 1> eta) {
  // eta is in the orientation of the mesh facet: eta = A zeta + b (orientation_map), zeta being the coordinates in the
  // orientation of the facet in the cell, which the facet map of the reference element takes to xi = origin + F zeta.
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(shape_);
  const AffineMap<T, Dim, Dim - 1>& map = reference.template entity_map<Dim - 1>(facet);
  facet_ = facet;
  n_ = static_cast<int>(eta.cols());
  Eigen::Matrix<T, Dim, 1> origin = map.origin;
  facet_jacobian_ = map.jacobian;
  if constexpr (Dim > 1) {
    orientation_ = space_->mesh().cell_entity_orientations(cell_, Dim - 1)[facet];
    const AffineMap<T, Dim - 1, Dim - 1>& o =
        orientation_map<T, Dim - 1>(reference.entity_shape(Dim - 1, facet), orientation_);
    facet_jacobian_ = map.jacobian * o.jacobian.inverse();
    origin -= facet_jacobian_ * o.origin;
  }
  Eigen::Map<PointMatrix<T, Dim>> xi(take(xi_, Dim * eta.cols()), Dim, eta.cols());
  xi = origin.replicate(1, eta.cols());
  if constexpr (Dim > 1) xi.noalias() += facet_jacobian_ * eta;
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::start(Index cell) {
  const FunctionSpace<T, Dim, SpaceDim>& space = *space_;
  rule_ = nullptr;
  facet_ = -1;
  orientation_ = 0;
  facet_rule_ = nullptr;
  across_rule_ = nullptr;
  kept_ = nullptr;
  kept_id_ = 0;
  cell_ = cell;
  element_ = &space.element_of(cell);
  shape_ = element_->shape();
  dofs_ = space.cell_dofs(cell);
  size_ = static_cast<int>(dofs_.size());
  functions_ = element_->size();
  constraint_ = space.constraint(cell);
  done_ = 0;
  // The closure corrections, the signs and the dense blocks of the shared sub-entities (the permutations are in
  // cell_dofs).
  closures_.clear();
  negated_.clear();
  blocks_.clear();
  space.for_each_transform(
      cell, [this](int row) { negated_.push_back(row); },
      [this](int, int, int, Indices owned, const detail::EntityTransform<T>& t) {
        blocks_.push_back(Block{owned, t.matrix});
        if (!t.closed.empty()) closures_.push_back(Closure{owned, &t.closed, &t.closure});
      });
}

// --- checks ---

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::check(const char* function) const {
  if (cell_ < 0) detail::invalid_argument(std::string("CellValues::") + function + ": no cell yet (call reinit first)");
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::unavailable(const char* function, const std::string& reason) const {
  detail::invalid_argument(std::string("CellValues::") + function + ": " + reason);
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::check_second_derivatives(const char* function) const {
  if (!detail::is_scalar(space_->family()))
    unavailable(function, std::string("the space is ") + detail::name(space_->family()) +
                              ", and second derivatives are for the scalar families");
  if (space_->options().l2_piola) unavailable(function, "no derivative with the l2_piola map");
  if (Dim < SpaceDim)
    unavailable(function, "second derivatives are for plane and volume cells, not for surfaces and wires (they would "
                          "need the curvature)");
}

// --- reference tables and geometry ---

template <class T, int Dim, int SpaceDim>
const T* CellValues<T, Dim, SpaceDim>::reference(Quantity quantity) const {
  const auto q = static_cast<std::size_t>(quantity);
  if (rule_ != nullptr) {
    const Matrix<T>*& table = memo_[static_cast<std::size_t>(shape_)].tables[q];
    if (table == nullptr) table = &space_->tables_->get(*element_, quantity, *rule_);
    return table->data();
  }
  if (facet_rule_ != nullptr) {
    const Matrix<T>*& table = facet_memo().tables[q];
    if (table == nullptr)
      table = &space_->tables_->get(*element_, quantity, *facet_rule_, facet_, orientation_, reference_points());
    return table->data();
  }
  if (kept_ != nullptr) {
    const Matrix<T>*& table = kept_memo_[static_cast<std::size_t>(shape_)].tables[q];
    if (table == nullptr) table = &space_->tables_->get(*element_, quantity, kept_id_, reference_points());
    return table->data();
  }
  once(has_reference << q, [&] {
    const Eigen::Index width = detail::basis_width<Dim>(element_->family(), quantity) * Eigen::Index(n_);
    Eigen::Map<Matrix<T>> out(take(reference_[q], functions_ * width), functions_, width);
    detail::evaluate_basis<T, Dim>(*element_, quantity, reference_points(), out);
  });
  return reference_[q].data();
}

template <class T, int Dim, int SpaceDim>
const std::vector<Jacobian<T, SpaceDim, Dim>>& CellValues<T, Dim, SpaceDim>::jacobians() const {
  check("jacobians");
  once(has_jacobians, [&] {
    if (rule_ != nullptr) {
      space_->mesh().jacobians(cell_, *rule_, jacobians_);
    } else if (const Matrix<T>* gradients = geometry_table(Quantity::derivative)) {
      // J = X grad_ref, with the gradients of the geometric element tabulated at the points (of a facet, or kept): one
      // product for all the points, written into the Jacobians, which lie one after the other as SpaceDim x (Dim n).
      static_assert(sizeof(CellJacobian) == sizeof(T) * SpaceDim * Dim, "the Jacobians are contiguous");
      jacobians_.resize(static_cast<std::size_t>(n_));
      if (n_ > 0)
        Eigen::Map<Matrix<T>>(jacobians_.front().data(), SpaceDim, Eigen::Index(Dim) * n_).noalias() =
            coordinates() * *gradients;
    } else {
      space_->mesh().jacobians(cell_, reference_points(), jacobians_);
    }
  });
  return jacobians_;
}

template <class T, int Dim, int SpaceDim>
const Matrix<T>& CellValues<T, Dim, SpaceDim>::facet_geometry(Quantity quantity) const {
  FacetMemo& memo = facet_memo();
  const ScalarElement<T, Dim>& geometry = space_->mesh().cell_element(cell_);
  if (memo.geometry != &geometry) {
    memo.geometry = &geometry;
    memo.geometry_tables = {};
  }
  const Matrix<T>*& table = memo.geometry_tables[static_cast<std::size_t>(quantity)];
  if (table == nullptr)
    table = &space_->tables_->get(geometry, quantity, *facet_rule_, facet_, orientation_, reference_points());
  return *table;
}

template <class T, int Dim, int SpaceDim>
const Matrix<T>& CellValues<T, Dim, SpaceDim>::kept_geometry(Quantity quantity) const {
  KeptMemo& memo = kept_memo_[static_cast<std::size_t>(shape_)];
  const ScalarElement<T, Dim>& geometry = space_->mesh().cell_element(cell_);
  if (memo.geometry != &geometry) {
    memo.geometry = &geometry;
    memo.geometry_tables = {};
  }
  const Matrix<T>*& table = memo.geometry_tables[static_cast<std::size_t>(quantity)];
  if (table == nullptr) table = &space_->tables_->get(geometry, quantity, kept_id_, reference_points());
  return *table;
}

template <class T, int Dim, int SpaceDim>
Eigen::Map<const PointMatrix<T, SpaceDim>> CellValues<T, Dim, SpaceDim>::coordinates() const {
  const Mesh<T, Dim, SpaceDim>& mesh = space_->mesh();
  const Span<Index> nodes = mesh.cell_nodes(cell_);
  once(has_coordinates, [&] {
    Eigen::Map<PointMatrix<T, SpaceDim>> X(take(coordinates_, SpaceDim * nodes.size()), SpaceDim, nodes.size());
    for (Index k = 0; k < nodes.size(); ++k) X.col(k) = mesh.nodes().col(nodes[k]);
  });
  return Eigen::Map<const PointMatrix<T, SpaceDim>>(coordinates_.data(), SpaceDim, nodes.size());
}

template <class T, int Dim, int SpaceDim>
const T* CellValues<T, Dim, SpaceDim>::determinants() const {
  once(has_determinants, [&] {
    const std::vector<CellJacobian>& J = jacobians();
    T* g = take(determinants_, n_);
    for (std::size_t q = 0; q < J.size(); ++q) {
      if constexpr (Dim == SpaceDim)
        g[q] = J[q].determinant();
      else if constexpr (Dim == 1)
        g[q] = J[q].norm();
      else
        g[q] = J[q].col(0).cross(J[q].col(1)).norm();  // a surface in space
    }
  });
  return determinants_.data();
}

template <class T, int Dim, int SpaceDim>
const std::vector<Jacobian<T, SpaceDim, Dim>>& CellValues<T, Dim, SpaceDim>::inverse_transposes() const {
  once(has_inverses, [&] {
    const std::vector<CellJacobian>& J = jacobians();
    inverses_.resize(J.size());
    for (std::size_t q = 0; q < J.size(); ++q) {
      if constexpr (Dim == SpaceDim) {
        inverses_[q] = J[q].inverse().transpose();
      } else {
        const Eigen::Matrix<T, Dim, Dim> metric = J[q].transpose() * J[q];
        inverses_[q] = J[q] * metric.inverse();
      }
    }
  });
  return inverses_;
}

template <class T, int Dim, int SpaceDim>
const T* CellValues<T, Dim, SpaceDim>::map_hessians() const {
  once(has_map_hessians, [&] {
    const Mesh<T, Dim, SpaceDim>& mesh = space_->mesh();
    const ScalarElement<T, Dim>& geometry = mesh.cell_element(cell_);
    affine_ = is_simplex(geometry.shape()) && geometry.orders()[0] == 1;
    if (affine_) return;
    constexpr int D2 = Dim * Dim;
    const T* table = nullptr;
    if (rule_ != nullptr) {
      if (geometry_element_ != &geometry || geometry_rule_ != rule_) {
        geometry_table_ = &space_->tables_->get(geometry, Quantity::hessian, *rule_);
        geometry_element_ = &geometry;
        geometry_rule_ = rule_;
      }
      table = geometry_table_->data();
    } else if (const Matrix<T>* tabulated = geometry_table(Quantity::hessian)) {
      table = tabulated->data();
    } else {
      Eigen::Map<Matrix<T>> out(take(geometry_, geometry.size() * D2 * Eigen::Index(n_)), geometry.size(), D2 * n_);
      geometry.hessian_bf(reference_points(), out);
      table = out.data();
    }
    const Eigen::Map<const PointMatrix<T, SpaceDim>> X = coordinates();
    Eigen::Map<Matrix<T>>(take(map_hessians_, SpaceDim * D2 * Eigen::Index(n_)), SpaceDim, D2 * n_).noalias() =
        X * Eigen::Map<const Matrix<T>>(table, X.cols(), D2 * n_);
  });
  return affine_ ? nullptr : map_hessians_.data();
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::transform(T* data, Eigen::Index width) const {
  if (untransformed()) return;
  Eigen::Map<Matrix<T>> m(data, functions_, width);
  // Closure corrections first, on the reference rows: those of higher dimension first, so that a sub-entity's own
  // rows are already corrected for the larger sub-entities that contain it when it corrects its closure (only faces
  // need corrections today). The rows owned by a sub-entity are in no other closure of the same dimension.
  for (auto c = closures_.rbegin(); c != closures_.rend(); ++c) {
    const int k = c->owned.size();
    Eigen::Map<Matrix<T>> rows(take(rows_, k * width), k, width);
    for (int a = 0; a < k; ++a) rows.row(a) = m.row(c->owned[a]);
    const std::vector<int>& closed = *c->closed;
    for (std::size_t r = 0; r < closed.size(); ++r)
      m.row(closed[r]).noalias() -= c->matrix->row(static_cast<Eigen::Index>(r)) * rows;
  }
  for (int row : negated_) m.row(row) *= T(-1);
  for (const Block& block : blocks_) {
    const int k = block.owned.size();
    Eigen::Map<Matrix<T>> rows(take(rows_, k * width), k, width);
    for (int a = 0; a < k; ++a) rows.row(a) = m.row(block.owned[a]);
    Eigen::Map<Matrix<T>> product(take(product_, k * width), k, width);
    product.noalias() = *block.matrix * rows;
    for (int a = 0; a < k; ++a) m.row(block.owned[a]) = product.row(a);
  }
}

template <class T, int Dim, int SpaceDim>
void CellValues<T, Dim, SpaceDim>::constrain(std::vector<T>& buffer, Eigen::Index width) const {
  if (constraint_ == nullptr) return;
  const Eigen::Map<const Matrix<T>> in(buffer.data(), functions_, width);
  Eigen::Map<Matrix<T>> out(take(scratch_, Eigen::Index(size_) * width), size_, width);
  detail::constrain(*constraint_, in, out);
  buffer.swap(scratch_);  // no copy: the buffers exchange their storage
}

// --- geometry at the points ---

template <class T, int Dim, int SpaceDim>
MatrixView<T> CellValues<T, Dim, SpaceDim>::points() const {
  check("points");
  once(has_points, [&] {
    Eigen::Map<Matrix<T>> x(take(points_, SpaceDim * Eigen::Index(n_)), SpaceDim, n_);
    if (rule_ != nullptr)
      space_->mesh().map(cell_, *rule_, x);
    else if (const Matrix<T>* values = geometry_table(Quantity::value))
      x.noalias() = coordinates() * *values;
    else
      space_->mesh().map(cell_, reference_points(), x);
  });
  return MatrixView<T>(points_.data(), SpaceDim, n_);
}

template <class T, int Dim, int SpaceDim>
VectorView<T> CellValues<T, Dim, SpaceDim>::weights() const {
  check("weights");
  once(has_weights, [&] {
    T* w = take(weights_, n_);
    if (facet_ < 0) {
      using std::abs;
      const T* g = determinants();
      for (int q = 0; q < n_; ++q) w[q] = abs(g[q]) * (rule_ != nullptr ? rule_->weights()(q) : T(1));
      return;
    }
    // The length or area element of the facet: the tangents of the facet are J times the columns of facet_jacobian_.
    const QuadratureRule<T, Dim - 1>* rule = facet_rule_ != nullptr ? facet_rule_ : across_rule_;
    for (int q = 0; q < n_; ++q) w[q] = rule != nullptr ? rule->weights()(q) : T(1);
    if constexpr (Dim > 1) {
      const std::vector<CellJacobian>& J = jacobians();
      for (int q = 0; q < n_; ++q) {
        const Eigen::Matrix<T, SpaceDim, Dim - 1> t = J[static_cast<std::size_t>(q)] * facet_jacobian_;
        if constexpr (Dim == 2)
          w[q] *= t.norm();
        else
          w[q] *= t.col(0).cross(t.col(1)).norm();
      }
    }
  });
  return VectorView<T>(weights_.data(), n_);
}

template <class T, int Dim, int SpaceDim>
MatrixView<T> CellValues<T, Dim, SpaceDim>::normals() const {
  check("normals");
  if (facet_ >= 0) {
    once(has_normals, [&] {
      const std::vector<CellJacobian>& K = inverse_transposes();
      const Eigen::Matrix<T, Dim, 1>& reference = reference_element<T, Dim>(shape_).outward_normal(facet_);
      Eigen::Map<PointMatrix<T, SpaceDim>> n(take(normals_, SpaceDim * Eigen::Index(n_)), SpaceDim, n_);
      for (int q = 0; q < n_; ++q) n.col(q) = (K[static_cast<std::size_t>(q)] * reference).normalized();
    });
    return MatrixView<T>(normals_.data(), SpaceDim, n_);
  }
  if constexpr (Dim + 1 == SpaceDim) {
    once(has_normals, [&] {
      const std::vector<CellJacobian>& J = jacobians();
      Eigen::Map<PointMatrix<T, SpaceDim>> n(take(normals_, SpaceDim * Eigen::Index(n_)), SpaceDim, n_);
      for (int q = 0; q < n_; ++q) {
        const CellJacobian& j = J[static_cast<std::size_t>(q)];
        Eigen::Matrix<T, SpaceDim, 1> normal;
        if constexpr (SpaceDim == 3)
          normal = j.col(0).cross(j.col(1));
        else
          normal << j(1, 0), -j(0, 0);  // to the right of the line, as Mesh::normals
        n.col(q) = normal.normalized();
      }
    });
    return MatrixView<T>(normals_.data(), SpaceDim, n_);
  } else {
    unavailable("normals", "after a cell reinit, only lines in the plane and surfaces in space have normals");
  }
}

// --- basis functions ---

template <class T, int Dim, int SpaceDim>
PointValues<T, Eigen::Dynamic> CellValues<T, Dim, SpaceDim>::bf() const {
  check("bf");
  const int cols = space_->value_size();
  once(has_values, [&] {
    const T* in = reference(Quantity::value);
    const Eigen::Index width = Eigen::Index(cols) * n_;
    const MapType map = space_->map_type();
    if (map == MapType::identity && untransformed()) {
      values_ = in;  // the reference values themselves: no copy
      return;
    }
    T* out = take(values_buffer_, functions_ * width);
    values_ = out;
    if (map == MapType::identity) {
      std::copy(in, in + functions_ * width, out);
    } else if (map == MapType::l2_piola) {
      const T* g = determinants();
      Eigen::Map<Matrix<T>>(out, functions_, n_).noalias() =
          Eigen::Map<const Matrix<T>>(in, functions_, n_) * Eigen::Map<const Vector<T>>(g, n_).cwiseInverse().asDiagonal();
    } else {
      using Reference = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Dim>>;
      using Physical = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, SpaceDim>>;
      const bool contravariant = map == MapType::contravariant_piola;
      const std::vector<CellJacobian>& J = contravariant ? jacobians() : inverse_transposes();
      const T* g = contravariant ? determinants() : nullptr;
      for (int q = 0; q < n_; ++q) {
        // u = A u_ref with A = J / g (contravariant) or J^+T (covariant): row i of point q times A^T.
        const CellJacobian& j = J[static_cast<std::size_t>(q)];
        const Eigen::Matrix<T, Dim, SpaceDim> At = contravariant ? Eigen::Matrix<T, Dim, SpaceDim>(j.transpose() / g[q])
                                                                 : Eigen::Matrix<T, Dim, SpaceDim>(j.transpose());
        Physical(out + Eigen::Index(functions_) * SpaceDim * q, functions_, SpaceDim).noalias() =
            Reference(in + Eigen::Index(functions_) * Dim * q, functions_, Dim) * At;
      }
    }
    transform(out, width);
    constrain(values_buffer_, width);
    values_ = values_buffer_.data();
  });
  return PointValues<T, Eigen::Dynamic>(values_, size_, cols, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, SpaceDim> CellValues<T, Dim, SpaceDim>::grad_bf() const {
  check("grad_bf");
  once(has_gradients, [&] {
    if (!detail::is_scalar(space_->family()))
      unavailable("grad_bf", std::string("the space is ") + detail::name(space_->family()) +
                                 ", and gradients are for the scalar families (see div_bf and curl_bf)");
    if (space_->options().l2_piola) unavailable("grad_bf", "no derivative with the l2_piola map");
    const T* in = reference(Quantity::derivative);
    const std::vector<CellJacobian>& K = inverse_transposes();
    T* out = take(gradients_, Eigen::Index(functions_) * SpaceDim * n_);
    for (int q = 0; q < n_; ++q)
      Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, SpaceDim>>(out + Eigen::Index(functions_) * SpaceDim * q, functions_, SpaceDim)
          .noalias() = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Dim>>(in + Eigen::Index(functions_) * Dim * q, functions_,
                                                                               Dim) *
                       K[static_cast<std::size_t>(q)].transpose();
    transform(out, Eigen::Index(SpaceDim) * n_);
    constrain(gradients_, Eigen::Index(SpaceDim) * n_);
  });
  return PointValues<T, SpaceDim>(gradients_.data(), size_, SpaceDim, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, SpaceDim * SpaceDim> CellValues<T, Dim, SpaceDim>::hessian_bf() const {
  check("hessian_bf");
  once(has_hessians, [&] {
    check_second_derivatives("hessian_bf");
    if constexpr (Dim == SpaceDim) {
      // With M = H_ref - grad_ref J^-1 B, B (Dim x Dim^2) holding the second derivatives of the map, the Hessian is
      // J^-T M J^-1, that is M L row by row with L(Dim c + d, Dim a + b) = J^-1(c, a) J^-1(d, b).
      constexpr int D2 = Dim * Dim;
      const T* hessians = reference(Quantity::hessian);
      const T* gradients = reference(Quantity::derivative);
      const std::vector<CellJacobian>& K = inverse_transposes();
      const T* B = map_hessians();
      T* out = take(hessians_, Eigen::Index(functions_) * D2 * n_);
      for (int q = 0; q < n_; ++q) {
        const Eigen::Matrix<T, Dim, Dim> inverse = K[static_cast<std::size_t>(q)].transpose();
        Eigen::Matrix<T, D2, D2> L;
        for (int c = 0; c < Dim; ++c)
          for (int d = 0; d < Dim; ++d)
            for (int a = 0; a < Dim; ++a)
              for (int b = 0; b < Dim; ++b) L(Dim * c + d, Dim * a + b) = inverse(c, a) * inverse(d, b);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, D2>> H(out + Eigen::Index(functions_) * D2 * q, functions_, D2);
        H.noalias() = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, D2>>(hessians + Eigen::Index(functions_) * D2 * q,
                                                                             functions_, D2) *
                      L;
        if (B != nullptr) {
          const Eigen::Matrix<T, Dim, D2> C =
              inverse * Eigen::Map<const Eigen::Matrix<T, Dim, D2>>(B + Eigen::Index(Dim) * D2 * q) * L;
          H.noalias() -= Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Dim>>(
                             gradients + Eigen::Index(functions_) * Dim * q, functions_, Dim) *
                         C;
        }
      }
      transform(out, Eigen::Index(D2) * n_);
      constrain(hessians_, Eigen::Index(D2) * n_);
    }
  });
  return PointValues<T, SpaceDim * SpaceDim>(hessians_.data(), size_, SpaceDim * SpaceDim, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, 1> CellValues<T, Dim, SpaceDim>::laplacian_bf() const {
  check("laplacian_bf");
  once(has_laplacians, [&] {
    check_second_derivatives("laplacian_bf");
    if constexpr (Dim == SpaceDim) {
      // The trace of J^-T M J^-1 (see hessian_bf) is M : (J^T J)^-1.
      constexpr int D2 = Dim * Dim;
      const T* hessians = reference(Quantity::hessian);
      const T* gradients = reference(Quantity::derivative);
      const std::vector<CellJacobian>& K = inverse_transposes();
      const T* B = map_hessians();
      T* out = take(laplacians_, Eigen::Index(functions_) * n_);
      for (int q = 0; q < n_; ++q) {
        const Eigen::Matrix<T, Dim, Dim> inverse = K[static_cast<std::size_t>(q)].transpose();
        const Eigen::Matrix<T, Dim, Dim> metric_inverse = inverse * inverse.transpose();
        const Eigen::Map<const Eigen::Matrix<T, D2, 1>> v(metric_inverse.data());  // symmetric: any order
        Eigen::Map<Vector<T>> laplacian(out + Eigen::Index(functions_) * q, functions_);
        laplacian.noalias() = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, D2>>(
                                  hessians + Eigen::Index(functions_) * D2 * q, functions_, D2) *
                              v;
        if (B != nullptr) {
          const Eigen::Matrix<T, Dim, 1> c =
              inverse * (Eigen::Map<const Eigen::Matrix<T, Dim, D2>>(B + Eigen::Index(Dim) * D2 * q) * v);
          laplacian.noalias() -= Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Dim>>(
                                     gradients + Eigen::Index(functions_) * Dim * q, functions_, Dim) *
                                 c;
        }
      }
      transform(out, n_);
      constrain(laplacians_, n_);
    }
  });
  return PointValues<T, 1>(laplacians_.data(), size_, 1, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, 1> CellValues<T, Dim, SpaceDim>::div_bf() const {
  check("div_bf");
  once(has_divergences, [&] {
    if (!detail::is_hdiv(space_->family()))
      unavailable("div_bf", std::string("the space is ") + detail::name(space_->family()) + ", not an H(div) family");
    const T* in = reference(Quantity::derivative);
    const T* g = determinants();
    T* out = take(divergences_, Eigen::Index(functions_) * n_);
    Eigen::Map<Matrix<T>>(out, functions_, n_).noalias() =
        Eigen::Map<const Matrix<T>>(in, functions_, n_) * Eigen::Map<const Vector<T>>(g, n_).cwiseInverse().asDiagonal();
    transform(out, n_);
    constrain(divergences_, n_);
  });
  return PointValues<T, 1>(divergences_.data(), size_, 1, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, Dim == 2 ? 1 : 3> CellValues<T, Dim, SpaceDim>::curl_bf() const {
  constexpr int C = Dim == 2 ? 1 : 3;
  check("curl_bf");
  once(has_curls, [&] {
    if (!detail::is_hcurl(space_->family()))
      unavailable("curl_bf", std::string("the space is ") + detail::name(space_->family()) + ", not an H(curl) family");
    const T* in = reference(Quantity::derivative);
    const T* g = determinants();
    T* out = take(curls_, Eigen::Index(functions_) * C * n_);
    if constexpr (Dim == 3) {
      const std::vector<CellJacobian>& J = jacobians();
      for (int q = 0; q < n_; ++q) {
        const Eigen::Matrix<T, 3, 3> At = J[static_cast<std::size_t>(q)].transpose() / g[q];
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 3>>(out + Eigen::Index(functions_) * 3 * q, functions_, 3).noalias() =
            Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 3>>(in + Eigen::Index(functions_) * 3 * q, functions_, 3) * At;
      }
    } else {
      Eigen::Map<Matrix<T>>(out, functions_, n_).noalias() =
          Eigen::Map<const Matrix<T>>(in, functions_, n_) * Eigen::Map<const Vector<T>>(g, n_).cwiseInverse().asDiagonal();
    }
    transform(out, Eigen::Index(C) * n_);
    constrain(curls_, Eigen::Index(C) * n_);
  });
  return PointValues<T, C>(curls_.data(), size_, C, n_);
}

template <class T, int Dim, int SpaceDim>
PointValues<T, SpaceDim == 3 ? 3 : 1> CellValues<T, Dim, SpaceDim>::curlS_bf() const {
  constexpr int C = SpaceDim == 3 ? 3 : 1;
  check("curlS_bf");
  once(has_surface_curls, [&] {
    if constexpr (Dim + 1 != SpaceDim) {
      unavailable("curlS_bf", "the surface curl is for surfaces in space and lines in the plane (cells of dimension "
                              "SpaceDim - 1)");
    } else {
      if (!detail::is_scalar(space_->family()))
        unavailable("curlS_bf", std::string("the space is ") + detail::name(space_->family()) +
                                    ", and the surface curl is for the scalar families");
      if (space_->options().l2_piola) unavailable("curlS_bf", "no derivative with the l2_piola map");
      if (facet_ >= 0) unavailable("curlS_bf", "after a cell reinit only (it needs the normal of the cell)");
      // Rows of the tangential gradients (already transformed) times the matrix of x -> x cross n.
      const PointValues<T, SpaceDim> grad = grad_bf();
      const MatrixView<T> unit_normals = normals();
      T* out = take(surface_curls_, Eigen::Index(size_) * C * n_);
      for (int q = 0; q < n_; ++q) {
        const auto n = unit_normals.col(q);
        Eigen::Matrix<T, SpaceDim, C> cross;
        if constexpr (SpaceDim == 3)
          cross << T(0), -n(2), n(1), n(2), T(0), -n(0), -n(1), n(0), T(0);
        else
          cross << n(1), -n(0);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, C>>(out + Eigen::Index(size_) * C * q, size_, C).noalias() =
            grad[q] * cross;
      }
    }
  });
  return PointValues<T, C>(surface_curls_.data(), size_, C, n_);
}

}  // namespace fe
