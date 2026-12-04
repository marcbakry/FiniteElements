#pragma once
/// \file
/// Implementation of product_space.hpp (included by it).

#include <algorithm>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace fe {

// --- ProductSpace ---

template <class T, int Dim, int SpaceDim>
ProductSpace<T, Dim, SpaceDim>::ProductSpace(const std::vector<Field<T, Dim, SpaceDim>>& fields, Numbering numbering)
    : fields_(fields), numbering_(numbering) {
  if (fields_.empty()) detail::invalid_argument("ProductSpace: the list of fields is empty");
  offsets_.assign(1, 0);
  counts_.reserve(fields_.size());
  for (std::size_t f = 0; f < fields_.size(); ++f) {
    const Field<T, Dim, SpaceDim>& entry = fields_[f];
    if (entry.space == nullptr)
      detail::invalid_argument("ProductSpace: field " + std::to_string(f) + " has no space (a null pointer)");
    if (entry.copies < 1)
      detail::invalid_argument("ProductSpace: field " + std::to_string(f) + " has " + std::to_string(entry.copies) +
                               " copies; a field needs at least one");
    if (&entry.space->mesh() != &fields_.front().space->mesh())
      detail::invalid_argument("ProductSpace: the spaces of fields 0 and " + std::to_string(f) +
                               " are on different mesh objects; a product lies on one mesh");
    counts_.push_back(entry.space->num_dofs());
    offsets_.push_back(offsets_.back() + static_cast<Index>(entry.copies) * counts_.back());
  }
}

template <class T, int Dim, int SpaceDim>
void ProductSpace<T, Dim, SpaceDim>::check_field(int field, const char* function) const {
  if (field < 0 || field >= num_fields())
    detail::invalid_argument(std::string(function) + ": field " + std::to_string(field) + " out of range (" +
                             std::to_string(num_fields()) + (num_fields() == 1 ? " field)" : " fields)"));
}

template <class T, int Dim, int SpaceDim>
void ProductSpace<T, Dim, SpaceDim>::check_copy(int field, int copy, const char* function) const {
  check_field(field, function);
  const int copies = fields_[static_cast<std::size_t>(field)].copies;
  if (copy < 0 || copy >= copies)
    detail::invalid_argument(std::string(function) + ": copy " + std::to_string(copy) + " of field " +
                             std::to_string(field) + " out of range (" + std::to_string(copies) +
                             (copies == 1 ? " copy)" : " copies)"));
}

template <class T, int Dim, int SpaceDim>
const FunctionSpace<T, Dim, SpaceDim>& ProductSpace<T, Dim, SpaceDim>::space(int field) const {
  check_field(field, "ProductSpace::space");
  return *fields_[static_cast<std::size_t>(field)].space;
}

template <class T, int Dim, int SpaceDim>
int ProductSpace<T, Dim, SpaceDim>::copies(int field) const {
  check_field(field, "ProductSpace::copies");
  return fields_[static_cast<std::size_t>(field)].copies;
}

template <class T, int Dim, int SpaceDim>
Index ProductSpace<T, Dim, SpaceDim>::offset(int field) const {
  check_field(field, "ProductSpace::offset");
  return offsets_[static_cast<std::size_t>(field)];
}

template <class T, int Dim, int SpaceDim>
Index ProductSpace<T, Dim, SpaceDim>::size(int field) const {
  check_field(field, "ProductSpace::size");
  return offsets_[static_cast<std::size_t>(field) + 1] - offsets_[static_cast<std::size_t>(field)];
}

template <class T, int Dim, int SpaceDim>
Index ProductSpace<T, Dim, SpaceDim>::dof(int field, int copy, Index j) const {
  check_copy(field, copy, "ProductSpace::dof");
  const Index n = counts_[static_cast<std::size_t>(field)];
  if (j < 0 || j >= n)
    detail::invalid_argument("ProductSpace::dof: DOF " + std::to_string(j) + " of the space of field " +
                             std::to_string(field) + " out of range (" + std::to_string(n) + " DOFs)");
  return position(field, copy, j);
}

template <class T, int Dim, int SpaceDim>
template <class VectorType>
auto ProductSpace<T, Dim, SpaceDim>::component(VectorType&& u, int field, int copy) const {
  using Source = std::remove_cv_t<std::remove_reference_t<VectorType>>;
  static_assert(Source::ColsAtCompileTime == 1 && Source::InnerStrideAtCompileTime == 1,
                "ProductSpace::component: u must be a contiguous column vector");
  using Plain = Eigen::Matrix<typename Source::Scalar, Eigen::Dynamic, 1>;
  // A read-only view when the data of u are (a const vector, a Map or a Ref of const data).
  constexpr bool read_only = std::is_const_v<std::remove_pointer_t<decltype(u.data())>>;
  using View = Eigen::Map<std::conditional_t<read_only, const Plain, Plain>, 0, Eigen::InnerStride<>>;
  if (static_cast<Index>(u.size()) != num_dofs())
    detail::invalid_argument("ProductSpace::component: u has " + std::to_string(u.size()) + " entries, expected the " +
                             std::to_string(num_dofs()) + " DOFs of the product");
  check_copy(field, copy, "ProductSpace::component");
  const std::size_t f = static_cast<std::size_t>(field);
  const bool by_component = numbering_ == Numbering::by_component;
  const Index start = offsets_[f] + (by_component ? copy * counts_[f] : copy);
  const Index stride = by_component ? 1 : fields_[f].copies;
  return View(u.data() + start, counts_[f], Eigen::InnerStride<>(stride));
}

// --- ProductValues ---

template <class T, int Dim, int SpaceDim>
ProductValues<T, Dim, SpaceDim>::ProductValues(const ProductSpace<T, Dim, SpaceDim>& product) : product_(&product) {
  // One CellValues per distinct space, found by address.
  std::vector<const FunctionSpace<T, Dim, SpaceDim>*> spaces;
  values_.reserve(product.fields_.size());
  for (const Field<T, Dim, SpaceDim>& entry : product.fields_) {
    const auto found = std::find(spaces.begin(), spaces.end(), entry.space);
    if (found != spaces.end()) {
      value_of_.push_back(static_cast<int>(found - spaces.begin()));
      continue;
    }
    spaces.push_back(entry.space);
    values_.emplace_back(*entry.space);
    value_of_.push_back(static_cast<int>(spaces.size()) - 1);
  }
  rows_.assign(product.fields_.size(), 0);
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit(Index cell, const QuadratureRule<T, Dim>& rule) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit(cell, rule);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit(Index cell, PointsIn<T, Dim> xi) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit(cell, xi);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit(cell, facet, rule);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit(Index cell, int facet, PointsIn<T, Dim - 1> eta) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit(cell, facet, eta);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit_across(Index cell, int facet, const QuadratureRule<T, Dim - 1>& rule) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit_across(cell, facet, rule);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::reinit_across(Index cell, int facet, PointsIn<T, Dim - 1> eta) {
  for (CellValues<T, Dim, SpaceDim>& values : values_) values.reinit_across(cell, facet, eta);
  update();
}

template <class T, int Dim, int SpaceDim>
void ProductValues<T, Dim, SpaceDim>::update() {
  dofs_.clear();
  int row = 0;
  for (std::size_t f = 0; f < rows_.size(); ++f) {
    const CellValues<T, Dim, SpaceDim>& values = values_[static_cast<std::size_t>(value_of_[f])];
    const Span<Index> local = values.dofs();
    const int copies = product_->fields_[f].copies;
    rows_[f] = row;
    for (int c = 0; c < copies; ++c)
      for (const Index j : local) dofs_.push_back(product_->position(static_cast<int>(f), c, j));
    row += copies * values.size();
  }
}

template <class T, int Dim, int SpaceDim>
const CellValues<T, Dim, SpaceDim>& ProductValues<T, Dim, SpaceDim>::field(int f) const {
  product_->check_field(f, "ProductValues::field");
  return values_[static_cast<std::size_t>(value_of_[static_cast<std::size_t>(f)])];
}

template <class T, int Dim, int SpaceDim>
int ProductValues<T, Dim, SpaceDim>::row(int f, int copy) const {
  product_->check_copy(f, copy, "ProductValues::row");
  const std::size_t field_index = static_cast<std::size_t>(f);
  return rows_[field_index] + copy * values_[static_cast<std::size_t>(value_of_[field_index])].size();
}

// --- interpolation and visualisation ---

namespace detail {

/// Throws std::invalid_argument, naming the function, unless the vector has the DOFs of the product.
template <class T, int Dim, int SpaceDim>
void check_product_vector(const char* function, const ProductSpace<T, Dim, SpaceDim>& product, Eigen::Index size) {
  if (static_cast<Index>(size) != product.num_dofs())
    invalid_argument(std::string(function) + ": u has " + std::to_string(size) + " entries, expected the " +
                     std::to_string(product.num_dofs()) + " DOFs of the product");
}

/// For each copy c of a field: `part` (the DOFs of the space) is copy c of u, interpolate_copy(g, part) changes it, g
/// being the function of copy c (the rows of copy c of f), and copy c of u becomes `part`.
template <class T, int Dim, int SpaceDim, class F, class InterpolateCopy>
void interpolate_copies(const ProductSpace<T, Dim, SpaceDim>& product, int field, F& f, Eigen::Ref<Vector<T>> u,
                        InterpolateCopy&& interpolate_copy) {
  const int copies = product.copies(field);
  const int rows = product.space(field).value_size();
  Vector<T> part(product.space(field).num_dofs());
  Matrix<T> buffer;
  for (int c = 0; c < copies; ++c) {
    const auto copy_of_f = [&f, &buffer, c, copies, rows](PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
      buffer.resize(copies * rows, x.cols());
      f(x, MatrixOut<T>(buffer));
      values = buffer.middleRows(c * rows, rows);
    };
    auto view = product.component(u, field, c);
    part = view;
    interpolate_copy(copy_of_f, part);
    view = part;
  }
}

}  // namespace detail

template <class T, int Dim, int SpaceDim, class F>
void interpolate(const ProductSpace<T, Dim, SpaceDim>& product, int field, F&& f,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> u) {
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  detail::check_product_vector("interpolate", product, u.size());
  detail::interpolate_copies(product, field, f, u, [&space](auto& g, Vector<T>& part) { interpolate(space, g, part); });
}

template <class T, int Dim, int SpaceDim, class F>
void interpolate_boundary(const ProductSpace<T, Dim, SpaceDim>& product, int field, F&& f,
                          detail::NonDeduced<Eigen::Ref<Vector<T>>> u, const std::vector<int>& colors) {
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  detail::check_product_vector("interpolate_boundary", product, u.size());
  detail::interpolate_copies(product, field, f, u, [&space, &colors](auto& g, Vector<T>& part) {
    interpolate_boundary(space, g, part, colors);
  });
}

template <class T, int Dim, int SpaceDim>
Matrix<T> node_values(const ProductSpace<T, Dim, SpaceDim>& product, int field,
                      detail::NonDeduced<Eigen::Ref<const Vector<T>>> u) {
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  detail::check_product_vector("node_values", product, u.size());
  const int copies = product.copies(field);
  const int rows = space.value_size();
  Matrix<T> out;
  for (int c = 0; c < copies; ++c) {
    const Vector<T> part = product.component(u, field, c);
    const Matrix<T> values = node_values(space, part);
    if (c == 0) out.resize(static_cast<Eigen::Index>(copies) * rows, values.cols());
    out.middleRows(static_cast<Eigen::Index>(c) * rows, rows) = values;
  }
  return out;
}

}  // namespace fe
