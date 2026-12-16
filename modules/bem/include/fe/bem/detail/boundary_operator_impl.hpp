#pragma once
/// \file
/// Implementation of BoundaryOperator: the fields, and the resolution of a term into one term per medium.

#include <string>
#include <utility>

#include "fe/bem/detail/terms.hpp"

namespace fe {

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>::BoundaryOperator(const Model& model, std::vector<Field> tests,
                                                  std::vector<Field> trials, const BemQuadrature& quadrature)
    : model_(&model), quadrature_(quadrature), tests_(std::move(tests)), trials_(std::move(trials)) {
  detail::check_fields(model, tests_, "BoundaryOperator: test field");
  detail::check_fields(model, trials_, "BoundaryOperator: trial field");
  if (quadrature_.degree < 0 || quadrature_.near_degree < 0 || !(quadrature_.near >= 0) ||
      quadrature_.far_degree < 0 || !(quadrature_.far >= 0) ||
      quadrature_.subdivisions < 0 || quadrature_.singular_order[0] < 1 || quadrature_.singular_order[1] < 1 ||
      quadrature_.singular_order[2] < 1)
    detail::invalid_argument("BoundaryOperator: invalid BemQuadrature");
  set_offsets();
}

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>::BoundaryOperator(const Model& model, std::vector<Field> fields,
                                                  const BemQuadrature& quadrature)
    : BoundaryOperator(model, fields, fields, quadrature) {}

template <class Scalar, class Model>
void BoundaryOperator<Scalar, Model>::set_offsets() {
  row_offsets_.assign(1, 0);
  for (const Field& f : tests_) row_offsets_.push_back(row_offsets_.back() + detail::field_size(f));
  col_offsets_.assign(1, 0);
  for (const Field& f : trials_) col_offsets_.push_back(col_offsets_.back() + detail::field_size(f));
}

template <class Scalar, class Model>
const typename BoundaryOperator<Scalar, Model>::Field& BoundaryOperator<Scalar, Model>::test(int i) const {
  if (i < 0 || i >= num_tests()) detail::invalid_argument("BoundaryOperator::test: no test field " + std::to_string(i));
  return tests_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
const typename BoundaryOperator<Scalar, Model>::Field& BoundaryOperator<Scalar, Model>::trial(int j) const {
  if (j < 0 || j >= num_trials())
    detail::invalid_argument("BoundaryOperator::trial: no trial field " + std::to_string(j));
  return trials_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::row_offset(int i) const {
  test(i);
  return row_offsets_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::row_size(int i) const {
  test(i);
  return row_offsets_[static_cast<std::size_t>(i) + 1] - row_offsets_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::col_offset(int j) const {
  trial(j);
  return col_offsets_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::col_size(int j) const {
  trial(j);
  return col_offsets_[static_cast<std::size_t>(j) + 1] - col_offsets_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
template <class Kernel, class Coefficient>
BoundaryOperator<Scalar, Model>& BoundaryOperator<Scalar, Model>::add(int test_field, Operator test_op,
                                                                      int trial_field, Operator trial_op, Side side,
                                                                      Kernel&& kernel, Coefficient&& coefficient,
                                                                      Product product) {
  const char* where = "BoundaryOperator::add";
  const Field& tf = test(test_field);
  const Field& sf = trial(trial_field);
  const int a = tf.copies * detail::field_components(tf, test_op, where);
  const int b = sf.copies * detail::field_components(sf, trial_op, where);
  const int ti = interface_of(tf), si = interface_of(sf);
  const Interface<T, SpaceDim>& test_interface = model_->interface(ti);
  const Interface<T, SpaceDim>& trial_interface = model_->interface(si);

  // The media of the term: one per side, with the normal of the term on the test interface.
  std::vector<std::pair<int, T>> media;
  if (side == Side::inside || side == Side::both) media.emplace_back(test_interface.inside, T(1));
  if (side == Side::outside || side == Side::both) media.emplace_back(test_interface.outside, T(-1));
  std::vector<detail::BemTerm<Scalar, T, SpaceDim>> added;
  for (const auto& [id, test_normal] : media) {
    const M& m = model_->medium(id);
    if (!m.has_field()) {
      if (side == Side::both) continue;
      detail::invalid_argument(std::string(where) + ": the medium " + std::to_string(id) + " on the " +
                               (side == Side::inside ? "inside" : "outside") + " of the test interface has no field");
    }
    // The normal of the term on the trial interface points out of the medium, as on the test interface.
    T trial_normal;
    if (si == ti)
      trial_normal = test_normal;
    else if (id == trial_interface.inside)
      trial_normal = T(1);
    else if (id == trial_interface.outside)
      trial_normal = T(-1);
    else
      continue;  // the medium does not touch the trial interface
    detail::BemTerm<Scalar, T, SpaceDim> term = detail::resolve_term<Scalar, T, SpaceDim>(m, kernel, coefficient);
    if (term.info.singularity == Singularity::hyper)
      detail::invalid_argument(std::string(where) +
                               ": a hypersingular kernel has no Galerkin integral on the interfaces (the dyadic function "
                               "of Maxwell serves the potentials; the operators use the scalar kernel with surface "
                               "divergences or curls)");
    term.test = test_field;
    term.trial = trial_field;
    term.test_op = test_op;
    term.trial_op = trial_op;
    term.test_normal = test_normal;
    term.trial_normal = trial_normal;
    term.coefficient *= Scalar((tf.oriented ? test_normal : T(1)) * (sf.oriented ? trial_normal : T(1)));
    term.entries = detail::product_entries<SpaceDim>(product, term.kernel_rows, term.kernel_cols, a, b, where);
    added.push_back(std::move(term));
  }
  for (auto& term : added) terms_.push_back(std::move(term));
  return *this;
}

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>& BoundaryOperator<Scalar, Model>::add_local(int test_field, Operator test_op,
                                                                            int trial_field, Operator trial_op,
                                                                            Scalar coefficient) {
  const char* where = "BoundaryOperator::add_local";
  const Field& tf = test(test_field);
  const Field& sf = trial(trial_field);
  if (&tf.space->mesh() != &sf.space->mesh())
    detail::invalid_argument(std::string(where) + ": the two fields are on different meshes");
  const int a = detail::field_components(tf, test_op, where), b = detail::field_components(sf, trial_op, where);
  if (a != b || tf.copies != sf.copies)
    detail::invalid_argument(std::string(where) + ": operators of " + std::to_string(tf.copies * a) + " and " +
                             std::to_string(sf.copies * b) + " components");
  local_.push_back(detail::LocalTerm<Scalar>{test_field, trial_field, test_op, trial_op, coefficient});
  return *this;
}

}  // namespace fe
