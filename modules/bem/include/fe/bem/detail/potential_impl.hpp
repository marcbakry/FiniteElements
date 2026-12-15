#pragma once
/// \file
/// Implementation of Potential, evaluate and locate_media.

#include <string>
#include <utility>
#include <vector>

#include "fe/bem/detail/evaluation.hpp"
#include "fe/bem/detail/locate.hpp"
#include "fe/bem/detail/terms.hpp"
#include "fe/bem/potential.hpp"

namespace fe {

template <class Scalar, class Model>
Potential<Scalar, Model>::Potential(const Model& model, std::vector<Field> fields, int components,
                                    const BemQuadrature& quadrature)
    : model_(&model), quadrature_(quadrature), components_(components), fields_(std::move(fields)) {
  detail::check_fields(model, fields_, "Potential: field");
  if (components < 1) detail::invalid_argument("Potential: " + std::to_string(components) + " components");
  if (quadrature_.degree < 0 || quadrature_.near_degree < 0 || !(quadrature_.near >= 0))
    detail::invalid_argument("Potential: invalid BemQuadrature");
  offsets_.assign(1, 0);
  for (const Field& f : fields_) offsets_.push_back(offsets_.back() + detail::field_size(f));
}

template <class Scalar, class Model>
const typename Potential<Scalar, Model>::Field& Potential<Scalar, Model>::field(int i) const {
  if (i < 0 || i >= num_fields()) detail::invalid_argument("Potential::field: no field " + std::to_string(i));
  return fields_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
Index Potential<Scalar, Model>::offset(int i) const {
  field(i);
  return offsets_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
template <class Kernel, class Coefficient>
Potential<Scalar, Model>& Potential<Scalar, Model>::add(int index, Operator op, Side side, Kernel&& kernel,
                                                        Coefficient&& coefficient, Product product, int row) {
  const std::string where = "Potential::add";
  const Field& f = field(index);
  const int b = f.copies * detail::field_components(f, op, where);
  const Interface<T, SpaceDim>& interface = model_->interface(model_->find(f.space->mesh()));
  std::vector<detail::BemTerm<Scalar, T, SpaceDim>> added;
  for (const Side s : {Side::inside, Side::outside}) {
    if (side != Side::both && side != s) continue;
    const int id = s == Side::inside ? interface.inside : interface.outside;
    const auto& medium = model_->medium(id);
    if (!medium.has_field()) {
      if (side == Side::both) continue;
      detail::invalid_argument(where + ": the medium " + std::to_string(id) + " on the " +
                               (s == Side::inside ? "inside" : "outside") + " of the interface has no field");
    }
    const T normal = s == Side::inside ? T(1) : T(-1);
    detail::BemTerm<Scalar, T, SpaceDim> term = detail::resolve_term<Scalar, T, SpaceDim>(medium, kernel, coefficient);
    term.trial = index;
    term.trial_op = op;
    term.trial_normal = normal;
    if (f.oriented) term.coefficient *= Scalar(normal);
    // The values of K (A u), as if tested with the unit vectors.
    const bool scalar = term.kernel_rows == 1 && term.kernel_cols == 1;
    const int a = product == Product::cross ? (SpaceDim == 3 ? 3 : 1) : scalar ? b : term.kernel_rows;
    term.entries = detail::product_entries<SpaceDim>(product, term.kernel_rows, term.kernel_cols, a, b, where);
    if (row < 0 || row + a > components_)
      detail::invalid_argument(where + ": " + std::to_string(a) + " values from component " + std::to_string(row) +
                               " on, in a potential of " + std::to_string(components_));
    for (detail::ProductEntry& e : term.entries) e.alpha += row;
    added.push_back(std::move(term));
  }
  for (auto& term : added) terms_.push_back(std::move(term));
  return *this;
}

template <class Scalar, class Model>
void evaluate(const Potential<Scalar, Model>& potential, PointsIn<typename Model::Real, Model::space_dim> points,
              Eigen::Ref<const Matrix<typename Potential<Scalar, Model>::ScalarType>> X,
              MatrixOut<typename Potential<Scalar, Model>::ScalarType> values, const EvaluationOptions& options) {
  const int threads = detail::worker_count(options.threads, "evaluate");
  if (X.rows() != potential.size() || values.rows() != potential.components() * points.cols() ||
      values.cols() != X.cols())
    detail::invalid_argument("evaluate: " + std::to_string(X.rows()) + " x " + std::to_string(X.cols()) +
                             " coefficients for " + std::to_string(potential.size()) + " functions, and " +
                             std::to_string(values.rows()) + " x " + std::to_string(values.cols()) + " values for " +
                             std::to_string(potential.components()) + " components at " +
                             std::to_string(points.cols()) + " points");
  detail::PotentialEvaluator<Scalar, Model>(potential, threads).run(points, X, values);
}

template <class Model>
std::vector<int> locate_media(const Model& model, PointsIn<typename Model::Real, Model::space_dim> points,
                              const EvaluationOptions& options) {
  const int threads = detail::worker_count(options.threads, "locate_media");
  std::vector<int> media;
  for (const detail::PointLocation& l : detail::MediaLocator<Model>(model, threads).at(points))
    media.push_back(l.interface >= 0 ? -1 : l.medium);
  return media;
}

}  // namespace fe
