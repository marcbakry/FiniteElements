#pragma once
/// \file
/// Implementation of the error functions of errors.hpp (included by it): a linear form of one term holds the operator,
/// the domain and the datum, and the engine of the assembly reduces each cell that the term reaches into one square.

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace fe {
namespace detail {

/// The number of cells of an integration mesh (0 for a type that is none, which check_domain rejects).
template <class Domain>
Index domain_cells(const Domain& domain) noexcept {
  if constexpr (!DomainTraits<Domain>::valid) {
    (void)domain;
    return 0;
  } else if constexpr (DomainTraits<Domain>::derived) {
    return domain.mesh.num_cells();
  } else {
    return domain.num_cells();
  }
}

inline std::string counted(Index n, const char* one, const char* many) {
  return std::to_string(n) + " " + (n == 1 ? one : many);
}

/// The linear form of one term that an error function integrates, after every check of errors.hpp but that of the
/// squares.
template <class Scalar, class Space, class Domain, class F>
LinearForm<Scalar, Space> error_form(const Space& space, const Eigen::Ref<const Vector<Scalar>>& x, int field,
                                     Operator op, const Domain& domain, F&& exact, int degree,
                                     const std::vector<int>& colors, const AssemblyOptions& options,
                                     const char* where) {
  using Traits = SpaceTraits<Space>;
  check_degree(degree, where);
  thread_count(options.threads, where);
  if (x.size() != Traits::num_dofs(space))
    invalid_argument(std::string(where) + ": x has " + counted(x.size(), "entry", "entries") + ", and the " +
                     (Traits::is_product ? "product" : "space") + " has " +
                     counted(Traits::num_dofs(space), "DOF", "DOFs"));
  LinearForm<Scalar, Space> form(space, degree);
  Assembler<Scalar, Space, Space>::add_error_term(form, field, op, domain, std::forward<F>(exact), colors, where);
  return form;
}

/// The squares of the errors of the cells of the domain of the form into `squares`, one entry per cell, 0 outside the
/// colours of the term.
template <class Scalar, class Space>
void error_squares(const LinearForm<Scalar, Space>& form, const Eigen::Ref<const Vector<Scalar>>& x,
                   const AssemblyOptions& options, Eigen::Ref<Vector<typename SpaceTraits<Space>::Real>> squares,
                   const char* where) {
  squares.setZero();
  const Assembler<Scalar, Space, Space> engine(nullptr, &form, options.threads, where);
  engine.error_squares(x, squares);
}

template <class Scalar, class Space, class Domain, class F>
typename SpaceTraits<Space>::Real error_norm_impl(const Space& space, const Eigen::Ref<const Vector<Scalar>>& x,
                                                  int field, Operator op, const Domain& domain, F&& exact, int degree,
                                                  const std::vector<int>& colors, const AssemblyOptions& options) {
  using T = typename SpaceTraits<Space>::Real;
  const char* where = "error_norm";
  const LinearForm<Scalar, Space> form =
      error_form(space, x, field, op, domain, std::forward<F>(exact), degree, colors, options, where);
  Vector<T> squares(domain_cells(domain));
  error_squares(form, x, options, squares, where);
  T sum(0);
  for (Index c = 0; c < squares.size(); ++c) sum += squares(c);  // in the order of the cells
  return std::sqrt(sum);
}

template <class Scalar, class Space, class Domain, class F>
void cell_errors_impl(const Space& space, const Eigen::Ref<const Vector<Scalar>>& x, int field, Operator op,
                      const Domain& domain, F&& exact, int degree,
                      Eigen::Ref<Vector<typename SpaceTraits<Space>::Real>> squares, const std::vector<int>& colors,
                      const AssemblyOptions& options) {
  const char* where = "cell_errors";
  const LinearForm<Scalar, Space> form =
      error_form(space, x, field, op, domain, std::forward<F>(exact), degree, colors, options, where);
  const Index cells = domain_cells(domain);
  if (squares.size() != cells)
    invalid_argument(std::string(where) + ": squares has " + counted(squares.size(), "entry", "entries") +
                     ", and the integration mesh has " + counted(cells, "cell", "cells"));
  error_squares(form, x, options, squares, where);
}

}  // namespace detail

template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
             Operator op, const Domain& domain, F&& exact, int degree, const std::vector<int>& colors,
             const AssemblyOptions& options) {
  return detail::error_norm_impl(space, x, 0, op, domain, std::forward<F>(exact), degree, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const FunctionSpace<T, Dim, SpaceDim>& space,
             detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, Operator op, const Domain& domain,
             F&& exact, int degree, const std::vector<int>& colors, const AssemblyOptions& options) {
  return detail::error_norm_impl(space, x, 0, op, domain, std::forward<F>(exact), degree, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const ProductSpace<T, Dim, SpaceDim>& product, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
             int field, Operator op, const Domain& domain, F&& exact, int degree, const std::vector<int>& colors,
             const AssemblyOptions& options) {
  return detail::error_norm_impl(product, x, field, op, domain, std::forward<F>(exact), degree, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const ProductSpace<T, Dim, SpaceDim>& product,
             detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, int field, Operator op,
             const Domain& domain, F&& exact, int degree, const std::vector<int>& colors,
             const AssemblyOptions& options) {
  return detail::error_norm_impl(product, x, field, op, domain, std::forward<F>(exact), degree, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
                 Operator op, const Domain& domain, F&& exact, int degree,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> squares, const std::vector<int>& colors,
                 const AssemblyOptions& options) {
  detail::cell_errors_impl(space, x, 0, op, domain, std::forward<F>(exact), degree, squares, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const FunctionSpace<T, Dim, SpaceDim>& space,
                 detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, Operator op, const Domain& domain,
                 F&& exact, int degree, detail::NonDeduced<Eigen::Ref<Vector<T>>> squares,
                 const std::vector<int>& colors, const AssemblyOptions& options) {
  detail::cell_errors_impl(space, x, 0, op, domain, std::forward<F>(exact), degree, squares, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const ProductSpace<T, Dim, SpaceDim>& product, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
                 int field, Operator op, const Domain& domain, F&& exact, int degree,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> squares, const std::vector<int>& colors,
                 const AssemblyOptions& options) {
  detail::cell_errors_impl(product, x, field, op, domain, std::forward<F>(exact), degree, squares, colors, options);
}

template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const ProductSpace<T, Dim, SpaceDim>& product,
                 detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, int field, Operator op,
                 const Domain& domain, F&& exact, int degree, detail::NonDeduced<Eigen::Ref<Vector<T>>> squares,
                 const std::vector<int>& colors, const AssemblyOptions& options) {
  detail::cell_errors_impl(product, x, field, op, domain, std::forward<F>(exact), degree, squares, colors, options);
}

}  // namespace fe
