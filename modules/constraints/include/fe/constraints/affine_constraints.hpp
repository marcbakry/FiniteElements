#pragma once
/// \file
/// Affine constraints on the unknowns of a linear system (module 4): each constrained unknown is a combination of free
/// unknowns plus a value. Dirichlet conditions, periodic conditions and linear relations between unknowns all take
/// this form.

#include <complex>
#include <string>
#include <utility>
#include <vector>

#include "fe/reference/config.hpp"
#include "fe/reference/types.hpp"

namespace fe {

template <class T>
class AffineConstraints;

namespace detail {

/// X, in a context where template arguments are not deduced (std::type_identity_t of C++20), so that the scalar type of
/// the matrices and vectors comes from the constraints. It plays the role of detail::NonDeduced of module 2, which
/// lives in a much larger header.
template <class X>
struct NoDeductionOf {
  using type = X;
};
template <class X>
using NoDeduction = typename NoDeductionOf<X>::type;

/// Order in which the lines of a set of constraints can be resolved (internal, non-template): every line comes after
/// the lines it depends on. Line k depends on the lines dependencies[offsets[k] .. offsets[k + 1]), and is the line of
/// unknown dofs[k] (used in the message of the exception). Throws std::invalid_argument, naming the unknowns, if the
/// lines depend on each other in a cycle.
std::vector<Index> resolution_order(const std::vector<Index>& offsets, const std::vector<Index>& dependencies,
                                    const std::vector<Index>& dofs);

/// The constraints after close() (internal): line k is
///   x_dofs[k] = sum over j in [offsets[k], offsets[k + 1]) of coefficients[j] * x_masters[j], plus values[k],
/// with the constrained unknowns dofs in increasing order, and the masters of each line free, increasing and with a
/// non-zero coefficient. index[d] is the position of unknown d in `free` if it is free, and -(k + 1) if it is the
/// unknown of line k.
template <class T>
struct ResolvedConstraints {
  std::vector<Index> dofs;
  std::vector<Index> offsets;
  std::vector<Index> masters;
  std::vector<T> coefficients;
  std::vector<T> values;
  std::vector<Index> index;
  std::vector<Index> free;
};

/// Read access to the resolved constraints, for the functions of linear_system.hpp (internal).
struct ConstraintsAccess {
  /// The resolved lines; throws std::invalid_argument, prefixed by `function`, if the constraints are not closed.
  template <class T>
  static const ResolvedConstraints<T>& resolved(const AffineConstraints<T>& constraints, const char* function);
};

}  // namespace detail

/// Affine constraints on the num_dofs() unknowns of a linear system: for each constrained unknown i,
///   x_i = sum_k c_ik x_k + g_i,
/// where, after close(), every unknown x_k on the right (a master of x_i) is free. Writing x_r for the free unknowns in
/// increasing order, the constraints read x = C x_r + g, C being num_dofs() x num_free and g zero on the free unknowns.
///
/// The constraints are added with constrain(), in any order, then close() resolves the chains (a master that is itself
/// constrained is replaced by its own line) and numbers the free unknowns. The functions of linear_system.hpp apply
/// closed constraints to matrices and right sides. Adding a constraint after close() reopens the object. The class
/// knows nothing about meshes or spaces: the constraints of a function space come from space_constraints.hpp.
///
/// T is the scalar of the coefficients, the values and the linear systems: float, double, std::complex<float> or
/// std::complex<double>, all four precompiled. Complex constraints serve time-harmonic problems and Floquet-Bloch
/// conditions (a complex factor between two sides); the spaces stay real (space_constraints.hpp).
///
/// Move-only. Once closed, its const functions are thread-safe.
template <class T>
class AffineConstraints {
 public:
  /// A system of num_dofs unknowns, all free. Throws std::invalid_argument if num_dofs is negative.
  explicit AffineConstraints(Index num_dofs);
  AffineConstraints(AffineConstraints&&) noexcept = default;
  AffineConstraints& operator=(AffineConstraints&&) noexcept = default;
  AffineConstraints(const AffineConstraints&) = delete;
  AffineConstraints& operator=(const AffineConstraints&) = delete;

  // --- adding constraints (each call reopens the object) ---

  /// x_dof = value. A later constraint on the same unknown replaces this one: the last one wins. Throws
  /// std::invalid_argument if dof is out of range.
  void constrain(Index dof, T value = T(0));
  /// x_dof = sum of c * x_k over the terms (k, c), plus value. The masters k may be constrained themselves (close()
  /// resolves the chains) and may repeat (their coefficients are summed). A later constraint on the same unknown
  /// replaces this one. Throws std::invalid_argument if an index is out of range or if dof is one of its own masters.
  void constrain(Index dof, const std::vector<std::pair<Index, T>>& terms, T value = T(0));

  /// Makes the constraints usable by the functions of linear_system.hpp. Each master that is itself constrained is
  /// replaced by its own line, recursively (for example an unknown tied to another one that lies on a Dirichlet side),
  /// the repeated masters are merged, the zero coefficients dropped, and the free unknowns numbered. The lines given by
  /// constrain() are kept as they were given, so a later change of one of them (and a new close()) reaches every line
  /// that depends on it. Throws std::invalid_argument, naming the unknowns, if lines depend on each other in a cycle
  /// (x_1 = x_2 and x_2 = x_1); the object then stays open. Its cost grows with the number of unknowns and with the
  /// number of terms of the resolved constraints.
  void close();
  /// True after close(), until the next constrain().
  bool closed() const noexcept { return closed_; }

  // --- queries ---

  Index num_dofs() const noexcept { return static_cast<Index>(resolved_.index.size()); }
  Index num_constrained() const noexcept { return static_cast<Index>(lines_.size()); }
  /// True if a constraint is set on the unknown. Throws std::invalid_argument if dof is out of range.
  bool is_constrained(Index dof) const;
  /// The free unknowns in increasing order: unknown r of a reduced system is free_dofs()[r], so that
  /// x(constraints.free_dofs()) restricts a full vector x with Eigen's indexing. Throws std::invalid_argument if the
  /// constraints are not closed.
  const std::vector<Index>& free_dofs() const;

 private:
  friend struct detail::ConstraintsAccess;

  /// A constraint as given by constrain().
  struct Line {
    Index dof;
    T value;
    std::vector<std::pair<Index, T>> terms;
  };

  void check_dof(Index dof, const char* function) const;
  /// The line of dof, created if needed; reopens the object.
  Line& line_of(Index dof);

  /// The lines as given, in the order of their first constrain() (sorted by unknown after close()).
  std::vector<Line> lines_;
  /// The resolved lines, valid when closed_. Its member `index` is kept up to date while the object is open as well:
  /// -(k + 1) for the unknown of lines_[k], and for a free unknown its position in `free` after close(), an unspecified
  /// non-negative value before.
  detail::ResolvedConstraints<T> resolved_;
  bool closed_ = false;
};

}  // namespace fe

#include "fe/constraints/detail/affine_constraints_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_AFFINE_CONSTRAINTS(T) extern template class AffineConstraints<T>;
FE_FOR_EACH_SCALAR(FE_DECLARE_AFFINE_CONSTRAINTS)
FE_FOR_EACH_COMPLEX(FE_DECLARE_AFFINE_CONSTRAINTS)
#undef FE_DECLARE_AFFINE_CONSTRAINTS
}  // namespace fe
#endif
