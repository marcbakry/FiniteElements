#pragma once
/// \file
/// Constraints applied during assembly: each entry of a local matrix is condensed as it is added, as module 4's reduce
/// and eliminate do on the whole matrix. With the constraints written x = C x_r + g, entry (i, j) of value v goes to
/// the rows that i reaches (i itself if it is free, its masters with the conjugates of their coefficients otherwise:
/// C^H) and to the columns that j reaches (C), and v g_j leaves the right sides of those rows (C^H (B - A g)).
///
/// - Reduction: the output is numbered by the free unknowns, free unknown r being constraints.free_dofs()[r].
/// - Elimination: the output keeps the numbering. The rows and columns of the constrained unknowns receive nothing
///   during the pass; the diagonal entries of the assembled matrix are summed, and a final pass sets the diagonal d_i
///   of each constrained unknown by module 4's rule and adds d_i g_i to its right sides.
///
/// The sinks run where the local matrices are added, in the order of the cells, so the result does not depend on the
/// number of threads.

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "fe/assembly/detail/storage.hpp"

namespace fe {
namespace detail {

/// The resolved constraints in the numbering of the output.
template <class Scalar>
class ConstraintMap {
 public:
  /// reduction: the numbering of the free unknowns, the numbering kept otherwise (elimination). values: the right sides
  /// are assembled, so the values g are used.
  ConstraintMap(const AffineConstraints<Scalar>& constraints, bool reduction, bool values, const char* where)
      : r_(&ConstraintsAccess::resolved(constraints, where)),
        reduction_(reduction),
        values_(values && has_values(*r_)) {
    const std::size_t n = r_->index.size();
    target_.resize(n);
    for (std::size_t d = 0; d < n; ++d) {
      const Index k = r_->index[d];
      target_[d] = k < 0 ? k : (reduction_ ? k : static_cast<Index>(d));
    }
    masters_.resize(r_->masters.size());
    for (std::size_t j = 0; j < masters_.size(); ++j)
      masters_[j] = reduction_ ? r_->index[static_cast<std::size_t>(r_->masters[j])] : r_->masters[j];
  }

  const ResolvedConstraints<Scalar>& resolved() const noexcept { return *r_; }
  bool reduction() const noexcept { return reduction_; }
  /// True if the values g are used (right sides given, and one of them is not zero).
  bool values() const noexcept { return values_; }
  /// Unknowns of the system, and rows of the output.
  Index num_dofs() const noexcept { return static_cast<Index>(target_.size()); }
  Index size() const noexcept { return reduction_ ? static_cast<Index>(r_->free.size()) : num_dofs(); }
  /// The output index of unknown d if it is free, -(k + 1) if it is the unknown of line k.
  Index target(Index d) const noexcept { return target_[static_cast<std::size_t>(d)]; }
  /// The output row of the first unknown d or later: the number of free unknowns before d for the reduction.
  Index start(Index d) const {
    if (!reduction_) return d;
    return static_cast<Index>(std::lower_bound(r_->free.begin(), r_->free.end(), d) - r_->free.begin());
  }
  /// Calls f(output, weight) for each output index that unknown d reaches: itself with weight 1 if it is free, its
  /// masters with their coefficients otherwise (conjugated for a row).
  template <class F>
  void expand(Index d, bool row, F&& f) const {
    const Index t = target(d);
    if (t >= 0) {
      f(t, Scalar(1));
      return;
    }
    const std::size_t k = static_cast<std::size_t>(-t - 1);
    for (Index j = r_->offsets[k]; j < r_->offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      f(masters_[jj], row ? conjugate(r_->coefficients[jj]) : r_->coefficients[jj]);
    }
  }
  /// The value g of a constrained unknown (zero when the values are not used).
  Scalar value(Index d) const noexcept {
    const Index t = target(d);
    return t < 0 && values_ ? r_->values[static_cast<std::size_t>(-t - 1)] : Scalar(0);
  }

 private:
  const ResolvedConstraints<Scalar>* r_;
  bool reduction_;
  bool values_;
  std::vector<Index> target_;
  std::vector<Index> masters_;
};

/// A sink that condenses each entry before passing it to the sink of the storage. B, when not null, receives the
/// lifting -A g of the right sides.
template <class Scalar, class Inner>
struct ConstrainedSink {
  Inner inner;
  const ConstraintMap<Scalar>* map;
  Matrix<Scalar>* B;
  std::vector<Scalar> diagonal;  ///< elimination: the diagonal of the assembled matrix, every unknown

  ConstrainedSink(Inner&& sink, const ConstraintMap<Scalar>& m, Matrix<Scalar>* rhs)
      : inner(std::move(sink)), map(&m), B(rhs) {
    if (!m.reduction()) diagonal.assign(static_cast<std::size_t>(m.num_dofs()), Scalar(0));
  }

  void add_entry(Index i, Index j, const Scalar& v) {
    if (!diagonal.empty() && i == j) diagonal[static_cast<std::size_t>(i)] += v;
    const Index ti = map->target(i);
    const Index tj = map->target(j);
    if (ti >= 0 && tj >= 0) {
      inner.add_entry(ti, tj, v);
      return;
    }
    const Scalar g = B != nullptr ? map->value(j) : Scalar(0);
    map->expand(i, true, [&](Index p, const Scalar& cp) {
      const Scalar row = cp * v;
      map->expand(j, false, [&](Index q, const Scalar& cq) { inner.add_entry(p, q, row * cq); });
      if (g != Scalar(0)) B->row(p).array() -= row * g;
    });
  }

  /// Elimination: the diagonal d_i of each constrained unknown by module 4's rule (A_ii, or the mean of the moduli of
  /// the non-zero diagonal entries where it is zero), and d_i g_i added to its right sides.
  void finish() {
    if (map->reduction()) return;
    const ResolvedConstraints<Scalar>& r = map->resolved();
    const std::vector<Scalar> d =
        constrained_diagonal(r, map->num_dofs(), [this](Index i) { return diagonal[static_cast<std::size_t>(i)]; });
    for (std::size_t k = 0; k < r.dofs.size(); ++k) {
      inner.add_entry(r.dofs[k], r.dofs[k], d[k]);
      if (B != nullptr && map->values()) B->row(r.dofs[k]).array() += d[k] * r.values[k];
    }
  }
};

/// Right sides with constraints: the rows of the constrained unknowns go to the rows of their masters (C^H).
template <class Scalar>
struct ConstrainedRhs {
  Matrix<Scalar>* B;
  const ConstraintMap<Scalar>* map;
};

template <class Scalar>
void add_local_rhs(ConstrainedRhs<Scalar>& B, Span<Index> rows, const Scalar* values, int columns) {
  const Index m = rows.size();
  for (Index i = 0; i < m; ++i)
    B.map->expand(rows[i], true, [&](Index p, const Scalar& cp) {
      for (int c = 0; c < columns; ++c) (*B.B)(p, c) += cp * values[i + m * c];
    });
}

/// An engine of assembly seen through the constraints: the sizes, the first rows of the fields and the couplings of
/// the output, for the preparation of the storages (storage.hpp).
template <class Engine, class Scalar>
struct ConstrainedEngine {
  const Engine* e;
  const ConstraintMap<Scalar>* map;

  Index rows() const { return map->size(); }
  Index cols() const { return map->size(); }
  std::vector<Index> row_starts() const { return outputs(e->row_starts()); }
  std::vector<Index> col_starts() const { return outputs(e->col_starts()); }

  /// The couplings of every local matrix after condensation, then, for the elimination, the diagonal entry of every
  /// constrained unknown.
  template <class F>
  void blocks(F&& f) const {
    std::vector<Index> rows, cols;
    const auto collect = [this](Span<Index> dofs, bool row, std::vector<Index>& out) {
      out.clear();
      for (const Index d : dofs) map->expand(d, row, [&out](Index p, const Scalar&) { out.push_back(p); });
    };
    e->blocks([&](Span<Index> r, Span<Index> c) {
      collect(r, true, rows);
      collect(c, false, cols);
      if (!rows.empty() && !cols.empty())
        f(Span<Index>(rows.data(), static_cast<Index>(rows.size())),
          Span<Index>(cols.data(), static_cast<Index>(cols.size())));
    });
    if (map->reduction()) return;
    for (Index d : map->resolved().dofs) f(Span<Index>(&d, 1), Span<Index>(&d, 1));
  }

 private:
  std::vector<Index> outputs(std::vector<Index> starts) const {
    for (Index& s : starts) s = map->start(s);
    return starts;
  }
};

/// Throws std::invalid_argument, prefixed by `where`, unless the constraints have the unknowns of both spaces.
inline void check_constrained_sizes(Index constraints, Index test, Index trial, const char* where) {
  if (constraints != test || constraints != trial)
    invalid_argument(std::string(where) + ": the constraints have " + std::to_string(constraints) +
                     " unknowns, and the spaces of the forms have " + std::to_string(test) + " and " +
                     std::to_string(trial) + " DOFs");
}

}  // namespace detail
}  // namespace fe
