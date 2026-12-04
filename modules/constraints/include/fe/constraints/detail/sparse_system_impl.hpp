#pragma once
/// \file
/// Implementation of the sparse functions of linear_system.hpp (included by it): Eigen::SparseMatrix, Eigen::Map of
/// CSR or CSC arrays, and triplets. Every entry is processed on its own, so repeated entries need no merging, and the
/// compressed arrays are read through their outer, inner and value arrays only, so their inner indices may come in any
/// order. An entry (i, j, v) of A goes to C^H A C as conj(c_ip) v c_jq at (p, q), for p an image of i (i itself if
/// free, its masters if constrained, nothing for a Dirichlet line) and q an image of j.

#include <algorithm>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace fe {
namespace detail {

/// The arrays of a compressed sparse matrix: the entries of the outer vector p (a row if row_major, a column
/// otherwise) are the positions begin(p) to end(p) - 1 of inner and values. counts holds the number of entries of
/// each outer vector in Eigen's uncompressed mode, and is null in compressed mode.
template <class V, class I>
struct Compressed {
  Index outer_size = 0;
  Index inner_size = 0;
  bool row_major = false;
  const I* outer = nullptr;
  const I* counts = nullptr;
  const I* inner = nullptr;
  V* values = nullptr;

  Index begin(Index p) const { return static_cast<Index>(outer[p]); }
  Index end(Index p) const {
    return counts ? static_cast<Index>(outer[p]) + static_cast<Index>(counts[p]) : static_cast<Index>(outer[p + 1]);
  }
  /// Calls f(row, column, position) for every entry.
  template <class F>
  void for_each(F&& f) const {
    for (Index p = 0; p < outer_size; ++p)
      for (Index k = begin(p); k < end(p); ++k) {
        const Index q = static_cast<Index>(inner[k]);
        if (row_major)
          f(p, q, k);
        else
          f(q, p, k);
      }
  }
};

/// The arrays of A, read only.
template <class Derived>
Compressed<const typename Derived::Scalar, typename Derived::StorageIndex> compressed(
    const Eigen::SparseCompressedBase<Derived>& A) {
  const Derived& a = A.derived();
  return {static_cast<Index>(a.outerSize()), static_cast<Index>(a.innerSize()), bool(Derived::IsRowMajor),
          a.outerIndexPtr(), a.innerNonZeroPtr(), a.innerIndexPtr(), a.valuePtr()};
}

/// The arrays of A, values writable (a SparseMatrix or a Map of a non-const one).
template <class Matrix>
Compressed<typename Matrix::Scalar, typename Matrix::StorageIndex> compressed_values(Matrix& A) {
  return {static_cast<Index>(A.outerSize()), static_cast<Index>(A.innerSize()), bool(Matrix::IsRowMajor),
          A.outerIndexPtr(), A.innerNonZeroPtr(), A.innerIndexPtr(), A.valuePtr()};
}

/// Throws std::invalid_argument, prefixed by the function, if an inner index is out of range.
template <class V, class I>
void check_inner(const char* function, const Compressed<V, I>& a) {
  for (Index p = 0; p < a.outer_size; ++p)
    for (Index k = a.begin(p); k < a.end(p); ++k) {
      const Index q = static_cast<Index>(a.inner[k]);
      if (q < 0 || q >= a.inner_size)
        invalid_argument(std::string(function) + ": A has the inner index " + std::to_string(q) + " in " +
                         (a.row_major ? "row " : "column ") + std::to_string(p) + ", out of range (" +
                         std::to_string(a.inner_size) + ")");
    }
}

/// Throws std::invalid_argument, prefixed by the function, if a triplet is out of range.
template <class T, class I>
void check_triplets(const char* function, const std::vector<Eigen::Triplet<T, I>>& A, Index n) {
  for (const Eigen::Triplet<T, I>& t : A) {
    const Index i = static_cast<Index>(t.row()), j = static_cast<Index>(t.col());
    if (i < 0 || i >= n || j < 0 || j >= n)
      invalid_argument(std::string(function) + ": the triplet (" + std::to_string(i) + ", " + std::to_string(j) +
                       ") of A is out of range (" + std::to_string(n) + " unknowns)");
  }
}

template <class T>
bool is_free(const ResolvedConstraints<T>& r, Index i) {
  return r.index[static_cast<std::size_t>(i)] >= 0;
}

/// Calls f(p, c) for the images of unknown i under C: i itself with c = 1 if it is free, its masters with their
/// coefficients if it is constrained, nothing for a constraint without master. With reduced_numbering, p is the
/// position in the reduced system rather than the unknown.
template <class T, class F>
void for_each_image(const ResolvedConstraints<T>& r, Index i, bool reduced_numbering, F&& f) {
  const Index position = r.index[static_cast<std::size_t>(i)];
  if (position >= 0) {
    f(reduced_numbering ? position : i, T(1));
    return;
  }
  const std::size_t k = static_cast<std::size_t>(-position - 1);
  for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
    const std::size_t jj = static_cast<std::size_t>(j);
    const Index master = r.masters[jj];
    f(reduced_numbering ? r.index[static_cast<std::size_t>(master)] : master, r.coefficients[jj]);
  }
}

/// Calls f(p, q, w) for the entries of C^H E C, E holding the single entry (i, j, value). Nothing for a zero value.
template <class T, class F>
void for_each_moved(const ResolvedConstraints<T>& r, Index i, Index j, T value, bool reduced_numbering, F&& f) {
  if (value == T(0)) return;
  for_each_image(r, i, reduced_numbering, [&](Index p, T ci) {
    const T row_value = conjugate(ci) * value;  // the row side: C^H
    for_each_image(r, j, reduced_numbering, [&](Index q, T cj) { f(p, q, row_value * cj); });
  });
}

/// Appends the triplets of C^H E C, in the reduced numbering, for the single entry (i, j, value).
template <class T, class I>
void push_reduced(const ResolvedConstraints<T>& r, Index i, Index j, T value, std::vector<Eigen::Triplet<T, I>>& out) {
  const Index free_i = r.index[static_cast<std::size_t>(i)], free_j = r.index[static_cast<std::size_t>(j)];
  if (free_i >= 0 && free_j >= 0) {
    out.emplace_back(static_cast<I>(free_i), static_cast<I>(free_j), value);
    return;
  }
  for_each_moved(r, i, j, value, true,
                 [&](Index p, Index q, T w) { out.emplace_back(static_cast<I>(p), static_cast<I>(q), w); });
}

/// The lifting A g, from a loop over the entries of A: entries(f) calls f(i, j, value) for each of them.
template <class T, class Entries>
Vector<T> sparse_lifting(const ResolvedConstraints<T>& r, Entries&& entries) {
  Vector<T> g = Vector<T>::Zero(static_cast<Eigen::Index>(r.index.size()));
  for (std::size_t k = 0; k < r.dofs.size(); ++k) g(r.dofs[k]) = r.values[k];
  Vector<T> ag = Vector<T>::Zero(g.size());
  entries([&](Index i, Index j, T value) {
    if (g(j) != T(0)) ag(i) += value * g(j);
  });
  return ag;
}

/// The diagonal d_k of each constrained line (constrained_diagonal), from a loop over the entries of A.
template <class T, class Entries>
std::vector<T> sparse_diagonal(const ResolvedConstraints<T>& r, Entries&& entries) {
  const Index n = static_cast<Index>(r.index.size());
  std::vector<T> sums(static_cast<std::size_t>(n), T(0));
  entries([&](Index i, Index j, T value) {
    if (i == j) sums[static_cast<std::size_t>(i)] += value;
  });
  return constrained_diagonal(r, n, [&](Index i) { return sums[static_cast<std::size_t>(i)]; });
}

/// A value moved by the elimination to an entry of the compressed arrays (outer and inner indices), from the row or
/// the column of the constrained unknown `source`; position is its place in the arrays, -1 if the pattern lacks it.
template <class T>
struct MovedEntry {
  Index outer;
  Index inner;
  T value;
  Index source;
  Index position;
};

/// Everything the elimination of compressed arrays reads from the original values, before any change.
template <class T>
struct CompressedElimination {
  std::vector<T> diagonal;
  Vector<T> lifting;
  std::vector<MovedEntry<T>> moved;  // sorted by outer index
  std::vector<Index> diagonal_positions;
};

template <class T, class V, class I>
CompressedElimination<T> compressed_elimination(const ResolvedConstraints<T>& r, const Compressed<V, I>& a,
                                                bool right_sides) {
  const auto entries = [&](auto&& f) { a.for_each([&](Index i, Index j, Index k) { f(i, j, T(a.values[k])); }); };
  CompressedElimination<T> e;
  e.diagonal = sparse_diagonal(r, entries);
  if (right_sides && has_values(r)) e.lifting = sparse_lifting(r, entries);
  a.for_each([&](Index i, Index j, Index k) {
    if (is_free(r, i) && is_free(r, j)) return;
    const Index source = is_free(r, i) ? j : i;
    for_each_moved(r, i, j, T(a.values[k]), false, [&](Index p, Index q, T w) {
      e.moved.push_back({a.row_major ? p : q, a.row_major ? q : p, w, source, -1});
    });
  });
  std::stable_sort(e.moved.begin(), e.moved.end(), [](const MovedEntry<T>& x, const MovedEntry<T>& y) {
    return x.outer < y.outer;
  });
  return e;
}

/// Finds the positions of the moved values and of the diagonal entries of the constrained unknowns in the arrays: the
/// first of repeated entries, or -1 where the pattern lacks the entry. Returns the number of entries lacking.
template <class T, class V, class I>
Index locate(const ResolvedConstraints<T>& r, const Compressed<V, I>& a, CompressedElimination<T>& e) {
  Index lacking = 0;
  std::vector<Index> marker(static_cast<std::size_t>(a.inner_size), -1);
  for (std::size_t b = 0; b < e.moved.size();) {
    const Index p = e.moved[b].outer;
    for (Index k = a.end(p) - 1; k >= a.begin(p); --k) marker[static_cast<std::size_t>(a.inner[k])] = k;
    for (; b < e.moved.size() && e.moved[b].outer == p; ++b) {
      e.moved[b].position = marker[static_cast<std::size_t>(e.moved[b].inner)];
      if (e.moved[b].position < 0) ++lacking;
    }
    for (Index k = a.begin(p); k < a.end(p); ++k) marker[static_cast<std::size_t>(a.inner[k])] = -1;
  }
  e.diagonal_positions.assign(r.dofs.size(), -1);
  for (std::size_t k = 0; k < r.dofs.size(); ++k) {
    const Index i = r.dofs[k];  // the entry (i, i) is in the outer vector i whatever the storage order
    for (Index q = a.begin(i); q < a.end(i); ++q)
      if (static_cast<Index>(a.inner[q]) == i) {
        e.diagonal_positions[k] = q;
        break;
      }
    if (e.diagonal_positions[k] < 0) ++lacking;
  }
  return lacking;
}

/// Throws std::invalid_argument for the first entry that the pattern lacks.
template <class T, class V, class I>
[[noreturn]] void throw_lacking(const ResolvedConstraints<T>& r, const Compressed<V, I>& a,
                                const CompressedElimination<T>& e) {
  const std::string remedy = "; use an Eigen::SparseMatrix, whose pattern can grow, or the reduction";
  for (const MovedEntry<T>& m : e.moved)
    if (m.position < 0) {
      const Index row = a.row_major ? m.outer : m.inner, column = a.row_major ? m.inner : m.outer;
      invalid_argument("eliminate: the pattern of A has no entry (" + std::to_string(row) + ", " +
                       std::to_string(column) + "), to which the constraint of unknown " + std::to_string(m.source) +
                       " moves a value" + remedy);
    }
  for (std::size_t k = 0; k < r.dofs.size(); ++k)
    if (e.diagonal_positions[k] < 0)
      invalid_argument("eliminate: the pattern of A has no diagonal entry (" + std::to_string(r.dofs[k]) + ", " +
                       std::to_string(r.dofs[k]) + ") for the constrained unknown " + std::to_string(r.dofs[k]) +
                       remedy);
  invalid_argument("eliminate: an entry lacks in the pattern of A" + remedy);
}

/// Changes the values in place, every position having been found: the moved values added, the rows and columns of the
/// constrained unknowns cleared, their diagonal set.
template <class T, class I>
void apply_elimination(const ResolvedConstraints<T>& r, const Compressed<T, I>& a, const CompressedElimination<T>& e) {
  for (const MovedEntry<T>& m : e.moved) a.values[m.position] += m.value;
  a.for_each([&](Index i, Index j, Index k) {
    if (!is_free(r, i) || !is_free(r, j)) a.values[k] = T(0);
  });
  for (std::size_t k = 0; k < r.dofs.size(); ++k) a.values[e.diagonal_positions[k]] = e.diagonal[k];
}

}  // namespace detail

// --- Reduction ---

template <class T, class Derived>
detail::SparseOf<Derived> reduce(const AffineConstraints<T>& constraints,
                                 const Eigen::SparseCompressedBase<Derived>& A) {
  static_assert(std::is_same_v<typename Derived::Scalar, T>, "reduce: A and the constraints have different scalars");
  using I = typename Derived::StorageIndex;
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce");
  const Index n = constraints.num_dofs();
  detail::check_shape("reduce", "A", A.rows(), A.cols(), n, n);
  const auto a = detail::compressed(A);
  detail::check_inner("reduce", a);
  std::vector<Eigen::Triplet<T, I>> entries;
  entries.reserve(static_cast<std::size_t>(A.nonZeros()));
  a.for_each([&](Index i, Index j, Index k) { detail::push_reduced(r, i, j, a.values[k], entries); });
  const Eigen::Index nf = static_cast<Eigen::Index>(r.free.size());
  detail::SparseOf<Derived> Ar(nf, nf);
  Ar.setFromTriplets(entries.begin(), entries.end());
  return Ar;
}

template <class T, class I>
std::vector<Eigen::Triplet<T, I>> reduce(const AffineConstraints<T>& constraints,
                                         const std::vector<Eigen::Triplet<T, I>>& A) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce");
  detail::check_triplets("reduce", A, constraints.num_dofs());
  std::vector<Eigen::Triplet<T, I>> entries;
  entries.reserve(A.size());
  for (const Eigen::Triplet<T, I>& t : A) detail::push_reduced(r, t.row(), t.col(), t.value(), entries);
  return entries;
}

template <class T, class Derived>
void reduce_rhs(const AffineConstraints<T>& constraints, const Eigen::SparseCompressedBase<Derived>& A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br) {
  static_assert(std::is_same_v<typename Derived::Scalar, T>,
                "reduce_rhs: A and the constraints have different scalars");
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  const Index n = constraints.num_dofs();
  detail::check_shape("reduce_rhs", "A", A.rows(), A.cols(), n, n);
  detail::check_shape("reduce_rhs", "B", B.rows(), B.cols(), n, -1);
  detail::check_shape("reduce_rhs", "Br", Br.rows(), Br.cols(), static_cast<Index>(r.free.size()), B.cols());
  Vector<T> ag;
  if (detail::has_values(r)) {
    const auto a = detail::compressed(A);
    detail::check_inner("reduce_rhs", a);
    ag = detail::sparse_lifting(
        r, [&](auto&& f) { a.for_each([&](Index i, Index j, Index k) { f(i, j, a.values[k]); }); });
  }
  detail::reduce_rhs_core(r, ag, B, Br);
}

template <class T, class Derived>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, const Eigen::SparseCompressedBase<Derived>& A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  Matrix<T> Br(static_cast<Eigen::Index>(r.free.size()), B.cols());
  reduce_rhs(constraints, A, B, Br);
  return Br;
}

template <class T, class I>
void reduce_rhs(const AffineConstraints<T>& constraints, const std::vector<Eigen::Triplet<T, I>>& A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  const Index n = constraints.num_dofs();
  detail::check_shape("reduce_rhs", "B", B.rows(), B.cols(), n, -1);
  detail::check_shape("reduce_rhs", "Br", Br.rows(), Br.cols(), static_cast<Index>(r.free.size()), B.cols());
  Vector<T> ag;
  if (detail::has_values(r)) {
    detail::check_triplets("reduce_rhs", A, n);
    ag = detail::sparse_lifting(r, [&](auto&& f) {
      for (const Eigen::Triplet<T, I>& t : A) f(static_cast<Index>(t.row()), static_cast<Index>(t.col()), t.value());
    });
  }
  detail::reduce_rhs_core(r, ag, B, Br);
}

template <class T, class I>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, const std::vector<Eigen::Triplet<T, I>>& A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  Matrix<T> Br(static_cast<Eigen::Index>(r.free.size()), B.cols());
  reduce_rhs(constraints, A, B, Br);
  return Br;
}

// --- Elimination ---

template <class T, int Options, class I>
void eliminate(const AffineConstraints<T>& constraints, Eigen::SparseMatrix<T, Options, I>& A,
               detail::NoDeduction<MatrixOut<T>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "eliminate");
  const Index n = constraints.num_dofs();
  detail::check_shape("eliminate", "A", A.rows(), A.cols(), n, n);
  detail::check_shape("eliminate", "B", B.rows(), B.cols(), n, -1);
  auto a = detail::compressed_values(A);
  detail::check_inner("eliminate", a);
  detail::CompressedElimination<T> e = detail::compressed_elimination(r, a, B.cols() > 0);
  if (detail::locate(r, a, e) > 0) {
    // Insert the entries that the pattern lacks, as zeros, then find the positions again in the new arrays.
    std::vector<std::pair<Index, Index>> lacking;  // (outer, inner)
    for (const detail::MovedEntry<T>& m : e.moved)
      if (m.position < 0) lacking.emplace_back(m.outer, m.inner);
    for (std::size_t k = 0; k < r.dofs.size(); ++k)
      if (e.diagonal_positions[k] < 0) lacking.emplace_back(r.dofs[k], r.dofs[k]);
    std::sort(lacking.begin(), lacking.end());
    lacking.erase(std::unique(lacking.begin(), lacking.end()), lacking.end());
    Eigen::Matrix<I, Eigen::Dynamic, 1> extra = Eigen::Matrix<I, Eigen::Dynamic, 1>::Zero(A.outerSize());
    for (const std::pair<Index, Index>& entry : lacking) ++extra(entry.first);
    A.reserve(extra);
    for (const std::pair<Index, Index>& entry : lacking)
      A.insert(a.row_major ? entry.first : entry.second, a.row_major ? entry.second : entry.first) = T(0);
    A.makeCompressed();
    a = detail::compressed_values(A);
    detail::locate(r, a, e);
  }
  detail::eliminate_rhs(r, e.lifting, e.diagonal, B);
  detail::apply_elimination(r, a, e);
}

template <class T, int Options, class I>
void eliminate(const AffineConstraints<T>& constraints, Eigen::Map<Eigen::SparseMatrix<T, Options, I>> A,
               detail::NoDeduction<MatrixOut<T>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "eliminate");
  const Index n = constraints.num_dofs();
  detail::check_shape("eliminate", "A", A.rows(), A.cols(), n, n);
  detail::check_shape("eliminate", "B", B.rows(), B.cols(), n, -1);
  const auto a = detail::compressed_values(A);
  detail::check_inner("eliminate", a);
  detail::CompressedElimination<T> e = detail::compressed_elimination(r, a, B.cols() > 0);
  if (detail::locate(r, a, e) > 0) detail::throw_lacking(r, a, e);
  detail::eliminate_rhs(r, e.lifting, e.diagonal, B);
  detail::apply_elimination(r, a, e);
}

template <class T, class I>
void eliminate(const AffineConstraints<T>& constraints, std::vector<Eigen::Triplet<T, I>>& A,
               detail::NoDeduction<MatrixOut<T>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "eliminate");
  const Index n = constraints.num_dofs();
  detail::check_shape("eliminate", "B", B.rows(), B.cols(), n, -1);
  detail::check_triplets("eliminate", A, n);
  const auto entries = [&](auto&& f) {
    for (const Eigen::Triplet<T, I>& t : A) f(static_cast<Index>(t.row()), static_cast<Index>(t.col()), t.value());
  };
  const std::vector<T> diagonal = detail::sparse_diagonal(r, entries);
  if (B.cols() > 0)
    detail::eliminate_rhs(r, detail::has_values(r) ? detail::sparse_lifting(r, entries) : Vector<T>(), diagonal, B);

  // The triplets of the free rows and columns are kept in place; those of the constrained ones are replaced by their
  // values moved to the masters, appended with the diagonal triplets.
  std::vector<Eigen::Triplet<T, I>> moved;
  std::size_t kept = 0;
  for (std::size_t t = 0; t < A.size(); ++t) {
    const Index i = static_cast<Index>(A[t].row()), j = static_cast<Index>(A[t].col());
    if (detail::is_free(r, i) && detail::is_free(r, j)) {
      A[kept++] = A[t];
      continue;
    }
    detail::for_each_moved(r, i, j, A[t].value(), false, [&](Index p, Index q, T w) {
      moved.emplace_back(static_cast<I>(p), static_cast<I>(q), w);
    });
  }
  A.erase(A.begin() + static_cast<std::ptrdiff_t>(kept), A.end());
  A.insert(A.end(), moved.begin(), moved.end());
  for (std::size_t k = 0; k < r.dofs.size(); ++k)
    A.emplace_back(static_cast<I>(r.dofs[k]), static_cast<I>(r.dofs[k]), diagonal[k]);
}

// --- Repeated entries ---

template <class T, class I, class Op>
void merge_duplicates(std::vector<Eigen::Triplet<T, I>>& entries, Op op) {
  std::stable_sort(entries.begin(), entries.end(), [](const Eigen::Triplet<T, I>& a, const Eigen::Triplet<T, I>& b) {
    return a.row() < b.row() || (a.row() == b.row() && a.col() < b.col());
  });
  std::size_t written = 0;
  for (std::size_t k = 0; k < entries.size();) {
    const I row = entries[k].row(), col = entries[k].col();
    T value = entries[k].value();
    for (++k; k < entries.size() && entries[k].row() == row && entries[k].col() == col; ++k)
      value = op(value, entries[k].value());
    entries[written++] = Eigen::Triplet<T, I>(row, col, value);
  }
  entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(written), entries.end());
}

template <class T, int Options, class I, class Op>
Index merge_duplicates(Eigen::Map<Eigen::SparseMatrix<T, Options, I>> A, Op op) {
  detail::check_inner("merge_duplicates", detail::compressed_values(A));
  I* outer = A.outerIndexPtr();
  I* counts = A.innerNonZeroPtr();
  I* inner = A.innerIndexPtr();
  T* values = A.valuePtr();
  const Index outer_size = static_cast<Index>(A.outerSize());
  const Index first = static_cast<Index>(outer[0]);
  Index written = first;
  std::vector<std::pair<I, T>> buffer;
  for (Index p = 0; p < outer_size; ++p) {
    // The entries of p are read before anything is written: the writing position never passes the reading one.
    const Index begin = static_cast<Index>(outer[p]);
    const Index end = counts ? begin + static_cast<Index>(counts[p]) : static_cast<Index>(outer[p + 1]);
    buffer.clear();
    for (Index k = begin; k < end; ++k) buffer.emplace_back(inner[k], values[k]);
    std::stable_sort(buffer.begin(), buffer.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    outer[p] = static_cast<I>(written);
    for (std::size_t b = 0; b < buffer.size();) {
      const I index = buffer[b].first;
      T value = buffer[b].second;
      for (++b; b < buffer.size() && buffer[b].first == index; ++b) value = op(value, buffer[b].second);
      inner[written] = index;
      values[written] = value;
      ++written;
    }
    if (counts) counts[p] = static_cast<I>(written - static_cast<Index>(outer[p]));
  }
  outer[outer_size] = static_cast<I>(written);
  return written - first;
}

}  // namespace fe
