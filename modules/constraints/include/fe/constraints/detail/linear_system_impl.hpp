#pragma once
/// \file
/// Implementation of the dense functions of linear_system.hpp (included by it).

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace fe {
namespace detail {

/// Throws std::invalid_argument, prefixed by the function, unless the matrix `name` is rows x cols. A negative expected
/// number of columns accepts any.
inline void check_shape(const char* function, const char* name, Eigen::Index rows, Eigen::Index cols,
                        Index expected_rows, Index expected_cols) {
  if (rows == expected_rows && (expected_cols < 0 || cols == expected_cols)) return;
  invalid_argument(std::string(function) + ": " + name + " is " + std::to_string(rows) + " x " + std::to_string(cols) +
                   ", expected " + std::to_string(expected_rows) + " x " +
                   (expected_cols < 0 ? std::string("k") : std::to_string(expected_cols)));
}

/// The complex conjugate of x; x itself for a real scalar. The rows of the constrained unknowns are added to the rows
/// of their masters times the conjugates of the coefficients (C^H), their columns to the columns of their masters times
/// the coefficients (C).
template <class T>
T conjugate(const T& x) {
  return Eigen::numext::conj(x);
}

/// The lines that have masters (the others are x_i = g_i).
template <class T>
std::vector<std::size_t> lines_with_masters(const ResolvedConstraints<T>& r) {
  std::vector<std::size_t> lines;
  for (std::size_t k = 0; k < r.dofs.size(); ++k)
    if (r.offsets[k + 1] > r.offsets[k]) lines.push_back(k);
  return lines;
}

/// True if a constrained unknown has a non-zero value g_i.
template <class T>
bool has_values(const ResolvedConstraints<T>& r) {
  for (const T value : r.values)
    if (value != T(0)) return true;
  return false;
}

/// A g: the columns of the constrained unknowns times their values.
template <class T>
Vector<T> lifting(const ResolvedConstraints<T>& r, const Eigen::Ref<const Matrix<T>>& A) {
  Vector<T> ag = Vector<T>::Zero(A.rows());
  for (std::size_t k = 0; k < r.dofs.size(); ++k)
    if (r.values[k] != T(0)) ag.noalias() += r.values[k] * A.col(r.dofs[k]);
  return ag;
}

/// Position of a free unknown in the reduced system.
template <class T>
Eigen::Index reduced(const ResolvedConstraints<T>& r, Index dof) {
  return static_cast<Eigen::Index>(r.index[static_cast<std::size_t>(dof)]);
}

/// C^H (B - A g) written into Br, given the lifting ag = A g (empty when every g_i is zero). Shared by every format of A.
template <class T>
void reduce_rhs_core(const ResolvedConstraints<T>& r, const Vector<T>& ag, const Eigen::Ref<const Matrix<T>>& B,
                     MatrixOut<T> Br) {
  const bool values = ag.size() > 0;
  // (B - A g) on the free rows, then the rows of the constrained unknowns added to the rows of their masters.
  for (std::size_t p = 0; p < r.free.size(); ++p) {
    const Index f = r.free[p];
    Br.row(static_cast<Eigen::Index>(p)) = B.row(f);
    if (values) Br.row(static_cast<Eigen::Index>(p)).array() -= ag(f);
  }
  Eigen::Matrix<T, 1, Eigen::Dynamic> y(B.cols());
  for (const std::size_t k : lines_with_masters(r)) {
    y = B.row(r.dofs[k]);
    if (values) y.array() -= ag(r.dofs[k]);
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      Br.row(reduced(r, r.masters[jj])) += conjugate(r.coefficients[jj]) * y;
    }
  }
}

/// The diagonal d_k of each constrained line k: A_ii for its unknown i (diagonal_of(i), the sum of the duplicates),
/// or, where it is zero, the mean of the absolute values (moduli) of the non-zero entries of the diagonal of A (1 if
/// none), a real number.
template <class T, class DiagonalOf>
std::vector<T> constrained_diagonal(const ResolvedConstraints<T>& r, Index n, DiagonalOf&& diagonal_of) {
  using Real = typename Eigen::NumTraits<T>::Real;
  std::vector<T> diagonal(r.dofs.size());
  bool zero = false;
  for (std::size_t k = 0; k < r.dofs.size(); ++k) {
    diagonal[k] = diagonal_of(r.dofs[k]);
    zero = zero || diagonal[k] == T(0);
  }
  if (zero) {
    Real sum = 0;
    Index count = 0;
    for (Index i = 0; i < n; ++i) {
      const T a = diagonal_of(i);
      if (a != T(0)) {
        sum += std::abs(a);
        ++count;
      }
    }
    const T mean = count > 0 ? T(sum / static_cast<Real>(count)) : T(1);
    for (T& d : diagonal)
      if (d == T(0)) d = mean;
  }
  return diagonal;
}

/// The right sides of an eliminated system, in place, given the lifting ag = A g of the original A (empty when every
/// g_i is zero): C^H (B - A g) on the free rows, d_i g_i on the constrained ones. Shared by every format of A.
template <class T>
void eliminate_rhs(const ResolvedConstraints<T>& r, const Vector<T>& ag, const std::vector<T>& diagonal,
                   MatrixOut<T> B) {
  if (B.cols() == 0) return;
  const bool values = ag.size() > 0;
  if (values)
    for (const Index f : r.free) B.row(f).array() -= ag(f);
  Eigen::Matrix<T, 1, Eigen::Dynamic> y(B.cols());
  for (const std::size_t k : lines_with_masters(r)) {
    y = B.row(r.dofs[k]);
    if (values) y.array() -= ag(r.dofs[k]);
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      B.row(r.masters[jj]) += conjugate(r.coefficients[jj]) * y;
    }
  }
  for (std::size_t k = 0; k < r.dofs.size(); ++k) B.row(r.dofs[k]).setConstant(diagonal[k] * r.values[k]);
}

}  // namespace detail

template <class T>
Matrix<T> reduce(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce");
  const Index n = constraints.num_dofs();
  detail::check_shape("reduce", "A", A.rows(), A.cols(), n, n);
  const std::vector<std::size_t> lines = detail::lines_with_masters(r);
  const Eigen::Index nf = static_cast<Eigen::Index>(r.free.size());

  // A_FF, then the columns of the constrained unknowns added to those of their masters: A_FF + A_FS C_S.
  Matrix<T> Ar = A(r.free, r.free);
  for (const std::size_t k : lines)
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      Ar.col(detail::reduced(r, r.masters[jj])).noalias() += r.coefficients[jj] * A(r.free, r.dofs[k]);
    }
  // Then their rows, C_S^H (A_SF + A_SS C_S), added to the rows of their masters.
  Eigen::Matrix<T, 1, Eigen::Dynamic> row(nf);
  for (const std::size_t k : lines) {
    row = A(r.dofs[k], r.free);
    for (const std::size_t k2 : lines) {
      const T a = A(r.dofs[k], r.dofs[k2]);
      if (a == T(0)) continue;
      for (Index j = r.offsets[k2]; j < r.offsets[k2 + 1]; ++j)
        row(detail::reduced(r, r.masters[static_cast<std::size_t>(j)])) += r.coefficients[static_cast<std::size_t>(j)] * a;
    }
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      Ar.row(detail::reduced(r, r.masters[jj])).noalias() += detail::conjugate(r.coefficients[jj]) * row;
    }
  }
  return Ar;
}

template <class T>
void reduce_rhs(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  const Index n = constraints.num_dofs();
  const Index nf = static_cast<Index>(r.free.size());
  detail::check_shape("reduce_rhs", "A", A.rows(), A.cols(), n, n);
  detail::check_shape("reduce_rhs", "B", B.rows(), B.cols(), n, -1);
  detail::check_shape("reduce_rhs", "Br", Br.rows(), Br.cols(), nf, B.cols());
  detail::reduce_rhs_core(r, detail::has_values(r) ? detail::lifting(r, A) : Vector<T>(), B, Br);
}

template <class T>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "reduce_rhs");
  Matrix<T> Br(static_cast<Eigen::Index>(r.free.size()), B.cols());
  reduce_rhs(constraints, A, B, Br);
  return Br;
}

template <class T>
void expand(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> Xr,
            detail::NoDeduction<MatrixOut<T>> X) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "expand");
  const Index nf = static_cast<Index>(r.free.size());
  detail::check_shape("expand", "Xr", Xr.rows(), Xr.cols(), nf, -1);
  detail::check_shape("expand", "X", X.rows(), X.cols(), constraints.num_dofs(), Xr.cols());
  for (Index p = 0; p < nf; ++p) X.row(r.free[static_cast<std::size_t>(p)]) = Xr.row(p);
  for (std::size_t k = 0; k < r.dofs.size(); ++k) {
    auto x = X.row(r.dofs[k]);
    x.setConstant(r.values[k]);
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      x += r.coefficients[jj] * Xr.row(detail::reduced(r, r.masters[jj]));
    }
  }
}

template <class T>
Matrix<T> expand(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> Xr) {
  Matrix<T> X(constraints.num_dofs(), Xr.cols());
  expand(constraints, Xr, X);
  return X;
}

template <class T>
void eliminate(const AffineConstraints<T>& constraints, detail::NoDeduction<MatrixOut<T>> A,
               detail::NoDeduction<MatrixOut<T>> B) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "eliminate");
  const Index n = constraints.num_dofs();
  detail::check_shape("eliminate", "A", A.rows(), A.cols(), n, n);
  detail::check_shape("eliminate", "B", B.rows(), B.cols(), n, -1);
  const std::size_t m = r.dofs.size();
  const std::vector<std::size_t> lines = detail::lines_with_masters(r);

  // 1. The diagonal of the constrained rows, from the original diagonal.
  const std::vector<T> diagonal = detail::constrained_diagonal(r, n, [&](Index i) { return A(i, i); });

  // 2. The right sides, from the original A: C^H (B - A g) on the free rows, d_i g_i on the constrained ones.
  if (B.cols() > 0)
    detail::eliminate_rhs(r, detail::has_values(r) ? detail::lifting<T>(r, A) : Vector<T>(), diagonal, B);

  // 3. The matrix: the columns of the constrained unknowns added to those of their masters (A C), then their rows to
  //    the rows of their masters (C^H A C on the free rows and columns), then their rows and columns cleared.
  for (const std::size_t k : lines)
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      A.col(r.masters[jj]) += r.coefficients[jj] * A.col(r.dofs[k]);
    }
  for (const std::size_t k : lines)
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      A.row(r.masters[jj]) += detail::conjugate(r.coefficients[jj]) * A.row(r.dofs[k]);
    }
  for (const Index s : r.dofs) {
    A.row(s).setZero();
    A.col(s).setZero();
  }
  for (std::size_t k = 0; k < m; ++k) A(r.dofs[k], r.dofs[k]) = diagonal[k];
}

template <class T>
void distribute(const AffineConstraints<T>& constraints, detail::NoDeduction<MatrixOut<T>> X) {
  const detail::ResolvedConstraints<T>& r = detail::ConstraintsAccess::resolved(constraints, "distribute");
  detail::check_shape("distribute", "X", X.rows(), X.cols(), constraints.num_dofs(), -1);
  for (std::size_t k = 0; k < r.dofs.size(); ++k) {
    auto x = X.row(r.dofs[k]);
    x.setConstant(r.values[k]);
    for (Index j = r.offsets[k]; j < r.offsets[k + 1]; ++j) {
      const std::size_t jj = static_cast<std::size_t>(j);
      x += r.coefficients[jj] * X.row(r.masters[jj]);
    }
  }
}

}  // namespace fe
