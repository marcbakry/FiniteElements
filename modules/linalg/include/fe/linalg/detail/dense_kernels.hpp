#pragma once
/// \file
/// The kernels of the dense decompositions: matrix products and triangular solves cut into pieces of a fixed size that
/// run in parallel, and the recursive factorizations of a panel (LU with partial pivoting, Cholesky, LDL^T). Every
/// piece has a size that does not depend on the number of threads, and the pieces write disjoint data, so the results
/// do not depend on it either.

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fe/linalg/detail/common.hpp"
#include "fe/linalg/detail/threads.hpp"

namespace fe::detail {

template <class S>
using DenseRef = Eigen::Ref<Matrix<S>>;
template <class S>
using ConstDenseRef = Eigen::Ref<const Matrix<S>>;

/// How a factor of a product is taken.
enum class BlockOp { none, adjoint, transpose };

/// The columns of the pieces of the triangular solves on the left.
constexpr Index column_piece = 256;

/// The threads of an operation of about `work` multiply-adds: one below 2^20, where the cost of starting the other
/// threads would show. The pieces are the same either way, so the results are too.
inline int threads_for(double work, int threads) { return work < double(1 << 20) ? 1 : threads; }

/// C -= A B, by pieces of rows of C.
template <class S>
void subtract_product(DenseRef<S> C, ConstDenseRef<S> A, ConstDenseRef<S> B, int threads) {
  if (C.size() == 0 || A.cols() == 0) return;
  threads = threads_for(double(C.size()) * double(A.cols()), threads);
  parallel_for(piece_count(C.rows(), row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, C.rows() - i);
    C.middleRows(i, h).noalias() -= A.middleRows(i, h) * B;
  });
}

/// C -= A B^H (conjugate) or C -= A B^T, by pieces of rows of C.
template <class S>
void subtract_product_adjoint(DenseRef<S> C, ConstDenseRef<S> A, ConstDenseRef<S> B, bool conjugate, int threads) {
  if (C.size() == 0 || A.cols() == 0) return;
  threads = threads_for(double(C.size()) * double(A.cols()), threads);
  parallel_for(piece_count(C.rows(), row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, C.rows() - i);
    if (conjugate)
      C.middleRows(i, h).noalias() -= A.middleRows(i, h) * B.adjoint();
    else
      C.middleRows(i, h).noalias() -= A.middleRows(i, h) * B.transpose();
  });
}

/// The lower triangle of the square C -= A W^H (conjugate) or A W^T: the rows [i, i + h) of a piece update the columns
/// [0, i + h) only.
template <class S>
void subtract_lower(DenseRef<S> C, ConstDenseRef<S> A, ConstDenseRef<S> W, bool conjugate, int threads) {
  if (C.size() == 0 || A.cols() == 0) return;
  threads = threads_for(double(C.size()) * double(A.cols()) / 2, threads);
  parallel_for(piece_count(C.rows(), row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, C.rows() - i);
    if (conjugate)
      C.block(i, 0, h, i + h).noalias() -= A.middleRows(i, h) * W.topRows(i + h).adjoint();
    else
      C.block(i, 0, h, i + h).noalias() -= A.middleRows(i, h) * W.topRows(i + h).transpose();
  });
}

/// C -= A^H B (conjugate) or C -= A^T B, with A and B of many rows: the partial products of at most 16 pieces of rows
/// are computed in parallel, then subtracted in order.
template <class S>
void subtract_adjoint_product(DenseRef<S> C, ConstDenseRef<S> A, ConstDenseRef<S> B, bool conjugate, int threads) {
  const Index m = A.rows();
  if (C.size() == 0 || m <= 0) return;
  const Index pieces = std::min<Index>(16, piece_count(m, row_piece));
  const Index size = (m + pieces - 1) / pieces;
  std::vector<Matrix<S>> partial(static_cast<std::size_t>(pieces));
  threads = threads_for(double(C.size()) * double(m), threads);
  parallel_for(pieces, threads, [&](Index p) {
    const Index i = p * size, h = std::min(size, m - i);
    if (h <= 0) return;
    if (conjugate)
      partial[static_cast<std::size_t>(p)].noalias() = A.middleRows(i, h).adjoint() * B.middleRows(i, h);
    else
      partial[static_cast<std::size_t>(p)].noalias() = A.middleRows(i, h).transpose() * B.middleRows(i, h);
  });
  for (const Matrix<S>& term : partial)
    if (term.size() > 0) C -= term;
}

/// X = T^{-1} X with T triangular (Mode: Eigen::Lower, UnitLower, Upper or UnitUpper), by pieces of columns of X.
template <unsigned int Mode, class S>
void solve_left(ConstDenseRef<S> T, DenseRef<S> X, int threads) {
  if (X.size() == 0) return;
  threads = threads_for(double(X.size()) * double(T.rows()) / 2, threads);
  parallel_for(piece_count(X.cols(), column_piece), threads, [&](Index p) {
    const Index j = p * column_piece, w = std::min(column_piece, X.cols() - j);
    auto piece = X.middleCols(j, w);
    T.template triangularView<Mode>().solveInPlace(piece);
  });
}

/// X = T^{-H} X (conjugate) or T^{-T} X with T lower triangular (unit or not), by pieces of columns of X.
template <bool Unit, class S>
void solve_left_adjoint(ConstDenseRef<S> T, DenseRef<S> X, bool conjugate, int threads) {
  if (X.size() == 0) return;
  constexpr unsigned int Mode = Unit ? Eigen::UnitUpper : Eigen::Upper;
  threads = threads_for(double(X.size()) * double(T.rows()) / 2, threads);
  parallel_for(piece_count(X.cols(), column_piece), threads, [&](Index p) {
    const Index j = p * column_piece, w = std::min(column_piece, X.cols() - j);
    auto piece = X.middleCols(j, w);
    if (conjugate)
      T.adjoint().template triangularView<Mode>().solveInPlace(piece);
    else
      T.transpose().template triangularView<Mode>().solveInPlace(piece);
  });
}

/// X = T^{-H} X (conjugate) or T^{-T} X with T upper triangular (not unit), by pieces of columns of X.
template <class S>
void solve_left_adjoint_of_upper(ConstDenseRef<S> T, DenseRef<S> X, bool conjugate, int threads) {
  if (X.size() == 0) return;
  threads = threads_for(double(X.size()) * double(T.rows()) / 2, threads);
  parallel_for(piece_count(X.cols(), column_piece), threads, [&](Index p) {
    const Index j = p * column_piece, w = std::min(column_piece, X.cols() - j);
    auto piece = X.middleCols(j, w);
    if (conjugate)
      T.adjoint().template triangularView<Eigen::Lower>().solveInPlace(piece);
    else
      T.transpose().template triangularView<Eigen::Lower>().solveInPlace(piece);
  });
}

/// X = X T^{-H} (conjugate) or X T^{-T} with T lower triangular (unit or not), by pieces of rows of X.
template <bool Unit, class S>
void solve_right_adjoint(ConstDenseRef<S> T, DenseRef<S> X, bool conjugate, int threads) {
  if (X.size() == 0) return;
  constexpr unsigned int Mode = Unit ? Eigen::UnitUpper : Eigen::Upper;
  threads = threads_for(double(X.size()) * double(T.rows()) / 2, threads);
  parallel_for(piece_count(X.rows(), row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, X.rows() - i);
    auto piece = X.middleRows(i, h);
    if (conjugate)
      T.adjoint().template triangularView<Mode>().template solveInPlace<Eigen::OnTheRight>(piece);
    else
      T.transpose().template triangularView<Mode>().template solveInPlace<Eigen::OnTheRight>(piece);
  });
}

/// The row interchanges of the steps [step, step + count) of an LU factorization, on X whose row 0 is the global row
/// `first_row`: step s exchanges the global rows s and pivots[s - step].
template <class S>
void apply_interchanges(DenseRef<S> X, const Index* pivots, Index count, Index step, Index first_row) {
  for (Index k = 0; k < count; ++k) {
    const Index a = step + k - first_row, b = pivots[k] - first_row;
    if (a != b) X.row(a).swap(X.row(b));
  }
}

/// The columns below which lu_panel works column by column.
constexpr Index lu_leaf = 16;

/// LU with partial pivoting of the m x w panel M (m >= w), whose row 0 is the global row `first_row`, by Toledo's
/// recursion down to panels of lu_leaf columns, which are factorised column by column: above them, every operation but
/// the interchanges is a matrix product or a triangular solve. pivots[k] receives the global row exchanged with the
/// global row first_row + k. Within the panel the interchanges are applied to every column, as LAPACK's getrf does.
/// Throws std::runtime_error for a zero pivot.
template <class S>
void lu_panel(DenseRef<S> M, Index* pivots, Index first_row, int threads) {
  const Index m = M.rows(), w = M.cols();
  if (w <= lu_leaf) {
    for (Index k = 0; k < w; ++k) {
      Index p = k;
      RealOf<S> best = -1;
      for (Index i = k; i < m; ++i) {
        const RealOf<S> magnitude = pivot_magnitude(M(i, k));
        if (magnitude > best) {
          best = magnitude;
          p = i;
        }
      }
      if (!(best > 0))
        throw std::runtime_error("fe: Decomposition: zero pivot in column " + std::to_string(first_row + k) +
                                 ": the matrix is singular");
      pivots[k] = first_row + p;
      if (p != k) M.row(k).swap(M.row(p));
      const Index below = m - k - 1, right = w - k - 1;
      M.col(k).tail(below) *= S(1) / M(k, k);
      if (right > 0) M.bottomRightCorner(below, right).noalias() -= M.col(k).tail(below) * M.row(k).tail(right);
    }
    return;
  }
  const Index w1 = w / 2, w2 = w - w1;
  lu_panel<S>(M.leftCols(w1), pivots, first_row, threads);
  apply_interchanges<S>(M.rightCols(w2), pivots, w1, first_row, first_row);
  solve_left<Eigen::UnitLower, S>(M.topLeftCorner(w1, w1), M.topRightCorner(w1, w2), threads);
  subtract_product<S>(M.bottomRightCorner(m - w1, w2), M.bottomLeftCorner(m - w1, w1), M.topRightCorner(w1, w2),
                      threads);
  lu_panel<S>(M.bottomRightCorner(m - w1, w2), pivots + w1, first_row + w1, threads);
  apply_interchanges<S>(M.bottomLeftCorner(m - w1, w1), pivots + w1, w2, first_row + w1, first_row + w1);
}

/// Cholesky (L L^H, lower) of the square block D in place, whose row 0 is the global row `first_row`: Eigen's LLT on
/// small blocks, and the recursion with products in parallel above. Throws std::runtime_error for a pivot that is not
/// positive.
template <class S>
void cholesky_block(DenseRef<S> D, Index first_row, int threads) {
  const Index w = D.rows();
  if (w <= 128) {
    Eigen::LLT<Eigen::Ref<Matrix<S>>, Eigen::Lower> llt(D);
    if (llt.info() != Eigen::Success)
      throw std::runtime_error("fe: Decomposition: the matrix is not positive definite (Cholesky, rows " +
                               std::to_string(first_row) + " to " + std::to_string(first_row + w - 1) + ")");
    return;
  }
  const Index w1 = w / 2, w2 = w - w1;
  cholesky_block<S>(D.topLeftCorner(w1, w1), first_row, threads);
  solve_right_adjoint<false, S>(D.topLeftCorner(w1, w1), D.bottomLeftCorner(w2, w1), true, threads);
  subtract_lower<S>(D.bottomRightCorner(w2, w2), D.bottomLeftCorner(w2, w1), D.bottomLeftCorner(w2, w1), true,
                    threads);
  cholesky_block<S>(D.bottomRightCorner(w2, w2), first_row + w1, threads);
}

/// LDL^T without pivoting of the square block D in place (D's diagonal and d receive the pivots, its strict lower part
/// the unit lower factor), whose row 0 is the global row `first_row`. Throws std::runtime_error for a zero pivot.
template <class S>
void ldlt_block(DenseRef<S> D, Eigen::Ref<Vector<S>> d, Index first_row, int threads) {
  const Index w = D.rows();
  if (w <= 64) {
    for (Index j = 0; j < w; ++j) {
      const S pivot = D(j, j);
      if (pivot == S(0))
        throw std::runtime_error("fe: Decomposition: zero pivot in column " + std::to_string(first_row + j) +
                                 " (LDL^T without pivoting)");
      d(j) = pivot;
      const Index below = w - j - 1;
      if (below == 0) continue;
      // The trailing lower triangle loses l a^T, with a the column below the pivot and l = a / pivot.
      const Vector<S> a = D.col(j).tail(below);
      const Vector<S> l = a / pivot;
      for (Index k = 0; k < below; ++k) D.col(j + 1 + k).tail(below - k) -= l.tail(below - k) * a(k);
      D.col(j).tail(below) = l;
    }
    return;
  }
  const Index w1 = w / 2, w2 = w - w1;
  ldlt_block<S>(D.topLeftCorner(w1, w1), d.head(w1), first_row, threads);
  // D21 <- D21 L11^{-T} D1^{-1}, keeping W = D21 L11^{-T} = L21 D1 for the update of D22.
  solve_right_adjoint<true, S>(D.topLeftCorner(w1, w1), D.bottomLeftCorner(w2, w1), false, threads);
  const Matrix<S> W = D.bottomLeftCorner(w2, w1);
  D.bottomLeftCorner(w2, w1) = W * d.head(w1).cwiseInverse().asDiagonal();
  subtract_lower<S>(D.bottomRightCorner(w2, w2), D.bottomLeftCorner(w2, w1), W, false, threads);
  ldlt_block<S>(D.bottomRightCorner(w2, w2), d.tail(w2), first_row + w1, threads);
}

}  // namespace fe::detail
