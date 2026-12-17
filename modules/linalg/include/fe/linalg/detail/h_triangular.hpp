#pragma once
/// \file
/// The triangular solves with the factors of a hierarchical matrix, whose diagonal leaves are dense: for the blocks
/// beside the diagonal during a decomposition, and for right sides after it.

#include <vector>

#include "fe/linalg/detail/dense_kernels.hpp"
#include "fe/linalg/detail/h_blocks.hpp"
#include "fe/linalg/files.hpp"
#include "fe/linalg/hmatrix.hpp"

namespace fe::detail {

/// The factors of a diagonal block take its place: L and U for LU (L with a unit diagonal, its rows being those of the
/// block after the interchanges of its leaves), L for Cholesky and LDL^T (with a unit diagonal for the second one).
template <class S>
class HTriangular {
 public:
  using Block = HBlock<S>;

  /// `pivots`: for LU, at the positions of each diagonal leaf, its interchanges within the leaf; `diagonal`: D for
  /// LDL^T. Both are in the order of the trees. With `threads` > 0, the products with large blocks are parallel, and
  /// the matrices given have the rows of the whole matrix; with 0, everything runs on the calling thread.
  HTriangular(Factorization kind, const std::vector<Index>& pivots, const Vector<S>& diagonal, LeafCache<S>& cache,
              int threads = 0)
      : kind_(kind), pivots_(pivots), diagonal_(diagonal), cache_(cache), threads_(threads) {}

  /// X <- L^-1 P X (P for LU only), for a diagonal block D and a matrix with its rows.
  void forward(const Block& D, DenseRef<S> X) const { forward(D, X, D.i); }
  /// LDL^T: X <- D^-1 X.
  void divide(const Block& D, DenseRef<S> X) const { X = diagonal_.segment(D.i, D.m).cwiseInverse().asDiagonal() * X; }
  /// X <- U^-1 X (LU), L^-H X (Cholesky) or L^-T X (LDL^T).
  void backward(const Block& D, DenseRef<S> X) const { backward(D, X, D.i); }
  /// For a block A = Y^H on the left of D in the lower part, whose factor is A U^-1 (LU), A L^-H (Cholesky) or
  /// A L^-T D^-1 (LDL^T): Y becomes the adjoint of this factor.
  void right_adjoint(const Block& D, DenseRef<S> Y) const {
    switch (kind_) {
      case Factorization::lu:
        forward_upper_adjoint(D, Y, D.i);
        return;
      case Factorization::cholesky:
        forward(D, Y, D.i);
        return;
      case Factorization::ldlt:  // the conjugate of D^-1 L^-1 conj(Y)
        Y = Y.conjugate().eval();
        forward(D, Y, D.i);
        divide(D, Y);
        Y = Y.conjugate().eval();
        return;
    }
  }

 private:
  /// Blocks with this number of rows and columns together are worth several threads.
  static constexpr Index wide = 512;

  /// Row 0 of X is the position `first`.
  static auto rows(DenseRef<S>& X, Index i, Index m, Index first) { return X.middleRows(i - first, m); }

  /// X_y -= op(A) X_x, for the rows of X that A reads and writes.
  void subtract(BlockOp op, const Block& A, DenseRef<S>& X, Index first) const {
    if (A.zero()) return;
    if (threads_ > 0 && A.m + A.n >= wide) {
      FE_ASSERT(first == 0);
      std::vector<const Block*> leaves;
      for_each_leaf<const Block>(A, [&](const Block& leaf) { leaves.push_back(&leaf); });
      multiply_blocks<S>(std::move(leaves), op, S(-1), X, X, threads_);
    } else if (op == BlockOp::none) {
      apply_block<S>(cache_, op, S(-1), A, rows(X, A.j, A.n, first), rows(X, A.i, A.m, first));
    } else {
      apply_block<S>(cache_, op, S(-1), A, rows(X, A.i, A.m, first), rows(X, A.j, A.n, first));
    }
  }

  void forward(const Block& D, DenseRef<S> X, Index first) const {
    if (D.split()) {
      for (int p = 0; p < D.down; ++p) {
        for (int k = 0; k < p; ++k) subtract(BlockOp::none, D.son(p, k), X, first);
        forward(D.son(p, p), X, first);
      }
      return;
    }
    const auto f = cache_.read(D);
    DenseRef<S> part = rows(X, D.i, D.m, first);
    if (kind_ == Factorization::lu) apply_interchanges<S>(part, pivots_.data() + D.i, D.m, 0, 0);
    if (kind_ == Factorization::cholesky)
      solve_left<Eigen::Lower, S>(f.u(), part, 1);
    else
      solve_left<Eigen::UnitLower, S>(f.u(), part, 1);
  }

  /// X <- U^-H X, U^H being lower triangular.
  void forward_upper_adjoint(const Block& D, DenseRef<S> X, Index first) const {
    if (D.split()) {
      for (int p = 0; p < D.down; ++p) {
        for (int k = 0; k < p; ++k) subtract(BlockOp::adjoint, D.son(k, p), X, first);
        forward_upper_adjoint(D.son(p, p), X, first);
      }
      return;
    }
    const auto f = cache_.read(D);
    solve_left_adjoint_of_upper<S>(f.u(), rows(X, D.i, D.m, first), true, 1);
  }

  void backward(const Block& D, DenseRef<S> X, Index first) const {
    if (D.split()) {
      for (int p = D.down - 1; p >= 0; --p) {
        for (int k = p + 1; k < D.down; ++k) {
          if (kind_ == Factorization::lu)
            subtract(BlockOp::none, D.son(p, k), X, first);
          else
            subtract(kind_ == Factorization::cholesky ? BlockOp::adjoint : BlockOp::transpose, D.son(k, p), X, first);
        }
        backward(D.son(p, p), X, first);
      }
      return;
    }
    const auto f = cache_.read(D);
    DenseRef<S> part = rows(X, D.i, D.m, first);
    if (kind_ == Factorization::lu)
      solve_left<Eigen::Upper, S>(f.u(), part, 1);
    else if (kind_ == Factorization::cholesky)
      solve_left_adjoint<false, S>(f.u(), part, true, 1);
    else
      solve_left_adjoint<true, S>(f.u(), part, false, 1);
  }

  Factorization kind_;
  const std::vector<Index>& pivots_;
  const Vector<S>& diagonal_;
  LeafCache<S>& cache_;
  int threads_;
};

}  // namespace fe::detail
