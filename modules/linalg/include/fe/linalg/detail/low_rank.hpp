#pragma once
/// \file
/// Low-rank matrices U V^H: their truncation by QR and SVD, and the adaptive cross approximations (ACA) that build them
/// from a few rows and columns of a block.

#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/linalg/detail/common.hpp"
#include "fe/linalg/detail/dense_kernels.hpp"

namespace fe::detail {

/// The m x n matrix U V^H, of rank U.cols() = V.cols() at most.
template <class S>
struct LowRankFactors {
  Matrix<S> u, v;
  Index rank() const noexcept { return u.cols(); }
};

/// True if the factors take less memory than the matrix.
constexpr bool low_rank_pays(Index m, Index n, Index rank) { return rank * (m + n) < m * n; }

/// The relative accuracy that a truncation to `tolerance` can reach in the precision of S.
template <class S>
RealOf<S> reachable(double tolerance) {
  return std::max(static_cast<RealOf<S>>(tolerance), 4 * std::numeric_limits<RealOf<S>>::epsilon());
}

/// What a truncation keeps of the singular values s, in decreasing order: the smallest number of them such that the
/// norm of the others is at most `tolerance` times the norm of all, at most max_rank (0: no limit), and none below
/// `noise`, the rounding errors of what was truncated.
template <class R>
Index kept_rank(const Vector<R>& s, R tolerance, int max_rank, R noise) {
  Index rank = s.size();
  const R limit = tolerance * s.norm();
  R rest = 0;  // squared
  while (rank > 0) {
    const R value = s(rank - 1);
    if (value > noise && rest + value * value > limit * limit) break;
    rest += value * value;
    --rank;
  }
  return max_rank > 0 ? std::min<Index>(rank, max_rank) : rank;
}

/// The rounding errors of a sum whose terms have the norm `size` together, with a margin: a truncation drops what is
/// below them, so that A - A is zero.
template <class S>
RealOf<S> rounding_noise(RealOf<S> size) {
  return 8 * std::numeric_limits<RealOf<S>>::epsilon() * size;
}

/// The truncated SVD of a dense matrix: U has the singular values, and V orthonormal columns.
template <class S>
LowRankFactors<S> truncated_svd(ConstDenseRef<S> matrix, double tolerance, int max_rank, RealOf<S> noise = 0) {
  LowRankFactors<S> out;
  const Index m = matrix.rows(), n = matrix.cols();
  if (m == 0 || n == 0 || !(matrix.cwiseAbs().maxCoeff() > 0)) {
    out.u.resize(m, 0), out.v.resize(n, 0);
    return out;
  }
  const auto keep = [&](const auto& svd) {
    const Vector<RealOf<S>> s = svd.singularValues();
    const Index rank = kept_rank<RealOf<S>>(s, reachable<S>(tolerance), max_rank, noise);
    out.u.noalias() = svd.matrixU().leftCols(rank) * s.head(rank).template cast<S>().asDiagonal();
    out.v = svd.matrixV().leftCols(rank);
  };
  // Jacobi is the faster one for the small matrices that most truncations end with.
  if (std::min(m, n) <= 12)
    keep(Eigen::JacobiSVD<Matrix<S>, Eigen::ComputeThinU | Eigen::ComputeThinV>(matrix));
  else
    keep(Eigen::BDCSVD<Matrix<S>, Eigen::ComputeThinU | Eigen::ComputeThinV>(matrix));
  return out;
}

/// Truncates U V^H: the QR decompositions of U and V reduce it to the SVD of a small matrix.
template <class S>
void truncate(LowRankFactors<S>& f, double tolerance, int max_rank) {
  const Index m = f.u.rows(), n = f.v.rows(), k = f.rank();
  if (k == 0) return;
  RealOf<S> size = 0;  // of the k products
  for (Index j = 0; j < k; ++j) size += f.u.col(j).norm() * f.v.col(j).norm();
  const Eigen::HouseholderQR<Eigen::Ref<Matrix<S>>> qu(f.u), qv(f.v);  // in the memory of the factors
  const Index ru = std::min(m, k), rv = std::min(n, k);
  const Matrix<S> tu = qu.matrixQR().topRows(ru).template triangularView<Eigen::Upper>();
  const Matrix<S> tv = qv.matrixQR().topRows(rv).template triangularView<Eigen::Upper>();
  const LowRankFactors<S> core =
      truncated_svd<S>(Matrix<S>(tu * tv.adjoint()), tolerance, max_rank, rounding_noise<S>(size));
  Matrix<S> u = Matrix<S>::Zero(m, core.rank()), v = Matrix<S>::Zero(n, core.rank());
  u.topRows(ru) = core.u;
  u.applyOnTheLeft(qu.householderQ());
  v.topRows(rv) = core.v;
  v.applyOnTheLeft(qv.householderQ());
  f.u = std::move(u), f.v = std::move(v);
}

/// The columns by which the factors of a cross approximation grow.
constexpr Index cross_block = 16;

/// A sum of crosses u_k w_k^T, of rank 0 at first. Its two matrices are allocated for cross_block columns, and for
/// cross_block more each time they are full: their memory follows the rank, and never the size of the block. Neither
/// factor is copied when the memory can grow in place.
template <class S>
class CrossSum {
 public:
  CrossSum(Index m, Index n)
      : most_(std::min(m, n)), u_(m, std::min(cross_block, most_)), w_(n, std::min(cross_block, most_)) {}
  Index rank() const noexcept { return rank_; }
  /// The columns allocated.
  Index capacity() const noexcept { return u_.cols(); }
  auto u() const { return u_.leftCols(rank_); }
  auto w() const { return w_.leftCols(rank_); }
  auto last_u() { return u_.col(rank_ - 1); }
  auto last_w() { return w_.col(rank_ - 1); }
  auto last_u() const { return u_.col(rank_ - 1); }
  auto last_w() const { return w_.col(rank_ - 1); }
  /// One more term, to write into last_u() and last_w().
  void extend() {
    if (rank_ == capacity()) {
      const Index columns = std::min(most_, rank_ + cross_block);
      u_.conservativeResize(Eigen::NoChange, columns);
      w_.conservativeResize(Eigen::NoChange, columns);
    }
    ++rank_;
  }
  /// The sum as U V^H, in the same memory, which is cut to the rank.
  LowRankFactors<S> factors() && {
    u_.conservativeResize(Eigen::NoChange, rank_);
    w_.conservativeResize(Eigen::NoChange, rank_);
    if constexpr (!std::is_same_v<S, RealOf<S>>) w_ = w_.conjugate();
    return {std::move(u_), std::move(w_)};
  }

 private:
  Index most_, rank_ = 0;
  Matrix<S> u_, w_;
};

/// A dense matrix as a truncated product: crosses with complete pivoting, whose residual is the matrix itself, so that
/// its norm is exact, until a third of the tolerance or the rounding errors `noise`, then a truncation. A matrix of
/// high rank gets an SVD.
template <class S>
LowRankFactors<S> compress(ConstDenseRef<S> matrix, double tolerance, int max_rank, RealOf<S> noise = 0) {
  using R = RealOf<S>;
  const Index m = matrix.rows(), n = matrix.cols(), limit = std::min(m, n) / 2;
  const R target = std::max<R>(reachable<S>(tolerance / 3) * matrix.norm(), noise);
  Matrix<S> rest = matrix;
  CrossSum<S> sum(m, n);
  while (rest.norm() > target) {
    if (sum.rank() == limit) return truncated_svd<S>(matrix, tolerance, max_rank, noise);
    Index i = 0, j = 0;
    rest.cwiseAbs2().maxCoeff(&i, &j);
    sum.extend();
    sum.last_u() = rest.col(j) / rest(i, j);
    sum.last_w() = rest.row(i).transpose();
    rest.noalias() -= sum.last_u() * sum.last_w().transpose();
  }
  LowRankFactors<S> f = std::move(sum).factors();
  truncate(f, tolerance, max_rank);
  return f;
}

/// How an approximation ended.
enum class CrossResult {
  accurate,   ///< the tolerance is reached
  rank_limit  ///< the largest rank is reached first
};

/// The crosses of an m x n block found so far, the residuals that they leave, and the norm of their sum. `Block` gives
/// the rows and the columns of the block: block.row(i, out) and block.col(j, out) write into a vector of their size.
template <class S, class Block>
class Crosses {
  using R = RealOf<S>;

 public:
  Crosses(Index m, Index n, const Block& block)
      : block_(block),
        m_(m),
        n_(n),
        sum_(m, n),
        weight_rows_(Vector<R>::Zero(m)),
        weight_cols_(Vector<R>::Zero(n)),
        used_rows_(static_cast<std::size_t>(m), 0),
        used_cols_(static_cast<std::size_t>(n), 0) {}

  Index rank() const noexcept { return sum_.rank(); }
  R norm() const { return std::sqrt(std::max(norm2_, R(0))); }
  bool row_used(Index i) const { return used_rows_[static_cast<std::size_t>(i)] != 0; }
  bool col_used(Index j) const { return used_cols_[static_cast<std::size_t>(j)] != 0; }

  /// Row i, or column j, of the block minus the crosses.
  void residual_row(Index i, Vector<S>& out) {
    out.resize(n_);
    block_.row(i, out);
    track(out);
    if (rank() > 0) out.noalias() -= sum_.w() * sum_.u().row(i).transpose();
  }
  void residual_col(Index j, Vector<S>& out) {
    out.resize(m_);
    block_.col(j, out);
    track(out);
    if (rank() > 0) out.noalias() -= sum_.u() * sum_.w().row(j).transpose();
  }
  /// True if a value is not a rounding error of the block.
  bool significant(R value) const { return value > 8 * std::numeric_limits<R>::epsilon() * largest_; }

  /// Adds the cross at (i, j), from the residuals of its row and of its column, whose common entry is not zero. Returns
  /// the norm of the new term.
  R add(Index i, Index j, const Vector<S>& row, const Vector<S>& col) {
    // |A + u w^T|^2 = |A|^2 + 2 Re <A, u w^T> + |u w^T|^2, with <A, u w^T> the sum over k of (u_k^H u) (w_k^H w).
    const S pivot = row(j);
    const R term = col.norm() * row.norm() / std::abs(pivot);
    if (rank() > 0) {
      products_u_.resize(sum_.capacity()), products_w_.resize(sum_.capacity());  // grow with the factors
      auto a = products_u_.head(rank()), b = products_w_.head(rank());
      a.noalias() = sum_.u().adjoint() * col;
      b.noalias() = sum_.w().adjoint() * row;
      norm2_ += 2 * Eigen::numext::real((a.array() * b.array()).sum() / pivot);
    }
    norm2_ += term * term;
    sum_.extend();
    sum_.last_u() = col / pivot;
    sum_.last_w() = row;
    weight_rows_ += col.cwiseAbs2() * (row.squaredNorm() / std::norm(pivot));
    weight_cols_ += row.cwiseAbs2() * (col.squaredNorm() / std::norm(pivot));
    mark_row(i);
    mark_col(j);
    return term;
  }
  /// The unused row, or column, that the crosses describe least: where they are the smallest. -1 when all are used.
  Index least_row() const { return smallest(weight_rows_, used_rows_); }
  Index least_col() const { return smallest(weight_cols_, used_cols_); }
  void mark_row(Index i) { used_rows_[static_cast<std::size_t>(i)] = 1; }
  void mark_col(Index j) { used_cols_[static_cast<std::size_t>(j)] = 1; }
  const CrossSum<S>& sum() const noexcept { return sum_; }

  /// The position of the largest, or the smallest, entry among the rows (or columns) not used yet; -1 when they all
  /// are.
  static Index largest(const Vector<S>& x, const std::vector<char>& used) {
    Index best = -1;
    R value = -1;
    for (Index k = 0; k < x.size(); ++k)
      if (!used[static_cast<std::size_t>(k)] && pivot_magnitude(x(k)) > value) best = k, value = pivot_magnitude(x(k));
    return best;
  }
  template <class V>
  static Index smallest(const Vector<V>& x, const std::vector<char>& used) {
    Index best = -1;
    R value = std::numeric_limits<R>::infinity();
    for (Index k = 0; k < x.size(); ++k)
      if (!used[static_cast<std::size_t>(k)] && pivot_magnitude(x(k)) < value) best = k, value = pivot_magnitude(x(k));
    return best;
  }
  const std::vector<char>& used_rows() const noexcept { return used_rows_; }
  const std::vector<char>& used_cols() const noexcept { return used_cols_; }

  LowRankFactors<S> factors() && { return std::move(sum_).factors(); }

 private:
  void track(const Vector<S>& values) {
    if (values.size() > 0) largest_ = std::max<R>(largest_, values.cwiseAbs().maxCoeff());
  }

  const Block& block_;
  Index m_, n_;
  CrossSum<S> sum_;
  Vector<S> products_u_, products_w_;
  Vector<R> weight_rows_, weight_cols_;  ///< the sum of the squared norms of the rows, and columns, of the crosses
  R norm2_ = 0;
  R largest_ = 0;  ///< the largest entry seen
  std::vector<char> used_rows_, used_cols_;
};

/// The samples that a search for a nonzero row or column tries, spread over the n positions: the k-th one.
inline Index spread(Index k, Index n) {
  const double golden = 0.6180339887498949, x = 0.5 + golden * double(k);
  return std::min<Index>(n - 1, static_cast<Index>((x - std::floor(x)) * double(n)));
}

/// The rows or columns that the approximations try before they take a block (or what is left of it) for zero.
constexpr Index cross_samples = 4;

/// ACA with partial pivoting: each row is where the last column was largest. Stops when the norm of a term is below
/// tolerance times that of their sum, or after cross_samples rows of zeros.
template <class S, class Block>
CrossResult aca(Index m, Index n, const Block& block, double tolerance, Index max_rank, LowRankFactors<S>& out) {
  using R = RealOf<S>;
  const R limit = reachable<S>(tolerance);
  Crosses<S, Block> s(m, n, block);
  Vector<S> row, col;
  Index i = 0, zeros = 0;
  CrossResult result = CrossResult::accurate;
  while (s.rank() < std::min(m, n)) {
    if (s.rank() >= max_rank) {
      result = CrossResult::rank_limit;
      break;
    }
    s.residual_row(i, row);
    const Index j = s.largest(row, s.used_cols());
    if (j < 0) break;
    if (!s.significant(pivot_magnitude(row(j)))) {
      s.mark_row(i);
      if (++zeros >= cross_samples) break;
      const Index next = spread(zeros, m);  // the unused row after a sample
      i = -1;
      for (Index k = 0; k < m && i < 0; ++k)
        if (!s.row_used((next + k) % m)) i = (next + k) % m;
      if (i < 0) break;
      continue;
    }
    s.residual_col(j, col);
    const R term = s.add(i, j, row, col);
    if (term <= limit * s.norm()) break;
    i = s.largest(col, s.used_rows());  // the residual of the column is the new u, but for its scale
    if (i < 0) break;
  }
  out = std::move(s).factors();
  return result;
}

/// ACA+: a reference row and a reference column, kept up to date with the crosses, choose the pivots and tell when the
/// rest of the block is small. A cross asks for one row and one column of the block, and for none that a reference
/// holds already. A reference that served as a pivot is replaced, and both are when they have nothing left: a block
/// with rows or columns of zeros is explored at cross_samples places before it is taken for zero.
///
/// A block may have several parts that do not see each other, such as the components of a displacement, and the two
/// references watch two of them. So once everything is small, they move to the row and to the column that the crosses
/// describe least, where a missing part is, and the approximation stops if they are small there too. In all, k crosses
/// cost about k + 2 rows and k + 2 columns.
template <class S, class Block>
CrossResult aca_plus(Index m, Index n, const Block& block, double tolerance, Index max_rank, LowRankFactors<S>& out) {
  using R = RealOf<S>;
  const R limit = reachable<S>(tolerance);
  Crosses<S, Block> s(m, n, block);
  Vector<S> row, col, ref_row, ref_col;
  Index i_ref = -1, j_ref = -1, places = 0, explored = 0;
  // Another reference column: the unused one after the next place. Another reference row: where the column is smallest,
  // far from its peaks. False when every one has been used.
  const auto new_column = [&] {
    const Index start = spread(places++, n);
    j_ref = -1;
    for (Index k = 0; k < n && j_ref < 0; ++k)
      if (!s.col_used((start + k) % n)) j_ref = (start + k) % n;
    if (j_ref >= 0) s.residual_col(j_ref, ref_col);
    return j_ref >= 0;
  };
  const auto new_row = [&] {
    i_ref = s.smallest(ref_col, s.used_rows());
    if (i_ref >= 0) s.residual_row(i_ref, ref_row);
    return i_ref >= 0;
  };
  // Looks for what is left of the block somewhere else.
  const auto explore = [&] { return ++explored < cross_samples && new_column() && new_row(); };

  CrossResult result = CrossResult::accurate;
  bool small = false;     // the last cross was below the tolerance
  bool verified = false;  // the references are where the crosses describe the block least
  // Moves the references there. False if nothing new can be seen.
  const auto verify = [&] {
    const Index i = s.least_row(), j = s.least_col();
    if (verified || i < 0 || j < 0 || (i == i_ref && j == j_ref)) return false;
    if (j != j_ref) j_ref = j, s.residual_col(j_ref, ref_col);
    if (i != i_ref) i_ref = i, s.residual_row(i_ref, ref_row);
    return verified = true;
  };
  bool going = m > 0 && n > 0 && new_column() && new_row();
  while (going && s.rank() < std::min(m, n)) {
    Index i = s.largest(ref_col, s.used_rows()), j = s.largest(ref_row, s.used_cols());
    if (i < 0 || j < 0) break;
    const R in_col = pivot_magnitude(ref_col(i)), in_row = pivot_magnitude(ref_row(j));
    if (!s.significant(std::max(in_col, in_row))) {
      going = s.rank() > 0 ? verify() : explore();
      continue;
    }
    if (small) {  // the rest of the block, estimated from the references, must be small too
      const R rest = std::max(ref_col.norm() * std::sqrt(R(n)), ref_row.norm() * std::sqrt(R(m)));
      if (rest <= limit * s.norm()) {
        going = verify();
        continue;
      }
    }
    if (s.rank() >= max_rank) {
      result = CrossResult::rank_limit;
      break;
    }
    // The residuals of the pivot row and of the pivot column, from the references where they are the same.
    const auto take_row = [&] { i == i_ref ? void(row = ref_row) : s.residual_row(i, row); };
    const auto take_col = [&] { j == j_ref ? void(col = ref_col) : s.residual_col(j, col); };
    if (in_col > in_row) {
      take_row();
      j = s.largest(row, s.used_cols());
      take_col();
    } else {
      take_col();
      i = s.largest(col, s.used_rows());
      take_row();
    }
    if (!s.significant(pivot_magnitude(row(j)))) {  // only rounding errors there
      going = s.rank() > 0 ? verify() : explore();
      continue;
    }
    small = s.add(i, j, row, col) <= limit * s.norm();
    verified = verified && small;
    ref_col.noalias() -= s.sum().last_u() * s.sum().last_w()(j_ref);
    ref_row.noalias() -= s.sum().last_u()(i_ref) * s.sum().last_w();
    if (s.col_used(j_ref)) going = new_column();
    if (going && s.row_used(i_ref)) going = new_row();
  }
  out = std::move(s).factors();
  return result;
}

}  // namespace fe::detail
