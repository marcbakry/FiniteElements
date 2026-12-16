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
/// the rows and the columns of the block: block.row(i, out) and block.col(j, out) write into a vector of their size, and
/// block.entries(rows, cols, out) the entries between some of them.
template <class S, class Block>
class Crosses {
  using R = RealOf<S>;

 public:
  Crosses(Index m, Index n, const Block& block)
      : block_(block),
        m_(m),
        n_(n),
        sum_(m, n),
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
  /// The entries of the block themselves, between some rows and some columns.
  void entries(const IndexVector& rows, const IndexVector& cols, Matrix<S>& out) {
    out.resize(rows.size(), cols.size());
    block_.entries(rows, cols, out);
    track(out);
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
    mark_row(i);
    mark_col(j);
    return term;
  }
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
  template <class Values>
  void track(const Values& values) {
    if (values.size() > 0) largest_ = std::max<R>(largest_, values.cwiseAbs().maxCoeff());
  }

  const Block& block_;
  Index m_, n_;
  CrossSum<S> sum_;
  Vector<S> products_u_, products_w_;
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

/// `count` different positions among n, spread over them; all of them when n is not larger.
inline IndexVector spread_positions(Index count, Index n) {
  if (n <= count) return IndexVector::LinSpaced(n, 0, n - 1);
  IndexVector positions(count);
  for (Index k = 0, found = 0; found < count; ++k) {
    const Index at = spread(k, n);
    if (!(positions.head(found).array() == at).any()) positions(found++) = at;
  }
  return positions;
}

/// A reference row or column of ACA+: its residual, kept up to date with the crosses.
template <class S>
struct CrossReference {
  Index at = 0;
  Vector<S> rest;
};

/// Two rows are alike when the squared cosine of their angle is above this one.
constexpr double cross_alike = 0.5;
/// The sides of the block of entries that checks an approximation, for a block in one part and in several.
constexpr Index cross_check = 8, cross_check_parts = 16;
/// The references added one after the other, without finding anything, because a row or a column is like no other.
constexpr int cross_rounds = 2;

/// The row of U W^T that is the least like those of the references, if it is alike to none of them, and -1 otherwise.
/// Its columns with U and W exchanged. The rows used by a cross, and those that the sum hardly describes, do not count.
template <class S, class U, class W>
Index least_alike(const U& u, const W& w, const std::vector<char>& used,
                  const std::vector<CrossReference<S>>& references) {
  using R = RealOf<S>;
  const Matrix<S> products = u * (w.transpose() * w.conjugate()).eval();  // of a row with another: products u^H
  const Vector<R> size = products.cwiseProduct(u.conjugate()).rowwise().sum().real();  // squared norms
  Vector<R> alike = Vector<R>::Zero(u.rows());
  for (const CrossReference<S>& r : references)
    if (size(r.at) > 0)
      alike = alike.cwiseMax((products * u.row(r.at).adjoint()).cwiseAbs2() / size(r.at));  // times the size of the row
  const R described = R(1e-4) * size.mean();
  Index best = -1;
  R value = R(cross_alike);
  for (Index k = 0; k < u.rows(); ++k)
    if (!used[static_cast<std::size_t>(k)] && size(k) > described && alike(k) < value * size(k))
      best = k, value = alike(k) / size(k);
  return best;
}

/// ACA+: reference rows and columns, kept up to date with the crosses, choose the pivots and tell when the rest of the
/// block is small. A cross asks for one row and one column of the block, and for none that a reference holds already.
/// It starts with one reference of each kind, and a reference that served as a pivot leaves its place to another. A
/// block with rows or columns of zeros is explored at cross_samples places before it is taken for zero.
///
/// A block may have several parts that hardly see each other, such as the components of a displacement, the tangential
/// directions of a current on flat faces, or the unknowns of a system. A reference only watches the part where it is.
/// So once everything is small, two things are checked before the end:
/// - a row, or a column, that is like no reference becomes one too. The crosses tell it, without any new entry;
/// - the crosses must agree with a small block of entries, spread over the rows and the columns. Where they disagree
///   the most, two references are added. This sees the parts that look alike at first order, and the missing ones.
/// Most blocks are in one part: k crosses cost about k + 1 rows, k + 1 columns and cross_check^2 entries.
template <class S, class Block>
CrossResult aca_plus(Index m, Index n, const Block& block, double tolerance, Index max_rank, LowRankFactors<S>& out) {
  using R = RealOf<S>;
  using References = std::vector<CrossReference<S>>;
  const R limit = reachable<S>(tolerance);
  Crosses<S, Block> s(m, n, block);
  References rows, cols;
  const auto find = [](const References& references, Index at) {
    const auto found =
        std::find_if(references.begin(), references.end(), [&](const CrossReference<S>& r) { return r.at == at; });
    return found == references.end() ? nullptr : &*found;
  };
  const auto watch_row = [&](Index i) {
    if (find(rows, i)) return;
    rows.push_back({i, {}});
    s.residual_row(i, rows.back().rest);
  };
  const auto watch_col = [&](Index j) {
    if (find(cols, j)) return;
    cols.push_back({j, {}});
    s.residual_col(j, cols.back().rest);
  };
  // Another reference column: the unused one after the next place. Another reference row: where the last column is the
  // smallest, far from its peaks. False when every one has been used.
  Index places = 0, explored = 0;
  const auto new_column = [&] {
    const Index start = spread(places++, n);
    for (Index k = 0; k < n; ++k) {
      const Index j = (start + k) % n;
      if (!s.col_used(j) && !find(cols, j)) return watch_col(j), true;
    }
    return false;
  };
  const auto new_row = [&] {
    std::vector<char> taken = s.used_rows();
    for (const CrossReference<S>& r : rows) taken[static_cast<std::size_t>(r.at)] = 1;
    const Index i = s.smallest(cols.back().rest, taken);
    if (i >= 0) watch_row(i);
    return i >= 0;
  };

  CrossResult result = CrossResult::accurate;
  bool small = false;    // the last cross was below the tolerance
  bool several = false;  // the block has several parts
  int rounds = 0;        // of references added since the last cross that was not small
  IndexVector check_rows, check_cols;
  Matrix<S> check;  // the entries between them
  // Adds references where the crosses disagree the most with the check. False if they agree.
  const auto disagrees = [&] {
    if (check.size() == 0) {
      const Index side = several ? cross_check_parts : cross_check;
      check_rows = spread_positions(side, m), check_cols = spread_positions(side, n);
      s.entries(check_rows, check_cols, check);
    }
    Matrix<S> rest = check;
    for (Index k = 0; k < s.rank(); ++k)
      rest.noalias() -= Vector<S>(s.sum().u().col(k)(check_rows)) * Vector<S>(s.sum().w().col(k)(check_cols)).transpose();
    if (rest.norm() * std::sqrt(R(m) * R(n) / R(rest.size())) <= limit * s.norm()) return false;
    for (Index a = 0; a < rest.rows(); ++a)
      for (Index b = 0; b < rest.cols(); ++b)
        if (s.row_used(check_rows(a)) || s.col_used(check_cols(b))) rest(a, b) = S(0);
    Index a = 0, b = 0;
    rest.cwiseAbs2().maxCoeff(&a, &b);
    if (!s.significant(pivot_magnitude(rest(a, b)))) return false;
    watch_col(check_cols(b));
    watch_row(check_rows(a));
    small = false;
    return true;
  };
  // Looks for what the references do not see. False if there is nothing more to look at.
  const auto look_around = [&] {
    if (s.rank() == 0) return (++explored < cross_samples && new_column() && new_row()) || disagrees();
    if (rounds < cross_rounds) {
      const Index i = least_alike<S>(s.sum().u(), s.sum().w(), s.used_rows(), rows);
      const Index j = least_alike<S>(s.sum().w(), s.sum().u(), s.used_cols(), cols);
      if (i >= 0) watch_row(i);
      if (j >= 0) watch_col(j);
      if (i >= 0 || j >= 0) return ++rounds, several = true;
    }
    return disagrees();
  };

  bool going = m > 0 && n > 0 && new_column() && new_row();
  Vector<S> row, col;
  while (going && s.rank() < std::min(m, n)) {
    // The largest entries of the references, and the rest of the block as they see it.
    Index i = -1, j = -1;
    R in_col = -1, in_row = -1, rest = 0;
    for (const CrossReference<S>& r : cols) {
      const Index at = s.largest(r.rest, s.used_rows());
      if (at >= 0 && pivot_magnitude(r.rest(at)) > in_col) i = at, in_col = pivot_magnitude(r.rest(at));
      rest = std::max(rest, r.rest.norm() * std::sqrt(R(n)));
    }
    for (const CrossReference<S>& r : rows) {
      const Index at = s.largest(r.rest, s.used_cols());
      if (at >= 0 && pivot_magnitude(r.rest(at)) > in_row) j = at, in_row = pivot_magnitude(r.rest(at));
      rest = std::max(rest, r.rest.norm() * std::sqrt(R(m)));
    }
    if (i < 0 || j < 0) break;
    if (!s.significant(std::max(in_col, in_row)) || (small && rest <= limit * s.norm())) {
      going = look_around();
      continue;
    }
    if (s.rank() >= max_rank) {
      result = CrossResult::rank_limit;
      break;
    }
    // The residuals of the pivot row and of the pivot column, from the references where they are the same.
    const auto take_row = [&] {
      const CrossReference<S>* const r = find(rows, i);
      r ? void(row = r->rest) : s.residual_row(i, row);
    };
    const auto take_col = [&] {
      const CrossReference<S>* const r = find(cols, j);
      r ? void(col = r->rest) : s.residual_col(j, col);
    };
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
      going = look_around();
      continue;
    }
    small = s.add(i, j, row, col) <= limit * s.norm();
    if (!small) rounds = 0;
    for (CrossReference<S>& r : cols) r.rest.noalias() -= s.sum().last_u() * s.sum().last_w()(r.at);
    for (CrossReference<S>& r : rows) r.rest.noalias() -= s.sum().last_u()(r.at) * s.sum().last_w();
    const auto leave = [](References& references, Index at) {
      references.erase(std::remove_if(references.begin(), references.end(),
                                      [&](const CrossReference<S>& r) { return r.at == at; }),
                       references.end());
    };
    leave(cols, j);
    leave(rows, i);
    if (cols.empty()) going = new_column();
    if (going && rows.empty()) going = new_row();
  }
  out = std::move(s).factors();
  return result;
}

}  // namespace fe::detail
