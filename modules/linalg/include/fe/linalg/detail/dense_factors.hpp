#pragma once
/// \file
/// The factors of a dense matrix: LU with partial pivoting, Cholesky and LDL^T, computed in place by a left-looking
/// algorithm on panels of `tile` columns, the same in RAM and on disk. Panel J is updated by the panels on its left,
/// then factorised (dense_kernels.hpp). In RAM the panels are views of the matrix; on disk they are read into a buffer
/// and written back, and the first panels that fit in the budget stay in RAM. Both cases do the same operations in the
/// same order, so they give the same bits.
///
/// LU stores its interchanges as LINPACK does across panels and as LAPACK does inside a panel: the rows of the L of a
/// panel are in the order of the interchanges of that panel and of the earlier ones, so the forward solve applies the
/// interchanges of each panel before using it. Cholesky and LDL^T read and write the lower triangle only (rows from
/// the first column of each panel).

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/dense_kernels.hpp"
#include "fe/linalg/detail/file_format.hpp"
#include "fe/linalg/files.hpp"

namespace fe::detail {

/// The factors held by a Decomposition, of any format.
template <class S>
class Factors {
 public:
  virtual ~Factors() = default;
  /// B <- A^-1 B on `threads` threads (a count from worker_count).
  virtual void solve(MatrixOut<S> B, int threads) const = 0;
  /// The payload of the file of the decomposition, after its header.
  virtual void save(std::ostream& out) const = 0;
};

/// The tag of the payload of a decomposition file: which factors follow.
enum class FactorsTag : std::int64_t { dense = 0, block = 1, hierarchical = 2 };

template <class S>
class DenseFactors final : public Factors<S> {
 public:
  using PanelMap = Eigen::Map<Matrix<S>, 0, Eigen::OuterStride<>>;
  using ConstPanelMap = Eigen::Map<const Matrix<S>, 0, Eigen::OuterStride<>>;

  /// Takes the storage of A (which becomes empty) and factorises it in place.
  DenseFactors(DenseMatrix<S>&& A, Factorization kind, const MatrixOptions& options);
  /// Reads factors written by save(), after the header and the tag.
  DenseFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory);

  void solve(MatrixOut<S> B, int threads) const override;
  void save(std::ostream& out) const override;

  // The parts of a solve, which the block decompositions use on their blocks (B with size() rows, X with size()
  // columns, in RAM).

  /// B <- L^-1 P B (LU), L^-1 B (Cholesky, and LDL^T with its unit L).
  void forward(MatrixOut<S> B, int threads) const;
  /// LDL^T: B <- D^-1 B.
  void divide_diagonal(MatrixOut<S> B, int threads) const;
  /// B <- U^-1 B (LU), L^-H B (Cholesky), L^-T B (LDL^T, unit).
  void backward(MatrixOut<S> B, int threads) const;
  /// X <- X U^-1 (LU, without the interchanges), X L^-H (Cholesky), X L^-T D^-1 (LDL^T).
  void right(MatrixOut<S> X, int threads) const;

  Index size() const noexcept { return n_; }
  Factorization kind() const noexcept { return kind_; }
  /// LDL^T: D.
  const Vector<S>& diagonal() const noexcept { return diagonal_; }
  /// The bytes of the factors in RAM (the matrix, the resident panels, the pivots and D).
  std::uint64_t memory() const;

 private:
  Index panels() const { return piece_count(n_, b_); }
  Index first(Index J) const { return J * b_; }
  Index width(Index J) const { return std::min(b_, n_ - J * b_); }
  /// The first row of panel J that the factors use: 0 for LU, the first column of the panel otherwise.
  Index used_row(Index J) const { return kind_ == Factorization::lu ? 0 : first(J); }

  /// Rows [row, n) of panel K, read-only: a view of the matrix or of a resident panel, or read into `buffer`.
  ConstPanelMap read_panel(Index K, Index row, Matrix<S>& buffer) const;
  /// Rows [row, n) of panel J, writable: a view of the matrix, or read into `buffer`, which close_panel writes back.
  PanelMap open_panel(Index J, Index row, Matrix<S>& buffer);
  void close_panel(Index J, Index row, Matrix<S>& buffer);
  /// Out of core: the number of panels that stay in RAM besides the two working panels, from the budget.
  void plan_residence(const MemoryOptions& memory, const char* where);
  /// Out of core, after a load: reads the resident panels.
  void read_resident();

  void factor_lu(int threads);
  void factor_cholesky(int threads);
  void factor_ldlt(int threads);

  Factorization kind_ = Factorization::lu;
  Index n_ = 0;
  Index b_ = 1;  ///< width of the panels
  Matrix<S> data_;
  std::unique_ptr<DiskMatrix> disk_;
  std::vector<Matrix<S>> resident_;  ///< out of core: panels 0, 1, ..., rows used_row(J) to n - 1
  std::size_t capacity_ = 0;         ///< out of core: the number of panels that may stay in RAM
  std::vector<Index> pivots_;        ///< LU: the global row exchanged at each step
  Vector<S> diagonal_;               ///< LDL^T: D
};

template <class S>
DenseFactors<S>::DenseFactors(DenseMatrix<S>&& A, Factorization kind, const MatrixOptions& options) : kind_(kind) {
  const char* where = "Decomposition";
  const int threads = worker_count(options.threads, where);
  if (A.rows() != A.cols())
    invalid_argument(std::string(where) + ": the matrix is not square (" + size_text(A.rows(), A.cols()) + ")");
  if (options.tile < 1)
    invalid_argument(std::string(where) + ": MatrixOptions::tile must be positive, not " + std::to_string(options.tile));
  n_ = A.rows();
  b_ = std::max<Index>(1, std::min(options.tile, n_));
  if (A.in_core()) {
    data_ = std::move(A.data_);
  } else {
    disk_ = std::move(A.disk_);
    plan_residence(options.memory, where);
  }
  A.rows_ = A.cols_ = 0;
  A.data_.resize(0, 0);
  switch (kind_) {
    case Factorization::lu:
      factor_lu(threads);
      break;
    case Factorization::cholesky:
      factor_cholesky(threads);
      break;
    case Factorization::ldlt:
      factor_ldlt(threads);
      break;
  }
}

template <class S>
void DenseFactors<S>::plan_residence(const MemoryOptions& memory, const char* where) {
  const std::uint64_t budget = read_budget(memory, where);
  const std::uint64_t panel = storage_bytes(n_, b_, sizeof(S));
  if (2 * panel > budget)
    throw std::runtime_error("fe: " + std::string(where) + ": two panels of " + size_text(n_, b_) + " entries (" +
                             bytes_text(2 * panel) + ") do not fit in the memory budget of " + bytes_text(budget) +
                             "; use a smaller MatrixOptions::tile");
  capacity_ = static_cast<std::size_t>(std::min<std::uint64_t>((budget - 2 * panel) / panel,
                                                               static_cast<std::uint64_t>(panels())));
}

template <class S>
typename DenseFactors<S>::ConstPanelMap DenseFactors<S>::read_panel(Index K, Index row, Matrix<S>& buffer) const {
  const Index w = width(K), h = n_ - row;
  if (!disk_) return ConstPanelMap(data_.data() + first(K) * n_ + row, h, w, Eigen::OuterStride<>(n_));
  if (static_cast<std::size_t>(K) < resident_.size()) {
    const Matrix<S>& panel = resident_[static_cast<std::size_t>(K)];
    return ConstPanelMap(panel.data() + (row - used_row(K)), h, w, Eigen::OuterStride<>(panel.rows()));
  }
  buffer.resize(h, w);
  disk_->read(row, first(K), h, w, buffer.data(), h);
  return ConstPanelMap(buffer.data(), h, w, Eigen::OuterStride<>(h));
}

template <class S>
typename DenseFactors<S>::PanelMap DenseFactors<S>::open_panel(Index J, Index row, Matrix<S>& buffer) {
  const Index w = width(J), h = n_ - row;
  if (!disk_) return PanelMap(data_.data() + first(J) * n_ + row, h, w, Eigen::OuterStride<>(n_));
  buffer.resize(h, w);
  disk_->read(row, first(J), h, w, buffer.data(), h);
  return PanelMap(buffer.data(), h, w, Eigen::OuterStride<>(h));
}

template <class S>
void DenseFactors<S>::close_panel(Index J, Index row, Matrix<S>& buffer) {
  if (!disk_) return;
  disk_->write(row, first(J), buffer.rows(), buffer.cols(), buffer.data(), buffer.rows());
  if (static_cast<std::size_t>(J) == resident_.size() && resident_.size() < capacity_ && row == used_row(J))
    resident_.push_back(buffer);
}

template <class S>
void DenseFactors<S>::read_resident() {
  resident_.clear();
  for (Index J = 0; static_cast<std::size_t>(J) < capacity_; ++J) {
    const Index row = used_row(J);
    Matrix<S> panel(n_ - row, width(J));
    disk_->read(row, first(J), panel.rows(), panel.cols(), panel.data(), panel.rows());
    resident_.push_back(std::move(panel));
  }
}

template <class S>
void DenseFactors<S>::factor_lu(int threads) {
  pivots_.assign(static_cast<std::size_t>(n_), 0);
  Matrix<S> work, other;
  for (Index J = 0; J < panels(); ++J) {
    const Index c0 = first(J);
    PanelMap A = open_panel(J, 0, work);
    for (Index K = 0; K < J; ++K) {
      const Index k0 = first(K), wk = width(K), below = n_ - k0 - wk;
      const ConstPanelMap L = read_panel(K, 0, other);
      apply_interchanges<S>(A, pivots_.data() + k0, wk, k0, 0);
      solve_left<Eigen::UnitLower, S>(L.block(k0, 0, wk, wk), A.middleRows(k0, wk), threads);
      subtract_product<S>(A.bottomRows(below), L.bottomRows(below), A.middleRows(k0, wk), threads);
    }
    lu_panel<S>(A.bottomRows(n_ - c0), pivots_.data() + c0, c0, threads);
    close_panel(J, 0, work);
  }
}

template <class S>
void DenseFactors<S>::factor_cholesky(int threads) {
  Matrix<S> work, other;
  for (Index J = 0; J < panels(); ++J) {
    const Index c0 = first(J), w = width(J);
    PanelMap A = open_panel(J, c0, work);  // rows [c0, n)
    const Index below = n_ - c0 - w;
    for (Index K = 0; K < J; ++K) {
      const ConstPanelMap L = read_panel(K, c0, other);  // rows [c0, n) of panel K
      // A -= L L_JK^H: the lower triangle of the diagonal block, then the rows below it.
      subtract_lower<S>(A.topRows(w), L.topRows(w), L.topRows(w), true, threads);
      subtract_product_adjoint<S>(A.bottomRows(below), L.bottomRows(below), L.topRows(w), true, threads);
    }
    cholesky_block<S>(A.topRows(w), c0, threads);
    solve_right_adjoint<false, S>(A.topRows(w), A.bottomRows(n_ - c0 - w), true, threads);
    close_panel(J, c0, work);
  }
}

template <class S>
void DenseFactors<S>::factor_ldlt(int threads) {
  diagonal_.resize(n_);
  Matrix<S> work, other, scaled;
  for (Index J = 0; J < panels(); ++J) {
    const Index c0 = first(J), w = width(J);
    PanelMap A = open_panel(J, c0, work);
    const Index below = n_ - c0 - w;
    for (Index K = 0; K < J; ++K) {
      const ConstPanelMap L = read_panel(K, c0, other);
      scaled.noalias() = L.topRows(w) * diagonal_.segment(first(K), width(K)).asDiagonal();  // L_JK D_K
      // A -= L D L_JK^T: the lower triangle of the diagonal block, then the rows below it.
      subtract_lower<S>(A.topRows(w), L.topRows(w), scaled, false, threads);
      subtract_product_adjoint<S>(A.bottomRows(below), L.bottomRows(below), scaled, false, threads);
    }
    ldlt_block<S>(A.topRows(w), diagonal_.segment(c0, w), c0, threads);
    solve_right_adjoint<true, S>(A.topRows(w), A.bottomRows(n_ - c0 - w), false, threads);
    A.bottomRows(n_ - c0 - w) = A.bottomRows(n_ - c0 - w) * diagonal_.segment(c0, w).cwiseInverse().asDiagonal();
    close_panel(J, c0, work);
  }
}

template <class S>
void DenseFactors<S>::solve(MatrixOut<S> B, int threads) const {
  forward(B, threads);
  if (kind_ == Factorization::ldlt) divide_diagonal(B, threads);
  backward(B, threads);
}

template <class S>
void DenseFactors<S>::forward(MatrixOut<S> B, int threads) const {
  Matrix<S> buffer;
  for (Index K = 0; K < panels(); ++K) {
    const Index k0 = first(K), wk = width(K), below = n_ - k0 - wk;
    if (kind_ == Factorization::lu) {  // the interchanges of each panel first, then its unit L
      const ConstPanelMap L = read_panel(K, 0, buffer);
      apply_interchanges<S>(B, pivots_.data() + k0, wk, k0, 0);
      solve_left<Eigen::UnitLower, S>(L.block(k0, 0, wk, wk), B.middleRows(k0, wk), threads);
      subtract_product<S>(B.bottomRows(below), L.bottomRows(below), B.middleRows(k0, wk), threads);
    } else {
      const ConstPanelMap L = read_panel(K, k0, buffer);
      if (kind_ == Factorization::cholesky)
        solve_left<Eigen::Lower, S>(L.topRows(wk), B.middleRows(k0, wk), threads);
      else
        solve_left<Eigen::UnitLower, S>(L.topRows(wk), B.middleRows(k0, wk), threads);
      subtract_product<S>(B.bottomRows(below), L.bottomRows(below), B.middleRows(k0, wk), threads);
    }
  }
}

template <class S>
void DenseFactors<S>::divide_diagonal(MatrixOut<S> B, int threads) const {
  parallel_for(piece_count(n_, row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, n_ - i);
    B.middleRows(i, h) = diagonal_.segment(i, h).cwiseInverse().asDiagonal() * B.middleRows(i, h);
  });
}

template <class S>
void DenseFactors<S>::backward(MatrixOut<S> B, int threads) const {
  Matrix<S> buffer;
  for (Index K = panels() - 1; K >= 0; --K) {
    const Index k0 = first(K), wk = width(K), below = n_ - k0 - wk;
    if (kind_ == Factorization::lu) {  // U
      const ConstPanelMap U = read_panel(K, 0, buffer);
      solve_left<Eigen::Upper, S>(U.block(k0, 0, wk, wk), B.middleRows(k0, wk), threads);
      subtract_product<S>(B.topRows(k0), U.topRows(k0), B.middleRows(k0, wk), threads);
    } else {  // L^H for Cholesky, L^T for LDL^T
      const bool cholesky = kind_ == Factorization::cholesky;
      const ConstPanelMap L = read_panel(K, k0, buffer);
      subtract_adjoint_product<S>(B.middleRows(k0, wk), L.bottomRows(below), B.bottomRows(below), cholesky, threads);
      if (cholesky)
        solve_left_adjoint<false, S>(L.topRows(wk), B.middleRows(k0, wk), true, threads);
      else
        solve_left_adjoint<true, S>(L.topRows(wk), B.middleRows(k0, wk), false, threads);
    }
  }
}

template <class S>
void DenseFactors<S>::right(MatrixOut<S> X, int threads) const {
  // The transposed problem: (X U^-1)^T = U^-T X^T, (X L^-H)^H = L^-1 X^H and (X L^-T D^-1)^T = D^-1 L^-1 X^T.
  const bool cholesky = kind_ == Factorization::cholesky;
  Matrix<S> B = cholesky ? Matrix<S>(X.adjoint()) : Matrix<S>(X.transpose());
  if (kind_ == Factorization::lu) {
    Matrix<S> buffer;  // U^-T B by panels: B_K -= U[<K, K]^T B_<K, then B_K = U_KK^-T B_K
    for (Index K = 0; K < panels(); ++K) {
      const Index k0 = first(K), wk = width(K);
      const ConstPanelMap U = read_panel(K, 0, buffer);
      subtract_adjoint_product<S>(B.middleRows(k0, wk), U.topRows(k0), B.topRows(k0), false, threads);
      solve_left_adjoint_of_upper<S>(U.block(k0, 0, wk, wk), B.middleRows(k0, wk), false, threads);
    }
  } else {
    forward(B, threads);
    if (!cholesky) divide_diagonal(B, threads);
  }
  if (cholesky)
    X = B.adjoint();
  else
    X = B.transpose();
}

template <class S>
std::uint64_t DenseFactors<S>::memory() const {
  std::uint64_t bytes = storage_bytes(data_.rows(), data_.cols(), sizeof(S)) +
                        storage_bytes(static_cast<Index>(pivots_.size()), 1, sizeof(Index)) +
                        storage_bytes(diagonal_.size(), 1, sizeof(S));
  for (const Matrix<S>& panel : resident_) bytes += storage_bytes(panel.rows(), panel.cols(), sizeof(S));
  return bytes;
}

template <class S>
void DenseFactors<S>::save(std::ostream& out) const {
  write_integer(out, static_cast<std::int64_t>(FactorsTag::dense));
  write_integer(out, b_);
  write_integer(out, static_cast<std::int64_t>(pivots_.size()));
  for (const Index pivot : pivots_) write_integer(out, pivot);
  write_integer(out, diagonal_.size());
  write_raw(out, diagonal_.data(), storage_bytes(diagonal_.size(), 1, sizeof(S)));
  if (disk_)
    disk_->save(out, panel_bytes);
  else
    write_raw(out, data_.data(), storage_bytes(n_, n_, sizeof(S)));
}

template <class S>
DenseFactors<S>::DenseFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory)
    : kind_(info.factorization), n_(info.rows) {
  const char* where = "Decomposition::load";
  b_ = read_integer(in);
  const std::int64_t pivots = read_integer(in);
  if (b_ < 1 || pivots < 0 || pivots > n_) invalid_argument(std::string(where) + ": the file is damaged");
  pivots_.resize(static_cast<std::size_t>(pivots));
  for (Index& pivot : pivots_) pivot = read_integer(in);
  const std::int64_t diagonal = read_integer(in);
  if (diagonal < 0 || diagonal > n_) invalid_argument(std::string(where) + ": the file is damaged");
  diagonal_.resize(diagonal);
  read_raw(in, diagonal_.data(), storage_bytes(diagonal, 1, sizeof(S)));
  const std::uint64_t budget = read_budget(memory, where);
  const std::uint64_t bytes = storage_bytes(n_, n_, sizeof(S));
  if (n_ == 0 || !goes_out_of_core(memory, bytes, budget, where)) {
    data_.resize(n_, n_);
    read_raw(in, data_.data(), bytes);
    return;
  }
  disk_ = std::make_unique<DiskMatrix>(n_, n_, sizeof(S), memory.folder);
  disk_->load(in, panel_bytes);
  // As for a factorization: two working panels, and the first panels in RAM with the rest of the budget.
  const std::uint64_t panel = std::max<std::uint64_t>(1, storage_bytes(n_, b_, sizeof(S)));
  const std::uint64_t spare = budget > 2 * panel ? (budget - 2 * panel) / panel : 0;
  capacity_ = static_cast<std::size_t>(std::min<std::uint64_t>(spare, static_cast<std::uint64_t>(panels())));
  read_resident();
}

}  // namespace fe::detail
