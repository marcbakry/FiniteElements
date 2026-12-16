#pragma once
/// \file
/// The factors of a block matrix, by the right-looking block algorithm, without pivoting across blocks. For each k,
/// the diagonal block A_kk is factorised as a dense matrix (dense_factors.hpp, with its own pivoting for LU), the
/// blocks of its row and column are solved against its factors, and the blocks below and to the right receive the
/// products: A_ij -= A_ik A_kj. A zero block that receives a product becomes a dense block (the fill-in), and a block
/// of the user is built as a dense block first. Cholesky and LDL^T read and keep the lower blocks only.
///
/// LU: P_k A_kk = L_kk U_kk, U_kj = L_kk^-1 P_k A_kj and L_ik = A_ik U_kk^-1 for i, j > k. The solve is
/// y_k = L_kk^-1 P_k (b_k - sum over j < k of L_kj y_j), then x_k = U_kk^-1 (y_k - sum over j > k of U_kj x_j).
/// Cholesky: L_ik = A_ik L_kk^-H and A_ij -= L_ik L_jk^H. LDL^T: L_ik = A_ik L_kk^-T D_k^-1 and A_ij -= L_ik D_k L_jk^T.
///
/// Every block may be in RAM or on disk: the operations on a block on disk read it by panels of columns, or by slabs
/// of rows for the solves on the right, and write it back. The build reads its budget once: the fill-in goes on disk
/// when it does not fit with the blocks in RAM, and the rest of the budget sizes the panels.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/detail/dense_factors.hpp"

namespace fe::detail {

/// The columns of the panels of a block operation whose buffers hold `rows` rows each within `entries` entries, at
/// most `tile`.
inline Index piece_columns(Index rows, std::uint64_t entries, Index tile) {
  const std::uint64_t per_column = static_cast<std::uint64_t>(std::max<Index>(rows, 1));
  return std::max<Index>(1, std::min<Index>(tile, static_cast<Index>(std::min<std::uint64_t>(
                                                      entries / per_column, std::uint64_t(1) << 40))));
}

/// X <- L^-1 P X (the forward part of the factors f), by panels of columns of X.
template <class S>
void forward_on_block(const DenseFactors<S>& f, DenseMatrix<S>& X, std::uint64_t entries, Index tile, int threads) {
  if (X.in_core()) {
    f.forward(X.matrix(), threads);
    return;
  }
  const Index width = piece_columns(X.rows(), entries, tile);
  Matrix<S> panel;
  for (Index j = 0; j < X.cols(); j += width) {
    panel.resize(X.rows(), std::min(width, X.cols() - j));
    X.read(0, j, panel);
    f.forward(panel, threads);
    DenseAccess<S>::write(X, 0, j, panel);
  }
}

/// X <- X U^-1 (LU), X L^-H (Cholesky) or X L^-T D^-1 (LDL^T), by slabs of rows of X (the solve on the right makes a
/// transposed copy of each slab).
template <class S>
void right_on_block(const DenseFactors<S>& f, DenseMatrix<S>& X, std::uint64_t entries, int threads) {
  const Index height = piece_columns(2 * X.cols(), entries, std::max<Index>(X.rows(), 1));
  Matrix<S> slab;
  for (Index i = 0; i < X.rows(); i += height) {
    const Index h = std::min(height, X.rows() - i);
    if (X.in_core()) {
      f.right(X.matrix().middleRows(i, h), threads);
    } else {
      slab.resize(h, X.cols());
      X.read(i, 0, slab);
      f.right(slab, threads);
      DenseAccess<S>::write(X, i, 0, slab);
    }
  }
}

/// How the second factor of a block product is taken.
enum class BlockOp { none, adjoint, transpose };

/// C -= A diag(d) op(B), with B of size q x p (none) or p x q (adjoint, transpose), A of size m x q and d of q entries
/// or null. All three in RAM without d: one parallel product. Otherwise by panels of columns of C, and of A when it is
/// on disk, within `entries` entries of buffers.
template <class S>
void subtract_block_product(DenseMatrix<S>& C, const DenseMatrix<S>& A, const DenseMatrix<S>& B, BlockOp op,
                            const S* d, std::uint64_t entries, Index tile, int threads) {
  const Index m = C.rows(), p = C.cols(), q = A.cols();
  if (m == 0 || p == 0 || q == 0) return;
  if (C.in_core() && A.in_core() && B.in_core() && !d) {
    if (op == BlockOp::none)
      subtract_product<S>(C.matrix(), A.matrix(), B.matrix(), threads);
    else
      subtract_product_adjoint<S>(C.matrix(), A.matrix(), B.matrix(), op == BlockOp::adjoint, threads);
    return;
  }
  const Index width = piece_columns(2 * m + q, entries, tile);
  Matrix<S> c_panel, b_panel, b_rows, a_panel;
  for (Index j = 0; j < p; j += width) {
    const Index w = std::min(width, p - j);
    if (op == BlockOp::none) {
      b_panel.resize(q, w);
      B.read(0, j, b_panel);
    } else {
      b_rows.resize(w, q);
      B.read(j, 0, b_rows);
      if (op == BlockOp::adjoint)
        b_panel = b_rows.adjoint();
      else
        b_panel = b_rows.transpose();
    }
    if (d) b_panel = Eigen::Map<const Vector<S>>(d, q).asDiagonal() * b_panel;
    const auto update = [&](DenseRef<S> target) {
      if (A.in_core()) {
        subtract_product<S>(target, A.matrix(), b_panel, threads);
        return;
      }
      for (Index t = 0; t < q; t += width) {
        const Index tw = std::min(width, q - t);
        a_panel.resize(m, tw);
        A.read(0, t, a_panel);
        subtract_product<S>(target, a_panel, b_panel.middleRows(t, tw), threads);
      }
    };
    if (C.in_core()) {
      update(C.matrix().middleCols(j, w));
    } else {
      c_panel.resize(m, w);
      C.read(0, j, c_panel);
      update(c_panel);
      DenseAccess<S>::write(C, 0, j, c_panel);
    }
  }
}

/// Y -= op(A) X, op the adjoint (conjugate) or the transpose, with A in RAM or on disk (read by panels of columns).
template <class S>
void subtract_adjoint_block(const DenseMatrix<S>& A, bool conjugate, Eigen::Ref<const Matrix<S>> X, MatrixOut<S> Y,
                            int threads) {
  if (A.in_core()) {
    subtract_adjoint_product<S>(Y, A.matrix(), X, conjugate, threads);
    return;
  }
  const Index width = panel_width(A.rows(), sizeof(S), std::max<Index>(A.cols(), 1));
  Matrix<S> panel;
  for (Index j = 0; j < A.cols(); j += width) {
    const Index w = std::min(width, A.cols() - j);
    panel.resize(A.rows(), w);
    A.read(0, j, panel);
    subtract_adjoint_product<S>(Y.middleRows(j, w), panel, X, conjugate, threads);
  }
}

template <class S>
class BlockFactors final : public Factors<S> {
 public:
  /// Takes the blocks of A (which becomes empty) and factorises them in place.
  BlockFactors(BlockMatrix<S>&& A, Factorization kind, const MatrixOptions& options);
  /// Reads factors written by save(), after the header and the tag.
  BlockFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory);

  void solve(MatrixOut<S> B, int threads) const override;
  void save(std::ostream& out) const override;

 private:
  std::size_t at(int i, int j) const { return static_cast<std::size_t>(i) * static_cast<std::size_t>(n_) + j; }
  bool used(int i, int j) const { return kind_ == Factorization::lu || i >= j; }
  void factor(int threads);
  /// The block (i, j), created as a zero dense block if it is zero.
  DenseMatrix<S>& target(int i, int j);

  Factorization kind_ = Factorization::lu;
  int n_ = 0;
  std::vector<Index> sizes_, offsets_;
  std::vector<std::unique_ptr<DenseFactors<S>>> diagonal_;
  std::vector<DenseMatrix<S>> blocks_;  ///< n x n, the off-diagonal blocks of L (and of U for LU)
  std::vector<char> nonzero_;           ///< n x n: the block holds entries
  // The plan of the build
  bool disk_ = false;          ///< where the fill-in goes
  std::filesystem::path folder_;
  std::uint64_t entries_ = 0;  ///< entries of the buffers of the operations on blocks on disk
  Index tile_ = 1;
  MatrixOptions diagonal_options_;  ///< for the dense factors of the diagonal blocks
};

template <class S>
BlockFactors<S>::BlockFactors(BlockMatrix<S>&& A, Factorization kind, const MatrixOptions& options) : kind_(kind) {
  const char* where = "Decomposition";
  const int threads = worker_count(options.threads, where);
  if (options.tile < 1)
    invalid_argument(std::string(where) + ": MatrixOptions::tile must be positive, not " + std::to_string(options.tile));
  bool square = A.block_rows() == A.block_cols();
  for (int k = 0; square && k < A.block_rows(); ++k) square = A.row_size(k) == A.col_size(k);
  if (!square)
    invalid_argument(std::string(where) + ": the block matrix must have square diagonal blocks (the same sizes for "
                                          "its row and column blocks)");
  n_ = A.block_rows();
  sizes_.resize(static_cast<std::size_t>(n_));
  for (int k = 0; k < n_; ++k) sizes_[static_cast<std::size_t>(k)] = A.row_size(k);
  offsets_ = block_offsets(sizes_, where);
  for (int k = 0; k < n_; ++k)
    if (A.format(k, k) == Format::zero)
      throw std::runtime_error("fe: Decomposition: the diagonal block " + std::to_string(k) +
                               " is zero, and the block decomposition does not pivot across blocks; order the blocks "
                               "so that the diagonal blocks are invertible");
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j)
      if (A.format(i, j) == Format::hierarchical)
        invalid_argument(std::string(where) + ": the block (" + std::to_string(i) + ", " + std::to_string(j) +
                         ") is hierarchical, and the hierarchical blocks have no decomposition yet");

  // The pattern of the factors: the blocks used, and the fill-in of the zero blocks.
  nonzero_.assign(static_cast<std::size_t>(n_) * n_, 0);
  std::uint64_t in_ram = 0, created = 0;
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j)
      if (used(i, j) && A.format(i, j) != Format::zero) {
        nonzero_[at(i, j)] = 1;
        if (A.format(i, j) == Format::dense)
          in_ram += DenseAccess<S>::memory(A.dense(i, j));
        else
          created += storage_bytes(sizes_[static_cast<std::size_t>(i)], sizes_[static_cast<std::size_t>(j)], sizeof(S));
      }
  for (int k = 0; k < n_; ++k)
    for (int i = k + 1; i < n_; ++i)
      for (int j = k + 1; j < n_; ++j)
        if (used(i, j) && !nonzero_[at(i, j)] && nonzero_[at(i, k)] &&
            nonzero_[kind_ == Factorization::lu ? at(k, j) : at(j, k)]) {
          nonzero_[at(i, j)] = 1;
          created += storage_bytes(sizes_[static_cast<std::size_t>(i)], sizes_[static_cast<std::size_t>(j)], sizeof(S));
        }

  // The budget, read once: the new blocks go on disk when they do not fit with the blocks in RAM; the rest sizes the
  // buffers and the panels of the diagonal blocks on disk.
  const std::uint64_t budget = read_budget(options.memory, where);
  disk_ = created > 0 && goes_out_of_core(options.memory, in_ram + created, budget, where);
  folder_ = options.memory.folder;
  const std::uint64_t held = in_ram + (disk_ ? 0 : created);
  const std::uint64_t spare = budget > held ? budget - held : 0;
  entries_ = std::max<std::uint64_t>(spare / sizeof(S), std::uint64_t(1) << 16);
  tile_ = options.tile;
  diagonal_options_ = options;
  diagonal_options_.memory.budget = std::max<std::uint64_t>(spare, 1);

  // The blocks: those in use are taken, the blocks of the user built as dense blocks, the others released.
  blocks_.resize(static_cast<std::size_t>(n_) * n_);
  MatrixOptions build = options;
  build.memory = decided(options.memory, disk_);
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j) {
      auto& block = BlockAccess<S>::block(A, i, j);
      if (used(i, j) && block.format == Format::dense)
        blocks_[at(i, j)] = std::move(block.dense);
      else if (used(i, j) && block.format == Format::user)
        blocks_[at(i, j)] = DenseMatrix<S>(*block.user, build);
    }
  A = BlockMatrix<S>();
  factor(threads);
}

template <class S>
DenseMatrix<S>& BlockFactors<S>::target(int i, int j) {
  DenseMatrix<S>& block = blocks_[at(i, j)];
  if (block.rows() == 0 && block.cols() == 0)
    block = DenseAccess<S>::zeros(sizes_[static_cast<std::size_t>(i)], sizes_[static_cast<std::size_t>(j)], disk_,
                                  folder_);
  return block;
}

template <class S>
void BlockFactors<S>::factor(int threads) {
  diagonal_.resize(static_cast<std::size_t>(n_));
  for (int k = 0; k < n_; ++k) {
    diagonal_[static_cast<std::size_t>(k)] =
        std::make_unique<DenseFactors<S>>(std::move(blocks_[at(k, k)]), kind_, diagonal_options_);
    const DenseFactors<S>& f = *diagonal_[static_cast<std::size_t>(k)];
    if (kind_ == Factorization::lu)
      for (int j = k + 1; j < n_; ++j)
        if (nonzero_[at(k, j)]) forward_on_block<S>(f, blocks_[at(k, j)], entries_, tile_, threads);
    for (int i = k + 1; i < n_; ++i)
      if (nonzero_[at(i, k)]) right_on_block<S>(f, blocks_[at(i, k)], entries_, threads);
    for (int i = k + 1; i < n_; ++i) {
      if (!nonzero_[at(i, k)]) continue;
      for (int j = k + 1; j < n_; ++j) {
        if (kind_ == Factorization::lu) {
          if (nonzero_[at(k, j)])
            subtract_block_product<S>(target(i, j), blocks_[at(i, k)], blocks_[at(k, j)], BlockOp::none, nullptr,
                                      entries_, tile_, threads);
        } else if (j <= i && nonzero_[at(j, k)]) {
          const bool cholesky = kind_ == Factorization::cholesky;
          subtract_block_product<S>(target(i, j), blocks_[at(i, k)], blocks_[at(j, k)],
                                    cholesky ? BlockOp::adjoint : BlockOp::transpose,
                                    cholesky ? nullptr : f.diagonal().data(), entries_, tile_, threads);
        }
      }
    }
  }
}

template <class S>
void BlockFactors<S>::solve(MatrixOut<S> B, int threads) const {
  const auto part = [&](int k) {
    return B.middleRows(offsets_[static_cast<std::size_t>(k)], sizes_[static_cast<std::size_t>(k)]);
  };
  for (int k = 0; k < n_; ++k) {  // L, the diagonal blocks with their interchanges
    for (int j = 0; j < k; ++j)
      if (nonzero_[at(k, j)]) blocks_[at(k, j)].multiply(S(-1), part(j), S(1), part(k), threads);
    diagonal_[static_cast<std::size_t>(k)]->forward(part(k), threads);
  }
  if (kind_ == Factorization::ldlt)
    for (int k = 0; k < n_; ++k) diagonal_[static_cast<std::size_t>(k)]->divide_diagonal(part(k), threads);
  for (int k = n_ - 1; k >= 0; --k) {  // U for LU; L^H or L^T for Cholesky and LDL^T
    for (int j = k + 1; j < n_; ++j) {
      if (kind_ == Factorization::lu) {
        if (nonzero_[at(k, j)]) blocks_[at(k, j)].multiply(S(-1), part(j), S(1), part(k), threads);
      } else if (nonzero_[at(j, k)]) {
        subtract_adjoint_block<S>(blocks_[at(j, k)], kind_ == Factorization::cholesky, part(j), part(k), threads);
      }
    }
    diagonal_[static_cast<std::size_t>(k)]->backward(part(k), threads);
  }
}

template <class S>
void BlockFactors<S>::save(std::ostream& out) const {
  write_integer(out, static_cast<std::int64_t>(FactorsTag::block));
  write_integer(out, n_);
  for (const Index size : sizes_) write_integer(out, size);
  for (const char flag : nonzero_) write_integer(out, flag);
  for (const auto& f : diagonal_) f->save(out);
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j)
      if (i != j && nonzero_[at(i, j)]) DenseAccess<S>::save(blocks_[at(i, j)], out);
}

template <class S>
BlockFactors<S>::BlockFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory)
    : kind_(info.factorization) {
  const char* where = "Decomposition::load";
  const std::int64_t n = read_integer(in);
  if (n < 0 || n > info.rows + 1) invalid_argument(std::string(where) + ": the file is damaged");
  n_ = static_cast<int>(n);
  sizes_.resize(static_cast<std::size_t>(n_));
  for (Index& size : sizes_) size = read_integer(in);
  offsets_ = block_offsets(sizes_, where);
  if (offsets_.back() != info.rows) invalid_argument(std::string(where) + ": the file is damaged");
  nonzero_.resize(static_cast<std::size_t>(n_) * n_);
  for (char& flag : nonzero_) flag = static_cast<char>(read_integer(in) != 0);
  // The budget, read once: everything on disk when the factors do not fit in it.
  std::uint64_t bytes = 0;
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j)
      if (i == j || nonzero_[at(i, j)])
        bytes += storage_bytes(sizes_[static_cast<std::size_t>(i)], sizes_[static_cast<std::size_t>(j)], sizeof(S));
  const std::uint64_t budget = read_budget(memory, where);
  disk_ = bytes > 0 && goes_out_of_core(memory, bytes, budget, where);
  MemoryOptions diagonal_memory = decided(memory, disk_);
  if (disk_) diagonal_memory.budget = 1;  // no resident panel: the budget is that of the whole decomposition
  diagonal_.resize(static_cast<std::size_t>(n_));
  for (int k = 0; k < n_; ++k) {
    if (static_cast<FactorsTag>(read_integer(in)) != FactorsTag::dense)
      invalid_argument(std::string(where) + ": the file is damaged");
    FileInfo block = info;
    block.rows = block.cols = sizes_[static_cast<std::size_t>(k)];
    diagonal_[static_cast<std::size_t>(k)] = std::make_unique<DenseFactors<S>>(in, block, diagonal_memory);
  }
  blocks_.resize(static_cast<std::size_t>(n_) * n_);
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j)
      if (i != j && nonzero_[at(i, j)])
        blocks_[at(i, j)] = DenseAccess<S>::load(in, sizes_[static_cast<std::size_t>(i)],
                                                 sizes_[static_cast<std::size_t>(j)], disk_, memory.folder);
}

}  // namespace fe::detail
