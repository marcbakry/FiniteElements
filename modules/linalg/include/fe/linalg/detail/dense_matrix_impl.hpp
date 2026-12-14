#pragma once
/// \file
/// Implementation of DenseMatrix and of its sum.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/file_format.hpp"
#include "fe/linalg/detail/threads.hpp"

namespace fe {
namespace detail {

/// The blocks that a build asks a generator for, in RAM: 256 x 256.
constexpr Index build_block = 256;

/// The bytes of the panels of the out-of-core products, sums, copies and files.
constexpr std::uint64_t panel_bytes = std::uint64_t(64) << 20;

/// The columns of a panel of `rows` rows of entries of `entry` bytes within panel_bytes (at least one).
inline Index panel_width(Index rows, std::size_t entry, Index cols) {
  const std::uint64_t column = std::max<std::uint64_t>(1, storage_bytes(rows, 1, entry));
  return std::max<Index>(1, std::min<Index>(cols, static_cast<Index>(panel_bytes / column)));
}

/// Fills `out` with the block of the generator's matrix that starts at (row, col), by blocks of build_block x
/// build_block computed on `threads` threads.
template <class S>
void fill_from_generator(const MatrixGenerator<S>& generator, Index row, Index col, MatrixOut<S> out, int threads) {
  const Index h = out.rows(), w = out.cols();
  if (h <= 0 || w <= 0) return;
  const Index pieces_down = piece_count(h, build_block), pieces_across = piece_count(w, build_block);
  parallel_for(pieces_down * pieces_across, threads, [&](Index t) {
    const Index i = (t % pieces_down) * build_block, j = (t / pieces_down) * build_block;
    const Index bh = std::min(build_block, h - i), bw = std::min(build_block, w - j);
    const IndexVector rows = IndexVector::LinSpaced(bh, row + i, row + i + bh - 1);
    const IndexVector cols = IndexVector::LinSpaced(bw, col + j, col + j + bw - 1);
    generator.entries(rows, cols, out.block(i, j, bh, bw));
  });
}

/// Y = beta Y on `threads` threads (Y set to zero, without being read, when beta = 0).
template <class S>
void scale_rows(MatrixOut<S> Y, S beta, int threads) {
  if (beta == S(1)) return;
  parallel_for(piece_count(Y.rows(), row_piece), threads, [&](Index p) {
    const Index i = p * row_piece, h = std::min(row_piece, Y.rows() - i);
    if (beta == S(0))
      Y.middleRows(i, h).setZero();
    else
      Y.middleRows(i, h) *= beta;
  });
}

}  // namespace detail

template <class S>
DenseMatrix<S>::DenseMatrix(Index rows, Index cols, const MemoryOptions& memory) : rows_(rows), cols_(cols) {
  const char* where = "DenseMatrix";
  detail::check_sizes(rows, cols, where);
  const std::uint64_t budget = detail::read_budget(memory, where);
  const std::uint64_t bytes = detail::storage_bytes(rows, cols, sizeof(S));
  if (!detail::no_entries(rows, cols) && detail::goes_out_of_core(memory, bytes, budget, where))
    disk_ = std::make_unique<detail::DiskMatrix>(rows, cols, sizeof(S), memory.folder);
  else
    data_ = Matrix<S>::Zero(rows, cols);
}

template <class S>
DenseMatrix<S>::DenseMatrix(Matrix<S>&& matrix) : rows_(matrix.rows()), cols_(matrix.cols()), data_(std::move(matrix)) {}

template <class S>
DenseMatrix<S>::DenseMatrix(const MatrixGenerator<S>& generator, const MatrixOptions& options)
    : rows_(generator.rows()), cols_(generator.cols()) {
  const char* where = "DenseMatrix";
  const int threads = detail::worker_count(options.threads, where);
  if (options.tile < 1)
    detail::invalid_argument(std::string(where) + ": MatrixOptions::tile must be positive, not " +
                             std::to_string(options.tile));
  detail::check_sizes(rows_, cols_, where);
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  const std::uint64_t bytes = detail::storage_bytes(rows_, cols_, sizeof(S));
  if (detail::no_entries(rows_, cols_) || !detail::goes_out_of_core(options.memory, bytes, budget, where)) {
    data_.resize(rows_, cols_);
    detail::fill_from_generator<S>(generator, 0, 0, data_, threads);
    return;
  }
  disk_ = std::make_unique<detail::DiskMatrix>(rows_, cols_, sizeof(S), options.memory.folder);
  const Index tile = options.tile;
  Matrix<S> block;
  for (Index j = 0; j < cols_; j += tile)
    for (Index i = 0; i < rows_; i += tile) {
      const Index h = std::min(tile, rows_ - i), w = std::min(tile, cols_ - j);
      block.resize(h, w);
      detail::fill_from_generator<S>(generator, i, j, block, threads);
      disk_->write(i, j, h, w, block.data(), h);
    }
}

template <class S>
DenseMatrix<S> DenseMatrix<S>::copy(const MemoryOptions& memory) const {
  const char* where = "DenseMatrix::copy";
  const std::uint64_t budget = detail::read_budget(memory, where);
  const std::uint64_t bytes = detail::storage_bytes(rows_, cols_, sizeof(S));
  DenseMatrix result;
  result.rows_ = rows_;
  result.cols_ = cols_;
  if (detail::no_entries(rows_, cols_) || !detail::goes_out_of_core(memory, bytes, budget, where)) {
    if (in_core()) {
      result.data_ = data_;
    } else {
      result.data_.resize(rows_, cols_);
      disk_->read(0, 0, rows_, cols_, result.data_.data(), rows_);
    }
    return result;
  }
  result.disk_ = std::make_unique<detail::DiskMatrix>(rows_, cols_, sizeof(S), memory.folder);
  if (in_core()) {
    result.disk_->write(0, 0, rows_, cols_, data_.data(), rows_);
  } else {
    const Index width = panel_columns();
    Matrix<S> panel(rows_, width);
    for (Index j = 0; j < cols_; j += width) {
      const Index w = std::min(width, cols_ - j);
      disk_->read(0, j, rows_, w, panel.data(), rows_);
      result.disk_->write(0, j, rows_, w, panel.data(), rows_);
    }
  }
  return result;
}

template <class S>
Eigen::Map<Matrix<S>> DenseMatrix<S>::matrix() {
  if (disk_)
    detail::invalid_argument("DenseMatrix::matrix: the " + detail::size_text(rows_, cols_) +
                             " matrix is out of core; read, add and multiply work in both cases");
  return Eigen::Map<Matrix<S>>(data_.data(), rows_, cols_);
}

template <class S>
Eigen::Map<const Matrix<S>> DenseMatrix<S>::matrix() const {
  if (disk_)
    detail::invalid_argument("DenseMatrix::matrix: the " + detail::size_text(rows_, cols_) +
                             " matrix is out of core; read, add and multiply work in both cases");
  return Eigen::Map<const Matrix<S>>(data_.data(), rows_, cols_);
}

template <class S>
Index DenseMatrix<S>::panel_columns() const {
  return detail::panel_width(rows_, sizeof(S), std::max<Index>(cols_, 1));
}

template <class S>
void DenseMatrix<S>::check_block(Index row, Index col, Index h, Index w, const char* where) const {
  if (row < 0 || col < 0 || row + h > rows_ || col + w > cols_)
    detail::invalid_argument(std::string(where) + ": the " + detail::size_text(h, w) + " block at (" +
                             std::to_string(row) + ", " + std::to_string(col) + ") is not inside the " +
                             detail::size_text(rows_, cols_) + " matrix");
}

template <class S>
void DenseMatrix<S>::read(Index row, Index col, MatrixOut<S> block) const {
  check_block(row, col, block.rows(), block.cols(), "DenseMatrix::read");
  if (block.size() == 0) return;
  if (in_core())
    block = data_.block(row, col, block.rows(), block.cols());
  else
    disk_->read(row, col, block.rows(), block.cols(), block.data(), block.outerStride());
}

template <class S>
void DenseMatrix<S>::add(Index row, Index col, Eigen::Ref<const Matrix<S>> block) {
  check_block(row, col, block.rows(), block.cols(), "DenseMatrix::add");
  if (block.size() == 0) return;
  if (in_core()) {
    data_.block(row, col, block.rows(), block.cols()) += block;
    return;
  }
  Matrix<S> current(block.rows(), block.cols());
  disk_->read(row, col, block.rows(), block.cols(), current.data(), block.rows());
  current += block;
  disk_->write(row, col, block.rows(), block.cols(), current.data(), block.rows());
}

template <class S>
void DenseMatrix<S>::multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads) const {
  const char* where = "DenseMatrix::multiply";
  const int count = detail::worker_count(threads, where);
  if (X.rows() != cols_ || Y.rows() != rows_ || X.cols() != Y.cols())
    detail::invalid_argument(std::string(where) + ": X is " + detail::size_text(X.rows(), X.cols()) + " and Y is " +
                             detail::size_text(Y.rows(), Y.cols()) + " for a " + detail::size_text(rows_, cols_) +
                             " matrix");
  if (detail::views_overlap(X, Y)) detail::invalid_argument(std::string(where) + ": X and Y overlap");
  const Index pieces = detail::piece_count(rows_, detail::row_piece);
  if (in_core()) {
    detail::parallel_for(pieces, count, [&](Index p) {
      const Index i = p * detail::row_piece, h = std::min(detail::row_piece, rows_ - i);
      auto y = Y.middleRows(i, h);
      if (beta == S(0)) {
        y.noalias() = alpha * data_.middleRows(i, h) * X;
      } else {
        y *= beta;
        y.noalias() += alpha * data_.middleRows(i, h) * X;
      }
    });
    return;
  }
  detail::scale_rows<S>(Y, beta, count);
  const Index width = panel_columns();
  Matrix<S> panel(rows_, std::min(width, cols_));
  for (Index j = 0; j < cols_; j += width) {
    const Index w = std::min(width, cols_ - j);
    disk_->read(0, j, rows_, w, panel.data(), rows_);
    detail::parallel_for(pieces, count, [&](Index p) {
      const Index i = p * detail::row_piece, h = std::min(detail::row_piece, rows_ - i);
      Y.middleRows(i, h).noalias() += alpha * panel.block(i, 0, h, w) * X.middleRows(j, w);
    });
  }
}

template <class S>
void DenseMatrix<S>::save(const std::filesystem::path& file) const {
  const char* where = "DenseMatrix::save";
  std::ofstream out = detail::open_output(file, where);
  FileInfo info;
  info.kind = StoredKind::dense;
  info.scalar = detail::scalar_kind<S>();
  info.rows = rows_;
  info.cols = cols_;
  detail::write_header(out, info);
  detail::DenseAccess<S>::save(*this, out);
  detail::check_written(out, file, where);
}

template <class S>
DenseMatrix<S> DenseMatrix<S>::load(const std::filesystem::path& file, const MemoryOptions& memory) {
  const char* where = "DenseMatrix::load";
  std::ifstream in = detail::open_input(file, where);
  const FileInfo info = detail::read_header(in, file, StoredKind::dense, detail::scalar_kind<S>(), where);
  detail::check_sizes(info.rows, info.cols, where);
  const std::uint64_t budget = detail::read_budget(memory, where);
  const std::uint64_t bytes = detail::storage_bytes(info.rows, info.cols, sizeof(S));
  const bool disk =
      !detail::no_entries(info.rows, info.cols) && detail::goes_out_of_core(memory, bytes, budget, where);
  return detail::DenseAccess<S>::load(in, info.rows, info.cols, disk, memory.folder);
}

namespace detail {

/// What the block matrices and decompositions need from a dense matrix besides its public members.
template <class S>
struct DenseAccess {
  /// A rows x cols matrix of zeros, on disk in `folder` or in RAM, as the caller's build decided.
  static DenseMatrix<S> zeros(Index rows, Index cols, bool disk, const std::filesystem::path& folder) {
    DenseMatrix<S> result;
    result.rows_ = rows;
    result.cols_ = cols;
    if (disk && !no_entries(rows, cols))
      result.disk_ = std::make_unique<DiskMatrix>(rows, cols, sizeof(S), folder);
    else
      result.data_ = Matrix<S>::Zero(rows, cols);
    return result;
  }
  /// Writes `block` at (row, col), whatever the residence.
  static void write(DenseMatrix<S>& A, Index row, Index col, Eigen::Ref<const Matrix<S>> block) {
    A.check_block(row, col, block.rows(), block.cols(), "DenseMatrix: write");
    if (block.size() == 0) return;
    if (A.in_core())
      A.data_.block(row, col, block.rows(), block.cols()) = block;
    else
      A.disk_->write(row, col, block.rows(), block.cols(), block.data(), block.outerStride());
  }
  /// A copy of A, on disk in `folder` or in RAM, as the caller's build decided.
  static DenseMatrix<S> copy(const DenseMatrix<S>& A, bool disk, const std::filesystem::path& folder) {
    if (!disk && A.in_core()) {
      DenseMatrix<S> result;
      result.rows_ = A.rows_;
      result.cols_ = A.cols_;
      result.data_ = A.data_;
      return result;
    }
    DenseMatrix<S> result = zeros(A.rows_, A.cols_, disk, folder);
    const Index width = A.panel_columns();
    Matrix<S> panel;
    for (Index j = 0; j < A.cols_; j += width) {
      const Index w = std::min(width, A.cols_ - j);
      panel.resize(A.rows_, w);
      A.read(0, j, panel);
      write(result, 0, j, panel);
    }
    return result;
  }
  /// The bytes of the matrix in RAM (0 on disk).
  static std::uint64_t memory(const DenseMatrix<S>& A) {
    return A.in_core() ? storage_bytes(A.rows_, A.cols_, sizeof(S)) : 0;
  }
  /// The data of a matrix to a stream, column-major, and back into a matrix in RAM or on disk.
  static void save(const DenseMatrix<S>& A, std::ostream& out) {
    if (A.in_core())
      write_raw(out, A.data_.data(), storage_bytes(A.rows_, A.cols_, sizeof(S)));
    else
      A.disk_->save(out, panel_bytes);
  }
  static DenseMatrix<S> load(std::istream& in, Index rows, Index cols, bool disk, const std::filesystem::path& folder) {
    DenseMatrix<S> result = zeros(rows, cols, disk, folder);
    if (result.in_core())
      read_raw(in, result.data_.data(), storage_bytes(rows, cols, sizeof(S)));
    else
      result.disk_->load(in, panel_bytes);
    return result;
  }
};

}  // namespace detail

template <class S>
void add(detail::undeduced_t<S> alpha, const DenseMatrix<S>& B, DenseMatrix<S>& A, const MatrixOptions& options) {
  const char* where = "add";
  const int threads = detail::worker_count(options.threads, where);
  if (A.rows() != B.rows() || A.cols() != B.cols())
    detail::invalid_argument(std::string(where) + ": A is " + detail::size_text(A.rows(), A.cols()) + " and B is " +
                             detail::size_text(B.rows(), B.cols()));
  const Index rows = A.rows(), cols = A.cols();
  if (A.in_core() && B.in_core()) {
    auto a = A.matrix();
    const auto b = B.matrix();
    detail::parallel_for(detail::piece_count(rows, detail::row_piece), threads, [&](Index p) {
      const Index i = p * detail::row_piece, h = std::min(detail::row_piece, rows - i);
      a.middleRows(i, h) += alpha * b.middleRows(i, h);
    });
    return;
  }
  // By panels of columns: one of them, at least, is on disk.
  const Index width = detail::panel_width(rows, sizeof(S), std::max<Index>(cols, 1));
  Matrix<S> panel;
  for (Index j = 0; j < cols; j += width) {
    const Index w = std::min(width, cols - j);
    panel.resize(rows, w);
    B.read(0, j, panel);
    panel *= alpha;
    A.add(0, j, panel);
  }
}

}  // namespace fe
