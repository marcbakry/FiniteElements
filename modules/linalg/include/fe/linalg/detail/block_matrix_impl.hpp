#pragma once
/// \file
/// Implementation of BlockMatrix and of its sum.

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/file_format.hpp"
#include "fe/linalg/detail/threads.hpp"

namespace fe {
namespace detail {

/// Memory options that put a build's storage where the build decided, without reading a budget again: on disk, or in
/// RAM whatever its size.
inline MemoryOptions decided(const MemoryOptions& memory, bool disk) {
  MemoryOptions forced = memory;
  forced.residence = disk ? Residence::out_of_core : Residence::in_core;
  forced.budget = std::numeric_limits<std::uint64_t>::max();
  return forced;
}

/// The offsets of blocks of the given sizes: sizes.size() + 1 entries, the last one the total.
inline std::vector<Index> block_offsets(const std::vector<Index>& sizes, const char* where) {
  std::vector<Index> offsets(sizes.size() + 1, 0);
  for (std::size_t k = 0; k < sizes.size(); ++k) {
    if (sizes[k] < 0) invalid_argument(std::string(where) + ": negative block size " + std::to_string(sizes[k]));
    offsets[k + 1] = offsets[k] + sizes[k];
  }
  return offsets;
}

/// What the sum and the decompositions need from a block matrix besides its public members.
template <class S>
struct BlockAccess {
  static typename BlockMatrix<S>::Block& block(BlockMatrix<S>& A, int r, int c) { return A.block(r, c); }
  static const typename BlockMatrix<S>::Block& block(const BlockMatrix<S>& A, int r, int c) { return A.block(r, c); }
  /// The bytes of the blocks in RAM.
  static std::uint64_t memory(const BlockMatrix<S>& A) {
    std::uint64_t bytes = 0;
    for (const auto& b : A.blocks_)
      if (b.format == Format::hierarchical ? b.hierarchical.in_core() : b.dense.in_core()) bytes += b.bytes();
    return bytes;
  }
};

}  // namespace detail

template <class S>
BlockMatrix<S>::BlockMatrix(std::vector<Index> row_sizes, std::vector<Index> col_sizes)
    : row_sizes_(std::move(row_sizes)), col_sizes_(std::move(col_sizes)) {
  row_offsets_ = detail::block_offsets(row_sizes_, "BlockMatrix");
  col_offsets_ = detail::block_offsets(col_sizes_, "BlockMatrix");
  blocks_.resize(row_sizes_.size() * col_sizes_.size());
}

template <class S>
std::size_t BlockMatrix<S>::index(int r, int c, const char* where) const {
  if (r < 0 || r >= block_rows() || c < 0 || c >= block_cols())
    detail::invalid_argument(std::string(where) + ": no block (" + std::to_string(r) + ", " + std::to_string(c) +
                             ") in a grid of " + detail::size_text(block_rows(), block_cols()) + " blocks");
  return static_cast<std::size_t>(r) * col_sizes_.size() + static_cast<std::size_t>(c);
}

template <class S>
Index BlockMatrix<S>::row_offset(int r) const {
  check_row(r, "BlockMatrix::row_offset");
  return row_offsets_[static_cast<std::size_t>(r)];
}

template <class S>
Index BlockMatrix<S>::row_size(int r) const {
  check_row(r, "BlockMatrix::row_size");
  return row_sizes_[static_cast<std::size_t>(r)];
}

template <class S>
Index BlockMatrix<S>::col_offset(int c) const {
  check_col(c, "BlockMatrix::col_offset");
  return col_offsets_[static_cast<std::size_t>(c)];
}

template <class S>
Index BlockMatrix<S>::col_size(int c) const {
  check_col(c, "BlockMatrix::col_size");
  return col_sizes_[static_cast<std::size_t>(c)];
}

template <class S>
void BlockMatrix<S>::check_row(int r, const char* where) const {
  if (r < 0 || r >= block_rows())
    detail::invalid_argument(std::string(where) + ": no row block " + std::to_string(r) + " among " +
                             std::to_string(block_rows()));
}

template <class S>
void BlockMatrix<S>::check_col(int c, const char* where) const {
  if (c < 0 || c >= block_cols())
    detail::invalid_argument(std::string(where) + ": no column block " + std::to_string(c) + " among " +
                             std::to_string(block_cols()));
}

template <class S>
Format BlockMatrix<S>::format(int r, int c) const {
  return blocks_[index(r, c, "BlockMatrix::format")].format;
}

template <class S>
typename BlockMatrix<S>::Block& BlockMatrix<S>::emptied(int r, int c, Index rows, Index cols) {
  Block& b = blocks_[index(r, c, "BlockMatrix::put")];
  if (rows != row_sizes_[static_cast<std::size_t>(r)] || cols != col_sizes_[static_cast<std::size_t>(c)])
    detail::invalid_argument("BlockMatrix::put: a " + detail::size_text(rows, cols) + " matrix for the block (" +
                             std::to_string(r) + ", " + std::to_string(c) + ") of " +
                             detail::size_text(row_sizes_[static_cast<std::size_t>(r)],
                                               col_sizes_[static_cast<std::size_t>(c)]));
  b = Block();
  return b;
}

template <class S>
void BlockMatrix<S>::put(int r, int c, DenseMatrix<S>&& dense) {
  Block& b = emptied(r, c, dense.rows(), dense.cols());
  b.dense = std::move(dense);
  b.format = Format::dense;
}

template <class S>
void BlockMatrix<S>::put(int r, int c, HMatrix<S>&& hierarchical) {
  Block& b = emptied(r, c, hierarchical.rows(), hierarchical.cols());
  b.hierarchical = std::move(hierarchical);
  b.format = Format::hierarchical;
}

template <class S>
void BlockMatrix<S>::put(int r, int c, std::shared_ptr<const MatrixGenerator<S>> user) {
  Block& b = emptied(r, c, user ? user->rows() : row_size(r), user ? user->cols() : col_size(c));
  b.user = std::move(user);
  b.format = b.user ? Format::user : Format::zero;
}

template <class S>
const DenseMatrix<S>& BlockMatrix<S>::dense(int r, int c) const {
  const Block& b = blocks_[index(r, c, "BlockMatrix::dense")];
  if (b.format != Format::dense)
    detail::invalid_argument("BlockMatrix::dense: the block (" + std::to_string(r) + ", " + std::to_string(c) +
                             ") is not dense");
  return b.dense;
}

template <class S>
const HMatrix<S>& BlockMatrix<S>::hierarchical(int r, int c) const {
  const Block& b = blocks_[index(r, c, "BlockMatrix::hierarchical")];
  if (b.format != Format::hierarchical)
    detail::invalid_argument("BlockMatrix::hierarchical: the block (" + std::to_string(r) + ", " + std::to_string(c) +
                             ") is not hierarchical");
  return b.hierarchical;
}

template <class S>
BlockMatrix<S> BlockMatrix<S>::copy(const MemoryOptions& memory) const {
  const char* where = "BlockMatrix::copy";
  std::uint64_t bytes = 0;
  for (const Block& b : blocks_) bytes += b.bytes();
  const std::uint64_t budget = detail::read_budget(memory, where);
  const bool disk = bytes > 0 && detail::goes_out_of_core(memory, bytes, budget, where);
  BlockMatrix result(row_sizes_, col_sizes_);
  for (std::size_t k = 0; k < blocks_.size(); ++k) {
    const Block& from = blocks_[k];
    Block& to = result.blocks_[k];
    to.format = from.format;
    to.user = from.user;
    if (from.format == Format::dense) to.dense = detail::DenseAccess<S>::copy(from.dense, disk, memory.folder);
    if (from.format == Format::hierarchical)
      to.hierarchical = detail::HAccess<S>::copy(from.hierarchical, disk, memory.folder);
  }
  return result;
}

template <class S>
void BlockMatrix<S>::multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads) const {
  const char* where = "BlockMatrix::multiply";
  const int count = detail::worker_count(threads, where);
  if (X.rows() != cols() || Y.rows() != rows() || X.cols() != Y.cols())
    detail::invalid_argument(std::string(where) + ": X is " + detail::size_text(X.rows(), X.cols()) + " and Y is " +
                             detail::size_text(Y.rows(), Y.cols()) + " for a " + detail::size_text(rows(), cols()) +
                             " matrix");
  if (detail::views_overlap(X, Y)) detail::invalid_argument(std::string(where) + ": X and Y overlap");
  detail::scale_rows<S>(Y, beta, count);
  for (int r = 0; r < block_rows(); ++r)
    for (int c = 0; c < block_cols(); ++c) {
      const Block& b = block(r, c);
      const Index i = row_offsets_[static_cast<std::size_t>(r)], h = row_sizes_[static_cast<std::size_t>(r)];
      const Index j = col_offsets_[static_cast<std::size_t>(c)], w = col_sizes_[static_cast<std::size_t>(c)];
      if (b.format == Format::dense)
        b.dense.multiply(alpha, X.middleRows(j, w), S(1), Y.middleRows(i, h), count);
      else if (b.format == Format::hierarchical)
        b.hierarchical.multiply(alpha, X.middleRows(j, w), S(1), Y.middleRows(i, h), count);
      else if (b.format == Format::user)
        b.user->apply(alpha, X.middleRows(j, w), Y.middleRows(i, h));
    }
}

template <class S>
void BlockMatrix<S>::save(const std::filesystem::path& file) const {
  const char* where = "BlockMatrix::save";
  for (const Block& b : blocks_)
    if (b.format == Format::user)
      detail::invalid_argument(std::string(where) + ": a block defined by the user cannot be saved; build it as a "
                                                    "DenseMatrix first");
  std::ofstream out = detail::open_output(file, where);
  FileInfo info;
  info.kind = StoredKind::block;
  info.scalar = detail::scalar_kind<S>();
  info.rows = rows();
  info.cols = cols();
  detail::write_header(out, info);
  detail::write_integer(out, block_rows());
  detail::write_integer(out, block_cols());
  for (const Index size : row_sizes_) detail::write_integer(out, size);
  for (const Index size : col_sizes_) detail::write_integer(out, size);
  for (const Block& b : blocks_) {
    detail::write_integer(out, static_cast<std::int64_t>(b.format));
    if (b.format == Format::hierarchical) detail::write_integer(out, static_cast<std::int64_t>(b.bytes()));
  }
  for (const Block& b : blocks_) {
    if (b.format == Format::dense) detail::DenseAccess<S>::save(b.dense, out);
    if (b.format == Format::hierarchical) detail::HAccess<S>::save(b.hierarchical, out);
  }
  detail::check_written(out, file, where);
}

template <class S>
BlockMatrix<S> BlockMatrix<S>::load(const std::filesystem::path& file, const MemoryOptions& memory) {
  const char* where = "BlockMatrix::load";
  std::ifstream in = detail::open_input(file, where);
  const FileInfo info = detail::read_header(in, file, StoredKind::block, detail::scalar_kind<S>(), where);
  const std::int64_t block_rows = detail::read_integer(in), block_cols = detail::read_integer(in);
  if (block_rows < 0 || block_cols < 0 || block_rows > info.rows + 1 || block_cols > info.cols + 1)
    detail::invalid_argument(std::string(where) + ": " + file.string() + " is damaged");
  std::vector<Index> row_sizes(static_cast<std::size_t>(block_rows)), col_sizes(static_cast<std::size_t>(block_cols));
  for (Index& size : row_sizes) size = detail::read_integer(in);
  for (Index& size : col_sizes) size = detail::read_integer(in);
  BlockMatrix result(row_sizes, col_sizes);
  if (result.rows() != info.rows || result.cols() != info.cols)
    detail::invalid_argument(std::string(where) + ": " + file.string() + " is damaged");
  std::uint64_t bytes = 0;
  for (int r = 0; r < result.block_rows(); ++r)
    for (int c = 0; c < result.block_cols(); ++c) {
      const std::int64_t format = detail::read_integer(in);
      if (format < 0 || format >= static_cast<std::int64_t>(Format::user))
        detail::invalid_argument(std::string(where) + ": " + file.string() + " is damaged");
      result.block(r, c).format = static_cast<Format>(format);
      if (result.block(r, c).format == Format::dense)
        bytes += detail::storage_bytes(row_sizes[static_cast<std::size_t>(r)], col_sizes[static_cast<std::size_t>(c)],
                                       sizeof(S));
      if (result.block(r, c).format == Format::hierarchical)
        bytes += static_cast<std::uint64_t>(detail::read_integer(in));
    }
  const std::uint64_t budget = detail::read_budget(memory, where);
  const bool disk = bytes > 0 && detail::goes_out_of_core(memory, bytes, budget, where);
  for (int r = 0; r < result.block_rows(); ++r)
    for (int c = 0; c < result.block_cols(); ++c) {
      Block& b = result.block(r, c);
      const Index h = row_sizes[static_cast<std::size_t>(r)], w = col_sizes[static_cast<std::size_t>(c)];
      if (b.format == Format::dense) b.dense = detail::DenseAccess<S>::load(in, h, w, disk, memory.folder);
      if (b.format == Format::hierarchical)
        b.hierarchical = detail::HAccess<S>::load(
            in, h, w, [disk](std::uint64_t) { return disk; }, memory.folder,
            std::string(where) + ": " + file.string() + " is damaged");
    }
  return result;
}

template <class S>
void add(detail::undeduced_t<S> alpha, const BlockMatrix<S>& B, BlockMatrix<S>& A, const MatrixOptions& options) {
  const char* where = "add";
  detail::worker_count(options.threads, where);
  bool same = A.block_rows() == B.block_rows() && A.block_cols() == B.block_cols();
  for (int r = 0; same && r < A.block_rows(); ++r) same = A.row_size(r) == B.row_size(r);
  for (int c = 0; same && c < A.block_cols(); ++c) same = A.col_size(c) == B.col_size(c);
  if (!same) detail::invalid_argument(std::string(where) + ": the two block matrices do not have the same blocks");
  std::uint64_t bytes = 0;  // the new blocks of A
  for (int r = 0; r < A.block_rows(); ++r)
    for (int c = 0; c < A.block_cols(); ++c) {
      if (A.format(r, c) == Format::user || B.format(r, c) == Format::user)
        detail::invalid_argument(std::string(where) + ": the block (" + std::to_string(r) + ", " + std::to_string(c) +
                                 ") is defined by the user; build it as a DenseMatrix to add it");
      if (A.format(r, c) != Format::zero && B.format(r, c) != Format::zero && A.format(r, c) != B.format(r, c))
        detail::invalid_argument(std::string(where) + ": the block (" + std::to_string(r) + ", " + std::to_string(c) +
                                 ") is dense in one matrix and hierarchical in the other");
      if (A.format(r, c) == Format::hierarchical && B.format(r, c) == Format::hierarchical &&
          !detail::HAccess<S>::same_trees(A.hierarchical(r, c), B.hierarchical(r, c)))
        detail::invalid_argument(std::string(where) + ": the hierarchical blocks (" + std::to_string(r) + ", " +
                                 std::to_string(c) + ") do not have the same cluster trees");
      if (A.format(r, c) == Format::zero) bytes += detail::BlockAccess<S>::block(B, r, c).bytes();
    }
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  const bool disk = bytes > 0 && detail::goes_out_of_core(options.memory, bytes, budget, where);
  for (int r = 0; r < A.block_rows(); ++r)
    for (int c = 0; c < A.block_cols(); ++c) {
      if (B.format(r, c) == Format::zero) continue;
      auto& a = detail::BlockAccess<S>::block(A, r, c);
      if (B.format(r, c) == Format::hierarchical) {
        if (a.format == Format::zero) {
          a.hierarchical = detail::HAccess<S>::copy(B.hierarchical(r, c), disk, options.memory.folder);
          a.hierarchical.scale(alpha);
          a.format = Format::hierarchical;
        } else {
          add<S>(alpha, B.hierarchical(r, c), a.hierarchical, options);
        }
        continue;
      }
      if (a.format == Format::zero) {
        a.dense = detail::DenseAccess<S>::zeros(A.row_size(r), A.col_size(c), disk, options.memory.folder);
        a.format = Format::dense;
      }
      add<S>(alpha, B.dense(r, c), a.dense, options);
    }
}

}  // namespace fe
