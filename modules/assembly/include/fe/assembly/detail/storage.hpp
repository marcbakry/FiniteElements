#pragma once
/// \file
/// The storages that assembly writes into: dense matrices, Eigen::SparseMatrix in either storage order, Eigen::Map of
/// the user's CSR or CSC arrays, triplets, and blocks of dense or sparse matrices. Each storage is prepared (sized and
/// given its pattern when empty, checked otherwise) before anything is added, then written through a sink.

#include <Eigen/SparseCore>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/constraints/linear_system.hpp"
#include "fe/mesh/types.hpp"

namespace fe {
namespace detail {

/// The couplings of a sparse matrix, row by row. Not a template: precompiled in the library.
class SparsityPattern {
 public:
  SparsityPattern(Index rows, Index cols);
  /// Adds the coupling of every row of `rows` with every column of `cols`.
  void add(Span<Index> rows, Span<Index> cols);
  /// Sorts the columns of every row and removes the repeated ones; row(i) is then sorted.
  void compress();
  Index rows() const noexcept { return static_cast<Index>(rows_.size()); }
  Index cols() const noexcept { return cols_; }
  /// Number of couplings, after compress().
  Index nonzeros() const noexcept;
  const std::vector<Index>& row(Index i) const { return rows_[static_cast<std::size_t>(i)]; }

 private:
  void merge(std::size_t i);

  Index cols_;
  std::vector<std::vector<Index>> rows_;
  /// Size of each row after its last merge: a row is merged again when it has grown well beyond it, which bounds the
  /// memory taken by repeated couplings.
  std::vector<std::size_t> merged_;
};

/// Gives A the pattern p: sized, compressed, every value zero. Throws std::invalid_argument, prefixed by `where`, if
/// the number of entries does not fit the storage index.
template <class Scalar, int Options, class I>
void set_pattern(Eigen::SparseMatrix<Scalar, Options, I>& A, const SparsityPattern& p, const char* where);

/// Adds into the arrays of a compressed matrix (a SparseMatrix, compressed or not, or a Map of CSR or CSC arrays).
template <class Scalar, class I>
class CompressedSink {
 public:
  explicit CompressedSink(const Compressed<Scalar, I>& a);
  /// The position of entry (i, j) in the arrays, or -1 if the matrix does not hold it.
  Index find(Index i, Index j) const;
  void add_entry(Index i, Index j, const Scalar& value) {
    const Index k = find(i, j);
    FE_ASSERT(k >= 0);
    a_.values[k] += value;
  }
  Index rows() const noexcept { return a_.row_major ? a_.outer_size : a_.inner_size; }
  Index cols() const noexcept { return a_.row_major ? a_.inner_size : a_.outer_size; }

 private:
  Compressed<Scalar, I> a_;
  bool sorted_ = true;  ///< inner indices increasing in every outer vector: binary search
};

template <class Scalar>
struct DenseSink {
  Matrix<Scalar>* A;
  void add_entry(Index i, Index j, const Scalar& value) { (*A)(i, j) += value; }
};

template <class Scalar, class I>
struct TripletSink {
  std::vector<Eigen::Triplet<Scalar, I>>* A;
  void add_entry(Index i, Index j, const Scalar& value) {
    A->emplace_back(static_cast<I>(i), static_cast<I>(j), value);
  }
};

/// The field of position i, given the first position of each field and the total.
inline std::size_t field_of(const std::vector<Index>& starts, Index i) {
  return static_cast<std::size_t>(std::upper_bound(starts.begin(), starts.end(), i) - starts.begin() - 1);
}

/// Blocks: the entries of field r of the rows and field s of the columns go to block r S + s, at the positions inside
/// the fields.
template <class Sink>
struct BlockSink {
  std::vector<Sink> blocks;
  std::vector<Index> row_starts, col_starts;  ///< first DOF of each field, then the total

  template <class Scalar>
  void add_entry(Index i, Index j, const Scalar& value) {
    const std::size_t r = field_of(row_starts, i);
    const std::size_t s = field_of(col_starts, j);
    blocks[r * (col_starts.size() - 1) + s].add_entry(i - row_starts[r], j - col_starts[s], value);
  }
};

/// Adds a local matrix (column-major, rows.size() x cols.size()) through a sink.
template <class Sink, class Scalar>
void add_local(Sink& sink, Span<Index> rows, Span<Index> cols, const Scalar* values) {
  const Index m = rows.size();
  for (Index j = 0; j < cols.size(); ++j)
    for (Index i = 0; i < m; ++i) sink.add_entry(rows[i], cols[j], values[i + m * j]);
}

/// Adds local right sides (column-major, rows.size() x columns) to B.
template <class Scalar>
void add_local_rhs(Matrix<Scalar>& B, Span<Index> rows, const Scalar* values, int columns) {
  const Index m = rows.size();
  for (int c = 0; c < columns; ++c)
    for (Index i = 0; i < m; ++i) B(rows[i], c) += values[i + m * c];
}

/// Sizes an empty dense matrix (set to zero), or checks the size of a filled one.
template <class Scalar>
void prepare_dense(Matrix<Scalar>& A, Index rows, Index cols, const std::string& what, const char* where) {
  if (A.size() == 0) {
    A.setZero(rows, cols);
  } else if (A.rows() != rows || A.cols() != cols) {
    invalid_argument(std::string(where) + ": " + what + " is " + std::to_string(A.rows()) + " x " +
                     std::to_string(A.cols()) + ", and the forms need " + std::to_string(rows) + " x " +
                     std::to_string(cols) + " (give an empty matrix to have it sized)");
  }
}

/// Throws std::invalid_argument, prefixed by `where`, if a filled sparse storage has another size or lacks an entry
/// that the forms reach. blocks(f) calls f(rows, cols) for the DOFs of every local matrix.
template <class Scalar, class I, class Blocks>
void check_entries(const CompressedSink<Scalar, I>& sink, Index rows, Index cols, const std::string& what,
                   const Blocks& blocks, const char* where) {
  if (sink.rows() != rows || sink.cols() != cols)
    invalid_argument(std::string(where) + ": " + what + " is " + std::to_string(sink.rows()) + " x " +
                     std::to_string(sink.cols()) + ", and the forms need " + std::to_string(rows) + " x " +
                     std::to_string(cols));
  blocks([&](Span<Index> r, Span<Index> c) {
    for (const Index j : c)
      for (const Index i : r)
        if (sink.find(i, j) < 0)
          invalid_argument(std::string(where) + ": " + what + " has no entry (" + std::to_string(i) + ", " +
                           std::to_string(j) + "), which the forms reach; give an empty matrix to have its pattern "
                           "built");
  });
}

/// Calls f(block, rows, cols) for every local matrix split into blocks of fields: rows and cols are the positions
/// inside the fields of the entries that fall in the block.
template <class Blocks, class F>
void for_each_split(const Blocks& blocks, const std::vector<Index>& row_starts, const std::vector<Index>& col_starts,
                    F&& f) {
  const std::size_t R = row_starts.size() - 1;
  const std::size_t S = col_starts.size() - 1;
  std::vector<std::vector<Index>> rows(R), cols(S);
  blocks([&](Span<Index> r, Span<Index> c) {
    for (auto& v : rows) v.clear();
    for (auto& v : cols) v.clear();
    for (const Index i : r) {
      const std::size_t k = field_of(row_starts, i);
      rows[k].push_back(i - row_starts[k]);
    }
    for (const Index j : c) {
      const std::size_t k = field_of(col_starts, j);
      cols[k].push_back(j - col_starts[k]);
    }
    for (std::size_t a = 0; a < R; ++a)
      for (std::size_t b = 0; b < S; ++b)
        if (!rows[a].empty() && !cols[b].empty())
          f(a * S + b, Span<Index>(rows[a].data(), static_cast<Index>(rows[a].size())),
            Span<Index>(cols[b].data(), static_cast<Index>(cols[b].size())));
  });
}

// --- preparation of each storage: returns its sink ---
//
// An engine gives rows(), cols(), row_starts(), col_starts() (the first DOF of each field of the test and trial
// spaces, then the total) and blocks(f), which calls f(rows, cols) for the DOFs of every local matrix.

template <class Scalar, class Engine>
DenseSink<Scalar> matrix_sink(Matrix<Scalar>& A, const Engine& e, const char* where) {
  prepare_dense(A, e.rows(), e.cols(), "the matrix", where);
  return DenseSink<Scalar>{&A};
}

template <class Scalar, int Options, class I, class Engine>
CompressedSink<Scalar, I> matrix_sink(Eigen::SparseMatrix<Scalar, Options, I>& A, const Engine& e,
                                      const char* where) {
  if (A.nonZeros() == 0) {
    SparsityPattern p(e.rows(), e.cols());
    e.blocks([&p](Span<Index> r, Span<Index> c) { p.add(r, c); });
    p.compress();
    set_pattern(A, p, where);
    return CompressedSink<Scalar, I>(compressed_values(A));
  }
  CompressedSink<Scalar, I> sink(compressed_values(A));
  check_entries(sink, e.rows(), e.cols(), "the sparse matrix", [&e](auto&& f) { e.blocks(f); }, where);
  return sink;
}

template <class Scalar, int Options, class I, class Engine>
CompressedSink<Scalar, I> matrix_sink(Eigen::Map<Eigen::SparseMatrix<Scalar, Options, I>>& A, const Engine& e,
                                      const char* where) {
  CompressedSink<Scalar, I> sink(compressed_values(A));
  check_entries(sink, e.rows(), e.cols(), "the mapped matrix", [&e](auto&& f) { e.blocks(f); }, where);
  return sink;
}

template <class Scalar, class I, class Engine>
TripletSink<Scalar, I> matrix_sink(std::vector<Eigen::Triplet<Scalar, I>>& A, const Engine& e, const char* where) {
  const Index largest = std::max(e.rows(), e.cols());
  if (largest > 0 && largest - 1 > static_cast<Index>(std::numeric_limits<I>::max()))
    invalid_argument(std::string(where) + ": the indices of the triplets cannot hold " + std::to_string(largest) +
                     " rows or columns");
  return TripletSink<Scalar, I>{&A};
}

/// Prepares a vector of blocks: an empty vector becomes R x S empty blocks; a filled one must have R x S blocks.
template <class Block>
void prepare_blocks(std::vector<Block>& A, std::size_t R, std::size_t S, const char* where) {
  if (A.empty()) A.resize(R * S);
  if (A.size() != R * S)
    invalid_argument(std::string(where) + ": " + std::to_string(A.size()) + " blocks are given, and the forms need " +
                     std::to_string(R) + " x " + std::to_string(S) + " (give an empty vector to have them made)");
}

inline std::string block_name(std::size_t k, std::size_t S) {
  return "block " + std::to_string(k) + " (fields " + std::to_string(k / S) + " and " + std::to_string(k % S) + ")";
}

template <class Scalar, class Engine>
BlockSink<DenseSink<Scalar>> matrix_sink(std::vector<Matrix<Scalar>>& A, const Engine& e, const char* where) {
  BlockSink<DenseSink<Scalar>> sink{{}, e.row_starts(), e.col_starts()};
  const std::size_t R = sink.row_starts.size() - 1;
  const std::size_t S = sink.col_starts.size() - 1;
  prepare_blocks(A, R, S, where);
  for (std::size_t k = 0; k < R * S; ++k) {
    const std::size_t r = k / S;
    const std::size_t s = k % S;
    prepare_dense(A[k], sink.row_starts[r + 1] - sink.row_starts[r], sink.col_starts[s + 1] - sink.col_starts[s],
                  block_name(k, S), where);
    sink.blocks.push_back(DenseSink<Scalar>{&A[k]});
  }
  return sink;
}

template <class Scalar, int Options, class I, class Engine>
BlockSink<CompressedSink<Scalar, I>> matrix_sink(std::vector<Eigen::SparseMatrix<Scalar, Options, I>>& A,
                                                 const Engine& e, const char* where) {
  BlockSink<CompressedSink<Scalar, I>> sink{{}, e.row_starts(), e.col_starts()};
  const std::size_t R = sink.row_starts.size() - 1;
  const std::size_t S = sink.col_starts.size() - 1;
  prepare_blocks(A, R, S, where);
  const auto blocks = [&e](auto&& f) { e.blocks(f); };
  const auto size = [&sink, S](std::size_t k, bool rows) {
    return rows ? sink.row_starts[k / S + 1] - sink.row_starts[k / S]
                : sink.col_starts[k % S + 1] - sink.col_starts[k % S];
  };
  // Empty blocks get the pattern of their part of the local matrices.
  std::vector<SparsityPattern> patterns;
  std::vector<bool> empty(R * S);
  for (std::size_t k = 0; k < R * S; ++k) {
    empty[k] = A[k].nonZeros() == 0;
    patterns.emplace_back(empty[k] ? size(k, true) : 0, empty[k] ? size(k, false) : 0);
  }
  if (std::find(empty.begin(), empty.end(), true) != empty.end())
    for_each_split(blocks, sink.row_starts, sink.col_starts, [&](std::size_t k, Span<Index> r, Span<Index> c) {
      if (empty[k]) patterns[k].add(r, c);
    });
  for (std::size_t k = 0; k < R * S; ++k) {
    if (empty[k]) {
      patterns[k].compress();
      set_pattern(A[k], patterns[k], where);
    }
    sink.blocks.emplace_back(compressed_values(A[k]));
  }
  // Filled blocks must hold every entry they receive.
  for (std::size_t k = 0; k < R * S; ++k) {
    if (empty[k]) continue;
    const CompressedSink<Scalar, I>& b = sink.blocks[k];
    if (b.rows() != size(k, true) || b.cols() != size(k, false))
      invalid_argument(std::string(where) + ": " + block_name(k, S) + " is " + std::to_string(b.rows()) + " x " +
                       std::to_string(b.cols()) + ", and the forms need " + std::to_string(size(k, true)) + " x " +
                       std::to_string(size(k, false)));
  }
  if (std::find(empty.begin(), empty.end(), false) != empty.end())
    for_each_split(blocks, sink.row_starts, sink.col_starts, [&](std::size_t k, Span<Index> r, Span<Index> c) {
      if (empty[k]) return;
      for (const Index j : c)
        for (const Index i : r)
          if (sink.blocks[k].find(i, j) < 0)
            invalid_argument(std::string(where) + ": " + block_name(k, S) + " has no entry (" + std::to_string(i) +
                             ", " + std::to_string(j) + "), which the forms reach; give an empty matrix to have its "
                             "pattern built");
    });
  return sink;
}

}  // namespace detail
}  // namespace fe

#include "fe/assembly/detail/storage_impl.hpp"
