#pragma once
/// \file
/// The sparse blocks of the block matrices, which are compressed Eigen::SparseMatrix<S> with sorted rows: their
/// products, their files, and their conversion to dense matrices. h_leaves.hpp cuts them along clusters.

#include <Eigen/SparseCore>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <ostream>
#include <string>
#include <utility>

#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/dense_kernels.hpp"
#include "fe/linalg/detail/file_format.hpp"
#include "fe/linalg/detail/threads.hpp"

namespace fe::detail {

/// The bytes of a sparse matrix of `cols` columns and `entries` entries.
template <class S>
constexpr std::uint64_t sparse_bytes(Index cols, Index entries) {
  return static_cast<std::uint64_t>(entries) * (sizeof(S) + sizeof(int)) +
         static_cast<std::uint64_t>(cols + 1) * sizeof(int);
}

/// The places, in the arrays of A, of the entries of column j in the rows first, ..., last - 1: the first one and the
/// end.
template <class S>
std::pair<Index, Index> places_in_column(const Eigen::SparseMatrix<S>& A, Index j, Index first, Index last) {
  const int *rows = A.innerIndexPtr(), *end = rows + A.outerIndexPtr()[j + 1];
  const int* const begin = std::lower_bound(rows + A.outerIndexPtr()[j], end, first);
  return {begin - rows, std::lower_bound(begin, end, last) - rows};
}

/// Y += alpha A X. Each thread computes a range of rows, where it adds the columns in their order: the result does not
/// depend on the number of threads.
template <class S>
void multiply_sparse(const Eigen::SparseMatrix<S>& A, S alpha, ConstDenseRef<S> X, DenseRef<S> Y, int threads) {
  const Index m = A.rows();
  const Index pieces = threads_for(8 * double(A.nonZeros()) * double(X.cols()), threads);  // 8: scattered accesses
  parallel_for(pieces, threads, [&](Index p) {
    for (Index j = 0; j < A.cols(); ++j) {
      const auto [begin, end] = places_in_column(A, j, p * m / pieces, (p + 1) * m / pieces);
      for (Index c = 0; c < X.cols(); ++c) {
        const S x = alpha * X(j, c);
        S* const y = Y.col(c).data();
        for (Index k = begin; k < end; ++k) y[A.innerIndexPtr()[k]] += A.valuePtr()[k] * x;
      }
    }
  });
}

/// The same matrix as a dense one, on disk in `folder` or in RAM.
template <class S>
DenseMatrix<S> to_dense(const Eigen::SparseMatrix<S>& A, bool disk, const std::filesystem::path& folder) {
  DenseMatrix<S> D = DenseAccess<S>::zeros(A.rows(), A.cols(), disk, folder);
  const Index width = panel_width(A.rows(), sizeof(S), std::max<Index>(A.cols(), 1));
  for (Index j = 0; j < A.cols(); j += width)
    DenseAccess<S>::write(D, 0, j, Matrix<S>(A.middleCols(j, std::min(width, A.cols() - j))));
  return D;
}

/// Writes the structure and the entries, without the sizes.
template <class S>
void save_sparse(const Eigen::SparseMatrix<S>& A, std::ostream& out) {
  write_raw(out, A.outerIndexPtr(), static_cast<std::uint64_t>(A.cols() + 1) * sizeof(int));
  write_raw(out, A.innerIndexPtr(), static_cast<std::uint64_t>(A.nonZeros()) * sizeof(int));
  write_raw(out, A.valuePtr(), static_cast<std::uint64_t>(A.nonZeros()) * sizeof(S));
}

/// Reads an m x n matrix of `entries` entries; throws std::invalid_argument, with the message `damaged`, for another
/// structure than that of a sparse block.
template <class S>
Eigen::SparseMatrix<S> load_sparse(std::istream& in, Index m, Index n, Index entries, const std::string& damaged) {
  Eigen::SparseMatrix<S> A(m, n);
  int* const start = A.outerIndexPtr();
  read_raw(in, start, static_cast<std::uint64_t>(n + 1) * sizeof(int));
  if (start[0] != 0 || start[n] != entries || !std::is_sorted(start, start + n + 1)) invalid_argument(damaged);
  A.resizeNonZeros(entries);
  read_raw(in, A.innerIndexPtr(), static_cast<std::uint64_t>(entries) * sizeof(int));
  read_raw(in, A.valuePtr(), static_cast<std::uint64_t>(entries) * sizeof(S));
  const int* const rows = A.innerIndexPtr();
  for (Index j = 0; j < n; ++j) {
    const int *first = rows + start[j], *last = rows + start[j + 1];
    if (first != last && (*first < 0 || *(last - 1) >= m || !std::is_sorted(first, last))) invalid_argument(damaged);
  }
  return A;
}

}  // namespace fe::detail
