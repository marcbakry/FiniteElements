#pragma once
/// \file
/// Dense matrices in RAM or on disk. Where a matrix lives is decided once, when it is built, from the memory budget
/// (memory.hpp): the code that uses it does not change, and the functions that need the matrix in RAM say so.

#include <filesystem>
#include <memory>

#include "fe/linalg/detail/common.hpp"
#include "fe/linalg/detail/disk.hpp"
#include "fe/linalg/generator.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

namespace detail {
template <class S>
class DenseFactors;
template <class S>
struct DenseAccess;
}  // namespace detail

/// A dense matrix in RAM, or on disk when its build does not fit in the budget: stored column-major in a scratch file
/// and worked on in panels of columns. Move-only; copy() makes an explicit copy.
template <class S>
class DenseMatrix {
 public:
  using Scalar = S;

  /// Empty (0 x 0): for the functions that size their output.
  DenseMatrix() = default;
  /// rows x cols zeros, where `memory` decides. Throws std::invalid_argument for negative sizes.
  DenseMatrix(Index rows, Index cols, const MemoryOptions& memory = {});
  /// Adopts an Eigen matrix, without copy: the matrix is in RAM.
  explicit DenseMatrix(Matrix<S>&& matrix);
  /// The entries of a generator, computed by blocks on options.threads threads. Out of core, the matrix is built by
  /// blocks of options.tile x options.tile entries, each computed in RAM and then written.
  explicit DenseMatrix(const MatrixGenerator<S>& generator, const MatrixOptions& options = {});

  DenseMatrix(DenseMatrix&&) noexcept = default;
  DenseMatrix& operator=(DenseMatrix&&) noexcept = default;
  DenseMatrix(const DenseMatrix&) = delete;
  DenseMatrix& operator=(const DenseMatrix&) = delete;
  ~DenseMatrix() = default;

  /// An explicit copy, in RAM or on disk as `memory` decides for it.
  DenseMatrix copy(const MemoryOptions& memory = {}) const;

  Index rows() const noexcept { return rows_; }
  Index cols() const noexcept { return cols_; }
  /// False when the matrix is on disk.
  bool in_core() const noexcept { return !disk_; }

  /// The matrix itself, in RAM only: throws std::invalid_argument out of core.
  Eigen::Map<Matrix<S>> matrix();
  Eigen::Map<const Matrix<S>> matrix() const;

  /// Copies the block that starts at (row, col), of the size of `block`, into `block`, whatever the residence.
  void read(Index row, Index col, MatrixOut<S> block) const;
  /// Adds `block` to the block that starts at (row, col). Not to be called from several threads at once.
  void add(Index row, Index col, Eigen::Ref<const Matrix<S>> block);

  /// Y = alpha A X + beta Y, with any number of columns, on `threads` threads (0: every hardware thread). With
  /// beta = 0, Y is not read. Out of core, the matrix is read once per product, by panels of columns of at most 64 MB.
  /// X and Y must not overlap. The result does not depend on the number of threads.
  void multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads = 1) const;

  /// Writes everything needed to rebuild the matrix to one file (files.hpp), and reads it back. load() reads the budget
  /// of `memory` to decide where the matrix lives; it throws std::invalid_argument for a file that holds something else.
  void save(const std::filesystem::path& file) const;
  static DenseMatrix load(const std::filesystem::path& file, const MemoryOptions& memory = {});

 private:
  template <class>
  friend class detail::DenseFactors;
  template <class>
  friend struct detail::DenseAccess;

  /// Columns of the panels of the out-of-core products and copies: at most 64 MB.
  Index panel_columns() const;
  void check_block(Index row, Index col, Index h, Index w, const char* where) const;

  Index rows_ = 0, cols_ = 0;
  Matrix<S> data_;                            ///< in RAM
  std::unique_ptr<detail::DiskMatrix> disk_;  ///< on disk
};

/// A <- A + alpha B, for two dense matrices of the same size, in RAM or on disk, on options.threads threads.
template <class S>
void add(detail::undeduced_t<S> alpha, const DenseMatrix<S>& B, DenseMatrix<S>& A, const MatrixOptions& options = {});

}  // namespace fe

#include "fe/linalg/detail/dense_matrix_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_DENSE_MATRIX(S)     \
  extern template class DenseMatrix<S>; \
  extern template void add<S>(detail::undeduced_t<S>, const DenseMatrix<S>&, DenseMatrix<S>&, const MatrixOptions&);
FE_FOR_EACH_SCALAR(FE_DECLARE_DENSE_MATRIX)
FE_FOR_EACH_COMPLEX(FE_DECLARE_DENSE_MATRIX)
#undef FE_DECLARE_DENSE_MATRIX
}  // namespace fe
#endif
