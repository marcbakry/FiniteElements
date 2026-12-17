#pragma once
/// \file
/// Hierarchical matrices (H-matrices): the blocks between clusters of rows and of columns that are far from each other
/// are low-rank products, so a matrix of n rows takes about n log n entries instead of n^2, and so do its products.

#include <Eigen/SparseCore>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "fe/linalg/cluster_tree.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/common.hpp"
#include "fe/linalg/detail/disk.hpp"
#include "fe/linalg/detail/h_blocks.hpp"
#include "fe/linalg/generator.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

namespace detail {
template <class S>
struct HAccess;
}  // namespace detail

/// A hierarchical matrix: the blocks of the leaves of the block tree are dense (inadmissible pairs of clusters, and the
/// others when a low rank would take more memory), low rank U V^H (admissible pairs, built and recompressed as
/// options.hierarchical says), or zero (negligible pairs, and blocks of rank 0). Row i is row i of the generator, and
/// column j its column j: the permutations of the trees are internal. Out of core, the blocks are in a scratch file and
/// are read when an operation needs them. Move-only; copy() makes an explicit copy, which shares the trees.
template <class S>
class HMatrix {
 public:
  using Scalar = S;
  using Real = detail::RealOf<S>;
  using Tree = ClusterTree<Real>;

  /// Empty (0 x 0): for the functions that size their output.
  HMatrix() = default;
  /// The matrix of a generator, whose rows and columns are the indices of the trees. The blocks are built in parallel
  /// on options.threads threads, and the result does not depend on their number. The build estimates its memory from a
  /// sample of its low-rank blocks when the dense matrix would not fit in the budget. Throws std::invalid_argument for
  /// null trees, sizes that do not fit, invalid options (such as a symmetric matrix whose rows and columns have other
  /// clusters), and entries that are not finite. Warns when blocks reach options.hierarchical.max_rank before the
  /// tolerance.
  HMatrix(std::shared_ptr<const Tree> rows, std::shared_ptr<const Tree> cols, const MatrixGenerator<S>& generator,
          const MatrixOptions& options = {});

  HMatrix(HMatrix&&) noexcept = default;
  HMatrix& operator=(HMatrix&&) noexcept = default;
  HMatrix(const HMatrix&) = delete;
  HMatrix& operator=(const HMatrix&) = delete;
  ~HMatrix() = default;

  /// An explicit copy, in RAM or on disk as `memory` decides for it.
  HMatrix copy(const MemoryOptions& memory = {}) const;

  Index rows() const noexcept { return rows_ ? rows_->size() : 0; }
  Index cols() const noexcept { return cols_ ? cols_->size() : 0; }
  /// False when the blocks are on disk.
  bool in_core() const noexcept { return !file_; }

  /// Y = alpha A X + beta Y, with any number of columns, on `threads` threads (0: every hardware thread). With beta =
  /// 0, Y is not read. Out of core, each block is read once per product. X and Y must not overlap. The result does not
  /// depend on the number of threads.
  void multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads = 1) const;
  /// A <- alpha A, exactly (one factor of each low-rank block is scaled).
  void scale(S alpha);

  /// The bytes of the entries of the blocks, in RAM or on disk, and that number divided by the bytes of the dense
  /// matrix (0 for an empty matrix).
  std::uint64_t memory() const noexcept;
  double compression() const noexcept;

  /// Writes everything needed to rebuild the matrix, its trees included, to one file (files.hpp), and reads it back.
  /// load() reads the budget of `memory` to decide where the matrix lives; it throws std::invalid_argument for a file
  /// that holds something else. The trees of a matrix read back are equal to those of the matrix saved, so the two can
  /// be added and multiplied.
  void save(const std::filesystem::path& file) const;
  static HMatrix load(const std::filesystem::path& file, const MemoryOptions& memory = {});

 private:
  template <class>
  friend struct detail::HAccess;

  std::shared_ptr<const Tree> rows_, cols_;
  std::unique_ptr<detail::ScratchFile> file_;  ///< out of core: the factors of the blocks
  std::unique_ptr<detail::HBlock<S>> root_;    ///< null when the matrix has no entry
};

/// A <- A + alpha B, for two H-matrices with the same cluster trees (the same objects, or trees with the same
/// clusters), whose blocks may differ. Each block of the sum is truncated to options.hierarchical.tolerance and
/// max_rank, in parallel on options.threads threads. A stays where it is, in RAM or on disk. Throws
/// std::invalid_argument for other trees and for A added to itself (use scale).
template <class S>
void add(detail::undeduced_t<S> alpha, const HMatrix<S>& B, HMatrix<S>& A, const MatrixOptions& options = {});

/// C <- alpha A B + beta C, the product of H-matrices, whose blocks are truncated to options.hierarchical.tolerance and
/// max_rank, in parallel on options.threads threads. The column tree of A must be the row tree of B. An empty C gets
/// the row tree of A, the column tree of B and the blocks of the admissibility of `options`, in RAM or on disk as
/// options.memory decides (its estimate is the memory of A and B together); otherwise its trees must be those, and it
/// stays where it is. C must be neither A nor B.
template <class S>
void multiply(detail::undeduced_t<S> alpha, const HMatrix<S>& A, const HMatrix<S>& B, detail::undeduced_t<S> beta,
              HMatrix<S>& C, const MatrixOptions& options = {});

/// The leaves of A that are stored as dense blocks, as a sparse matrix of the size of A: A is this matrix plus its
/// low-rank blocks. Every entry of these leaves is stored, zeros included, at its row and its column in A (not in the
/// trees), and the matrix is compressed. The result is in RAM; the leaves of a matrix on disk are read one by one, each
/// once. The result does not depend on the number of threads (0: every hardware thread). Throws std::runtime_error
/// beyond 2^31 - 1 entries, the limit of the indices of Eigen::SparseMatrix<S>.
template <class S>
Eigen::SparseMatrix<S> dense_leaves(const HMatrix<S>& A, int threads = 1);

}  // namespace fe

#include "fe/linalg/detail/hmatrix_impl.hpp"

#include "fe/linalg/detail/h_arithmetic.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_HMATRIX(S)                                                                                \
  extern template class HMatrix<S>;                                                                          \
  extern template void add<S>(detail::undeduced_t<S>, const HMatrix<S>&, HMatrix<S>&, const MatrixOptions&); \
  extern template void multiply<S>(detail::undeduced_t<S>, const HMatrix<S>&, const HMatrix<S>&,             \
                                   detail::undeduced_t<S>, HMatrix<S>&, const MatrixOptions&);               \
  extern template Eigen::SparseMatrix<S> dense_leaves<S>(const HMatrix<S>&, int);
FE_FOR_EACH_SCALAR(FE_DECLARE_HMATRIX)
FE_FOR_EACH_COMPLEX(FE_DECLARE_HMATRIX)
#undef FE_DECLARE_HMATRIX
}  // namespace fe
#endif
