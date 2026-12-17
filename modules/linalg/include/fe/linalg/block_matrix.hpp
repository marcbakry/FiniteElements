#pragma once
/// \file
/// Block matrices (the "super-block" matrices of the spec): a grid of blocks, each in its own format, and a block never
/// set is zero. The residence of a block (RAM or disk) is that of the matrix put there, so the out-of-core blocks are
/// not formats of their own.

#include <Eigen/SparseCore>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "fe/linalg/cluster_tree.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/sparse.hpp"
#include "fe/linalg/generator.hpp"
#include "fe/linalg/hmatrix.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

/// The format of a block of a BlockMatrix.
enum class Format : std::uint8_t {
  zero,          ///< nothing is stored
  dense,         ///< a DenseMatrix, in RAM or on disk
  hierarchical,  ///< an HMatrix, in RAM or on disk
  user,          ///< a MatrixGenerator kept as it is and used through apply()
  sparse,        ///< an Eigen::SparseMatrix, in RAM
};

namespace detail {
template <class S>
class BlockFactors;
template <class S>
struct BlockAccess;
}  // namespace detail

/// A grid of blocks of the given sizes, each zero, dense, hierarchical, sparse or defined by the user. Move-only;
/// copy() makes an explicit copy (a user block is shared, since it is read-only).
template <class S>
class BlockMatrix {
 public:
  using Scalar = S;
  using Tree = ClusterTree<detail::RealOf<S>>;

  /// Empty: no block.
  BlockMatrix() = default;
  /// Zero blocks: row block r has row_sizes[r] rows and column block c has col_sizes[c] columns. Throws
  /// std::invalid_argument for a negative size.
  BlockMatrix(std::vector<Index> row_sizes, std::vector<Index> col_sizes);

  BlockMatrix(BlockMatrix&&) noexcept = default;
  BlockMatrix& operator=(BlockMatrix&&) noexcept = default;
  BlockMatrix(const BlockMatrix&) = delete;
  BlockMatrix& operator=(const BlockMatrix&) = delete;
  ~BlockMatrix() = default;

  /// An explicit copy, with the clusters. Its dense and hierarchical blocks are in RAM or on disk as `memory` decides
  /// for all of them at once: on disk when the blocks do not fit in its budget together. The sparse ones stay in RAM.
  BlockMatrix copy(const MemoryOptions& memory = {}) const;

  int block_rows() const noexcept { return static_cast<int>(row_sizes_.size()); }
  int block_cols() const noexcept { return static_cast<int>(col_sizes_.size()); }
  Index rows() const noexcept { return row_offsets_.empty() ? 0 : row_offsets_.back(); }
  Index cols() const noexcept { return col_offsets_.empty() ? 0 : col_offsets_.back(); }
  /// The rows of row block r are row_offset(r) to row_offset(r) + row_size(r) - 1; the same for the columns.
  Index row_offset(int r) const;
  Index row_size(int r) const;
  Index col_offset(int c) const;
  Index col_size(int c) const;
  Format format(int r, int c) const;

  /// Puts a dense or a hierarchical block, which must have the sizes of (r, c), by move, and releases the previous one.
  void put(int r, int c, DenseMatrix<S>&& block);
  void put(int r, int c, HMatrix<S>&& block);
  /// A block defined by the user, kept by shared pointer (never copied) and used through apply(). A decomposition
  /// builds it as a dense block first; to keep it compressed, build an HMatrix from it and put that instead. A null
  /// pointer makes the block zero.
  void put(int r, int c, std::shared_ptr<const MatrixGenerator<S>> block);
  /// A sparse block, by move, which the products use as it is. A decomposition cuts it along the clusters of its rows
  /// and its columns, so that its parts without entries take no memory; without clusters, it makes it dense.
  void put(int r, int c, Eigen::SparseMatrix<S>&& block);
  /// The dense, the hierarchical, or the sparse block at (r, c); throws std::invalid_argument for a block of another
  /// format.
  const DenseMatrix<S>& dense(int r, int c) const;
  const HMatrix<S>& hierarchical(int r, int c) const;
  const Eigen::SparseMatrix<S>& sparse(int r, int c) const;

  /// Gives the clusters of the unknowns k, those of row block k and of column block k, which must have the same size;
  /// the products do not read them. A decomposition cuts the sparse, dense and user blocks of these unknowns along the
  /// clusters. The hierarchical blocks bring their own clusters, so only the unknowns without such a block need this
  /// call; the others may have it with equal trees. A null pointer removes the clusters.
  void set_clusters(int k, std::shared_ptr<const Tree> tree);

  /// Y = alpha A X + beta Y, with any number of columns, on `threads` threads (0: every hardware thread). With
  /// beta = 0, Y is not read. Zero blocks are skipped, and user blocks go through apply(). X and Y must not overlap.
  void multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads = 1) const;

  /// Writes everything needed to rebuild the matrix, its clusters included, to one file (files.hpp), and reads it back;
  /// load() decides the residence of every block at once from the budget of `memory`, as copy() does. A user block
  /// cannot be saved: save() throws std::invalid_argument, before writing anything, if the matrix holds one.
  void save(const std::filesystem::path& file) const;
  static BlockMatrix load(const std::filesystem::path& file, const MemoryOptions& memory = {});

 private:
  template <class>
  friend class detail::BlockFactors;
  template <class>
  friend struct detail::BlockAccess;

  struct Block {
    Format format = Format::zero;
    DenseMatrix<S> dense;
    HMatrix<S> hierarchical;
    std::shared_ptr<const MatrixGenerator<S>> user;
    Eigen::SparseMatrix<S> sparse;  ///< compressed, with sorted rows
    /// The bytes of its entries, in RAM or on disk (0 for a block of the user).
    std::uint64_t bytes() const {
      if (format == Format::hierarchical) return hierarchical.memory();
      if (format == Format::sparse) return detail::sparse_bytes<S>(sparse.cols(), sparse.nonZeros());
      return format == Format::dense ? detail::storage_bytes(dense.rows(), dense.cols(), sizeof(S)) : 0;
    }
  };

  std::size_t index(int r, int c, const char* where) const;
  /// The block (r, c), emptied, for a matrix of rows x cols; throws std::invalid_argument for other sizes.
  Block& emptied(int r, int c, Index rows, Index cols);
  void check_row(int r, const char* where) const;
  void check_col(int c, const char* where) const;
  Block& block(int r, int c) {
    return blocks_[static_cast<std::size_t>(r) * col_sizes_.size() + static_cast<std::size_t>(c)];
  }
  const Block& block(int r, int c) const {
    return blocks_[static_cast<std::size_t>(r) * col_sizes_.size() + static_cast<std::size_t>(c)];
  }

  std::vector<Index> row_sizes_, col_sizes_;
  std::vector<Index> row_offsets_, col_offsets_;  ///< sizes + 1 entries: the first row of each block, then rows()
  std::vector<Block> blocks_;                      ///< row by row
  /// The clusters of the unknowns k, null where none was given; as many as there are both row and column blocks.
  std::vector<std::shared_ptr<const Tree>> clusters_;
};

/// A <- A + alpha B, for two block matrices with the same blocks (sizes), on options.threads threads: dense blocks are
/// added as dense matrices, hierarchical ones as H-matrices (hmatrix.hpp) and sparse ones as sparse matrices, a zero
/// block of A receives a copy of the block of B, and zero blocks of B add nothing. The new blocks of A are in RAM or on
/// disk as options.memory decides for all of them at once, and A keeps its clusters. Throws std::invalid_argument,
/// before any sum, for other blocks, for a user block in either matrix, and for a block that has another format in the
/// other matrix.
template <class S>
void add(detail::undeduced_t<S> alpha, const BlockMatrix<S>& B, BlockMatrix<S>& A, const MatrixOptions& options = {});

}  // namespace fe

#include "fe/linalg/detail/block_matrix_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_BLOCK_MATRIX(S)     \
  extern template class BlockMatrix<S>; \
  extern template void add<S>(detail::undeduced_t<S>, const BlockMatrix<S>&, BlockMatrix<S>&, const MatrixOptions&);
FE_FOR_EACH_SCALAR(FE_DECLARE_BLOCK_MATRIX)
FE_FOR_EACH_COMPLEX(FE_DECLARE_BLOCK_MATRIX)
#undef FE_DECLARE_BLOCK_MATRIX
}  // namespace fe
#endif
