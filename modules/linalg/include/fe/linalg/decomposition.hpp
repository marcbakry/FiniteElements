#pragma once
/// \file
/// Decompositions of square matrices: LU, Cholesky and LDL^T, computed in place and in parallel, in RAM or on disk
/// where the matrix is, with any number of right sides, saved to a file and read back.

#include <filesystem>
#include <memory>

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/block_factors.hpp"
#include "fe/linalg/detail/dense_factors.hpp"
#include "fe/linalg/detail/h_factors.hpp"
#include "fe/linalg/files.hpp"
#include "fe/linalg/hmatrix.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

/// The factors of a square matrix, computed in parallel and in place: the factors take the storage of the matrix, in
/// RAM or on disk.
/// - Dense: LU with partial pivoting over whole columns, Cholesky (L L^H) and LDL^T (L D L^T, without pivoting), by a
///   left-looking algorithm on panels of options.tile columns, the same in RAM and on disk. On disk, two panels of
///   n x tile entries must fit in the budget, and the first panels that fit in the rest of it stay in RAM.
/// - Hierarchical: H-LU, H-Cholesky and H-LDL^T (detail/h_elimination.hpp), whose products are truncated to
///   options.hierarchical.tolerance and max_rank. A coarse tolerance gives a preconditioner for gmres. LU pivots inside
///   the blocks of the leaves of the cluster tree only.
/// - Blocks: the right-looking block algorithm (detail/block_factors.hpp), each diagonal block factorised as a dense
///   matrix (LU pivots inside it), without pivoting across blocks. The diagonal blocks must be square and not zero. The
///   zero blocks that receive products become dense blocks, on disk when they do not fit with the blocks in RAM in the
///   budget of options.memory; sparse blocks and blocks of the user are built as dense blocks first. With a
///   hierarchical block, or clusters given by BlockMatrix::set_clusters, the whole matrix is factorised as one
///   H-matrix: the other blocks are cut along the clusters of their rows and columns, and LU pivots inside the leaves
///   of these clusters. A sparse block, or a zero block that receives products, is hierarchical when its rows and its
///   columns have clusters, and dense otherwise; the parts of a sparse block without entries take no memory.
/// cholesky and ldlt read the lower triangle only (the lower blocks, and the lower triangle of the diagonal ones). The
/// factors do not depend on the number of threads, and a matrix on disk gives the same bits as the same matrix in RAM
/// (with the same tile if it is dense). Move-only.
template <class S>
class Decomposition {
 public:
  using Scalar = S;

  /// Factorises A in place: A is moved in and becomes empty, and its storage holds the factors. To keep A, pass
  /// A.copy(). Throws std::invalid_argument for a matrix that is not square, and std::runtime_error for a zero pivot
  /// (lu, ldlt) or a pivot that is not positive (cholesky), and when the panels of a matrix on disk do not fit in the
  /// budget of options.memory.
  explicit Decomposition(DenseMatrix<S>&& A, Factorization kind = Factorization::lu, const MatrixOptions& options = {});
  /// The same for an H-matrix, which must have the same clusters for its rows and its columns. The factors stay where
  /// the matrix is, in RAM or on disk; the blocks on disk that are read again are kept in half of the budget.
  explicit Decomposition(HMatrix<S>&& A, Factorization kind = Factorization::lu, const MatrixOptions& options = {});
  /// The same for a block matrix, which must have square diagonal blocks (the same sizes for its row and column
  /// blocks); a zero diagonal block throws std::runtime_error. Its hierarchical blocks must have the same cluster tree
  /// for the rows and for the columns of the same number, which is that of BlockMatrix::set_clusters if it was called.
  explicit Decomposition(BlockMatrix<S>&& A, Factorization kind = Factorization::lu, const MatrixOptions& options = {});

  Decomposition(Decomposition&&) noexcept = default;
  Decomposition& operator=(Decomposition&&) noexcept = default;
  Decomposition(const Decomposition&) = delete;
  Decomposition& operator=(const Decomposition&) = delete;
  ~Decomposition() = default;

  /// The number of rows of the matrix.
  Index size() const noexcept { return size_; }
  Factorization kind() const noexcept { return kind_; }

  /// B <- A^-1 B, in place, with any number of columns, all solved together by matrix-matrix operations on `threads`
  /// threads (0: every hardware thread). With hierarchical factors, the threads share the columns, so the last bits may
  /// depend on their number. Throws std::invalid_argument if B does not have size() rows.
  void solve(MatrixOut<S> B, int threads = 1) const;

  /// Writes everything needed to rebuild the decomposition to one file (files.hpp), and reads it back; load() reads the
  /// budget of `memory` to decide where the factors live, and throws std::invalid_argument for a file that holds
  /// something else.
  void save(const std::filesystem::path& file) const;
  static Decomposition load(const std::filesystem::path& file, const MemoryOptions& memory = {});

 private:
  Decomposition() = default;
  void check(const char* where) const;

  Factorization kind_ = Factorization::lu;
  Index size_ = 0;
  std::unique_ptr<detail::Factors<S>> factors_;
};

}  // namespace fe

#include "fe/linalg/detail/decomposition_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_DECOMPOSITION(S)                \
  extern template class detail::DenseFactors<S>; \
  extern template class detail::BlockFactors<S>; \
  extern template class detail::HFactors<S>;     \
  extern template class Decomposition<S>;
FE_FOR_EACH_SCALAR(FE_DECLARE_DECOMPOSITION)
FE_FOR_EACH_COMPLEX(FE_DECLARE_DECOMPOSITION)
#undef FE_DECLARE_DECOMPOSITION
}  // namespace fe
#endif
