#pragma once
/// \file
/// Helpers of the tests of block matrices: a block matrix cut from an Eigen matrix with a format per block, a generator
/// of a given matrix, and the entries of a block matrix.

#include <memory>
#include <vector>

#include "linalg_test_helpers.hpp"

namespace fe::test {

/// What a block of a test matrix is: zero, dense in RAM, dense on disk, or defined by the user.
enum class Kind { zero, ram, disk, user };

/// A generator of a given matrix.
template <class S>
class MatrixOf final : public MatrixGenerator<S> {
 public:
  explicit MatrixOf(Matrix<S> m) : m_(std::move(m)) {}
  Index rows() const override { return m_.rows(); }
  Index cols() const override { return m_.cols(); }
  void entries(IndexList rows, IndexList cols, MatrixOut<S> out) const override {
    for (Index j = 0; j < cols.size(); ++j)
      for (Index i = 0; i < rows.size(); ++i) out(i, j) = m_(rows[i], cols[j]);
  }

 private:
  Matrix<S> m_;
};

/// The block matrix of `a` cut into blocks of the given sizes, block (r, c) of kind kinds[r * cols.size() + c]. The
/// zero blocks of `a` are set to zero, so that `a` is the matrix of the result.
template <class S>
BlockMatrix<S> block_matrix(Matrix<S>& a, const std::vector<Index>& rows, const std::vector<Index>& cols,
                            const std::vector<Kind>& kinds, const std::filesystem::path& folder) {
  BlockMatrix<S> result(rows, cols);
  for (int r = 0; r < result.block_rows(); ++r)
    for (int c = 0; c < result.block_cols(); ++c) {
      auto part = a.block(result.row_offset(r), result.col_offset(c), result.row_size(r), result.col_size(c));
      switch (kinds[static_cast<std::size_t>(r) * cols.size() + static_cast<std::size_t>(c)]) {
        case Kind::zero:
          part.setZero();
          break;
        case Kind::ram:
          result.put(r, c, DenseMatrix<S>(Matrix<S>(part)));
          break;
        case Kind::disk: {
          DenseMatrix<S> block(part.rows(), part.cols(), on_disk(folder));
          block.add(0, 0, part);
          result.put(r, c, std::move(block));
          break;
        }
        case Kind::user:
          result.put(r, c, std::make_shared<MatrixOf<S>>(Matrix<S>(part)));
          break;
      }
    }
  return result;
}

/// The matrix of a block matrix, through its product with the identity.
template <class S>
Matrix<S> entries(const BlockMatrix<S>& A) {
  Matrix<S> m(A.rows(), A.cols());
  A.multiply(S(1), Matrix<S>::Identity(A.cols(), A.cols()), S(0), m);
  return m;
}

}  // namespace fe::test
