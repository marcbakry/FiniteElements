#pragma once
/// \file
/// Matrices defined by their entries: the one input from which every format of module linalg is built. Module bem
/// implements it for its operators, and a user implements it for any other matrix, by deriving from MatrixGenerator or
/// with fe::generator and a callable.

#include <Eigen/Core>

#include <string>
#include <type_traits>
#include <utility>

#include "fe/reference/types.hpp"

namespace fe {

/// Indices of rows or of columns.
using IndexVector = Eigen::Matrix<Index, Eigen::Dynamic, 1>;
using IndexList = Eigen::Ref<const IndexVector>;

/// An axis-aligned box: its lower and upper corners, d entries each.
struct Box {
  Eigen::VectorXd lower, upper;
};

/// A matrix given by its entries. The functions are called from several threads at once, and must not modify shared
/// state.
template <class S>
class MatrixGenerator {
 public:
  using Scalar = S;

  virtual ~MatrixGenerator() = default;
  virtual Index rows() const = 0;
  virtual Index cols() const = 0;
  /// out(i, j) = A(rows[i], cols[j]), with out of size rows.size() x cols.size(). Asked for by blocks, never entry by
  /// entry.
  virtual void entries(IndexList rows, IndexList cols, MatrixOut<S> out) const = 0;

  // --- optional paths, which speed up a construction; the defaults are always correct ---

  /// True if every entry between the rows whose supports lie in `row_box` and the columns in `col_box` is below
  /// `tolerance` times the largest entry of the matrix. Such a block is stored as zero without computing any entry:
  /// the path of kernels that decay exponentially. Default: false.
  virtual bool negligible(const Box& row_box, const Box& col_box, double tolerance) const {
    (void)row_box, (void)col_box, (void)tolerance;
    return false;
  }
  /// Y += alpha A X without forming A (a fast method, for example), with any number of columns. Used by the products of
  /// a block kept in this form, and by gmres. Default: through entries(), by blocks of 256 x 256, on one thread.
  virtual void apply(S alpha, Eigen::Ref<const Matrix<S>> X, MatrixOut<S> Y) const;
};

namespace detail {

/// The generator of fe::generator.
template <class S, class F>
class CallableGenerator final : public MatrixGenerator<S> {
 public:
  CallableGenerator(Index rows, Index cols, F f) : rows_(rows), cols_(cols), f_(std::move(f)) {}
  Index rows() const override { return rows_; }
  Index cols() const override { return cols_; }
  void entries(IndexList rows, IndexList cols, MatrixOut<S> out) const override { f_(rows, cols, out); }

 private:
  Index rows_, cols_;
  F f_;
};

}  // namespace detail

/// A generator from a callable f(IndexList rows, IndexList cols, MatrixOut<Scalar> out), kept by value: for small
/// programs and tests. Throws std::invalid_argument for negative sizes.
template <class Scalar, class F>
detail::CallableGenerator<Scalar, std::decay_t<F>> generator(Index rows, Index cols, F&& f) {
  if (rows < 0 || cols < 0)
    detail::invalid_argument("generator: negative sizes " + std::to_string(rows) + " x " + std::to_string(cols));
  return detail::CallableGenerator<Scalar, std::decay_t<F>>(rows, cols, std::forward<F>(f));
}

}  // namespace fe

#include "fe/linalg/detail/generator_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MATRIX_GENERATOR(S) extern template class MatrixGenerator<S>;
FE_FOR_EACH_SCALAR(FE_DECLARE_MATRIX_GENERATOR)
FE_FOR_EACH_COMPLEX(FE_DECLARE_MATRIX_GENERATOR)
#undef FE_DECLARE_MATRIX_GENERATOR
}  // namespace fe
#endif
