#pragma once
/// \file
/// Implementation of the products of matrix_free.hpp (included by it): the engine of the assembly computes the local
/// products, gathering the entries of X at the columns of each cell or facet and scattering its rows into Y.

#include <functional>
#include <string>
#include <utility>

namespace fe {
namespace detail {

/// True if the memory of two views overlaps.
template <class X, class Y>
bool overlap(const X& x, const Y& y) {
  if (x.size() == 0 || y.size() == 0) return false;
  const auto range = [](const auto& v) {
    const auto* begin = v.data();
    const auto* end = begin + (v.cols() - 1) * v.outerStride() + v.rows();
    return std::make_pair(static_cast<const void*>(begin), static_cast<const void*>(end));
  };
  const auto a = range(x);
  const auto b = range(y);
  const std::less<const void*> less;
  return less(a.first, b.second) && less(b.first, a.second);
}

/// The checks of apply on the sizes of X and Y and on their overlap.
template <class Scalar, class TestSpace, class TrialSpace>
void check_product(const BilinearForm<Scalar, TestSpace, TrialSpace>& a, const Eigen::Ref<const Matrix<Scalar>>& X,
                   const MatrixOut<Scalar>& Y, const char* where) {
  using TestTraits = SpaceTraits<TestSpace>;
  using TrialTraits = SpaceTraits<TrialSpace>;
  const Index rows = TestTraits::num_dofs(a.test());
  const Index cols = TrialTraits::num_dofs(a.trial());
  if (X.rows() != cols)
    invalid_argument(std::string(where) + ": X has " + counted(X.rows(), "row", "rows") + ", and the trial " +
                     (TrialTraits::is_product ? "product" : "space") + " has " + counted(cols, "DOF", "DOFs"));
  if (Y.rows() != rows)
    invalid_argument(std::string(where) + ": Y has " + counted(Y.rows(), "row", "rows") + ", and the test " +
                     (TestTraits::is_product ? "product" : "space") + " has " + counted(rows, "DOF", "DOFs"));
  if (X.cols() != Y.cols())
    invalid_argument(std::string(where) + ": X has " + counted(X.cols(), "column", "columns") + ", and Y has " +
                     std::to_string(Y.cols()));
  if (overlap(X, Y)) invalid_argument(std::string(where) + ": X and Y overlap");
}

/// A storage that keeps the diagonal entries of the local matrices.
template <class Scalar>
struct DiagonalSink {
  Eigen::Ref<Vector<Scalar>>* d;
  void add_entry(Index i, Index j, const Scalar& value) {
    if (i == j) (*d)(i) += value;
  }
};

}  // namespace detail

template <class Scalar, class TestSpace, class TrialSpace>
void apply(const BilinearForm<Scalar, TestSpace, TrialSpace>& a,
           detail::NonDeduced<Eigen::Ref<const Matrix<Scalar>>> X, detail::NonDeduced<MatrixOut<Scalar>> Y,
           const AssemblyOptions& options) {
  const char* where = "apply";
  detail::check_product(a, X, Y, where);
  const detail::Assembler<Scalar, TestSpace, TrialSpace> engine(&a, nullptr, options.threads, where);
  const Index columns = X.cols();
  if (columns == 0) return;
  engine.products(
      columns,
      [&X](Span<Index> cols, Matrix<Scalar>& local) {
        for (Index j = 0; j < cols.size(); ++j) local.row(j) = X.row(cols[j]);
      },
      [&Y, columns](Span<Index> rows, const Scalar* values) {
        const Index m = rows.size();
        for (Index c = 0; c < columns; ++c)
          for (Index i = 0; i < m; ++i) Y(rows[i], c) += values[i + m * c];
      });
}

template <class Scalar, class Space>
void diagonal(const BilinearForm<Scalar, Space, Space>& a, detail::NonDeduced<Eigen::Ref<Vector<Scalar>>> d,
              const AssemblyOptions& options) {
  const char* where = "diagonal";
  using Traits = detail::SpaceTraits<Space>;
  if (&a.test() != &a.trial())
    detail::invalid_argument(std::string(where) + ": the test and trial spaces are not the same object");
  const Index n = Traits::num_dofs(a.test());
  if (d.size() != n)
    detail::invalid_argument(std::string(where) + ": d has " + detail::counted(d.size(), "entry", "entries") +
                             ", and the " + (Traits::is_product ? "product" : "space") + " has " +
                             detail::counted(n, "DOF", "DOFs"));
  const detail::Assembler<Scalar, Space, Space> engine(&a, nullptr, options.threads, where);
  detail::DiagonalSink<Scalar> sink{&d};
  detail::NoSink none;
  engine.run(sink, none);
}

}  // namespace fe
