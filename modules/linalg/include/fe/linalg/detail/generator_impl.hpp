#pragma once
/// \file
/// The default product of a MatrixGenerator.

#include <algorithm>
#include <string>

namespace fe {

template <class S>
void MatrixGenerator<S>::apply(S alpha, Eigen::Ref<const Matrix<S>> X, MatrixOut<S> Y) const {
  const Index m = rows(), n = cols();
  if (X.rows() != n || Y.rows() != m || X.cols() != Y.cols())
    detail::invalid_argument("MatrixGenerator::apply: X is " + std::to_string(X.rows()) + " x " +
                             std::to_string(X.cols()) + " and Y is " + std::to_string(Y.rows()) + " x " +
                             std::to_string(Y.cols()) + " for a " + std::to_string(m) + " x " + std::to_string(n) +
                             " matrix");
  constexpr Index block = 256;
  Matrix<S> entries_block;
  IndexVector row_indices, col_indices;
  for (Index i = 0; i < m; i += block) {
    const Index h = std::min(block, m - i);
    row_indices = IndexVector::LinSpaced(h, i, i + h - 1);
    for (Index j = 0; j < n; j += block) {
      const Index w = std::min(block, n - j);
      col_indices = IndexVector::LinSpaced(w, j, j + w - 1);
      entries_block.resize(h, w);
      entries(row_indices, col_indices, entries_block);
      Y.middleRows(i, h).noalias() += alpha * entries_block * X.middleRows(j, w);
    }
  }
}

}  // namespace fe
