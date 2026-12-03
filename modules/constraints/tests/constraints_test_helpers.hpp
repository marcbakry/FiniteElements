#pragma once
// Helpers of the tests of module 4: random constraint lines, random matrices, and the solution of a constrained system
// computed independently of the module (Lagrange multipliers in long double).

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "fe/constraints/affine_constraints.hpp"
#include "fe/constraints/linear_system.hpp"
#include "fe_test_helpers.hpp"

namespace fe::test {

/// A constraint as the tests give it: x_dof = sum of c x_k over the terms (k, c), plus value.
template <class T>
struct TestLine {
  Index dof;
  std::vector<std::pair<Index, T>> terms;
  T value;
};

/// Random lines on n unknowns: about a third of the unknowns are constrained; half of these lines are Dirichlet lines,
/// the others have 1 to 3 masters taken among the unknowns of larger number, so that some masters are constrained
/// themselves (chains) but no cycle can occur. Values and coefficients are uniform in [-2, 2] and [-1, 1].
template <class T>
std::vector<TestLine<T>> random_lines(Index n, unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> value(-2, 2), coefficient(-1, 1), unit(0, 1);
  std::vector<TestLine<T>> lines;
  for (Index s = 0; s < n; ++s) {
    if (unit(random) > 1.0 / 3.0) continue;
    TestLine<T> line{s, {}, static_cast<T>(value(random))};
    if (unit(random) < 0.5 && s + 1 < n) {
      std::uniform_int_distribution<Index> master(s + 1, n - 1);
      const int count = 1 + static_cast<int>(unit(random) * 3);
      for (int t = 0; t < count; ++t) line.terms.emplace_back(master(random), static_cast<T>(coefficient(random)));
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

/// Closed constraints made of the lines, added in their order.
template <class T>
AffineConstraints<T> make_constraints(Index n, const std::vector<TestLine<T>>& lines) {
  AffineConstraints<T> constraints(n);
  for (const TestLine<T>& line : lines) constraints.constrain(line.dof, line.terms, line.value);
  constraints.close();
  return constraints;
}

/// A random rows x cols matrix, entries uniform in [-1, 1].
template <class T>
Matrix<T> random_matrix(Index rows, Index cols, unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> entry(-1, 1);
  Matrix<T> m(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) m(i, j) = static_cast<T>(entry(random));
  return m;
}

/// A random n x n matrix with n added to its diagonal (well conditioned): non-symmetric, or symmetric positive definite.
template <class T>
Matrix<T> random_system(Index n, unsigned seed, bool symmetric) {
  Matrix<T> a = random_matrix<T>(n, n, seed);
  if (symmetric) a = (a + a.transpose()).eval() / T(2);
  a.diagonal().array() += static_cast<T>(n);
  return a;
}

/// The solution of A X = B under the lines (the last line given for an unknown wins), computed independently of the
/// module: the lines as given (masters not resolved) are the rows of Q x = h, and [A Q^T; Q 0] [X; L] = [B; h] is
/// solved in long double. Its X satisfies the constraints and C^T (A X - B) = 0, which defines both methods.
template <class T>
Matrix<T> reference_solution(const Matrix<T>& a, const Matrix<T>& b, const std::vector<TestLine<T>>& lines) {
  using L = long double;
  using MatrixL = Eigen::Matrix<L, Eigen::Dynamic, Eigen::Dynamic>;
  const Index n = a.rows();
  std::vector<const TestLine<T>*> last(static_cast<std::size_t>(n), nullptr);
  for (const TestLine<T>& line : lines) last[static_cast<std::size_t>(line.dof)] = &line;
  std::vector<const TestLine<T>*> kept;
  for (const TestLine<T>* line : last)
    if (line) kept.push_back(line);
  const Index m = static_cast<Index>(kept.size());
  MatrixL system = MatrixL::Zero(n + m, n + m);
  MatrixL right = MatrixL::Zero(n + m, b.cols());
  system.topLeftCorner(n, n) = a.template cast<L>();
  right.topRows(n) = b.template cast<L>();
  for (Index k = 0; k < m; ++k) {
    const TestLine<T>& line = *kept[static_cast<std::size_t>(k)];
    system(n + k, line.dof) += 1;
    for (const auto& [master, c] : line.terms) system(n + k, master) -= static_cast<L>(c);
    right.row(n + k).setConstant(static_cast<L>(line.value));
  }
  system.topRightCorner(n, m) = system.bottomLeftCorner(m, n).transpose();
  const MatrixL x = system.partialPivLu().solve(right);
  return x.topRows(n).template cast<T>();
}

/// max |a - b| / max(1, max |b|).
template <class T>
T relative_error(const Matrix<T>& a, const Matrix<T>& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return std::numeric_limits<T>::infinity();
  if (a.size() == 0) return T(0);
  return (a - b).cwiseAbs().maxCoeff() / std::max(T(1), b.cwiseAbs().maxCoeff());
}

/// The constraints seen through expand(): g (num_dofs x 1) and C (num_dofs x num_free), x = C x_r + g.
template <class T>
std::pair<Matrix<T>, Matrix<T>> probe(const AffineConstraints<T>& constraints) {
  const Index nf = static_cast<Index>(constraints.free_dofs().size());
  const Matrix<T> g = expand(constraints, Matrix<T>::Zero(nf, 1));
  Matrix<T> c = expand(constraints, Matrix<T>::Identity(nf, nf));
  c.colwise() -= g.col(0);
  return {g, c};
}

}  // namespace fe::test
