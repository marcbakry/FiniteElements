#pragma once
/// \file
/// Helpers shared by the tests of all the modules.

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <limits>

namespace fe::test {

/// Every typed test runs for these floating-point types.
using Scalars = ::testing::Types<float, double>;

/// Tolerance of `factor` machine epsilons of T.
template <class T>
T tolerance(double factor = 100.0) {
  return static_cast<T>(factor) * std::numeric_limits<T>::epsilon();
}

/// True if |a - b| <= tol * max(1, |a|, |b|).
template <class T>
bool near(T a, T b, T tol) {
  using std::abs;
  return abs(a - b) <= tol * std::max({T(1), abs(a), abs(b)});
}

/// True if every entry of the matrix differs from the identity by at most tol.
template <class Derived>
bool near_identity(const Eigen::MatrixBase<Derived>& m, typename Derived::Scalar tol) {
  if (m.rows() != m.cols()) return false;
  using Scalar = typename Derived::Scalar;
  for (Eigen::Index j = 0; j < m.cols(); ++j)
    for (Eigen::Index i = 0; i < m.rows(); ++i)
      if (!(std::abs(m(i, j) - (i == j ? Scalar(1) : Scalar(0))) <= tol)) return false;  // also rejects NaN
  return true;
}

}  // namespace fe::test
