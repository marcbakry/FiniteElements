#pragma once
/// \file
/// Helpers of the tests of H-matrices: clouds of points, matrices of kernels between them, and the entries of an
/// H-matrix.

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "fe/linalg/hmatrix.hpp"
#include "linalg_test_helpers.hpp"

namespace fe::test {

/// n points spread over the unit sphere, moved by `shift`.
inline Eigen::Matrix3Xd sphere_points(Index n, double shift = 0) {
  Eigen::Matrix3Xd x(3, n);
  for (Index i = 0; i < n; ++i) {
    const double z = 1 - 2 * (double(i) + 0.5) / double(n), r = std::sqrt(1 - z * z), p = 2.399963229728653 * double(i);
    x.col(i) << r * std::cos(p) + shift, r * std::sin(p), z;
  }
  return x;
}

/// The faces of the unit cube with k x k points each, and their normals.
struct Cube {
  Eigen::Matrix3Xd points, normals;
  explicit Cube(int k) : points(3, 6 * k * k), normals(Eigen::Matrix3Xd::Zero(3, 6 * k * k)) {
    Index at = 0;
    for (int f = 0; f < 6; ++f)
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j, ++at) {
          points(f % 3, at) = f < 3 ? 0 : 1;
          points((f + 1) % 3, at) = (i + 0.5) / k;
          points((f + 2) % 3, at) = (j + 0.5) / k;
          normals(f % 3, at) = f < 3 ? -1 : 1;
        }
  }
};

/// The cluster tree of points, in the real type of S.
template <class S>
std::shared_ptr<const ClusterTree<RealOf<S>>> tree_of(const Eigen::MatrixXd& points,
                                                      const ClusterOptions& options = {}) {
  return std::make_shared<const ClusterTree<RealOf<S>>>(points.cast<RealOf<S>>().eval(), options);
}

/// A generator of f(i, j), a function of the numbers of the row and of the column.
template <class S>
auto entries_of(Index rows, Index cols, std::function<std::complex<double>(Index, Index)> f) {
  return generator<S>(rows, cols, [f = std::move(f)](IndexList r, IndexList c, MatrixOut<S> out) {
    for (Index j = 0; j < c.size(); ++j)
      for (Index i = 0; i < r.size(); ++i) {
        const std::complex<double> value = f(r[i], c[j]);
        if constexpr (is_complex<S>)
          out(i, j) = S(static_cast<RealOf<S>>(value.real()), static_cast<RealOf<S>>(value.imag()));
        else
          out(i, j) = static_cast<S>(value.real());
      }
  });
}

/// exp(i k r) / r between two clouds (its real part for a real S), and `diagonal` where the points coincide.
template <class S>
auto wave(const Eigen::Matrix3Xd& x, const Eigen::Matrix3Xd& y, std::complex<double> k, double diagonal = 10) {
  return entries_of<S>(x.cols(), y.cols(), [x, y, k, diagonal](Index i, Index j) {
    const double r = (x.col(i) - y.col(j)).norm();
    return r < 1e-12 ? std::complex<double>(diagonal) : std::exp(std::complex<double>(0, 1) * k * r) / r;
  });
}

/// The matrix of a generator.
template <class S>
Matrix<S> matrix_of(const MatrixGenerator<S>& g) {
  Matrix<S> m(g.rows(), g.cols());
  g.entries(IndexVector::LinSpaced(g.rows(), 0, g.rows() - 1), IndexVector::LinSpaced(g.cols(), 0, g.cols() - 1), m);
  return m;
}

/// The matrix of an H-matrix, through its product with the identity.
template <class S>
Matrix<S> entries(const HMatrix<S>& A) {
  Matrix<S> m(A.rows(), A.cols());
  A.multiply(S(1), Matrix<S>::Identity(A.cols(), A.cols()), S(0), m, 8);
  return m;
}

/// |a - b| / |b| in the Frobenius norm.
template <class S>
double distance_to(const Matrix<S>& a, const Matrix<S>& b) {
  return double((a - b).norm()) / double(b.norm());
}

/// The largest relative error of a low-rank block of an H-matrix, in the Frobenius norm of the block. The error of the
/// whole matrix hides that of a few blocks.
template <class S>
double worst_block(const HMatrix<S>& A, const Matrix<S>& exact) {
  const Matrix<S> difference = entries(A) - exact;
  const auto& rows = detail::ClusterAccess::order(*detail::HAccess<S>::rows(A));
  const auto& cols = detail::ClusterAccess::order(*detail::HAccess<S>::cols(A));
  double worst = 0;
  for (const auto* leaf : detail::HAccess<S>::leaves(A)) {
    if (leaf->kind != detail::HKind::low_rank) continue;
    const IndexVector i = rows.segment(leaf->i, leaf->m), j = cols.segment(leaf->j, leaf->n);
    const double size = double(Matrix<S>(exact(i, j)).norm());
    if (size > 0) worst = std::max(worst, double(Matrix<S>(difference(i, j)).norm()) / size);
  }
  return worst;
}

/// A tolerance that the precision of S can reach.
template <class S>
double tolerance_for(double tolerance) {
  return std::is_same_v<RealOf<S>, float> ? std::max(tolerance, 1e-3) : tolerance;
}

inline MatrixOptions h_options(double tolerance, int threads = 8) {
  MatrixOptions o;
  o.threads = threads;
  o.hierarchical.tolerance = tolerance;
  return o;
}

}  // namespace fe::test
