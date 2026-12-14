#pragma once
/// \file
/// Restarted GMRES with several right sides, preconditioned on the right by a decomposition, for any format of module
/// linalg and any MatrixGenerator.

#include <algorithm>
#include <cmath>
#include <complex>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/detail/common.hpp"
#include "fe/linalg/detail/threads.hpp"
#include "fe/linalg/generator.hpp"

namespace fe {

struct GmresOptions {
  double tolerance = 1e-8;  ///< relative residual of each column, |b - A x| / |b|
  int restart = 50;         ///< Krylov vectors per cycle
  int max_iterations = 1000;
  int threads = 1;  ///< threads of the products and of the solves; 0 for every hardware thread
};

struct GmresResult {
  int iterations = 0;
  double residual = 0;  ///< the relative residual reached, computed from b - A x
  bool converged = false;
};

namespace detail {

/// Y = A X, for the formats (multiply) and the generators (apply).
template <class Operator, class S>
void operator_product(const Operator& A, const Matrix<S>& X, Matrix<S>& Y, int threads) {
  Y.resize(A.rows(), X.cols());
  if constexpr (std::is_base_of_v<MatrixGenerator<S>, Operator>) {
    Y.setZero();
    A.apply(S(1), X, Y);
  } else {
    A.multiply(S(1), X, S(0), Y, threads);
  }
}

/// The plane rotation [c s; -conj(s) c] that maps (a, b) to (r, 0), with c real.
template <class S>
void givens_rotation(const S& a, const S& b, RealOf<S>& c, S& s) {
  using std::abs;
  using std::sqrt;
  const RealOf<S> na = abs(a), nb = abs(b);
  if (nb == 0) {
    c = 1;
    s = S(0);
  } else if (na == 0) {
    c = 0;
    s = S(1);
  } else {
    const RealOf<S> rho = sqrt(na * na + nb * nb);
    c = na / rho;
    if constexpr (std::is_same_v<S, RealOf<S>>)
      s = (a / na) * b / rho;
    else
      s = (a / na) * std::conj(b) / rho;
  }
}

template <class S>
S conjugate_value(const S& value) {
  if constexpr (std::is_same_v<S, RealOf<S>>)
    return value;
  else
    return std::conj(value);
}

}  // namespace detail

/// Solves A X = B by restarted GMRES, preconditioned on the right by M when it is not null (a decomposition of A, or
/// of an approximation of A such as an H-LU at a coarse tolerance). A is a DenseMatrix, an HMatrix, a BlockMatrix or
/// a MatrixGenerator; its scalar gives the scalar of B, X and M. X holds the initial guesses and receives the
/// solutions. Each column has its own Krylov space, and the columns that have not converged share each product with A
/// and each solve with M. A column of B that is zero gets X = 0. Returns one result per column, whose residual is
/// computed from B - A X at the end. Throws std::invalid_argument for sizes that do not match, a negative number of
/// threads, a tolerance that is not positive, and restart < 1.
template <class Operator>
std::vector<GmresResult> gmres(const Operator& A, Eigen::Ref<const Matrix<typename Operator::Scalar>> B,
                               MatrixOut<typename Operator::Scalar> X,
                               const Decomposition<typename Operator::Scalar>* M = nullptr,
                               const GmresOptions& options = {}) {
  using S = typename Operator::Scalar;
  using R = detail::RealOf<S>;
  const char* where = "gmres";
  const int threads = detail::worker_count(options.threads, where);
  const Index n = A.rows();
  if (A.cols() != n) detail::invalid_argument(std::string(where) + ": the matrix is " + detail::size_text(n, A.cols()));
  if (B.rows() != n || X.rows() != n || X.cols() != B.cols())
    detail::invalid_argument(std::string(where) + ": B is " + detail::size_text(B.rows(), B.cols()) + " and X is " +
                             detail::size_text(X.rows(), X.cols()) + " for a matrix of " + std::to_string(n) +
                             " rows");
  if (M && M->size() != n)
    detail::invalid_argument(std::string(where) + ": the preconditioner has " + std::to_string(M->size()) +
                             " rows for a matrix of " + std::to_string(n));
  if (!(options.tolerance > 0) || options.restart < 1 || options.max_iterations < 0)
    detail::invalid_argument(std::string(where) + ": the tolerance must be positive, restart at least 1 and "
                                                  "max_iterations not negative");
  const Index columns = B.cols();
  const int m = options.restart;
  std::vector<GmresResult> results(static_cast<std::size_t>(columns));
  std::vector<double> norm_b(static_cast<std::size_t>(columns));
  std::vector<Index> active;
  for (Index c = 0; c < columns; ++c) {
    norm_b[static_cast<std::size_t>(c)] = static_cast<double>(B.col(c).norm());
    if (norm_b[static_cast<std::size_t>(c)] == 0) {
      X.col(c).setZero();
      results[static_cast<std::size_t>(c)].converged = true;
    } else {
      active.push_back(c);
    }
  }

  Matrix<S> XA, RA;
  while (!active.empty()) {
    // The true residuals of the active columns: those that converged, or have no iteration left, stop here.
    XA.resize(n, static_cast<Index>(active.size()));
    for (std::size_t q = 0; q < active.size(); ++q) XA.col(static_cast<Index>(q)) = X.col(active[q]);
    detail::operator_product(A, XA, RA, threads);
    std::vector<Index> cycle;
    std::vector<Vector<S>> start;
    for (std::size_t q = 0; q < active.size(); ++q) {
      const Index c = active[q];
      GmresResult& result = results[static_cast<std::size_t>(c)];
      Vector<S> r = B.col(c) - RA.col(static_cast<Index>(q));
      result.residual = static_cast<double>(r.norm()) / norm_b[static_cast<std::size_t>(c)];
      result.converged = result.residual <= options.tolerance;
      if (!result.converged && result.iterations < options.max_iterations) {
        cycle.push_back(c);
        start.push_back(std::move(r));
      }
    }
    active = cycle;
    if (active.empty()) break;

    // One cycle of Arnoldi with modified Gram-Schmidt and Givens rotations, for every active column.
    const std::size_t a = active.size();
    std::vector<Matrix<S>> V(a), H(a);
    std::vector<Vector<S>> g(a), s(a);
    std::vector<Vector<R>> cosines(a);
    std::vector<int> steps(a, 0);
    std::vector<bool> extending(a, true);
    for (std::size_t q = 0; q < a; ++q) {
      const R beta = start[q].norm();
      V[q].resize(n, m + 1);
      V[q].col(0) = start[q] / beta;
      H[q] = Matrix<S>::Zero(m + 1, m);
      g[q] = Vector<S>::Zero(m + 1);
      g[q](0) = beta;
      s[q].resize(m);
      cosines[q].resize(m);
    }
    Matrix<S> Z, W;
    for (int j = 0; j < m; ++j) {
      std::vector<std::size_t> extended;
      for (std::size_t q = 0; q < a; ++q)
        if (extending[q]) extended.push_back(q);
      if (extended.empty()) break;
      Z.resize(n, static_cast<Index>(extended.size()));
      for (std::size_t e = 0; e < extended.size(); ++e) Z.col(static_cast<Index>(e)) = V[extended[e]].col(j);
      if (M) M->solve(Z, threads);
      detail::operator_product(A, Z, W, threads);
      for (std::size_t e = 0; e < extended.size(); ++e) {
        const std::size_t q = extended[e];
        auto w = W.col(static_cast<Index>(e));
        for (int i = 0; i <= j; ++i) {
          const S h = V[q].col(i).dot(w);  // v_i^H w
          H[q](i, j) = h;
          w -= h * V[q].col(i);
        }
        const R next = w.norm();
        H[q](j + 1, j) = next;
        if (next > 0) V[q].col(j + 1) = w / next;
        for (int i = 0; i < j; ++i) {  // the earlier rotations
          const S top = H[q](i, j), bottom = H[q](i + 1, j);
          H[q](i, j) = cosines[q](i) * top + s[q](i) * bottom;
          H[q](i + 1, j) = -detail::conjugate_value(s[q](i)) * top + cosines[q](i) * bottom;
        }
        detail::givens_rotation(H[q](j, j), H[q](j + 1, j), cosines[q](j), s[q](j));
        H[q](j, j) = cosines[q](j) * H[q](j, j) + s[q](j) * H[q](j + 1, j);
        H[q](j + 1, j) = S(0);
        g[q](j + 1) = -detail::conjugate_value(s[q](j)) * g[q](j);
        g[q](j) = cosines[q](j) * g[q](j);
        steps[q] = j + 1;
        GmresResult& result = results[static_cast<std::size_t>(active[q])];
        ++result.iterations;
        const double estimate =
            static_cast<double>(std::abs(g[q](j + 1))) / norm_b[static_cast<std::size_t>(active[q])];
        if (estimate <= options.tolerance || next == 0 || result.iterations >= options.max_iterations)
          extending[q] = false;
      }
    }
    // X += M^{-1} V y, y solving the triangular least-squares system of each column.
    Matrix<S> U(n, static_cast<Index>(a));
    for (std::size_t q = 0; q < a; ++q) {
      const int k = steps[q];
      const Vector<S> y = H[q].topLeftCorner(k, k).template triangularView<Eigen::Upper>().solve(g[q].head(k));
      U.col(static_cast<Index>(q)).noalias() = V[q].leftCols(k) * y;
    }
    if (M) M->solve(U, threads);
    for (std::size_t q = 0; q < a; ++q) X.col(active[q]) += U.col(static_cast<Index>(q));
  }
  return results;
}

}  // namespace fe
