#pragma once
/// \file
/// Internal: definitions of the polynomial templates (included by polynomials.hpp).

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace fe {
namespace detail {

/// Checks the degrees of an orthonormal basis and returns them per direction (std::invalid_argument if invalid).
std::array<int, 3> polynomial_degrees(Shape shape, const Orders& degrees, PolynomialSpace space);

/// P_m^(a,b)(x) by the three-term recurrence.
template <class R>
R jacobi_value(int m, R a, R b, R x) {
  if (m == 0) return R(1);
  R p0 = R(1);
  R p1 = ((a + b + 2) * x + (a - b)) / 2;
  for (int k = 1; k < m; ++k) {
    const R s = 2 * k + a + b;
    const R p2 = ((s + 1) * ((s + 2) * s * x + a * a - b * b) * p1 - 2 * (k + a) * (k + b) * (s + 2) * p0) /
                 (2 * (k + 1) * (k + a + b + 1) * s);
    p0 = p1;
    p1 = p2;
  }
  return p1;
}

/// Value, gradient and Hessian (up to order O) of a function of Dim variables at one point.
template <class T, int Dim, int O>
struct Jet {
  T v = T(0);
  std::array<T, Dim> g{};
  std::array<T, Dim * Dim> h{};
};

template <class T, int Dim, int O>
Jet<T, Dim, O> constant_jet(T value) {
  Jet<T, Dim, O> j;
  j.v = value;
  return j;
}

/// Affine function with the given value at the point and the given gradient.
template <class T, int Dim, int O>
Jet<T, Dim, O> affine_jet(T value, const std::array<T, Dim>& gradient) {
  Jet<T, Dim, O> j;
  j.v = value;
  if constexpr (O >= 1) j.g = gradient;
  return j;
}

template <class T, int Dim, int O>
Jet<T, Dim, O> operator*(const Jet<T, Dim, O>& a, const Jet<T, Dim, O>& b) {
  Jet<T, Dim, O> r;
  r.v = a.v * b.v;
  if constexpr (O >= 1)
    for (int i = 0; i < Dim; ++i) r.g[i] = a.g[i] * b.v + a.v * b.g[i];
  if constexpr (O >= 2)
    for (int i = 0; i < Dim; ++i)
      for (int k = 0; k < Dim; ++k)
        r.h[Dim * i + k] = a.h[Dim * i + k] * b.v + a.v * b.h[Dim * i + k] + a.g[i] * b.g[k] + b.g[i] * a.g[k];
  return r;
}

/// c1 x + c2 y
template <class T, int Dim, int O>
Jet<T, Dim, O> combine(T c1, const Jet<T, Dim, O>& x, T c2, const Jet<T, Dim, O>& y) {
  Jet<T, Dim, O> r;
  r.v = c1 * x.v + c2 * y.v;
  if constexpr (O >= 1)
    for (int i = 0; i < Dim; ++i) r.g[i] = c1 * x.g[i] + c2 * y.g[i];
  if constexpr (O >= 2)
    for (int i = 0; i < Dim * Dim; ++i) r.h[i] = c1 * x.h[i] + c2 * y.h[i];
  return r;
}

template <class T, int Dim, int O>
Jet<T, Dim, O> scaled(T c, const Jet<T, Dim, O>& x) {
  return combine(c, x, T(0), x);
}

/// Scaled Jacobi polynomials R_k = P_k^(alpha,beta)(U/S) S^k for k = 0..m, from the jets of U, S and S2 = S^2.
/// With S = 1 they are the Jacobi polynomials of U.
template <class T, int Dim, int O>
void scaled_jacobi(int m, T alpha, T beta, const Jet<T, Dim, O>& U, const Jet<T, Dim, O>& S,
                   const Jet<T, Dim, O>& S2, Jet<T, Dim, O>* R) {
  R[0] = constant_jet<T, Dim, O>(T(1));
  if (m == 0) return;
  R[1] = combine((alpha + beta + 2) / 2, U, (alpha - beta) / 2, S);
  for (int k = 1; k < m; ++k) {
    const T s = 2 * k + alpha + beta;
    const T den = 2 * (k + 1) * (k + alpha + beta + 1) * s;
    const T a = (s + 1) * (s + 2) * s / den;
    const T b = (s + 1) * (alpha * alpha - beta * beta) / den;
    const T c = 2 * (k + alpha) * (k + beta) * (s + 2) / den;
    R[k + 1] = combine(T(1), combine(a, U, b, S) * R[k], -c, S2 * R[k - 1]);
  }
}

/// Jet of s^(-n) for s = 1 - z (3D), with s != 0.
template <class T, int O>
Jet<T, 3, O> inverse_power_jet(T s, int n) {
  Jet<T, 3, O> r;
  r.v = std::pow(s, T(-n));
  if constexpr (O >= 1) r.g[2] = T(n) * r.v / s;
  if constexpr (O >= 2) r.h[8] = T(n) * T(n + 1) * r.v / (s * s);
  return r;
}

/// Writes a jet into row f of the output, at point q, with the layout of orthonormal_polynomials.
template <class T, int Dim, int O>
void write_jet(MatrixOut<T>& out, int f, Eigen::Index q, const Jet<T, Dim, O>& phi) {
  if constexpr (O == 0) {
    out(f, q) = phi.v;
  } else if constexpr (O == 1) {
    for (int a = 0; a < Dim; ++a) out(f, Dim * q + a) = phi.g[a];
  } else {
    for (int a = 0; a < Dim * Dim; ++a) out(f, Dim * Dim * q + a) = phi.h[a];
  }
}

/// Orthonormal polynomials with derivatives up to order O (see orthonormal_polynomials).
template <class T, int Dim, int O>
void evaluate_orthonormal(Shape shape, const std::array<int, 3>& p, PolynomialSpace space, PointsIn<T, Dim> x,
                          MatrixOut<T>& out) {
  using J = Jet<T, Dim, O>;
  const J one = constant_jet<T, Dim, O>(T(1));
  const int pmax = *std::max_element(p.begin(), p.end());
  thread_local std::array<std::vector<J>, 3> seq;  // 1D sequences, reused between calls
  for (auto& s : seq)
    if (static_cast<int>(s.size()) < pmax + 1) s.resize(static_cast<std::size_t>(pmax + 1));

  for (Eigen::Index q = 0; q < x.cols(); ++q) {
    if constexpr (Dim == 0) {
      write_jet<T, Dim, O>(out, 0, q, one);
    } else if (shape == Shape::triangle) {
      if constexpr (Dim == 2) {
        const int n = p[0];
        const T xv = x(0, q), yv = x(1, q);
        const J S = affine_jet<T, Dim, O>(T(1) - yv, {T(0), T(-1)});
        const J U = affine_jet<T, Dim, O>(T(2) * xv - (T(1) - yv), {T(2), T(1)});
        const J t = affine_jet<T, Dim, O>(T(2) * yv - T(1), {T(0), T(2)});
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), U, S, S * S, seq[0].data());
        for (int i = 0; i <= n; ++i) {
          scaled_jacobi<T, Dim, O>(n - i, T(2 * i + 1), T(0), t, one, one, seq[1].data());
          for (int j = 0; j <= n - i; ++j) {
            const int d = i + j;
            const T c = std::sqrt(T((2 * i + 1) * (i + j + 1)));
            write_jet<T, Dim, O>(out, d * (d + 1) / 2 + j, q, scaled(c, seq[0][i] * seq[1][j]));
          }
        }
      }
    } else if (shape == Shape::tetrahedron) {
      if constexpr (Dim == 3) {
        const int n = p[0];
        const T xv = x(0, q), yv = x(1, q), zv = x(2, q);
        const J S1 = affine_jet<T, Dim, O>(T(1) - yv - zv, {T(0), T(-1), T(-1)});
        const J U1 = affine_jet<T, Dim, O>(T(2) * xv - (T(1) - yv - zv), {T(2), T(1), T(1)});
        const J S2 = affine_jet<T, Dim, O>(T(1) - zv, {T(0), T(0), T(-1)});
        const J U2 = affine_jet<T, Dim, O>(T(2) * yv - (T(1) - zv), {T(0), T(2), T(1)});
        const J t = affine_jet<T, Dim, O>(T(2) * zv - T(1), {T(0), T(0), T(2)});
        const J S2sq = S2 * S2;
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), U1, S1, S1 * S1, seq[0].data());
        for (int i = 0; i <= n; ++i) {
          scaled_jacobi<T, Dim, O>(n - i, T(2 * i + 1), T(0), U2, S2, S2sq, seq[1].data());
          for (int j = 0; j <= n - i; ++j) {
            const J qr = seq[0][i] * seq[1][j];
            scaled_jacobi<T, Dim, O>(n - i - j, T(2 * i + 2 * j + 2), T(0), t, one, one, seq[2].data());
            for (int k = 0; k <= n - i - j; ++k) {
              const int d = i + j + k;
              const T c = std::sqrt(T((2 * i + 1) * (i + j + 1) * (2 * i + 2 * j + 2 * k + 3)) / T(3));
              const int f = d * (d + 1) * (d + 2) / 6 + k * (d + 1) - k * (k - 1) / 2 + j;
              write_jet<T, Dim, O>(out, f, q, scaled(c, qr * seq[2][k]));
            }
          }
        }
      }
    } else if (shape == Shape::prism) {
      if constexpr (Dim == 3) {
        // Dubiner polynomials of (x, y) times sqrt(2k+1) P_k(2z - 1).
        const int n = p[0];
        const T xv = x(0, q), yv = x(1, q), zv = x(2, q);
        thread_local std::vector<J> triangle;
        triangle.resize(static_cast<std::size_t>((n + 1) * (n + 2) / 2));
        const J S = affine_jet<T, Dim, O>(T(1) - yv, {T(0), T(-1), T(0)});
        const J U = affine_jet<T, Dim, O>(T(2) * xv - (T(1) - yv), {T(2), T(1), T(0)});
        const J t = affine_jet<T, Dim, O>(T(2) * yv - T(1), {T(0), T(2), T(0)});
        const J tz = affine_jet<T, Dim, O>(T(2) * zv - T(1), {T(0), T(0), T(2)});
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), U, S, S * S, seq[0].data());
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), tz, one, one, seq[2].data());
        for (int k = 0; k <= n; ++k) seq[2][k] = scaled(std::sqrt(T(2 * k + 1)), seq[2][k]);
        for (int i = 0; i <= n; ++i) {
          scaled_jacobi<T, Dim, O>(n - i, T(2 * i + 1), T(0), t, one, one, seq[1].data());
          for (int j = 0; j <= n - i; ++j) {
            const int d = i + j;
            triangle[static_cast<std::size_t>(d * (d + 1) / 2 + j)] =
                scaled(std::sqrt(T((2 * i + 1) * (i + j + 1))), seq[0][i] * seq[1][j]);
          }
        }
        if (space == PolynomialSpace::tensor) {
          const int nt = (n + 1) * (n + 2) / 2;
          for (int k = 0; k <= n; ++k)
            for (int f = 0; f < nt; ++f)
              write_jet<T, Dim, O>(out, f + nt * k, q, triangle[static_cast<std::size_t>(f)] * seq[2][k]);
        } else {
          for (int d = 0; d <= n; ++d)
            for (int k = 0; k <= d; ++k)
              for (int j = 0; j <= d - k; ++j) {
                const int dt = d - k;
                const int f = d * (d + 1) * (d + 2) / 6 + k * (d + 1) - k * (k - 1) / 2 + j;
                write_jet<T, Dim, O>(out, f, q, triangle[static_cast<std::size_t>(dt * (dt + 1) / 2 + j)] * seq[2][k]);
              }
        }
      }
    } else if (shape == Shape::pyramid) {
      if constexpr (Dim == 3) {
        // Collapsed coordinates a = x / s, b = y / s, c = z with s = 1 - z. A_i = P_i(2a - 1) s^i and
        // B_j = P_j(2b - 1) s^j are polynomials. Total degree: A_i B_j P_k^(2i+2j+2,0)(2z - 1), i + j + k <= p.
        // Tensor (rational space): A_i B_j s^(-min(i,j)) P_k^(2m+2,0)(2z - 1), m = max(i, j), k <= p - m.
        const int n = p[0];
        const T xv = x(0, q), yv = x(1, q), zv = x(2, q);
        const T sv = T(1) - zv;
        const J S = affine_jet<T, Dim, O>(sv, {T(0), T(0), T(-1)});
        const J S2 = S * S;
        const J Ux = affine_jet<T, Dim, O>(T(2) * xv - sv, {T(2), T(0), T(1)});
        const J Uy = affine_jet<T, Dim, O>(T(2) * yv - sv, {T(0), T(2), T(1)});
        const J t = affine_jet<T, Dim, O>(T(2) * zv - T(1), {T(0), T(0), T(2)});
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), Ux, S, S2, seq[0].data());
        scaled_jacobi<T, Dim, O>(n, T(0), T(0), Uy, S, S2, seq[1].data());
        if (space == PolynomialSpace::tensor) {
          const bool apex = sv == T(0);
          if constexpr (O == 2)
            if (apex && n >= 1)
              invalid_argument("orthonormal_polynomials: the second derivatives of the rational pyramid space are "
                               "unbounded at the apex");
          int f = 0;
          for (int k = 0; k <= n; ++k)
            for (int j = 0; j <= n - k; ++j)
              for (int i = 0; i <= n - k; ++i, ++f) {
                const int m = std::max(i, j), r = std::min(i, j);
                const T c = std::sqrt(T((2 * i + 1) * (2 * j + 1) * (2 * k + 2 * m + 3)) / T(3));
                if (apex && r > 0) {
                  // Limit along the axis: zero, except the gradient of i = j = 1, which is
                  // c P_k^(4,0)(1) (-2, -2, -1).
                  J phi;
                  if constexpr (O >= 1) {
                    if (m == 1) {
                      const T value = c * jacobi_value(k, T(4), T(0), T(1));
                      phi.g = {T(-2) * value, T(-2) * value, -value};
                    }
                  }
                  write_jet<T, Dim, O>(out, f, q, phi);
                  continue;
                }
                scaled_jacobi<T, Dim, O>(k, T(2 * m + 2), T(0), t, one, one, seq[2].data());
                J phi = seq[0][i] * seq[1][j] * seq[2][k];
                if (r > 0) phi = phi * inverse_power_jet<T, O>(sv, r);
                write_jet<T, Dim, O>(out, f, q, scaled(c, phi));
              }
        } else {
          for (int i = 0; i <= n; ++i)
            for (int j = 0; j <= n - i; ++j) {
              const J ab = seq[0][i] * seq[1][j];
              scaled_jacobi<T, Dim, O>(n - i - j, T(2 * i + 2 * j + 2), T(0), t, one, one, seq[2].data());
              for (int k = 0; k <= n - i - j; ++k) {
                const int d = i + j + k;
                const T c = std::sqrt(T((2 * i + 1) * (2 * j + 1) * (2 * d + 3)) / T(3));
                const int f = d * (d + 1) * (d + 2) / 6 + k * (d + 1) - k * (k - 1) / 2 + j;
                write_jet<T, Dim, O>(out, f, q, scaled(c, ab * seq[2][k]));
              }
            }
        }
      }
    } else {
      // Line, quadrangle, hexahedron: sqrt(2i+1) P_i(2 x_d - 1) in each direction.
      const bool tensor = space == PolynomialSpace::tensor || Dim == 1;
      for (int d = 0; d < Dim; ++d) {
        std::array<T, Dim> gradient{};
        gradient[d] = T(2);
        const J t = affine_jet<T, Dim, O>(T(2) * x(d, q) - T(1), gradient);
        const int m = tensor ? p[d] : p[0];
        scaled_jacobi<T, Dim, O>(m, T(0), T(0), t, one, one, seq[d].data());
        for (int i = 0; i <= m; ++i) seq[d][i] = scaled(std::sqrt(T(2 * i + 1)), seq[d][i]);
      }
      if constexpr (Dim == 1) {
        for (int i = 0; i <= p[0]; ++i) write_jet<T, Dim, O>(out, i, q, seq[0][i]);
      } else if constexpr (Dim == 2) {
        if (tensor) {
          for (int j = 0; j <= p[1]; ++j)
            for (int i = 0; i <= p[0]; ++i)
              write_jet<T, Dim, O>(out, i + (p[0] + 1) * j, q, seq[0][i] * seq[1][j]);
        } else {
          for (int d = 0; d <= p[0]; ++d)
            for (int j = 0; j <= d; ++j) write_jet<T, Dim, O>(out, d * (d + 1) / 2 + j, q, seq[0][d - j] * seq[1][j]);
        }
      } else {
        if (tensor) {
          for (int k = 0; k <= p[2]; ++k)
            for (int j = 0; j <= p[1]; ++j) {
              const J yz = seq[1][j] * seq[2][k];
              for (int i = 0; i <= p[0]; ++i)
                write_jet<T, Dim, O>(out, i + (p[0] + 1) * (j + (p[1] + 1) * k), q, seq[0][i] * yz);
            }
        } else {
          for (int d = 0; d <= p[0]; ++d)
            for (int k = 0; k <= d; ++k)
              for (int j = 0; j <= d - k; ++j) {
                const int f = d * (d + 1) * (d + 2) / 6 + k * (d + 1) - k * (k - 1) / 2 + j;
                write_jet<T, Dim, O>(out, f, q, seq[0][d - j - k] * seq[1][j] * seq[2][k]);
              }
        }
      }
    }
  }
}

}  // namespace detail

template <class T>
void jacobi(int n, T alpha, T beta, Eigen::Ref<const Vector<T>> x, MatrixOut<T> out, int derivative) {
  if (n < 0) detail::invalid_argument("jacobi: negative degree " + std::to_string(n));
  if (!(alpha > T(-1)) || !(beta > T(-1))) detail::invalid_argument("jacobi: alpha and beta must be > -1");
  if (derivative < 0 || derivative > 2) detail::invalid_argument("jacobi: derivative must be 0, 1 or 2");
  FE_ASSERT(out.rows() == n + 1 && out.cols() == x.size());
  out.setZero();
  const int d = derivative;
  if (n < d) return;
  // Row k holds c_k P_{k-d}^(a,b) with a = alpha + d, b = beta + d: first the unscaled polynomials, then the
  // factors c_k = prod_{i=1..d} (k + alpha + beta + i) / 2.
  const T a = alpha + T(d), b = beta + T(d);
  const auto xr = x.transpose().array();
  out.row(d).setOnes();
  if (n > d) out.row(d + 1) = (((a + b + T(2)) * xr + (a - b)) / T(2)).matrix();
  for (int m = 1; m + d < n; ++m) {
    const T s = T(2 * m) + a + b;
    const T den = T(2 * (m + 1)) * (T(m) + a + b + T(1)) * s;
    const T c1 = (s + T(1)) * (s + T(2)) * s / den;
    const T c2 = (s + T(1)) * (a * a - b * b) / den;
    const T c3 = T(2) * (T(m) + a) * (T(m) + b) * (s + T(2)) / den;
    out.row(m + d + 1) = ((c1 * xr + c2) * out.row(m + d).array() - c3 * out.row(m + d - 1).array()).matrix();
  }
  for (int k = d; k <= n; ++k) {
    T c = T(1);
    for (int i = 1; i <= d; ++i) c *= (T(k) + alpha + beta + T(i)) / T(2);
    if (d > 0) out.row(k) *= c;
  }
}

template <class T>
void gauss_jacobi(int n, T alpha, T beta, Vector<T>& points, Vector<T>& weights) {
  if (n < 1) detail::invalid_argument("gauss_jacobi: the number of points must be >= 1");
  if (!(alpha > T(-1)) || !(beta > T(-1))) detail::invalid_argument("gauss_jacobi: alpha and beta must be > -1");
  using R = long double;
  using RVector = Eigen::Matrix<R, Eigen::Dynamic, 1>;
  const R a = static_cast<R>(alpha), b = static_cast<R>(beta);
  RVector x(n);
  if (n == 1) {
    x(0) = (b - a) / (a + b + 2);
  } else {
    // Golub-Welsch: eigenvalues of the Jacobi matrix of the monic Jacobi polynomials.
    RVector diag(n), sub(n - 1);
    for (int k = 0; k < n; ++k) {
      const R s = 2 * k + a + b;
      diag(k) = k == 0 ? (b - a) / (a + b + 2) : (b * b - a * a) / (s * (s + 2));
    }
    for (int k = 1; k < n; ++k) {
      const R s = 2 * k + a + b;
      sub(k - 1) = k == 1 ? std::sqrt(4 * (1 + a) * (1 + b) / ((2 + a + b) * (2 + a + b) * (3 + a + b)))
                          : std::sqrt(4 * k * (k + a) * (k + b) * (k + a + b) / (s * s * (s + 1) * (s - 1)));
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<R, Eigen::Dynamic, Eigen::Dynamic>> solver;
    solver.computeFromTridiagonal(diag, sub, Eigen::EigenvaluesOnly);
    x = solver.eigenvalues();
  }
  const auto derivative = [&](R xi) { return (n + a + b + 1) / 2 * detail::jacobi_value(n - 1, a + 1, b + 1, xi); };
  for (int i = 0; i < n; ++i)
    for (int iteration = 0; iteration < 3; ++iteration) {
      const R dp = derivative(x(i));
      if (dp != R(0)) x(i) -= detail::jacobi_value(n, a, b, x(i)) / dp;
    }
  const R log_c = (a + b + 1) * std::log(R(2)) + std::lgamma(n + a + 1) + std::lgamma(n + b + 1) -
                  std::lgamma(n + a + b + 1) - std::lgamma(R(n + 1));
  points.resize(n);
  weights.resize(n);
  for (int i = 0; i < n; ++i) {
    const R dp = derivative(x(i));
    points(i) = static_cast<T>(x(i));
    weights(i) = static_cast<T>(std::exp(log_c) / ((1 - x(i) * x(i)) * dp * dp));
  }
}

template <class T>
void gauss_lobatto_jacobi(int n, T alpha, T beta, Vector<T>& points, Vector<T>& weights) {
  if (n < 2) detail::invalid_argument("gauss_lobatto_jacobi: the number of points must be >= 2");
  if (!(alpha > T(-1)) || !(beta > T(-1)))
    detail::invalid_argument("gauss_lobatto_jacobi: alpha and beta must be > -1");
  using R = long double;
  const R a = static_cast<R>(alpha), b = static_cast<R>(beta);
  // Interior points: Gauss-Jacobi points for (alpha+1, beta+1), with weights divided by 1 - x^2. The end weights
  // make the rule exact for 1 and x.
  Vector<R> xi, wi;
  if (n > 2) gauss_jacobi<R>(n - 2, a + 1, b + 1, xi, wi);
  points.resize(n);
  weights.resize(n);
  R sum = 0, sum_x = 0;
  for (int i = 0; i < n - 2; ++i) {
    const R w = wi(i) / (1 - xi(i) * xi(i));
    sum += w;
    sum_x += w * xi(i);
    points(i + 1) = static_cast<T>(xi(i));
    weights(i + 1) = static_cast<T>(w);
  }
  const R mu0 = std::exp((a + b + 1) * std::log(R(2)) + std::lgamma(a + 1) + std::lgamma(b + 1) - std::lgamma(a + b + 2));
  const R mu1 = mu0 * (b - a) / (a + b + 2);
  points(0) = T(-1);
  points(n - 1) = T(1);
  weights(0) = static_cast<T>(((mu0 - sum) - (mu1 - sum_x)) / 2);
  weights(n - 1) = static_cast<T>(((mu0 - sum) + (mu1 - sum_x)) / 2);
}

template <class T, int Dim>
void orthonormal_polynomials(Shape shape, Orders degrees, PolynomialSpace space, PointsIn<T, Dim> x,
                             MatrixOut<T> out, int derivative) {
  if (dimension(shape) != Dim)
    detail::invalid_argument("orthonormal_polynomials: the " + std::string(detail::name(shape)) +
                             " does not have dimension " + std::to_string(Dim));
  if (derivative < 0 || derivative > 2) detail::invalid_argument("orthonormal_polynomials: derivative must be 0, 1 or 2");
  const std::array<int, 3> p = detail::polynomial_degrees(shape, degrees, space);
  FE_ASSERT(out.rows() == orthonormal_size(shape, degrees, space));
  FE_ASSERT(out.cols() == x.cols() * (derivative == 0 ? 1 : (derivative == 1 ? Dim : Dim * Dim)));
  switch (derivative) {
    case 0:
      detail::evaluate_orthonormal<T, Dim, 0>(shape, p, space, x, out);
      break;
    case 1:
      detail::evaluate_orthonormal<T, Dim, 1>(shape, p, space, x, out);
      break;
    default:
      detail::evaluate_orthonormal<T, Dim, 2>(shape, p, space, x, out);
      break;
  }
}

}  // namespace fe
