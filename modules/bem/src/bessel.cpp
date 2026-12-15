// Hankel functions of the first kind of complex argument (detail/bessel.hpp).

#include "fe/bem/detail/bessel.hpp"

#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <stdexcept>

namespace fe::detail {
namespace {

using Complex = std::complex<double>;
constexpr double pi = 3.14159265358979323846;
constexpr double euler_gamma = 0.57721566490153286061;

/// The power series of J_0, J_1, Y_0 and Y_1 (Abramowitz and Stegun 9.1.10 and 9.1.11), for |z| <= 4.
void series(Complex z, Complex& h0, Complex& h1) {
  const Complex q = -0.25 * z * z;  // -z^2 / 4
  Complex j0 = 0, j1 = 0, s0 = 0, s1 = 0;
  Complex term0 = 1.0;  // q^k / (k!)^2
  Complex term1 = 1.0;  // q^k / (k! (k + 1)!)
  double harmonic = 0;  // H_k
  for (int k = 0; k < 60; ++k) {
    if (k > 0) {
      term0 *= q / (double(k) * k);
      term1 *= q / (double(k) * (k + 1));
      harmonic += 1.0 / k;
    }
    j0 += term0;
    j1 += term1;
    s0 += harmonic * term0;
    s1 += (2 * harmonic + 1.0 / (k + 1)) * term1;  // H_k + H_{k+1}
    if (std::abs(term0) < 1e-18 * std::abs(j0) && std::abs(term1) < 1e-18 * std::abs(j1) && k > 2) break;
  }
  const Complex half = 0.5 * z;
  j1 *= half;
  const Complex log_half = std::log(half);
  const Complex y0 = (2.0 / pi) * ((log_half + euler_gamma) * j0 - s0);
  // Y_1 = -2 / (pi z) + (2 / pi) log(z / 2) J_1 - (z / 2) / pi sum (psi(k + 1) + psi(k + 2)) q^k / (k! (k + 1)!),
  // with psi(k + 1) + psi(k + 2) = H_k + H_{k+1} - 2 gamma.
  const Complex y1 = -2.0 / (pi * z) + (2.0 / pi) * log_half * j1 - (half / pi) * (s1 - 2 * euler_gamma * (j1 / half));
  h0 = j0 + Complex(0, 1) * y0;
  h1 = j1 + Complex(0, 1) * y1;
}

/// A generalized Gauss-Laguerre rule for the weight u^alpha exp(-u) on (0, infinity), by the Golub-Welsch algorithm.
struct Laguerre {
  static constexpr int n = 48;
  std::array<double, n> x{}, w{};
  explicit Laguerre(double alpha) {
    Eigen::VectorXd diag(n), off(n - 1);
    for (int k = 0; k < n; ++k) diag(k) = 2.0 * k + alpha + 1.0;
    for (int k = 1; k < n; ++k) off(k - 1) = std::sqrt(k * (k + alpha));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    es.computeFromTridiagonal(diag, off, Eigen::ComputeEigenvectors);
    const double mu0 = std::tgamma(alpha + 1.0);
    for (int j = 0; j < n; ++j) {
      x[static_cast<std::size_t>(j)] = es.eigenvalues()(j);
      w[static_cast<std::size_t>(j)] = mu0 * es.eigenvectors()(0, j) * es.eigenvectors()(0, j);
    }
  }
};

/// The integral representation, for |z| > 4.
void laguerre(Complex z, Complex& h0, Complex& h1) {
  static const Laguerre rule0(-0.5), rule1(0.5);
  const Complex a = Complex(0, 0.5) / z;  // i / (2 z)
  Complex i0 = 0, i1 = 0;
  for (int j = 0; j < Laguerre::n; ++j) {
    i0 += rule0.w[static_cast<std::size_t>(j)] / std::sqrt(1.0 + a * rule0.x[static_cast<std::size_t>(j)]);
    i1 += rule1.w[static_cast<std::size_t>(j)] * std::sqrt(1.0 + a * rule1.x[static_cast<std::size_t>(j)]);
  }
  const Complex front = std::sqrt(2.0 / (pi * z));
  const Complex phase = std::exp(Complex(0, 1) * (z - 0.25 * pi));
  h0 = front * phase * i0 / std::sqrt(pi);
  h1 = front * phase * Complex(0, -1) * i1 / (0.5 * std::sqrt(pi));  // exp(-i pi / 2) = -i, Gamma(3/2) = sqrt(pi) / 2
}

/// The asymptotic expansion of Hankel (Abramowitz and Stegun 9.2.7), for |z| >= 20.
void asymptotic(Complex z, Complex& h0, Complex& h1) {
  Complex s0 = 0, s1 = 0;
  Complex t0 = 1.0, t1 = 1.0;  // i^k a_k(nu) / z^k
  double last0 = 1e300, last1 = 1e300;
  for (int k = 0; k < 80; ++k) {
    if (k > 0) {
      const double odd = (2.0 * k - 1) * (2.0 * k - 1);
      t0 *= Complex(0, 1) * (0.0 - odd) / (k * 8.0 * z);
      t1 *= Complex(0, 1) * (4.0 - odd) / (k * 8.0 * z);
    }
    const double m0 = std::abs(t0), m1 = std::abs(t1);
    if (m0 > last0 && m1 > last1) break;  // past the smallest term
    if (m0 <= last0) s0 += t0;
    if (m1 <= last1) s1 += t1;
    last0 = std::min(last0, m0);
    last1 = std::min(last1, m1);
    if (m0 < 1e-18 * std::abs(s0) && m1 < 1e-18 * std::abs(s1)) break;
  }
  const Complex front = std::sqrt(2.0 / (pi * z));
  h0 = front * std::exp(Complex(0, 1) * (z - 0.25 * pi)) * s0;
  h1 = front * std::exp(Complex(0, 1) * (z - 0.75 * pi)) * s1;
}

}  // namespace

void hankel1(Complex z, Complex& h0, Complex& h1) {
  const double m = std::abs(z);
  if (!(m > 0)) throw std::invalid_argument("fe: the Hankel functions are singular at 0");
  if (m <= 4)
    series(z, h0, h1);
  else if (m < 20)
    laguerre(z, h0, h1);
  else
    asymptotic(z, h0, h1);
}

}  // namespace fe::detail
