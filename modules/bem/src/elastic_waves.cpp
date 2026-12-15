// The radial functions of the Green tensor of time-harmonic elastodynamics (detail/elastic_waves.hpp).
#include "fe/bem/detail/elastic_waves.hpp"

#include <cmath>

#include "fe/bem/detail/bessel.hpp"

namespace fe::detail {
namespace {

using C = std::complex<double>;
constexpr double pi = 3.14159265358979323846;
constexpr double euler_gamma = 0.57721566490153286061;
const C I(0, 1);

// 3D. The three entire functions e^w P(w), w = i z, whose differences between the two waves give psi, chi and b:
//   E1 = e^{iz} (iz - 1),  E2 = e^{iz} (3 - 3iz - z^2),  E3 = z E2'(z) - 5 E2 = e^{iz} (-15 + 15iz + 6z^2 - iz^3),
// with the coefficients of w^n / n! in their series.
double c1(int n) { return n - 1.0; }
double c2(int n) { return (n - 1.0) * (n - 3.0); }
double c3(int n) { return -15.0 + 15.0 * n - 6.0 * n * (n - 1.0) + n * (n - 1.0) * (n - 2.0); }

// E(i ks r) - E(i kp r), summed from n = 2 (the terms n = 0 and n = 1 cancel or vanish), for |ks r| <= 1.
template <class Coefficient>
C series_difference(C ks, C kp, double r, Coefficient c) {
  const C ws = I * ks * r, wp = I * kp * r;
  C ps = ws, pp = wp, sum = 0;
  double factorial = 1;
  for (int n = 2; n < 60; ++n) {
    ps *= ws;
    pp *= wp;
    factorial *= n;
    const C term = c(n) / factorial * (ps - pp);
    sum += term;
    if (n > 6 && std::abs(term) <= 1e-18 * std::abs(sum)) break;
  }
  return sum;
}

NavierRadial radial3(C ks, C kp, double r) {
  const C zs = ks * r, zp = kp * r;
  C d1, d2, d3;
  if (std::abs(zs) <= 1) {
    d1 = series_difference(ks, kp, r, c1);
    d2 = series_difference(ks, kp, r, c2);
    d3 = series_difference(ks, kp, r, c3);
  } else {
    const auto E1 = [](C z) { return std::exp(I * z) * (I * z - 1.0); };
    const auto E2 = [](C z) { return std::exp(I * z) * (3.0 - 3.0 * I * z - z * z); };
    const auto E3 = [](C z) { return std::exp(I * z) * (-15.0 + 15.0 * I * z + 6.0 * z * z - I * z * z * z); };
    d1 = E1(zs) - E1(zp);
    d2 = E2(zs) - E2(zp);
    d3 = E3(zs) - E3(zp);
  }
  const double q = 1 / (4 * pi * r);
  const C ks2 = ks * ks, beta2 = kp * kp / ks2;
  const C gs = std::exp(I * zs) * q, gs1 = gs * (I * ks - 1 / r);
  const C gp1 = std::exp(I * zp) * q * (I * kp - 1 / r);
  NavierRadial out;
  out.psi = gs + d1 * q / (ks2 * r * r);
  out.chi = d2 * q / (ks2 * r * r);
  out.b = d3 * q / (ks2 * r * r * r);
  out.c = out.chi / r;
  out.a = gs1 + 2.0 * out.c;
  out.e = (1.0 - 2.0 * beta2) * gp1;
  return out;
}

// 2D. The regular part R_n = H_n - S_n of the Hankel function of order n = 1, 2, 3, with S_n = -(i / pi) times the sum
// over k < n of (n - k - 1)! / k! (z/2)^(2k - n) (Abramowitz and Stegun 9.1.11): J_n + i [(2/pi) log(z/2) J_n -
// (1/pi) sum over k of (psi(k + 1) + psi(n + k + 1)) (-z^2/4)^k (z/2)^n / (k! (n + k)!)].
C regular_hankel(int n, C z) {
  const C half = z / 2.0, q = -half * half;
  C power = std::pow(half, n), j = 0, s = 0;
  double kf = 1, nkf = 1;  // k! and (n + k)!
  for (int m = 2; m <= n; ++m) nkf *= m;
  double hk = 0, hnk = 0;  // harmonic numbers H_k and H_(n + k)
  for (int m = 1; m <= n; ++m) hnk += 1.0 / m;
  for (int k = 0; k < 60; ++k) {
    if (k > 0) {
      power *= q;
      kf *= k;
      nkf *= n + k;
      hk += 1.0 / k;
      hnk += 1.0 / (n + k);
    }
    const C term = power / (kf * nkf);
    j += term;
    s += (hk + hnk - 2 * euler_gamma) * term;
    if (k > 3 && std::abs(term) <= 1e-18 * std::abs(j)) break;
  }
  return j + I * ((2 / pi) * std::log(half) * j - s / pi);
}

NavierRadial radial2(C ks, C kp, double r) {
  const C zs = ks * r, zp = kp * r, beta = kp / ks, beta2 = beta * beta;
  C hs0, hs1, hp0, hp1;
  hankel1(zs, hs0, hs1);
  hankel1(zp, hp0, hp1);
  C dpsi, chi, b;
  if (std::abs(zs) <= 2) {
    // The singular parts S_n of the two waves cancel exactly, up to the terms written out.
    const C rs1 = regular_hankel(1, zs), rp1 = regular_hankel(1, zp);
    dpsi = -I / 4.0 * (rs1 / zs - beta2 * rp1 / zp);
    chi = (1.0 - beta2) / (4 * pi) + I / 4.0 * (regular_hankel(2, zs) - beta2 * regular_hankel(2, zp));
    b = -ks / (4 * pi) * (2.0 * (1.0 - beta2) / zs + zs / 4.0 * (1.0 - beta2 * beta2)) -
        I * ks / 4.0 * (regular_hankel(3, zs) - beta2 * beta * regular_hankel(3, zp));
  } else {
    const C hs2 = 2.0 * hs1 / zs - hs0, hp2 = 2.0 * hp1 / zp - hp0;
    const C hs3 = 4.0 * hs2 / zs - hs1, hp3 = 4.0 * hp2 / zp - hp1;
    dpsi = -I / 4.0 * (hs1 / zs - beta2 * hp1 / zp);
    chi = I / 4.0 * (hs2 - beta2 * hp2);
    b = -I * ks / 4.0 * (hs3 - beta2 * beta * hp3);
  }
  NavierRadial out;
  out.psi = I / 4.0 * hs0 + dpsi;
  out.chi = chi;
  out.b = b;
  out.c = chi / r;
  out.a = -I * ks / 4.0 * hs1 + 2.0 * out.c;
  out.e = (1.0 - 2.0 * beta2) * (-I * kp / 4.0 * hp1);
  return out;
}

}  // namespace

NavierRadial navier_radial(int dim, std::complex<double> ks, std::complex<double> kp, double r) {
  return dim == 3 ? radial3(ks, kp, r) : radial2(ks, kp, r);
}

}  // namespace fe::detail
