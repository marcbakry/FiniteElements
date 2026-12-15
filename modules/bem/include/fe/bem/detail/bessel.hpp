#pragma once
/// \file
/// Hankel functions of the first kind of complex argument, H_0^(1)(z) and H_1^(1)(z), for the kernels of the Helmholtz
/// equation in 2D (the C++17 special functions are real only, and libc++ has none). In double, for z != 0 with
/// -pi/2 < arg z < 3pi/2, which holds for z = k r with Im k >= 0 (the time convention exp(-i omega t)):
/// - |z| <= 4: the power series of J_0, J_1, Y_0 and Y_1, and H = J + i Y;
/// - 4 < |z| < 20: H_nu(z) = sqrt(2 / (pi z)) exp(i (z - nu pi / 2 - pi / 4)) / Gamma(nu + 1/2)
///   times the integral over u > 0 of exp(-u) u^(nu - 1/2) (1 + i u / (2 z))^(nu - 1/2), by a generalized Gauss-Laguerre
///   rule (the integrand is analytic out to u = 2 |z|);
/// - |z| >= 20: the asymptotic expansion of Hankel, stopped at its smallest term (below 1e-17 relative).

#include <complex>

namespace fe::detail {

/// H_0^(1)(z) and H_1^(1)(z). Throws std::invalid_argument for z = 0.
void hankel1(std::complex<double> z, std::complex<double>& h0, std::complex<double>& h1);

}  // namespace fe::detail
