#pragma once
/// \file
/// The radial functions of the Green tensor of time-harmonic elastodynamics in an isotropic solid, in double, for the
/// kernel Navier. With G_s and G_p the Helmholtz kernels of the shear and pressure wavenumbers, beta = k_p / k_s and
/// F = G_s - G_p, the tensor is U = (psi I + chi d^ d^T) / mu with
///   psi = G_s + F' / (k_s^2 r),  chi = (F'' - F' / r) / k_s^2,
/// and the traction of U on a normal n (section on Navier in kernels.hpp) needs
///   a = psi' + chi / r = G_s' + 2 chi / r,  b = chi' - 2 chi / r,  c = chi / r,  e = (1 - 2 beta^2) G_p',
/// e being lambda times the coefficient of d^ in the divergence of U. Near r = 0, the terms of the two waves cancel
/// down to the static tensor of Kelvin: below |k_s r| = 1 in 3D and 2 in 2D, the differences are taken from series
/// in which the cancelling terms are removed exactly (in 3D the power series of e^{iz} times polynomials of z, in 2D the
/// regular parts of the Hankel functions H_1 to H_3), so that the functions keep their accuracy at every distance.

#include <complex>

namespace fe::detail {

struct NavierRadial {
  std::complex<double> psi, chi;  ///< in units of 1 / mu: U = (psi I + chi d^ d^T) / mu
  std::complex<double> a, b, c, e;
};

/// The radial functions at r > 0 in dimension 2 or 3, for wavenumbers with Re > 0 and Im >= 0.
NavierRadial navier_radial(int dim, std::complex<double> ks, std::complex<double> kp, double r);

}  // namespace fe::detail
