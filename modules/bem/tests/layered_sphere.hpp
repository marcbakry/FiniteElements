#pragma once
/// \file
/// The exact scattering of a plane wave by a sphere made of concentric layers (the Mie series, Bohren and Huffman,
/// chapters 4 and 8), for the tests of the electromagnetic operators. Time convention exp(-i omega t).

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace fe::test {

/// The Riccati-Bessel functions psi_n(z) = z j_n(z) and xi_n(z) = z h_n^(1)(z), n = 0 to N, and their derivatives.
struct RiccatiBessel {
  using C = std::complex<double>;
  std::vector<C> psi, dpsi, xi, dxi;
  RiccatiBessel(C z, int N) {
    const auto size = static_cast<std::size_t>(N) + 1;
    psi.resize(size), dpsi.resize(size), xi.resize(size), dxi.resize(size);
    const C i(0, 1);
    // xi by the upward recurrence, which is stable; psi by the downward one, scaled by psi_0 = sin z or psi_1.
    C before = std::exp(i * z) , at = -i * std::exp(i * z);  // xi_(-1) and xi_0
    for (std::size_t n = 0; n < size; ++n) {
      xi[n] = at;
      dxi[n] = before - double(n) / z * at;  // xi_n' = xi_(n-1) - n xi_n / z
      const C next = (2.0 * double(n) + 1.0) / z * at - before;
      before = at;
      at = next;
    }
    const int start = N + 20 + static_cast<int>(2 * std::abs(z));
    std::vector<C> down(static_cast<std::size_t>(start) + 2, C(0));
    down[static_cast<std::size_t>(start)] = 1e-200;
    for (int n = start; n > 0; --n)
      down[static_cast<std::size_t>(n) - 1] =
          (2.0 * n + 1.0) / z * down[static_cast<std::size_t>(n)] - down[static_cast<std::size_t>(n) + 1];
    const C psi0 = std::sin(z), psi1 = std::sin(z) / z - std::cos(z);
    const C scale = std::abs(psi0) > std::abs(psi1) ? psi0 / down[0] : psi1 / down[1];
    for (std::size_t n = 0; n < size; ++n) psi[n] = scale * down[n];
    for (std::size_t n = 0; n < size; ++n) dpsi[n] = (n == 0 ? std::cos(z) : psi[n - 1]) - double(n) / z * psi[n];
  }
};

/// A layer of a sphere: its outer radius, and its relative permittivity and permeability.
struct SphereLayer {
  double radius;
  std::complex<double> epsilon, mu = 1;
};

/// The extinction and scattering cross-sections of the sphere of `layers` (from the core outwards) in vacuum, for the
/// wavenumber k of the vacuum. In each layer the radial functions u of the two polarizations are combinations of psi
/// and xi; u and u' / p are continuous, p = mu for the magnetic modes (b_n) and epsilon for the electric ones (a_n).
/// With `conductor`, the core is a perfect conductor, on which u = 0 for the magnetic modes and u' = 0 for the electric.
struct CrossSections {
  double extinction = 0, scattering = 0;
};
inline CrossSections layered_sphere(const std::vector<SphereLayer>& layers, double k, bool conductor = false) {
  using C = std::complex<double>;
  const double outer = layers.back().radius;
  const int N = 8 + static_cast<int>(2 * k * outer);
  CrossSections out;
  for (int n = 1; n <= N; ++n) {
    const auto m = static_cast<std::size_t>(n);
    for (const bool electric : {false, true}) {
      C ratio = 0;  // u' / (p u) at the outer radius of the last layer done
      for (std::size_t l = 0; l < layers.size(); ++l) {
        if (l == 0 && conductor) {
          ratio = electric ? 0 : 1e30;
          continue;
        }
        const C kl = k * std::sqrt(layers[l].epsilon * layers[l].mu), p = electric ? layers[l].epsilon : layers[l].mu;
        C b = 0;  // u = psi + b xi in the layer
        if (l > 0) {
          const RiccatiBessel in(kl * layers[l - 1].radius, N);
          b = -(kl / p * in.dpsi[m] - ratio * in.psi[m]) / (kl / p * in.dxi[m] - ratio * in.xi[m]);
        }
        const RiccatiBessel at(kl * layers[l].radius, N);
        ratio = kl / p * (at.dpsi[m] + b * at.dxi[m]) / (at.psi[m] + b * at.xi[m]);
      }
      // Outside, u = psi - c xi: c is b_n or a_n.
      const RiccatiBessel x(C(k * outer), N);
      const C c = (k * x.dpsi[m] - ratio * x.psi[m]) / (k * x.dxi[m] - ratio * x.xi[m]);
      const double weight = 2 * 3.14159265358979323846 / (k * k) * (2.0 * n + 1.0);
      out.extinction += weight * c.real();
      out.scattering += weight * std::norm(c);
    }
  }
  return out;
}

}  // namespace fe::test
