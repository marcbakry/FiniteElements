#pragma once
/// \file
/// The exact scattering of a plane wave by a sphere made of concentric layers (the Mie series, Bohren and Huffman,
/// chapters 4 and 8), for the tests of the electromagnetic operators and the scattering examples of the user guide.
/// Time convention exp(-i omega t).

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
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

/// The extinction and scattering cross-sections.
struct CrossSections {
  double extinction = 0, scattering = 0;
};

/// The scattering of the wave E = e_x exp(i k z), eta H = e_y exp(i k z) of the vacuum by the sphere of `layers` (from
/// the core outwards). In each layer the radial functions u of the two polarizations are combinations of psi and xi; u
/// and u' / p are continuous, p = mu for the magnetic modes (b_n) and epsilon for the electric ones (a_n). With
/// `conductor`, the core is a perfect conductor, on which u = 0 for the magnetic modes and u' = 0 for the electric.
class LayeredSphere {
 public:
  using C = std::complex<double>;

  LayeredSphere(const std::vector<SphereLayer>& layers, double k, bool conductor = false)
      : k_(k),
        radius_(layers.back().radius),
        N_(8 + static_cast<int>(2 * k * layers.back().radius)),
        x_(k_ * radius_, N_) {
    for (const bool electric : {false, true})
      for (int n = 1; n <= N_; ++n) {
        const auto m = static_cast<std::size_t>(n);
        C ratio = 0;  // u' / (p u) at the outer radius of the last layer done
        for (std::size_t l = 0; l < layers.size(); ++l) {
          if (l == 0 && conductor) {
            ratio = electric ? 0 : 1e30;
            continue;
          }
          const C kl = k * std::sqrt(layers[l].epsilon * layers[l].mu), p = electric ? layers[l].epsilon : layers[l].mu;
          C b = 0;  // u = psi + b xi in the layer
          if (l > 0) {
            const RiccatiBessel in(kl * layers[l - 1].radius, N_);
            b = -(kl / p * in.dpsi[m] - ratio * in.psi[m]) / (kl / p * in.dxi[m] - ratio * in.xi[m]);
          }
          const RiccatiBessel at(kl * layers[l].radius, N_);
          ratio = kl / p * (at.dpsi[m] + b * at.dxi[m]) / (at.psi[m] + b * at.xi[m]);
        }
        // Outside, u = psi - c xi: c is b_n or a_n.
        (electric ? a_ : b_).push_back((k * x_.dpsi[m] - ratio * x_.psi[m]) / (k * x_.dxi[m] - ratio * x_.xi[m]));
      }
  }

  CrossSections cross_sections() const {
    CrossSections out;
    for (int n = 1; n <= N_; ++n) {
      const double weight = 2 * 3.14159265358979323846 / (k_ * k_) * (2.0 * n + 1.0);
      out.extinction += weight * (a(n) + b(n)).real();
      out.scattering += weight * (std::norm(a(n)) + std::norm(b(n)));
    }
    return out;
  }
  /// E_far in the direction e: the scattered field is exp(i k r) / r E_far as r tends to infinity.
  Eigen::Vector3cd far_field(const Eigen::Vector3d& e) const {
    const Frame f(e);
    C s1 = 0, s2 = 0;
    f.for_each_mode(N_, [&](int n, double pi_n, double tau_n) {
      const double weight = (2.0 * n + 1) / (n * (n + 1.0));
      s1 += weight * (a(n) * pi_n + b(n) * tau_n);
      s2 += weight * (a(n) * tau_n + b(n) * pi_n);
    });
    return C(0, 1) / k_ * (f.cosine * s2 * f.theta.cast<C>() - f.sine * s1 * f.phi.cast<C>());
  }
  /// The currents eta J = eta n x H and M = E x n of the total field on the sphere, in the direction of x, with n the
  /// outward normal and eta the impedance of the vacuum.
  std::pair<Eigen::Vector3cd, Eigen::Vector3cd> currents(const Eigen::Vector3d& x) const {
    const Frame f(x);
    C e_theta = 0, e_phi = 0, h_theta = 0, h_phi = 0;
    C power(0, 1);  // i^n
    f.for_each_mode(N_, [&](int n, double pi_n, double tau_n) {
      const auto m = static_cast<std::size_t>(n);
      const C weight = power * (2.0 * n + 1) / (n * (n + 1.0)) / (k_ * radius_), i(0, 1);
      const C ua = x_.psi[m] - a(n) * x_.xi[m], dua = i * (x_.dpsi[m] - a(n) * x_.dxi[m]);
      const C ub = x_.psi[m] - b(n) * x_.xi[m], dub = i * (x_.dpsi[m] - b(n) * x_.dxi[m]);
      e_theta += weight * (ub * pi_n - dua * tau_n) * f.cosine;
      e_phi += weight * (dua * pi_n - ub * tau_n) * f.sine;
      h_theta += weight * (ua * pi_n - dub * tau_n) * f.sine;
      h_phi += weight * (ua * tau_n - dub * pi_n) * f.cosine;
      power *= i;
    });
    const Eigen::Vector3cd theta = f.theta.cast<C>(), phi = f.phi.cast<C>();
    return {phi * h_theta - theta * h_phi, theta * e_phi - phi * e_theta};
  }

 private:
  /// The spherical coordinates of a direction: cos and sin of phi, the unit vectors, and the angular functions.
  struct Frame {
    explicit Frame(const Eigen::Vector3d& x) {
      const double rho = std::hypot(x(0), x(1)), r = x.norm();
      mu = x(2) / r;
      cosine = rho > 0 ? x(0) / rho : 1;
      sine = rho > 0 ? x(1) / rho : 0;
      theta = Eigen::Vector3d(mu * cosine, mu * sine, -rho / r);
      phi = Eigen::Vector3d(-sine, cosine, 0);
    }
    /// f(n, pi_n, tau_n) for n = 1 to N, with pi_n = P_n^1 / sin(theta) and tau_n = dP_n^1 / d theta.
    template <class F>
    void for_each_mode(int N, F&& f) const {
      double before = 0, pi_n = 1;
      for (int n = 1; n <= N; ++n) {
        f(n, pi_n, n * mu * pi_n - (n + 1) * before);
        const double next = ((2 * n + 1) * mu * pi_n - (n + 1) * before) / n;
        before = pi_n;
        pi_n = next;
      }
    }
    double mu, cosine, sine;
    Eigen::Vector3d theta, phi;
  };
  C a(int n) const { return a_[static_cast<std::size_t>(n) - 1]; }
  C b(int n) const { return b_[static_cast<std::size_t>(n) - 1]; }

  double k_, radius_;
  int N_;
  RiccatiBessel x_;  ///< of the vacuum at the surface
  std::vector<C> a_, b_;
};

inline CrossSections layered_sphere(const std::vector<SphereLayer>& layers, double k, bool conductor = false) {
  return LayeredSphere(layers, k, conductor).cross_sections();
}

}  // namespace fe::test
