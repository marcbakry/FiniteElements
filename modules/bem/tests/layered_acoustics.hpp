#pragma once
/// \file
/// The exact pressure around and inside a sphere or a cylinder made of concentric fluid layers, with a fluid, rigid or
/// soft core, lit by a plane wave or by a monopole at its centre, for the tests of the acoustic formulation and the
/// scattering examples of the user guide. Time convention exp(-i omega t). The special functions are written here,
/// since the standard library of macOS does not have those of C++17.

#include <Eigen/Dense>

#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

#include "layered_sphere.hpp"

namespace fe::test {

/// The Legendre polynomial P_n(x).
inline double legendre(int n, double x) {
  double before = 0, p = 1;
  for (int m = 0; m < n; ++m) {
    const double next = ((2 * m + 1) * x * p - m * before) / (m + 1);
    before = p;
    p = next;
  }
  return p;
}

/// The Bessel functions J_n(x) and Y_n(x), n = 0 to N, for x > 0: J by the downward recurrence, scaled by
/// J_0 + 2 (J_2 + J_4 + ...) = 1, and Y from Neumann's series for Y_0 and for Y_1 = -Y_0', then upwards.
struct CylindricalBessel {
  std::vector<double> J, Y;
  CylindricalBessel(double x, int N) : J(static_cast<std::size_t>(N) + 1), Y(J.size()) {
    const std::size_t start = J.size() + 20 + 2 * static_cast<std::size_t>(x);
    std::vector<double> down(start + 2, 0.0);
    down[start] = 1e-200;
    for (std::size_t n = start; n > 0; --n) down[n - 1] = 2 * double(n) / x * down[n] - down[n + 1];
    double sum = down[0];
    for (std::size_t n = 2; n <= start; n += 2) sum += 2 * down[n];
    for (double& value : down) value /= sum;
    const double c = 2 / 3.14159265358979323846, log = std::log(x / 2) + 0.57721566490153286061;
    double y0 = c * log * down[0], y1 = c * (log * down[1] - down[0] / x);
    for (std::size_t k = 1; 2 * k + 1 <= start; ++k) {
      const double s = (k % 2 == 1 ? c : -c) / double(k);
      y0 += 2 * s * down[2 * k];
      y1 -= s * (down[2 * k - 1] - down[2 * k + 1]);
    }
    for (std::size_t n = 0; n < J.size(); ++n) {
      J[n] = down[n];
      Y[n] = n == 0 ? y0 : n == 1 ? y1 : 2 * double(n - 1) / x * Y[n - 1] - Y[n - 2];
    }
  }
};

enum class Core { fluid, rigid, soft };

/// A fluid region: its wavenumber and density.
struct Fluid {
  std::complex<double> k;
  double density;
};

/// The regions from the core outwards: regions[i] ends at radii[i], and the last one is unbounded. A rigid or soft core
/// ignores regions[0]. SpaceDim = 2: a cylinder, for real wavenumbers; SpaceDim = 3: a sphere.
template <int SpaceDim>
class LayeredBody {
 public:
  using C = std::complex<double>;
  using Point = Eigen::Matrix<double, SpaceDim, 1>;

  /// Lit by exp(i k d . x) in the outer region, d the unit vector `direction`.
  LayeredBody(std::vector<double> radii, std::vector<Fluid> regions, Core core, const Point& direction)
      : radii_(std::move(radii)), regions_(std::move(regions)), core_(core), direction_(direction) {
    const double size = std::abs(regions_.back().k) * radii_.back();
    for (int l = 0; l <= 12 + static_cast<int>(2 * size); ++l) {
      const C i_l = std::pow(C(0, 1), l);
      solve(l, SpaceDim == 3 ? (2.0 * l + 1) * i_l : (l == 0 ? 1.0 : 2.0) * i_l, 0);
    }
  }
  /// Lit by the monopole G(x, 0) in the fluid core.
  LayeredBody(std::vector<double> radii, std::vector<Fluid> regions)
      : radii_(std::move(radii)), regions_(std::move(regions)), core_(Core::fluid), direction_(Point::UnitX()) {
    solve(0, 0, SpaceDim == 3 ? C(0, 1) * regions_[0].k / (4 * 3.14159265358979323846) : C(0, 0.25));
  }

  /// The pressure and its radial derivative on interface i in the direction of x, seen from outside (or inside).
  std::pair<C, C> trace(int i, const Point& x, bool outside = true) const {
    return at(static_cast<std::size_t>(i) + (outside ? 1 : 0), radii_[static_cast<std::size_t>(i)], x);
  }
  /// The total pressure at a point, the source included; 0 in a rigid or soft core.
  C pressure(const Point& x) const {
    std::size_t region = 0;
    while (region < radii_.size() && x.norm() > radii_[region]) ++region;
    return region == 0 && core_ != Core::fluid ? C(0) : at(region, x.norm(), x).first;
  }
  /// The far field of the waves that leave the body: exp(-i k r) times r (3D) or sqrt(r) (2D) times them.
  C far_field(const Point& x) const {
    const C k = regions_.back().k;
    C p = 0;
    for (std::size_t l = 0; l < waves_.size(); ++l) {
      const C outgoing = SpaceDim == 3 ? std::pow(C(0, -1), double(l) + 1) / k
                                       : std::sqrt(2.0 / (3.14159265358979323846 * k)) *
                                             std::polar(1.0, -(double(l) / 2 + 0.25) * 3.14159265358979323846);
      p += waves_[l].back().second * outgoing * angular(l, x);
    }
    return p;
  }

 private:
  double angular(std::size_t l, const Point& x) const {
    const double cosine = std::min(1.0, std::max(-1.0, direction_.dot(x.normalized())));
    return SpaceDim == 3 ? legendre(static_cast<int>(l), cosine) : std::cos(double(l) * std::acos(cosine));
  }
  /// The pressure and its radial derivative in a region at the distance r, in the direction of x.
  std::pair<C, C> at(std::size_t region, double r, const Point& x) const {
    C p = 0, dp = 0;
    for (std::size_t l = 0; l < waves_.size(); ++l) {
      const auto [f, df, h, dh] = radial(static_cast<int>(l), regions_[region].k, r);
      const auto& [a, b] = waves_[l][region];
      p += angular(l, x) * (a * f + (b == C(0) ? C(0) : b * h));
      dp += angular(l, x) * (a * df + (b == C(0) ? C(0) : b * dh));
    }
    return {p, dp};
  }
  struct Radial {
    C f, df, h, dh;
  };
  /// The regular and the outgoing radial functions of order l at r, and their derivatives with respect to r.
  static Radial radial(int l, C k, double r) {
    const C z = k * r;
    const auto n = static_cast<std::size_t>(l);
    if constexpr (SpaceDim == 3) {
      const RiccatiBessel u(z, l + 1);
      return {u.psi[n] / z, k * (u.dpsi[n] - u.psi[n] / z) / z, u.xi[n] / z, k * (u.dxi[n] - u.xi[n] / z) / z};
    } else {
      const CylindricalBessel b(z.real(), l + 1);
      const double n_x = l / z.real(), dJ = n_x * b.J[n] - b.J[n + 1], dY = n_x * b.Y[n] - b.Y[n + 1];
      return {b.J[n], k * dJ, C(b.J[n], b.Y[n]), k * C(dJ, dY)};
    }
  }
  /// The coefficients (a, b) of f and h in each region, for the incident coefficients in the outer region (of f) and in
  /// the core (of h): p and dp/dr / rho are continuous; dp/dr = 0 or p = 0 on a rigid or soft core.
  void solve(int l, C outer, C inner) {
    const std::size_t n = radii_.size();
    Eigen::MatrixXcd A = Eigen::MatrixXcd::Zero(Eigen::Index(2 * n + 2), Eigen::Index(2 * n + 2));
    Eigen::VectorXcd b = Eigen::VectorXcd::Zero(Eigen::Index(2 * n + 2));
    Eigen::Index row = 0;
    const auto fix = [&](std::size_t unknown, C value) {
      A(row, Eigen::Index(unknown)) = 1;
      b(row++) = value;
    };
    fix(2 * n, outer);
    if (core_ == Core::fluid) {
      fix(1, inner);
    } else {
      fix(0, 0);
      fix(1, 0);
    }
    for (std::size_t i = 0; i < n; ++i) {
      const Radial in = radial(l, regions_[i].k, radii_[i]), out = radial(l, regions_[i + 1].k, radii_[i]);
      const auto c = Eigen::Index(2 * i);
      const double ri = 1 / regions_[i].density, ro = 1 / regions_[i + 1].density;
      if (i == 0 && core_ != Core::fluid) {
        const bool rigid = core_ == Core::rigid;
        A(row, c + 2) = rigid ? out.df : out.f;
        A(row++, c + 3) = rigid ? out.dh : out.h;
        continue;
      }
      A(row, c) = in.f, A(row, c + 1) = in.h, A(row, c + 2) = -out.f, A(row++, c + 3) = -out.h;
      A(row, c) = ri * in.df, A(row, c + 1) = ri * in.dh, A(row, c + 2) = -ro * out.df, A(row++, c + 3) = -ro * out.dh;
    }
    const Eigen::VectorXd scale = A.cwiseAbs().colwise().maxCoeff().cwiseInverse();  // the h_l are huge for high l
    const Eigen::VectorXcd x = scale.asDiagonal() * (A * scale.asDiagonal()).fullPivLu().solve(b);
    waves_.emplace_back();
    for (std::size_t i = 0; i <= n; ++i) waves_.back().emplace_back(x(Eigen::Index(2 * i)), x(Eigen::Index(2 * i + 1)));
  }

  std::vector<double> radii_;
  std::vector<Fluid> regions_;
  Core core_;
  Point direction_;
  std::vector<std::vector<std::pair<C, C>>> waves_;  ///< of each order, in each region
};

}  // namespace fe::test
