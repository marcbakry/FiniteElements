#pragma once
/// \file
/// Implementation of the built-in kernels: plain loops over blocks of kernel_block pairs of points, that the compilers
/// vectorize, with every temporary on the stack, in the first cache.
///
/// The tensor kernels of elasticity and Stokes flow are isotropic: U = psi(r) I + chi(r) d^ d^T with d^ = d / r. The
/// traction of a displacement u in a solid of Lame coefficients (lambda, mu) is lambda (div u) n + mu (grad u +
/// grad u^T) n, and for U it reads, with rho = d^ . n and the radial functions a = mu (psi' + chi / r),
/// b = mu (chi' - 2 chi / r), c = mu chi / r and e = lambda D (D d^_i being the divergence of row i of U):
/// - at y, on n_y, of U(. - x) e_i, component j (normal_y; derivatives with respect to y = -those with respect to d):
///   T_ij = -[e d^_i n_j + a (rho delta_ij + n_i d^_j) + 2 b rho d^_i d^_j + 2 c d^_i n_j];
/// - at x, on n_x, of U(. - y) e_j, component i (normal_x):
///   T'_ij = e n_i d^_j + a (rho delta_ij + d^_i n_j) + 2 b rho d^_i d^_j + 2 c n_i d^_j.
/// Kelvin's solution has psi = A (3 - 4 nu) / r and chi = A / r in 3D (A = 1 / (16 pi mu (1 - nu))), psi =
/// -B (3 - 4 nu) log r and chi = B in 2D (B = 1 / (8 pi mu (1 - nu))), and e = -4 mu nu A / r^2 or -4 mu nu B / r,
/// which stays finite at nu = 1/2, where lambda D becomes minus the pressure of Stokes flow.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <string>

namespace fe {
namespace detail {

constexpr double kernel_pi = 3.14159265358979323846;

/// The pairs of points that a kernel handles at once.
constexpr Index kernel_block = 64;

/// A value at each pair of a block.
template <class T>
using Lane = std::array<T, static_cast<std::size_t>(kernel_block)>;

/// out = a . b, for the m columns of a and b from `first`.
template <class T, int SpaceDim>
void block_dots(const PointsIn<T, SpaceDim>& a, const PointsIn<T, SpaceDim>& b, Index first, Index m, Lane<T>& out) {
  const T *pa = a.data() + first * a.outerStride(), *pb = b.data() + first * b.outerStride();
  const Index sa = a.outerStride(), sb = b.outerStride();
  for (Index j = 0; j < m; ++j) {
    T sum = 0;
    for (int c = 0; c < SpaceDim; ++c) sum += pa[sa * j + c] * pb[sb * j + c];
    out[j] = sum;
  }
}

/// r = |d|, for the m columns of d from `first`.
template <class T, int SpaceDim>
void block_distances(const PointsIn<T, SpaceDim>& d, Index first, Index m, Lane<T>& r) {
  block_dots<T, SpaceDim>(d, d, first, m, r);
  for (Index j = 0; j < m; ++j) r[j] = std::sqrt(r[j]);
}

/// x <- exp(x) for the first m values, with Eigen's vectorized exponential.
template <class T>
void block_exp(Lane<T>& x, Index m) {
  Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1>> values(x.data(), m);
  values = values.exp();
}

/// The free wave g = exp(i k r) / (4 pi r) of the space at m distances r, in real arithmetic. The sine and the cosine of
/// x = Re(k) r come together, without branch: y = (x - 2 pi q) / 4, q the integer closest to x / (2 pi), is in [-pi / 4,
/// pi / 4], where Taylor polynomials of sin y and 1 - cos y have the accuracy of the type, and the angle is doubled twice.
template <class T>
void block_wave(std::complex<T> k, const Lane<T>& r, Index m, Lane<T>& re, Lane<T>& im) {
  constexpr bool in_double = std::is_same_v<T, double>;
  // Added to a number and subtracted from it, 1.5 x 2^(digits) rounds it to the closest integer.
  constexpr T rounding = in_double ? T(6755399441055744.0) : T(12582912.0);
  // 2 pi in two parts: the first has few digits, so that its product with q is exact.
  constexpr T turn = in_double ? T(6.28318530693650245668) : T(6.28125);
  constexpr T turn_rest = in_double ? T(2.43084020260247689973e-10) : T(1.93530717958647692e-3);
  constexpr T per_turn = T(1 / (2 * kernel_pi));
  const T kr = k.real(), ki = k.imag();
  Lane<T> modulus;
  if (ki != 0) {
    for (Index j = 0; j < m; ++j) modulus[j] = -ki * r[j];
    block_exp<T>(modulus, m);
    for (Index j = 0; j < m; ++j) modulus[j] *= T(1 / (4 * kernel_pi)) / r[j];
  } else {
    for (Index j = 0; j < m; ++j) modulus[j] = T(1 / (4 * kernel_pi)) / r[j];
  }
  for (Index j = 0; j < m; ++j) {
    const T x = kr * r[j];
    const T q = (x * per_turn + rounding) - rounding;
    const T y = T(0.25) * ((x - q * turn) - q * turn_rest), z = y * y;
    const T s1 = y * (1 + z * (T(-1.0 / 6) + z * (T(1.0 / 120) + z * (T(-1.0 / 5040) + z * (T(1.0 / 362880) +
                 z * (T(-1.0 / 39916800) + z * (T(1.0 / 6227020800.0) - z * T(1.0 / 1307674368000.0))))))));
    const T v1 = z * (T(0.5) + z * (T(-1.0 / 24) + z * (T(1.0 / 720) + z * (T(-1.0 / 40320) + z * (T(1.0 / 3628800) +
                 z * (T(-1.0 / 479001600.0) + z * T(1.0 / 87178291200.0)))))));
    // sin 2y = 2 sin y cos y and 1 - cos 2y = 2 sin^2 y, twice.
    const T s2 = 2 * s1 * (1 - v1), v2 = 2 * s1 * s1;
    im[j] = modulus[j] * (2 * s2 * (1 - v2));
    re[j] = modulus[j] * (1 - 2 * s2 * s2);
  }
}

/// True for the parts of a scalar kernel that come from dG/dr, and not from G.
constexpr bool needs_derivative(KernelPart part) noexcept {
  return part != KernelPart::value && part != KernelPart::normals;
}

/// Writes a scalar kernel G(r), or its part, block by block: radial(r, m, re, im) gives the real and imaginary parts of G
/// at the m distances r, or of dG/dr for the parts that come from it (needs_derivative). A real kernel leaves im alone.
template <class T, int SpaceDim, class S, class Radial>
void scalar_kernel(KernelPart part, const KernelPoints<T, SpaceDim>& p, MatrixOut<S>& values, const Radial& radial) {
  const Index n = p.d.cols(), stride = values.outerStride();
  const auto put = [](const T& re, const T& im, S& out) {
    if constexpr (Eigen::NumTraits<S>::IsComplex)
      out = S(re, im);
    else
      (void)im, out = re;
  };
  Lane<T> r, re, im{}, f;
  for (Index first = 0; first < n; first += kernel_block) {
    const Index m = std::min(kernel_block, n - first);
    S* const out = values.data() + stride * first;
    block_distances<T, SpaceDim>(p.d, first, m, r);
    radial(r, m, re, im);
    if (part == KernelPart::gradient_x) {  // grad_x G = G'(r) (x - y) / r
      const T* const d = p.d.data() + first * p.d.outerStride();
      for (Index j = 0; j < m; ++j) re[j] /= r[j], im[j] /= r[j];
      for (Index j = 0; j < m; ++j)
        for (int c = 0; c < SpaceDim; ++c) {
          const T along = d[p.d.outerStride() * j + c];
          put(re[j] * along, im[j] * along, out[stride * j + c]);
        }
      continue;
    }
    if (part == KernelPart::normals) {
      block_dots<T, SpaceDim>(p.nx, p.ny, first, m, f);
    } else if (part == KernelPart::normal_x) {  // grad_x G . n_x = G'(r) (x - y) . n_x / r
      block_dots<T, SpaceDim>(p.d, p.nx, first, m, f);
      for (Index j = 0; j < m; ++j) f[j] /= r[j];
    } else if (part == KernelPart::normal_y) {  // grad_y G . n_y = -G'(r) (x - y) . n_y / r
      block_dots<T, SpaceDim>(p.d, p.ny, first, m, f);
      for (Index j = 0; j < m; ++j) f[j] /= -r[j];
    }
    if (part != KernelPart::value)
      for (Index j = 0; j < m; ++j) re[j] *= f[j], im[j] *= f[j];
    for (Index j = 0; j < m; ++j) put(re[j], im[j], out[stride * j]);
  }
}

/// Writes an isotropic tensor kernel (value, normal_y or normal_x) block by block from its radial functions (see above):
/// radial(r, m, f) gives, at the m distances r, psi and chi in f[0] and f[1] for the value, and a, b, c and e in f[0] to
/// f[3] for the tractions. values(i + SpaceDim j, pair).
template <class T, int SpaceDim, class S, class Radial>
void tensor_kernel(KernelPart part, const KernelPoints<T, SpaceDim>& p, MatrixOut<S>& values, const Radial& radial) {
  const bool at_y = part == KernelPart::normal_y;
  const PointsIn<T, SpaceDim>& normals = at_y ? p.ny : p.nx;
  const Index n = p.d.cols(), stride = values.outerStride(), step = p.d.outerStride();
  Lane<T> r, rho;
  std::array<Lane<S>, 4> f;
  const Lane<S> &a = f[0], &b = f[1], &c = f[2], &e = f[3];
  std::array<Lane<T>, SpaceDim> dh, normal;  // by component
  for (Index first = 0; first < n; first += kernel_block) {
    const Index m = std::min(kernel_block, n - first);
    S* const out = values.data() + stride * first;
    block_distances<T, SpaceDim>(p.d, first, m, r);
    for (std::size_t i = 0; i < SpaceDim; ++i)
      for (Index j = 0; j < m; ++j) dh[i][j] = p.d.data()[step * (first + j) + Index(i)] / r[j];
    radial(r, m, f);
    if (part == KernelPart::value) {
      for (std::size_t k = 0; k < SpaceDim; ++k)
        for (std::size_t i = 0; i < SpaceDim; ++i) {
          S* const entry = out + i + SpaceDim * k;
          for (Index j = 0; j < m; ++j) entry[stride * j] = f[1][j] * (dh[i][j] * dh[k][j]);
          if (i == k)
            for (Index j = 0; j < m; ++j) entry[stride * j] += f[0][j];
        }
      continue;
    }
    for (std::size_t i = 0; i < SpaceDim; ++i)
      for (Index j = 0; j < m; ++j) normal[i][j] = normals(Index(i), first + j);
    rho.fill(T(0));
    for (std::size_t i = 0; i < SpaceDim; ++i)
      for (Index j = 0; j < m; ++j) rho[j] += dh[i][j] * normal[i][j];
    for (std::size_t k = 0; k < SpaceDim; ++k)
      for (std::size_t i = 0; i < SpaceDim; ++i) {
        S* const entry = out + i + SpaceDim * k;
        const Lane<T> &di = dh[i], &dk = dh[k], &ni = normal[i], &nk = normal[k];
        const T same = i == k ? T(1) : T(0);
        if (at_y)
          for (Index j = 0; j < m; ++j)
            entry[stride * j] = -(b[j] * (2 * rho[j] * di[j] * dk[j]) + a[j] * (same * rho[j] + ni[j] * dk[j]) +
                                  (e[j] + T(2) * c[j]) * (di[j] * nk[j]));
        else
          for (Index j = 0; j < m; ++j)
            entry[stride * j] = b[j] * (2 * rho[j] * di[j] * dk[j]) + a[j] * (same * rho[j] + di[j] * nk[j]) +
                                (e[j] + T(2) * c[j]) * (ni[j] * dk[j]);
      }
  }
}

/// Kelvin's solution of elastostatics for the shear modulus mu and the Poisson ratio nu (Lame and, with nu = 1/2,
/// Stokes).
template <class T, int SpaceDim>
void kelvin(KernelPart part, T mu, T nu, const KernelPoints<T, SpaceDim>& p, MatrixOut<T>& values) {
  // In 3D the functions go like 1 / r (value) and 1 / r^2 (tractions), in 2D like log r and 1 / r.
  const T scale = T(1 / ((SpaceDim == 3 ? 16 : 8) * kernel_pi)) / (mu * (1 - nu)), t = mu * scale;
  const bool value = part == KernelPart::value;
  tensor_kernel<T, SpaceDim, T>(part, p, values, [&](const Lane<T>& r, Index m, std::array<Lane<T>, 4>& f) {
    if (value) {
      for (Index j = 0; j < m; ++j) {
        f[0][j] = scale * (3 - 4 * nu) * (SpaceDim == 3 ? 1 / r[j] : -std::log(r[j]));
        f[1][j] = SpaceDim == 3 ? scale / r[j] : scale;
      }
    } else {
      for (Index j = 0; j < m; ++j) {
        const T inverse = SpaceDim == 3 ? 1 / (r[j] * r[j]) : 1 / r[j];
        f[0][j] = -2 * t * (1 - 2 * nu) * inverse;
        f[1][j] = -T(SpaceDim) * t * inverse;
        f[2][j] = t * inverse;
        f[3][j] = -4 * t * nu * inverse;
      }
    }
  });
}

/// Throws unless `part` is one of the parts of a tensor kernel (value, normal_y, normal_x).
inline void check_tensor_part(KernelPart part, const char* kernel) {
  if (part != KernelPart::value && part != KernelPart::normal_y && part != KernelPart::normal_x)
    invalid_argument(std::string(kernel) + ": the parts are value, normal_y and normal_x");
}

/// The information of a scalar kernel: the parts that come from G are weakly singular and symmetric, its derivatives
/// strongly singular.
template <class T>
KernelInfo<T> scalar_info(KernelPart part, T decay) {
  KernelInfo<T> info;
  info.symmetric = !needs_derivative(part);
  info.singularity = info.symmetric ? Singularity::weak : Singularity::strong;
  info.decay = decay;
  info.difference_only = part == KernelPart::value || part == KernelPart::gradient_x;
  return info;
}

/// The information of a tensor kernel: the value is weakly singular and symmetric, the tractions strongly singular.
template <class T>
KernelInfo<T> tensor_info(KernelPart part, T decay) {
  KernelInfo<T> info;
  info.singularity = part == KernelPart::value ? Singularity::weak : Singularity::strong;
  info.symmetric = info.difference_only = part == KernelPart::value;
  info.decay = decay;
  return info;
}

}  // namespace detail

template <class T, int SpaceDim>
KernelInfo<T> Laplace<T, SpaceDim>::info() const noexcept {
  return detail::scalar_info<T>(part_, T(0));
}

template <class T, int SpaceDim>
void Laplace<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  using Lane = detail::Lane<T>;
  const bool derivative = detail::needs_derivative(part_);
  const T c = T(1 / ((SpaceDim == 3 ? 4 : 2) * detail::kernel_pi));
  detail::scalar_kernel<T, SpaceDim, T>(part_, p, values, [&](const Lane& r, Index m, Lane& g, Lane&) {
    if (derivative)  // -1 / (4 pi r^2), or -1 / (2 pi r)
      for (Index j = 0; j < m; ++j) g[j] = SpaceDim == 3 ? -c / (r[j] * r[j]) : -c / r[j];
    else  // 1 / (4 pi r), or -log(r) / (2 pi)
      for (Index j = 0; j < m; ++j) g[j] = SpaceDim == 3 ? c / r[j] : -c * std::log(r[j]);
  });
}

template <class T, int SpaceDim>
Helmholtz<T, SpaceDim>::Helmholtz(std::complex<T> wavenumber, KernelPart part) : k_(wavenumber), part_(part) {
  if (SpaceDim == 2 && wavenumber == std::complex<T>(0))
    detail::invalid_argument("Helmholtz: k = 0 in 2D, where the kernel is the Laplace one (fe::laplace)");
}

template <class T, int SpaceDim>
KernelInfo<T> Helmholtz<T, SpaceDim>::info() const noexcept {
  return detail::scalar_info<T>(part_, std::max(k_.imag(), T(0)));
}

template <class T, int SpaceDim>
void Helmholtz<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<std::complex<T>> values) const {
  using Lane = detail::Lane<T>;
  const bool derivative = detail::needs_derivative(part_);
  detail::scalar_kernel<T, SpaceDim, std::complex<T>>(
      part_, p, values, [&](const Lane& r, Index m, Lane& re, Lane& im) {
        if constexpr (SpaceDim == 3) {
          detail::block_wave<T>(k_, r, m, re, im);
          if (!derivative) return;
          const T kr = k_.real(), ki = k_.imag();
          for (Index j = 0; j < m; ++j) {  // G' = G (i k - 1 / r)
            const T a = re[j], b = im[j], decay = -(ki + 1 / r[j]);
            re[j] = a * decay - kr * b;
            im[j] = b * decay + kr * a;
          }
        } else {
          const std::complex<double> k(k_);
          for (Index j = 0; j < m; ++j) {
            std::complex<double> h0, h1;
            detail::hankel1(k * double(r[j]), h0, h1);
            // (i/4) H_0(k r), and -(i k / 4) H_1(k r)
            const std::complex<double> g = derivative ? std::complex<double>(0, -0.25) * k * h1
                                                      : std::complex<double>(0, 0.25) * h0;
            re[j] = T(g.real()), im[j] = T(g.imag());
          }
        }
      });
}

// --- modified Helmholtz ---

template <class T, int SpaceDim>
ModifiedHelmholtz<T, SpaceDim>::ModifiedHelmholtz(T screening, KernelPart part) : kappa_(screening), part_(part) {
  if (!(screening >= 0)) detail::invalid_argument("ModifiedHelmholtz: kappa must not be negative");
  if (SpaceDim == 2 && screening == 0)
    detail::invalid_argument("ModifiedHelmholtz: kappa = 0 in 2D, where the kernel is the Laplace one (fe::laplace)");
}

template <class T, int SpaceDim>
KernelInfo<T> ModifiedHelmholtz<T, SpaceDim>::info() const noexcept {
  return detail::scalar_info<T>(part_, kappa_);
}

template <class T, int SpaceDim>
void ModifiedHelmholtz<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  using Lane = detail::Lane<T>;
  const bool derivative = detail::needs_derivative(part_);
  detail::scalar_kernel<T, SpaceDim, T>(part_, p, values, [&](const Lane& r, Index m, Lane& g, Lane&) {
    if constexpr (SpaceDim == 3) {
      for (Index j = 0; j < m; ++j) g[j] = -kappa_ * r[j];
      detail::block_exp<T>(g, m);
      for (Index j = 0; j < m; ++j) g[j] *= T(1 / (4 * detail::kernel_pi)) / r[j];  // exp(-kappa r) / (4 pi r)
      if (derivative)
        for (Index j = 0; j < m; ++j) g[j] *= -(kappa_ + 1 / r[j]);
    } else {
      // K_0(x) = (i pi / 2) H_0(i x) and K_1(x) = -(pi / 2) H_1(i x): K_0(kappa r) / (2 pi), and its derivative.
      for (Index j = 0; j < m; ++j) {
        std::complex<double> h0, h1;
        detail::hankel1(std::complex<double>(0, double(kappa_) * double(r[j])), h0, h1);
        g[j] = derivative ? T(double(kappa_) * h1.real() / 4) : T(-h0.imag() / 4);
      }
    }
  });
}

// --- elastostatics and Stokes flow ---

template <class T, int SpaceDim>
Lame<T, SpaceDim>::Lame(T lambda, T mu, KernelPart part) : lambda_(lambda), mu_(mu), part_(part) {
  if (!(mu > 0)) detail::invalid_argument("Lame: mu must be positive");
  if (!(lambda + 2 * mu / SpaceDim > 0))
    detail::invalid_argument("Lame: the bulk modulus lambda + 2 mu / SpaceDim must be positive");
  detail::check_tensor_part(part, "Lame");
}

template <class T, int SpaceDim>
KernelInfo<T> Lame<T, SpaceDim>::info() const noexcept {
  return detail::tensor_info<T>(part_, T(0));
}

template <class T, int SpaceDim>
void Lame<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  detail::kelvin<T, SpaceDim>(part_, mu_, lambda_ / (2 * (lambda_ + mu_)), p, values);
}

template <class T, int SpaceDim>
Stokes<T, SpaceDim>::Stokes(T viscosity, KernelPart part) : mu_(viscosity), part_(part) {
  if (!(viscosity > 0)) detail::invalid_argument("Stokes: the viscosity must be positive");
  detail::check_tensor_part(part, "Stokes");
}

template <class T, int SpaceDim>
KernelInfo<T> Stokes<T, SpaceDim>::info() const noexcept {
  return detail::tensor_info<T>(part_, T(0));
}

template <class T, int SpaceDim>
void Stokes<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  detail::kelvin<T, SpaceDim>(part_, mu_, T(0.5), p, values);
}

// --- elastodynamics ---

template <class T, int SpaceDim>
Navier<T, SpaceDim>::Navier(std::complex<T> lambda, std::complex<T> mu, std::complex<T> density, T frequency,
                            KernelPart part)
    : lambda_(lambda), mu_(mu), part_(part) {
  using Complex = std::complex<T>;
  if (!(frequency > 0)) detail::invalid_argument("Navier: the frequency must be positive (Lame is the static case)");
  if (mu == Complex(0) || lambda + T(2) * mu == Complex(0) || density == Complex(0))
    detail::invalid_argument("Navier: mu, lambda + 2 mu and the density must not be zero");
  detail::check_tensor_part(part, "Navier");
  const T omega = T(2 * detail::kernel_pi) * frequency;
  ks_ = omega * std::sqrt(density / mu);
  kp_ = omega * std::sqrt(density / (lambda + T(2) * mu));
}

template <class T, int SpaceDim>
KernelInfo<T> Navier<T, SpaceDim>::info() const noexcept {
  return detail::tensor_info<T>(part_, std::max(T(0), std::min(ks_.imag(), kp_.imag())));
}

template <class T, int SpaceDim>
void Navier<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<std::complex<T>> values) const {
  using Complex = std::complex<T>;
  const bool value = part_ == KernelPart::value;
  const std::complex<double> ks(ks_), kp(kp_), inverse_mu = 1.0 / std::complex<double>(mu_);
  detail::tensor_kernel<T, SpaceDim, Complex>(
      part_, p, values, [&](const detail::Lane<T>& r, Index m, std::array<detail::Lane<Complex>, 4>& out) {
        for (Index j = 0; j < m; ++j) {
          const detail::NavierRadial f = detail::navier_radial(SpaceDim, ks, kp, double(r[j]));
          if (value)
            out[0][j] = Complex(f.psi * inverse_mu), out[1][j] = Complex(f.chi * inverse_mu);
          else
            out[0][j] = Complex(f.a), out[1][j] = Complex(f.b), out[2][j] = Complex(f.c), out[3][j] = Complex(f.e);
        }
      });
}

// --- Maxwell ---

template <class T>
Maxwell<T>::Maxwell(std::complex<T> wavenumber, KernelPart part) : k_(wavenumber), part_(part) {
  if (wavenumber == std::complex<T>(0)) detail::invalid_argument("Maxwell: the wavenumber must not be zero");
  if (part != KernelPart::value && part != KernelPart::gradient_x)
    detail::invalid_argument("Maxwell: the parts are value (the dyadic function) and gradient_x (its curl)");
}

template <class T>
KernelInfo<T> Maxwell<T>::info() const noexcept {
  KernelInfo<T> info;
  info.singularity = part_ == KernelPart::value ? Singularity::hyper : Singularity::strong;
  info.symmetric = part_ == KernelPart::value;
  info.decay = k_.imag() > 0 ? k_.imag() : T(0);
  info.difference_only = true;
  return info;
}

template <class T>
void Maxwell<T>::operator()(const KernelPoints<T, 3>& p, MatrixOut<std::complex<T>> values) const {
  using Complex = std::complex<T>;
  const Complex ik = Complex(0, 1) * k_;
  if (part_ == KernelPart::value) {
    // (I + grad grad / k^2) G = G [(1 + i/z - 1/z^2) I + (-1 - 3i/z + 3/z^2) d^ d^T], z = k r.
    detail::tensor_kernel<T, 3, Complex>(
        part_, p, values, [&](const detail::Lane<T>& r, Index m, std::array<detail::Lane<Complex>, 4>& f) {
          detail::Lane<T> re, im;
          detail::block_wave<T>(k_, r, m, re, im);
          for (Index j = 0; j < m; ++j) {
            const Complex g(re[j], im[j]), iz = Complex(-1) / (ik * r[j]), iz2 = iz * iz;  // i / z and -1 / z^2
            f[0][j] = g * (T(1) + iz + iz2);
            f[1][j] = g * (T(-1) - T(3) * iz - T(3) * iz2);
          }
        });
    return;
  }
  // The curl: the matrix of grad_x G x, (i, j) = eps_ikj d_k G.
  Matrix<Complex> g(3, p.d.cols());
  Helmholtz<T, 3>(k_, KernelPart::gradient_x)(p, g);
  values.row(0 + 3 * 0).setZero(), values.row(1 + 3 * 1).setZero(), values.row(2 + 3 * 2).setZero();
  values.row(0 + 3 * 1) = -g.row(2), values.row(0 + 3 * 2) = g.row(1);
  values.row(1 + 3 * 0) = g.row(2), values.row(1 + 3 * 2) = -g.row(0);
  values.row(2 + 3 * 0) = -g.row(1), values.row(2 + 3 * 1) = g.row(0);
}

}  // namespace fe
