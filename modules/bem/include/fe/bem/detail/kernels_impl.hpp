#pragma once
/// \file
/// Implementation of the built-in kernels, on whole batches of pairs of points with Eigen's arrays.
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
#include <cmath>
#include <complex>
#include <string>

namespace fe {
namespace detail {

constexpr double kernel_pi = 3.14159265358979323846;

/// a . b column by column, 1 x n.
template <class T, int SpaceDim>
Eigen::Array<T, 1, Eigen::Dynamic> column_dots(const PointsIn<T, SpaceDim>& a, const PointsIn<T, SpaceDim>& b) {
  return (a.array() * b.array()).colwise().sum();
}

/// True for the parts of a scalar kernel that come from dG/dr, and not from G.
constexpr bool needs_derivative(KernelPart part) noexcept {
  return part != KernelPart::value && part != KernelPart::normals;
}

/// Fills `values` for a kernel G(r) with radial derivative dG/dr, both 1 x n, and the part of the kernel; only the one
/// that the part needs is read (needs_derivative).
template <class T, int SpaceDim, class S>
void write_part(KernelPart part, const KernelPoints<T, SpaceDim>& p, const Eigen::Array<T, 1, Eigen::Dynamic>& r,
                const Eigen::Array<S, 1, Eigen::Dynamic>& g, const Eigen::Array<S, 1, Eigen::Dynamic>& dg,
                MatrixOut<S>& values) {
  switch (part) {
    case KernelPart::value:
      values.row(0) = g.matrix();
      break;
    case KernelPart::normals:
      values.row(0) = (g * column_dots<T, SpaceDim>(p.nx, p.ny).template cast<S>()).matrix();
      break;
    case KernelPart::normal_y:  // grad_y G . n_y = -G'(r) (x - y) . n_y / r
      values.row(0) = (-dg * (column_dots<T, SpaceDim>(p.d, p.ny) / r).template cast<S>()).matrix();
      break;
    case KernelPart::normal_x:  // grad_x G . n_x = G'(r) (x - y) . n_x / r
      values.row(0) = (dg * (column_dots<T, SpaceDim>(p.d, p.nx) / r).template cast<S>()).matrix();
      break;
    case KernelPart::gradient_x: {
      const Eigen::Array<S, 1, Eigen::Dynamic> f = dg / r.template cast<S>();
      for (int a = 0; a < SpaceDim; ++a) values.row(a) = (f * p.d.row(a).array().template cast<S>()).matrix();
      break;
    }
  }
}

/// Writes an isotropic tensor kernel (value, normal_y or normal_x) from its radial functions at each pair (1 x n):
/// psi and chi for the value, a, b, c and e for the tractions (see above). values(i + SpaceDim j, pair).
template <class T, int SpaceDim, class S>
void write_tensor(KernelPart part, const KernelPoints<T, SpaceDim>& p, const Eigen::Array<T, 1, Eigen::Dynamic>& r,
                  const Eigen::Array<S, 1, Eigen::Dynamic>* radial, MatrixOut<S>& values) {
  using Row = Eigen::Array<S, 1, Eigen::Dynamic>;
  const Eigen::Array<T, SpaceDim, Eigen::Dynamic> dh = p.d.array().rowwise() / r;
  const auto at = [](int i, int j) { return i + SpaceDim * j; };
  if (part == KernelPart::value) {
    const Row& psi = radial[0];
    const Row& chi = radial[1];
    for (int j = 0; j < SpaceDim; ++j)
      for (int i = 0; i < SpaceDim; ++i) {
        Row v = chi * (dh.row(i) * dh.row(j)).template cast<S>();
        if (i == j) v += psi;
        values.row(at(i, j)) = v.matrix();
      }
    return;
  }
  const Row &a = radial[0], &b = radial[1], &c = radial[2], &e = radial[3];
  const bool at_y = part == KernelPart::normal_y;
  const PointsIn<T, SpaceDim>& normal = at_y ? p.ny : p.nx;
  const Eigen::Array<T, SpaceDim, Eigen::Dynamic> n = normal.array();
  const Row rho = (dh * n).colwise().sum().template cast<S>();
  for (int j = 0; j < SpaceDim; ++j)
    for (int i = 0; i < SpaceDim; ++i) {
      const Row di = dh.row(i).template cast<S>(), dj = dh.row(j).template cast<S>();
      const Row ni = n.row(i).template cast<S>(), nj = n.row(j).template cast<S>();
      Row v = S(2) * b * rho * di * dj;
      if (i == j) v += a * rho;
      if (at_y)
        v = -(v + e * di * nj + a * ni * dj + S(2) * c * di * nj);
      else
        v += e * ni * dj + a * di * nj + S(2) * c * ni * dj;
      values.row(at(i, j)) = v.matrix();
    }
}

/// Kelvin's solution of elastostatics for the shear modulus mu and the Poisson ratio nu (Lame and, with nu = 1/2,
/// Stokes): the radial functions of `part` at the distances r.
template <class T, int SpaceDim>
void kelvin(KernelPart part, T mu, T nu, const KernelPoints<T, SpaceDim>& p, MatrixOut<T>& values) {
  using Row = Eigen::Array<T, 1, Eigen::Dynamic>;
  const Row r = p.d.colwise().norm().array();
  Row radial[4];
  // In 3D the functions go like 1 / r (value) and 1 / r^2 (tractions), in 2D like log r and 1 / r.
  const T scale = SpaceDim == 3 ? T(1 / (16 * kernel_pi)) / (mu * (1 - nu)) : T(1 / (8 * kernel_pi)) / (mu * (1 - nu));
  if (part == KernelPart::value) {
    if constexpr (SpaceDim == 3) {
      radial[0] = scale * (3 - 4 * nu) / r;
      radial[1] = scale / r;
    } else {
      radial[0] = -scale * (3 - 4 * nu) * r.log();
      radial[1] = Row::Constant(r.size(), scale);
    }
  } else {
    const Row inverse = SpaceDim == 3 ? Row(1 / (r * r)) : Row(1 / r);
    const T m = mu * scale;
    radial[0] = -2 * m * (1 - 2 * nu) * inverse;
    radial[1] = -T(SpaceDim) * m * inverse;
    radial[2] = m * inverse;
    radial[3] = -4 * m * nu * inverse;
  }
  write_tensor<T, SpaceDim, T>(part, p, r, radial, values);
}

/// Throws unless `part` is one of the parts of a tensor kernel (value, normal_y, normal_x).
inline void check_tensor_part(KernelPart part, const char* kernel) {
  if (part != KernelPart::value && part != KernelPart::normal_y && part != KernelPart::normal_x)
    invalid_argument(std::string(kernel) + ": the parts are value, normal_y and normal_x");
}

/// The information of a tensor kernel: the value is weakly singular and symmetric, the tractions strongly singular.
template <class T>
KernelInfo<T> tensor_info(KernelPart part, T decay) {
  KernelInfo<T> info;
  info.singularity = part == KernelPart::value ? Singularity::weak : Singularity::strong;
  info.symmetric = part == KernelPart::value;
  info.decay = decay;
  return info;
}

}  // namespace detail

template <class T, int SpaceDim>
KernelInfo<T> Laplace<T, SpaceDim>::info() const noexcept {
  KernelInfo<T> info;
  const bool plain = part_ == KernelPart::value || part_ == KernelPart::normals;
  info.singularity = plain ? Singularity::weak : Singularity::strong;
  info.symmetric = plain;
  return info;
}

template <class T, int SpaceDim>
void Laplace<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  const Eigen::Array<T, 1, Eigen::Dynamic> r = p.d.colwise().norm().array();
  Eigen::Array<T, 1, Eigen::Dynamic> g, dg;
  if constexpr (SpaceDim == 3) {
    const T c = T(1 / (4 * detail::kernel_pi));
    g = c / r;                // 1 / (4 pi r)
    dg = -c / (r * r);        // -1 / (4 pi r^2)
  } else {
    const T c = T(1 / (2 * detail::kernel_pi));
    g = -c * r.log();         // -log(r) / (2 pi)
    dg = -c / r;              // -1 / (2 pi r)
  }
  detail::write_part<T, SpaceDim, T>(part_, p, r, g, dg, values);
}

template <class T, int SpaceDim>
Helmholtz<T, SpaceDim>::Helmholtz(std::complex<T> wavenumber, KernelPart part) : k_(wavenumber), part_(part) {
  if (SpaceDim == 2 && wavenumber == std::complex<T>(0))
    detail::invalid_argument("Helmholtz: k = 0 in 2D, where the kernel is the Laplace one (fe::laplace)");
}

template <class T, int SpaceDim>
KernelInfo<T> Helmholtz<T, SpaceDim>::info() const noexcept {
  KernelInfo<T> info;
  const bool plain = part_ == KernelPart::value || part_ == KernelPart::normals;
  info.singularity = plain ? Singularity::weak : Singularity::strong;
  info.symmetric = plain;
  info.decay = k_.imag() > 0 ? k_.imag() : T(0);
  return info;
}

template <class T, int SpaceDim>
void Helmholtz<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<std::complex<T>> values) const {
  using C = std::complex<T>;
  const Eigen::Array<T, 1, Eigen::Dynamic> r = p.d.colwise().norm().array();
  const Index n = r.size();
  Eigen::Array<C, 1, Eigen::Dynamic> g(n), dg(n);
  if constexpr (SpaceDim == 3) {
    // G = exp(i k r) / (4 pi r) and G' = G (i k - 1 / r), in real arithmetic: Eigen vectorizes it.
    using Row = Eigen::Array<T, 1, Eigen::Dynamic>;
    const T kr = k_.real(), ki = k_.imag(), c = T(1 / (4 * detail::kernel_pi));
    const Row inverse = r.inverse(), phase = kr * r;
    Row modulus = c * inverse;
    if (ki != 0) modulus *= (-ki * r).exp();
    const Row re = modulus * phase.cos(), im = modulus * phase.sin();
    if (detail::needs_derivative(part_)) {
      const Row decay = -(ki + inverse);
      dg.real() = re * decay - kr * im;
      dg.imag() = im * decay + kr * re;
    } else {
      g.real() = re;
      g.imag() = im;
    }
  } else {
    const std::complex<double> k(k_);
    for (Index j = 0; j < n; ++j) {
      std::complex<double> h0, h1;
      detail::hankel1(k * double(r(j)), h0, h1);
      g(j) = C(std::complex<double>(0, 0.25) * h0);           // (i/4) H_0(k r)
      dg(j) = C(std::complex<double>(0, -0.25) * k * h1);     // -(i k / 4) H_1(k r)
    }
  }
  detail::write_part<T, SpaceDim, C>(part_, p, r, g, dg, values);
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
  KernelInfo<T> info;
  const bool plain = part_ == KernelPart::value || part_ == KernelPart::normals;
  info.singularity = plain ? Singularity::weak : Singularity::strong;
  info.symmetric = plain;
  info.decay = kappa_;
  return info;
}

template <class T, int SpaceDim>
void ModifiedHelmholtz<T, SpaceDim>::operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const {
  const Eigen::Array<T, 1, Eigen::Dynamic> r = p.d.colwise().norm().array();
  const Index n = r.size();
  Eigen::Array<T, 1, Eigen::Dynamic> g(n), dg(n);
  if constexpr (SpaceDim == 3) {
    g = (-kappa_ * r).exp() * T(1 / (4 * detail::kernel_pi)) / r;  // exp(-kappa r) / (4 pi r)
    dg = -g * (kappa_ + 1 / r);
  } else {
    // K_0(x) = (i pi / 2) H_0(i x) and K_1(x) = -(pi / 2) H_1(i x).
    for (Index j = 0; j < n; ++j) {
      std::complex<double> h0, h1;
      detail::hankel1(std::complex<double>(0, double(kappa_) * double(r(j))), h0, h1);
      g(j) = T(-h0.imag() / 4);                       // K_0(kappa r) / (2 pi)
      dg(j) = T(double(kappa_) * h1.real() / 4);      // -kappa K_1(kappa r) / (2 pi)
    }
  }
  detail::write_part<T, SpaceDim, T>(part_, p, r, g, dg, values);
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
  using C = std::complex<T>;
  if (!(frequency > 0)) detail::invalid_argument("Navier: the frequency must be positive (Lame is the static case)");
  if (mu == C(0) || lambda + T(2) * mu == C(0) || density == C(0))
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
  using C = std::complex<T>;
  const Eigen::Array<T, 1, Eigen::Dynamic> r = p.d.colwise().norm().array();
  const Index n = r.size();
  Eigen::Array<C, 1, Eigen::Dynamic> radial[4];
  for (auto& f : radial) f.resize(n);
  const bool value = part_ == KernelPart::value;
  const std::complex<double> ks(ks_), kp(kp_), inverse_mu = 1.0 / std::complex<double>(mu_);
  for (Index j = 0; j < n; ++j) {
    const detail::NavierRadial f = detail::navier_radial(SpaceDim, ks, kp, double(r(j)));
    if (value) {
      radial[0](j) = C(f.psi * inverse_mu);
      radial[1](j) = C(f.chi * inverse_mu);
    } else {
      radial[0](j) = C(f.a), radial[1](j) = C(f.b), radial[2](j) = C(f.c), radial[3](j) = C(f.e);
    }
  }
  detail::write_tensor<T, SpaceDim, C>(part_, p, r, radial, values);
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
  return info;
}

template <class T>
void Maxwell<T>::operator()(const KernelPoints<T, 3>& p, MatrixOut<std::complex<T>> values) const {
  using C = std::complex<T>;
  using Row = Eigen::Array<C, 1, Eigen::Dynamic>;
  const Eigen::Array<T, 1, Eigen::Dynamic> r = p.d.colwise().norm().array();
  const Row rc = r.template cast<C>();
  const C ik = C(0, 1) * k_;
  const Row g = (ik * rc).exp() * T(1 / (4 * detail::kernel_pi)) / rc;  // exp(i k r) / (4 pi r)
  const Eigen::Array<T, 3, Eigen::Dynamic> dh = p.d.array().rowwise() / r;
  if (part_ == KernelPart::value) {
    // (I + grad grad / k^2) G = G [(1 + i/z - 1/z^2) I + (-1 - 3i/z + 3/z^2) d^ d^T], z = k r.
    const Row iz = C(0, 1) / (k_ * rc), iz2 = iz * iz;  // i / z and -1 / z^2
    const Row diagonal = g * (C(1) + iz + iz2), outer = g * (C(-1) - C(3) * iz - C(3) * iz2);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 3; ++i) {
        Row v = outer * (dh.row(i) * dh.row(j)).template cast<C>();
        if (i == j) v += diagonal;
        values.row(i + 3 * j) = v.matrix();
      }
  } else {
    // The curl: the matrix of grad_x G x, (i, j) = eps_ikj d_k G, with grad_x G = G (i k - 1/r) d^.
    const Row f = g * (ik - C(1) / rc);
    Row grad[3];
    for (int a = 0; a < 3; ++a) grad[a] = f * dh.row(a).template cast<C>();
    values.row(0 + 3 * 0).setZero(), values.row(1 + 3 * 1).setZero(), values.row(2 + 3 * 2).setZero();
    values.row(0 + 3 * 1) = (-grad[2]).matrix(), values.row(0 + 3 * 2) = grad[1].matrix();
    values.row(1 + 3 * 0) = grad[2].matrix(), values.row(1 + 3 * 2) = (-grad[0]).matrix();
    values.row(2 + 3 * 0) = (-grad[1]).matrix(), values.row(2 + 3 * 1) = grad[0].matrix();
  }
}

}  // namespace fe
