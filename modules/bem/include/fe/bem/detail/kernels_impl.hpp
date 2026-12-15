#pragma once
/// \file
/// Implementation of the built-in kernels, on whole batches of pairs of points with Eigen's arrays.

#include <cmath>
#include <complex>

namespace fe {
namespace detail {

constexpr double kernel_pi = 3.14159265358979323846;

/// a . b column by column, 1 x n.
template <class T, int SpaceDim>
Eigen::Array<T, 1, Eigen::Dynamic> column_dots(const PointsIn<T, SpaceDim>& a, const PointsIn<T, SpaceDim>& b) {
  return (a.array() * b.array()).colwise().sum();
}

/// Fills `values` for a kernel G(r) with radial derivative dG/dr, both 1 x n, and the part of the kernel.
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
    const C ik = C(0, 1) * k_;
    const T c = T(1 / (4 * detail::kernel_pi));
    const Eigen::Array<C, 1, Eigen::Dynamic> rc = r.template cast<C>();
    g = (ik * rc).exp() * c / rc;      // exp(i k r) / (4 pi r)
    dg = g * (ik - C(1) / rc);         // G (i k - 1 / r)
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

}  // namespace fe
