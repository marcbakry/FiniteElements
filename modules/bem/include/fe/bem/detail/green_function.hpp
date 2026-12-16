#pragma once
/// \file
/// The kernels that are a part of the Green function of -lap - k^2, recognized by the methods that know this function
/// (the Fast Free Memory method). The other kernels, such as those of the user, have none.

#include <complex>
#include <optional>

#include "fe/bem/kernels.hpp"

namespace fe::detail {

/// A part of the Green function of -lap - k^2 in the plane or in space: k = 0 for Laplace, i kappa for modified
/// Helmholtz.
struct GreenFunction {
  std::complex<double> wavenumber;
  KernelPart part = KernelPart::value;
};

template <class Kernel>
std::optional<GreenFunction> green_function(const Kernel&) {
  return std::nullopt;
}
template <class T, int SpaceDim>
std::optional<GreenFunction> green_function(const Laplace<T, SpaceDim>& k) {
  return GreenFunction{0, k.part()};
}
template <class T, int SpaceDim>
std::optional<GreenFunction> green_function(const Helmholtz<T, SpaceDim>& k) {
  return GreenFunction{std::complex<double>(k.wavenumber()), k.part()};
}
template <class T, int SpaceDim>
std::optional<GreenFunction> green_function(const ModifiedHelmholtz<T, SpaceDim>& k) {
  return GreenFunction{std::complex<double>(0, double(k.screening())), k.part()};
}

/// True for the kernels with K(y, x) = -K(x, y), such as the gradient of a function of |x - y|.
template <class Kernel>
bool is_odd(const Kernel&) {
  return false;
}
template <class T, int SpaceDim>
bool is_odd(const Laplace<T, SpaceDim>& k) {
  return k.part() == KernelPart::gradient_x;
}
template <class T, int SpaceDim>
bool is_odd(const Helmholtz<T, SpaceDim>& k) {
  return k.part() == KernelPart::gradient_x;
}
template <class T, int SpaceDim>
bool is_odd(const ModifiedHelmholtz<T, SpaceDim>& k) {
  return k.part() == KernelPart::gradient_x;
}

}  // namespace fe::detail
