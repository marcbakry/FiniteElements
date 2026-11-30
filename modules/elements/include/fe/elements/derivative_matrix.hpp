#pragma once
/// \file
/// Local matrices of the derivative operators between families, the building blocks of loop-star decompositions.
///
/// Each matrix D gives d(phi_j) = sum_i D(i, j) psi_i, with phi the basis of `from` and psi the basis of `to`. It
/// depends only on the reference element. Every function throws std::invalid_argument if d(from) is not contained
/// in `to` (for example the gradient of Lagrange Q_k is not in N2 on the quadrangle: the H1 member of the second-family
/// sequences on quadrangles and hexahedra is Family::Serendipity).

#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"

namespace fe {

/// Gradient: H1 -> H(curl).
template <class T, int Dim>
Matrix<T> derivative_matrix(const ScalarElement<T, Dim>& from, const HcurlElement<T, Dim>& to) {
  return detail::master_derivative<Dim>(from.key(), to.key(), detail::Derivative::gradient).template cast<T>();
}

/// Curl of a scalar in 2D, (d phi / dy, -d phi / dx): H1 -> H(div).
template <class T>
Matrix<T> derivative_matrix(const ScalarElement<T, 2>& from, const HdivElement<T, 2>& to) {
  return detail::master_derivative<2>(from.key(), to.key(), detail::Derivative::rotated_gradient).template cast<T>();
}

/// Scalar curl in 2D, d u_y / dx - d u_x / dy: H(curl) -> L2.
template <class T>
Matrix<T> derivative_matrix(const HcurlElement<T, 2>& from, const ScalarElement<T, 2>& to) {
  return detail::master_derivative<2>(from.key(), to.key(), detail::Derivative::scalar_curl).template cast<T>();
}

/// Curl in 3D: H(curl) -> H(div).
template <class T>
Matrix<T> derivative_matrix(const HcurlElement<T, 3>& from, const HdivElement<T, 3>& to) {
  return detail::master_derivative<3>(from.key(), to.key(), detail::Derivative::curl).template cast<T>();
}

/// Divergence: H(div) -> L2.
template <class T, int Dim>
Matrix<T> derivative_matrix(const HdivElement<T, Dim>& from, const ScalarElement<T, Dim>& to) {
  return detail::master_derivative<Dim>(from.key(), to.key(), detail::Derivative::divergence).template cast<T>();
}

}  // namespace fe
