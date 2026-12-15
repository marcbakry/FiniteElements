#pragma once
/// \file
/// Implementation of the standard sources.

#include <Eigen/Geometry>

#include <cmath>
#include <limits>
#include <string>

#include "fe/bem/kernels.hpp"
#include "fe/bem/sources.hpp"

namespace fe {
namespace detail {

template <class Vector>
Vector unit_direction(const Vector& direction, const char* where) {
  const auto norm = direction.norm();
  if (!(norm > 0)) invalid_argument(std::string(where) + ": the direction is zero");
  return direction / norm;
}

/// exp(i k d . x) at the points, 1 x n.
template <class T, int SpaceDim>
Eigen::Matrix<std::complex<T>, 1, Eigen::Dynamic> plane_phase(std::complex<T> k, const Eigen::Matrix<T, SpaceDim, 1>& d,
                                                              const PointsIn<T, SpaceDim>& x) {
  return (std::complex<T>(0, 1) * k * (d.transpose() * x).template cast<std::complex<T>>()).array().exp().matrix();
}

/// The values at the points of a kernel that depends on x - y only, for a source at y.
template <class T, int SpaceDim, class Kernel>
Matrix<std::complex<T>> from_point(const Kernel& kernel, const Eigen::Matrix<T, SpaceDim, 1>& y,
                                   const PointsIn<T, SpaceDim>& x) {
  const PointMatrix<T, SpaceDim> d = x.colwise() - y;
  Matrix<std::complex<T>> values = Matrix<std::complex<T>>::Zero(kernel.rows() * kernel.cols(), x.cols());
  kernel(KernelPoints<T, SpaceDim>{d, d, d, d, d}, values);
  return values;
}

}  // namespace detail

// --- acoustics ---

template <class T, int SpaceDim>
AcousticPlaneWave<T, SpaceDim>::AcousticPlaneWave(int id, int medium, const Eigen::Matrix<T, SpaceDim, 1>& direction,
                                                  std::complex<T> amplitude)
    : AcousticSource<T, SpaceDim>(id, medium),
      direction_(detail::unit_direction(direction, "AcousticPlaneWave")),
      amplitude_(amplitude) {}

template <class T, int SpaceDim>
void AcousticPlaneWave<T, SpaceDim>::incident(std::complex<T> k, PointsIn<T, SpaceDim> x,
                                              MatrixOut<std::complex<T>> values) const {
  values.row(0) = amplitude_ * detail::plane_phase<T, SpaceDim>(k, direction_, x);
  values.bottomRows(SpaceDim) =
      (std::complex<T>(0, 1) * k * direction_.template cast<std::complex<T>>()) * values.row(0);
}

template <class T, int SpaceDim>
AcousticPointSource<T, SpaceDim>::AcousticPointSource(int id, int medium, const Eigen::Matrix<T, SpaceDim, 1>& position,
                                                      std::complex<T> amplitude)
    : AcousticSource<T, SpaceDim>(id, medium), position_(position), amplitude_(amplitude) {}

template <class T, int SpaceDim>
void AcousticPointSource<T, SpaceDim>::incident(std::complex<T> k, PointsIn<T, SpaceDim> x,
                                                MatrixOut<std::complex<T>> values) const {
  values.row(0) = amplitude_ * detail::from_point<T, SpaceDim>(Helmholtz<T, SpaceDim>(k), position_, x);
  values.bottomRows(SpaceDim) =
      amplitude_ * detail::from_point<T, SpaceDim>(Helmholtz<T, SpaceDim>(k, KernelPart::gradient_x), position_, x);
}

// --- electromagnetism ---

template <class T>
ElectromagneticPlaneWave<T>::ElectromagneticPlaneWave(int id, int medium, const Eigen::Matrix<T, 3, 1>& direction,
                                                      const Eigen::Matrix<std::complex<T>, 3, 1>& polarization)
    : ElectromagneticSource<T>(id, medium),
      direction_(detail::unit_direction(direction, "ElectromagneticPlaneWave")),
      polarization_(polarization) {
  const std::complex<T> along = direction_.template cast<std::complex<T>>().dot(polarization_);
  if (std::abs(along) > std::sqrt(std::numeric_limits<T>::epsilon()) * polarization_.norm())
    detail::invalid_argument("ElectromagneticPlaneWave: the polarization is not orthogonal to the direction");
}

template <class T>
void ElectromagneticPlaneWave<T>::incident(std::complex<T> k, std::complex<T> eta, PointsIn<T, 3> x,
                                           MatrixOut<std::complex<T>> values) const {
  // Eigen conjugates the cross product of complex vectors: the real and the imaginary parts apart.
  Eigen::Matrix<std::complex<T>, 3, 1> h;
  h.real() = direction_.cross(Eigen::Matrix<T, 3, 1>(polarization_.real()));
  h.imag() = direction_.cross(Eigen::Matrix<T, 3, 1>(polarization_.imag()));
  Eigen::Matrix<std::complex<T>, 6, 1> amplitude;
  amplitude << polarization_, h / eta;
  values = amplitude * detail::plane_phase<T, 3>(k, direction_, x);
}

template <class T>
ElectricDipole<T>::ElectricDipole(int id, int medium, const Eigen::Matrix<T, 3, 1>& position,
                                  const Eigen::Matrix<std::complex<T>, 3, 1>& moment)
    : ElectromagneticSource<T>(id, medium), position_(position), moment_(moment) {}

template <class T>
void ElectricDipole<T>::incident(std::complex<T> k, std::complex<T> eta, PointsIn<T, 3> x,
                                 MatrixOut<std::complex<T>> values) const {
  const Matrix<std::complex<T>> dyad = detail::from_point<T, 3>(Maxwell<T>(k), position_, x);
  const Matrix<std::complex<T>> curl = detail::from_point<T, 3>(Maxwell<T>(k, KernelPart::gradient_x), position_, x);
  const std::complex<T> factor = std::complex<T>(0, 1) * k * eta;
  for (Index j = 0; j < x.cols(); ++j) {
    using Dyad = Eigen::Map<const Eigen::Matrix<std::complex<T>, 3, 3>>;  // column-major, as the kernels
    values.col(j).template head<3>() = factor * (Dyad(dyad.col(j).data()) * moment_);
    values.col(j).template tail<3>() = Dyad(curl.col(j).data()) * moment_;
  }
}

}  // namespace fe
