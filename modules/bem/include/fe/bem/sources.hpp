#pragma once
/// \file
/// The sources of the ready-made formulations: incident waves, each with an id and the medium it radiates in. The
/// standard ones are plane waves and point sources in acoustics, plane waves and electric dipoles in electromagnetism.
/// Another source is a class derived from AcousticSource or ElectromagneticSource with the function `incident`.
/// The formulations integrate the incident fields over the cells, with the degree BemQuadrature::near_degree raised by
/// that of the functions: a source closer to an interface than the size of its cells needs a larger one.

#include <Eigen/Core>

#include <complex>

#include "fe/reference/types.hpp"

namespace fe {

/// A source of the acoustic formulations: an incident pressure in one medium. It solves the Helmholtz equation of this
/// medium, except at the source itself, which lies in the medium and away from the interfaces.
template <class T, int SpaceDim>
class AcousticSource {
 public:
  AcousticSource(int id, int medium) noexcept : id_(id), medium_(medium) {}
  virtual ~AcousticSource() = default;
  int id() const noexcept { return id_; }          ///< names the column of the right sides and solutions of this source
  int medium() const noexcept { return medium_; }  ///< the id of the medium it radiates in
  /// The incident pressure and its gradient at the points (SpaceDim x n), given the wavenumber of the medium: values is
  /// (1 + SpaceDim) x n, p in row 0 and grad p below.
  virtual void incident(std::complex<T> wavenumber, PointsIn<T, SpaceDim> x,
                        MatrixOut<std::complex<T>> values) const = 0;

 private:
  int id_, medium_;
};

/// A source of the Maxwell formulation: incident fields E and H in one medium, with curl E = i k eta H and
/// curl H = -(i k / eta) E away from the source itself, k and eta the wavenumber and the impedance of the medium.
template <class T>
class ElectromagneticSource {
 public:
  ElectromagneticSource(int id, int medium) noexcept : id_(id), medium_(medium) {}
  virtual ~ElectromagneticSource() = default;
  int id() const noexcept { return id_; }
  int medium() const noexcept { return medium_; }
  /// E and H at the points, given the wavenumber and the impedance of the medium: values is 6 x n, E then H.
  virtual void incident(std::complex<T> wavenumber, std::complex<T> impedance, PointsIn<T, 3> x,
                        MatrixOut<std::complex<T>> values) const = 0;

 private:
  int id_, medium_;
};

/// p = amplitude exp(i k d . x), with the unit vector d of `direction`. Throws std::invalid_argument for a direction 0.
template <class T, int SpaceDim>
class AcousticPlaneWave final : public AcousticSource<T, SpaceDim> {
 public:
  AcousticPlaneWave(int id, int medium, const Eigen::Matrix<T, SpaceDim, 1>& direction,
                    std::complex<T> amplitude = T(1));
  void incident(std::complex<T> wavenumber, PointsIn<T, SpaceDim> x, MatrixOut<std::complex<T>> values) const override;

 private:
  Eigen::Matrix<T, SpaceDim, 1> direction_;
  std::complex<T> amplitude_;
};

/// A monopole: p = amplitude G(x, position), with G = (i/4) H_0(k r) in 2D and exp(i k r) / (4 pi r) in 3D.
template <class T, int SpaceDim>
class AcousticPointSource final : public AcousticSource<T, SpaceDim> {
 public:
  AcousticPointSource(int id, int medium, const Eigen::Matrix<T, SpaceDim, 1>& position,
                      std::complex<T> amplitude = T(1));
  void incident(std::complex<T> wavenumber, PointsIn<T, SpaceDim> x, MatrixOut<std::complex<T>> values) const override;

 private:
  Eigen::Matrix<T, SpaceDim, 1> position_;
  std::complex<T> amplitude_;
};

/// E = polarization exp(i k d . x) and H = d ^ E / eta, with the unit vector d of `direction`. The polarization gives
/// the amplitude too, and may be complex (a circular one, for instance). Throws std::invalid_argument for a direction 0
/// and a polarization that is not orthogonal to the direction.
template <class T>
class ElectromagneticPlaneWave final : public ElectromagneticSource<T> {
 public:
  ElectromagneticPlaneWave(int id, int medium, const Eigen::Matrix<T, 3, 1>& direction,
                           const Eigen::Matrix<std::complex<T>, 3, 1>& polarization);
  void incident(std::complex<T> wavenumber, std::complex<T> impedance, PointsIn<T, 3> x,
                MatrixOut<std::complex<T>> values) const override;

 private:
  Eigen::Matrix<T, 3, 1> direction_;
  Eigen::Matrix<std::complex<T>, 3, 1> polarization_;
};

/// An electric dipole of current moment m (the integral of its current density, in A m; -i omega times its dipole
/// moment): E = i k eta (G m + grad (grad G . m) / k^2) and H = grad G ^ m, with G = exp(i k r) / (4 pi r).
template <class T>
class ElectricDipole final : public ElectromagneticSource<T> {
 public:
  ElectricDipole(int id, int medium, const Eigen::Matrix<T, 3, 1>& position,
                 const Eigen::Matrix<std::complex<T>, 3, 1>& moment);
  void incident(std::complex<T> wavenumber, std::complex<T> impedance, PointsIn<T, 3> x,
                MatrixOut<std::complex<T>> values) const override;

 private:
  Eigen::Matrix<T, 3, 1> position_;
  Eigen::Matrix<std::complex<T>, 3, 1> moment_;
};

}  // namespace fe

#include "fe/bem/detail/sources_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_SOURCES(T)                        \
  extern template class AcousticPlaneWave<T, 2>;     \
  extern template class AcousticPlaneWave<T, 3>;     \
  extern template class AcousticPointSource<T, 2>;   \
  extern template class AcousticPointSource<T, 3>;   \
  extern template class ElectromagneticPlaneWave<T>; \
  extern template class ElectricDipole<T>;
FE_FOR_EACH_SCALAR(FE_DECLARE_SOURCES)
#undef FE_DECLARE_SOURCES
}  // namespace fe
#endif
