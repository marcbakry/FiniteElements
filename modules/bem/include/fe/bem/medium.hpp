#pragma once
/// \file
/// The physical media of a boundary element model: their coefficients and their unique identifiers.

#include <Eigen/Core>

#include <complex>
#include <cstdint>
#include <string>
#include <type_traits>

#include "fe/reference/config.hpp"

namespace fe {

/// The kinds of the built-in medium.
enum class MediumKind : std::uint8_t {
  acoustic,           ///< a fluid: celerity and density
  electromagnetic,    ///< permittivity, permeability and conductivity
  elastic,            ///< Lame coefficients and density
  viscous,            ///< a Stokes flow: viscosity
  screened,           ///< the modified Helmholtz equation -lap u + kappa^2 u = 0
  rigid,              ///< acoustics, no field inside: dp/dn = 0 on its interfaces (sound-hard)
  soft,               ///< acoustics, no field inside: p = 0 on its interfaces (sound-soft)
  perfect_conductor,  ///< electromagnetism, no field inside: n x E = 0 on its interfaces
  other,              ///< only an id: the kernels and coefficients of the user find their constants by it
};

/// The name of a kind, for the messages.
const char* name(MediumKind kind) noexcept;

/// Physical constants of the built-in medium (SI, CODATA 2018).
namespace constants {
constexpr double vacuum_permittivity = 8.8541878128e-12;  ///< epsilon_0, F/m
constexpr double vacuum_permeability = 1.25663706212e-6;  ///< mu_0, H/m
constexpr double pi = 3.14159265358979323846;
}  // namespace constants

/// The physical coefficients of a medium and its unique identifier. Scalar is the type of the coefficients: T for real
/// problems (Laplace, modified Helmholtz, elastostatics, Stokes), std::complex<T> for time-harmonic waves and lossy
/// media. The time convention is exp(-i omega t): a lossy medium has Im k > 0, and the outgoing Green function of 3D is
/// exp(i k r) / (4 pi r). SI units. Built by the factories, which compute the derived coefficients; immutable and
/// small, so kept by value.
template <class Scalar>
class Medium {
 public:
  using Real = typename Eigen::NumTraits<Scalar>::Real;

  /// A fluid: k = omega / c, omega = 2 pi frequency, and the impedance rho c. Frequency 0 gives k = 0 (the Laplace
  /// equation). Throws std::invalid_argument for a negative frequency, a zero celerity or a zero density.
  static Medium acoustic(int id, Real frequency, Scalar celerity, Scalar density);
  /// From the relative permittivity and permeability and the conductivity sigma: epsilon = epsilon_0 epsilon_r
  /// + i sigma / omega, mu = mu_0 mu_r, k = omega sqrt(mu epsilon) and the impedance sqrt(mu / epsilon), with the
  /// principal square roots. Any complex values, so lossy, magnetic or unusual media are written directly. Throws
  /// std::invalid_argument for a frequency that is not positive, for a negative conductivity, for a conductivity with
  /// real coefficients, and for real coefficients whose product mu epsilon is not positive.
  static Medium electromagnetic(int id, Real frequency, Scalar relative_permittivity,
                                Scalar relative_permeability = Scalar(1), Real conductivity = 0);
  /// Lame coefficients and density. Frequency 0 gives elastostatics; a positive frequency also gives the pressure and
  /// shear wavenumbers k_p = omega sqrt(rho / (lambda + 2 mu)) and k_s = omega sqrt(rho / mu). Throws
  /// std::invalid_argument for a negative frequency, mu = 0, lambda + 2 mu = 0, or a zero density.
  static Medium elastic(int id, Real frequency, Scalar lambda, Scalar mu, Scalar density);
  /// A Stokes flow. Throws std::invalid_argument for a zero viscosity.
  static Medium viscous(int id, Scalar viscosity);
  /// The modified Helmholtz equation -lap u + kappa^2 u = 0, whose kernels decay like exp(-kappa r).
  static Medium screened(int id, Scalar kappa);
  static Medium rigid(int id);
  static Medium soft(int id);
  static Medium perfect_conductor(int id);
  static Medium other(int id);

  int id() const noexcept { return id_; }
  MediumKind kind() const noexcept { return kind_; }
  /// False for rigid, soft and perfect_conductor, whose interfaces carry boundary conditions instead of fields.
  bool has_field() const noexcept;

  // The accessors below throw std::invalid_argument for a kind that has no such coefficient.
  Real frequency() const;               ///< acoustic, electromagnetic, elastic
  Scalar wavenumber() const;            ///< acoustic, electromagnetic
  Scalar celerity() const;              ///< acoustic, electromagnetic (1 / sqrt(mu epsilon))
  Scalar impedance() const;             ///< acoustic (rho c), electromagnetic (sqrt(mu / epsilon))
  Scalar density() const;               ///< acoustic, elastic
  Scalar permittivity() const;          ///< electromagnetic: absolute, with the conductivity
  Scalar permeability() const;          ///< electromagnetic: absolute
  Real conductivity() const;            ///< electromagnetic
  Scalar lame_lambda() const;           ///< elastic
  Scalar lame_mu() const;               ///< elastic
  Scalar pressure_wavenumber() const;   ///< elastic, frequency > 0
  Scalar shear_wavenumber() const;      ///< elastic, frequency > 0
  Scalar viscosity() const;             ///< viscous
  Scalar screening() const;             ///< screened: kappa

 private:
  Medium(int id, MediumKind kind) : id_(id), kind_(kind) {}
  [[noreturn]] void missing(const char* coefficient) const;
  void require(bool ok, const char* coefficient) const {
    if (!ok) missing(coefficient);
  }

  int id_ = 0;
  MediumKind kind_ = MediumKind::other;
  Real frequency_ = 0;
  Real conductivity_ = 0;
  Scalar wavenumber_ = Scalar(0), celerity_ = Scalar(0), impedance_ = Scalar(0), density_ = Scalar(0);
  Scalar permittivity_ = Scalar(0), permeability_ = Scalar(0);
  Scalar lambda_ = Scalar(0), mu_ = Scalar(0), pressure_ = Scalar(0), shear_ = Scalar(0);
  Scalar viscosity_ = Scalar(0), screening_ = Scalar(0);
};

}  // namespace fe

#include "fe/bem/detail/medium_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MEDIUM(S) extern template class Medium<S>;
FE_FOR_EACH_SCALAR(FE_DECLARE_MEDIUM)
FE_FOR_EACH_COMPLEX(FE_DECLARE_MEDIUM)
#undef FE_DECLARE_MEDIUM
}  // namespace fe
#endif
