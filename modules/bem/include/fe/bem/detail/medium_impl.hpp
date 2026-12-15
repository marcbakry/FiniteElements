#pragma once
/// \file
/// Implementation of Medium.

#include <cmath>
#include <complex>
#include <string>

namespace fe {

inline const char* name(MediumKind kind) noexcept {
  switch (kind) {
    case MediumKind::acoustic:
      return "acoustic";
    case MediumKind::electromagnetic:
      return "electromagnetic";
    case MediumKind::elastic:
      return "elastic";
    case MediumKind::viscous:
      return "viscous";
    case MediumKind::screened:
      return "screened";
    case MediumKind::rigid:
      return "rigid";
    case MediumKind::soft:
      return "soft";
    case MediumKind::perfect_conductor:
      return "perfect_conductor";
    case MediumKind::other:
      return "other";
  }
  return "unknown";
}

namespace detail {

/// The principal square root, real when Scalar is real (the argument must then be non-negative).
template <class Scalar>
Scalar principal_sqrt(const Scalar& z) {
  using std::sqrt;
  return sqrt(z);
}

template <class Scalar>
bool is_zero(const Scalar& z) {
  return z == Scalar(0);
}

template <class Scalar>
constexpr bool is_complex_scalar = !std::is_same_v<Scalar, typename Eigen::NumTraits<Scalar>::Real>;

}  // namespace detail

template <class Scalar>
void Medium<Scalar>::missing(const char* coefficient) const {
  detail::invalid_argument(std::string("Medium::") + coefficient + ": the " + name(kind_) + " medium " +
                           std::to_string(id_) + " has no such coefficient");
}

template <class Scalar>
bool Medium<Scalar>::has_field() const noexcept {
  return kind_ != MediumKind::rigid && kind_ != MediumKind::soft && kind_ != MediumKind::perfect_conductor;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::acoustic(int id, Real frequency, Scalar celerity, Scalar density) {
  if (!(frequency >= 0)) detail::invalid_argument("Medium::acoustic: the frequency must not be negative");
  if (detail::is_zero(celerity) || detail::is_zero(density))
    detail::invalid_argument("Medium::acoustic: the celerity and the density must not be zero");
  Medium m(id, MediumKind::acoustic);
  m.frequency_ = frequency;
  m.celerity_ = celerity;
  m.density_ = density;
  m.wavenumber_ = Scalar(Real(2 * constants::pi) * frequency) / celerity;
  m.impedance_ = density * celerity;
  return m;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::electromagnetic(int id, Real frequency, Scalar relative_permittivity,
                                               Scalar relative_permeability, Real conductivity) {
  if (!(frequency > 0)) detail::invalid_argument("Medium::electromagnetic: the frequency must be positive");
  if (!(conductivity >= 0)) detail::invalid_argument("Medium::electromagnetic: the conductivity must not be negative");
  const Real omega = Real(2 * constants::pi) * frequency;
  Scalar epsilon = Scalar(Real(constants::vacuum_permittivity)) * relative_permittivity;
  if constexpr (detail::is_complex_scalar<Scalar>) {
    epsilon += Scalar(0, conductivity / omega);
  } else {
    if (conductivity > 0)
      detail::invalid_argument("Medium::electromagnetic: a conducting medium needs complex coefficients "
                               "(Medium<std::complex<T>>)");
    if (!(relative_permittivity * relative_permeability > 0))
      detail::invalid_argument("Medium::electromagnetic: with real coefficients, epsilon_r mu_r must be positive");
  }
  if (detail::is_zero(epsilon) || detail::is_zero(relative_permeability))
    detail::invalid_argument("Medium::electromagnetic: the permittivity and the permeability must not be zero");
  Medium m(id, MediumKind::electromagnetic);
  m.frequency_ = frequency;
  m.conductivity_ = conductivity;
  m.permittivity_ = epsilon;
  m.permeability_ = Scalar(Real(constants::vacuum_permeability)) * relative_permeability;
  m.wavenumber_ = Scalar(omega) * detail::principal_sqrt(m.permeability_ * epsilon);
  m.celerity_ = Scalar(omega) / m.wavenumber_;
  m.impedance_ = detail::principal_sqrt(m.permeability_ / epsilon);
  return m;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::elastic(int id, Real frequency, Scalar lambda, Scalar mu, Scalar density) {
  if (!(frequency >= 0)) detail::invalid_argument("Medium::elastic: the frequency must not be negative");
  if (detail::is_zero(mu) || detail::is_zero(lambda + Scalar(2) * mu) || detail::is_zero(density))
    detail::invalid_argument("Medium::elastic: mu, lambda + 2 mu and the density must not be zero");
  Medium m(id, MediumKind::elastic);
  m.frequency_ = frequency;
  m.lambda_ = lambda;
  m.mu_ = mu;
  m.density_ = density;
  const Scalar omega = Scalar(Real(2 * constants::pi) * frequency);
  if (frequency > 0) {
    if constexpr (!detail::is_complex_scalar<Scalar>) {
      if (!(density / (lambda + Scalar(2) * mu) > 0 && density / mu > 0))
        detail::invalid_argument("Medium::elastic: with real coefficients, rho / (lambda + 2 mu) and rho / mu must "
                                 "be positive");
    }
    m.pressure_ = omega * detail::principal_sqrt(density / (lambda + Scalar(2) * mu));
    m.shear_ = omega * detail::principal_sqrt(density / mu);
  }
  return m;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::viscous(int id, Scalar viscosity) {
  if (detail::is_zero(viscosity)) detail::invalid_argument("Medium::viscous: the viscosity must not be zero");
  Medium m(id, MediumKind::viscous);
  m.viscosity_ = viscosity;
  return m;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::screened(int id, Scalar kappa) {
  Medium m(id, MediumKind::screened);
  m.screening_ = kappa;
  return m;
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::rigid(int id) {
  return Medium(id, MediumKind::rigid);
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::soft(int id) {
  return Medium(id, MediumKind::soft);
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::perfect_conductor(int id) {
  return Medium(id, MediumKind::perfect_conductor);
}

template <class Scalar>
Medium<Scalar> Medium<Scalar>::other(int id) {
  return Medium(id, MediumKind::other);
}

template <class Scalar>
typename Medium<Scalar>::Real Medium<Scalar>::frequency() const {
  require(kind_ == MediumKind::acoustic || kind_ == MediumKind::electromagnetic || kind_ == MediumKind::elastic,
          "frequency");
  return frequency_;
}

template <class Scalar>
Scalar Medium<Scalar>::wavenumber() const {
  require(kind_ == MediumKind::acoustic || kind_ == MediumKind::electromagnetic, "wavenumber");
  return wavenumber_;
}

template <class Scalar>
Scalar Medium<Scalar>::celerity() const {
  require(kind_ == MediumKind::acoustic || kind_ == MediumKind::electromagnetic, "celerity");
  return celerity_;
}

template <class Scalar>
Scalar Medium<Scalar>::impedance() const {
  require(kind_ == MediumKind::acoustic || kind_ == MediumKind::electromagnetic, "impedance");
  return impedance_;
}

template <class Scalar>
Scalar Medium<Scalar>::density() const {
  require(kind_ == MediumKind::acoustic || kind_ == MediumKind::elastic, "density");
  return density_;
}

template <class Scalar>
Scalar Medium<Scalar>::permittivity() const {
  require(kind_ == MediumKind::electromagnetic, "permittivity");
  return permittivity_;
}

template <class Scalar>
Scalar Medium<Scalar>::permeability() const {
  require(kind_ == MediumKind::electromagnetic, "permeability");
  return permeability_;
}

template <class Scalar>
typename Medium<Scalar>::Real Medium<Scalar>::conductivity() const {
  require(kind_ == MediumKind::electromagnetic, "conductivity");
  return conductivity_;
}

template <class Scalar>
Scalar Medium<Scalar>::lame_lambda() const {
  require(kind_ == MediumKind::elastic, "lame_lambda");
  return lambda_;
}

template <class Scalar>
Scalar Medium<Scalar>::lame_mu() const {
  require(kind_ == MediumKind::elastic, "lame_mu");
  return mu_;
}

template <class Scalar>
Scalar Medium<Scalar>::pressure_wavenumber() const {
  require(kind_ == MediumKind::elastic && frequency_ > 0, "pressure_wavenumber");
  return pressure_;
}

template <class Scalar>
Scalar Medium<Scalar>::shear_wavenumber() const {
  require(kind_ == MediumKind::elastic && frequency_ > 0, "shear_wavenumber");
  return shear_;
}

template <class Scalar>
Scalar Medium<Scalar>::viscosity() const {
  require(kind_ == MediumKind::viscous, "viscosity");
  return viscosity_;
}

template <class Scalar>
Scalar Medium<Scalar>::screening() const {
  require(kind_ == MediumKind::screened, "screening");
  return screening_;
}

}  // namespace fe
