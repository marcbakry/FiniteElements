#pragma once
/// \file
/// Kernels of boundary integral operators: what a kernel gives (values at batches of pairs of points), the built-in
/// fundamental solutions with their parts (Laplace, Helmholtz, modified Helmholtz, elastostatics, elastodynamics,
/// Stokes flow, and the dyadic function of Maxwell), and the families that build a kernel from the medium of a term.
///
/// A kernel written by the user is any class with these members:
///   using Scalar = ...;                     // T or std::complex<T>
///   int rows() const; int cols() const;     // 1 x 1 scalar, SpaceDim x 1 vector, a x b matrix
///   fe::KernelInfo<T> info() const;
///   void operator()(const fe::KernelPoints<T, SpaceDim>& p, fe::MatrixOut<Scalar> values) const;
/// where values is (rows() cols()) x n, the matrix of pair j in column j, column-major. It may depend on x, y and the
/// normals in any way. An optional operator== says when two kernels are the same: the assembly then evaluates them once
/// for all the terms between the same spaces, as it does for the built-in kernels. A family is a callable that receives
/// the medium of a term and returns its kernel.

#include <Eigen/Core>

#include <complex>
#include <cstdint>
#include <string>
#include <type_traits>

#include "fe/bem/detail/bessel.hpp"
#include "fe/bem/detail/elastic_waves.hpp"
#include "fe/reference/types.hpp"

namespace fe {

/// The pairs of points that a kernel receives, SpaceDim x n each: the points x (test) and y (trial), the unit normals
/// of the term at them (they point out of the medium of the term), and d = x - y computed without cancellation, which a
/// kernel should use instead of x - y: close to the diagonal, x - y loses its relative accuracy.
template <class T, int SpaceDim>
struct KernelPoints {
  PointsIn<T, SpaceDim> x, y, nx, ny, d;
};

/// How a kernel behaves at r = |x - y| -> 0. A hypersingular kernel (1/r^3 in 3D) has no integral in the Galerkin
/// sense: the boundary operators refuse it, and take it in a regularized form, such as Maue's form with surface curls.
enum class Singularity : std::uint8_t {
  none,    ///< smooth
  weak,    ///< like log r in 2D and 1/r in 3D
  strong,  ///< like 1/r in 2D and 1/r^2 in 3D (gradients and tractions), Cauchy principal values included
  hyper,   ///< like 1/r^2 in 2D and 1/r^3 in 3D: for the potentials away from the interfaces only
};

template <class T>
struct KernelInfo {
  Singularity singularity = Singularity::weak;
  /// |K(x, y)| <= C exp(-decay |x - y|) for large |x - y|: Im k for Helmholtz, kappa for modified Helmholtz. A positive
  /// decay lets the assembly skip the pairs of cells whose distance makes the kernel negligible, and resolve the decay
  /// on the others when it is fast compared with the cells.
  T decay = 0;
  /// K(x, y) = K(y, x)^T with the normals swapped. The assembly of the symmetric operators relies on it.
  bool symmetric = false;
  /// The kernel reads d = x - y alone: the assembly of matrices then leaves x, y and the normals empty.
  bool difference_only = false;
};

/// The parts of a fundamental solution G that the built-in kernels give, with the normals of the term.
enum class KernelPart : std::uint8_t {
  value,       ///< G: the single layer
  normal_y,    ///< dG/dn_y, the normal derivative at y: the double layer
  normal_x,    ///< dG/dn_x, the normal derivative at x: the adjoint double layer
  gradient_x,  ///< grad_x G, SpaceDim x 1: with Product::cross, the operator K of electromagnetism
  normals,     ///< (n_x . n_y) G: the second term of the hypersingular operator in Maue's form
};

/// The Laplace kernel G = -log(r) / (2 pi) in 2D and 1 / (4 pi r) in 3D, and its parts; real.
template <class T, int SpaceDim>
class Laplace {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "Laplace: SpaceDim is 2 or 3");

 public:
  using Scalar = T;
  explicit Laplace(KernelPart part = KernelPart::value) : part_(part) {}
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return part_ == KernelPart::gradient_x ? SpaceDim : 1; }
  int cols() const noexcept { return 1; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const;
  friend bool operator==(const Laplace& a, const Laplace& b) noexcept {
    return a.part_ == b.part_;
  }

 private:
  KernelPart part_;
};

/// The Helmholtz kernel G = (i/4) H_0^(1)(k r) in 2D and exp(i k r) / (4 pi r) in 3D, and its parts; complex. The
/// wavenumber may be complex (Im k > 0 in a lossy medium). Throws std::invalid_argument for k = 0 in 2D, where the
/// kernel is the Laplace one.
template <class T, int SpaceDim>
class Helmholtz {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "Helmholtz: SpaceDim is 2 or 3");

 public:
  using Scalar = std::complex<T>;
  explicit Helmholtz(std::complex<T> wavenumber, KernelPart part = KernelPart::value);
  std::complex<T> wavenumber() const noexcept { return k_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return part_ == KernelPart::gradient_x ? SpaceDim : 1; }
  int cols() const noexcept { return 1; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<std::complex<T>> values) const;
  friend bool operator==(const Helmholtz& a, const Helmholtz& b) noexcept {
    return a.k_ == b.k_ && a.part_ == b.part_;
  }

 private:
  std::complex<T> k_;
  KernelPart part_;
};

/// The modified Helmholtz kernel of -lap u + kappa^2 u = 0 (screened Poisson, Yukawa): G = K_0(kappa r) / (2 pi) in 2D
/// and exp(-kappa r) / (4 pi r) in 3D, and its parts; real. It decays like exp(-kappa r), and its info().decay is kappa.
/// Throws std::invalid_argument for kappa < 0, and for kappa = 0 in 2D, where the kernel is the Laplace one.
template <class T, int SpaceDim>
class ModifiedHelmholtz {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "ModifiedHelmholtz: SpaceDim is 2 or 3");

 public:
  using Scalar = T;
  explicit ModifiedHelmholtz(T screening, KernelPart part = KernelPart::value);
  T screening() const noexcept { return kappa_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return part_ == KernelPart::gradient_x ? SpaceDim : 1; }
  int cols() const noexcept { return 1; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const;
  friend bool operator==(const ModifiedHelmholtz& a, const ModifiedHelmholtz& b) noexcept {
    return a.kappa_ == b.kappa_ && a.part_ == b.part_;
  }

 private:
  T kappa_;
  KernelPart part_;
};

/// Elastostatics in an isotropic solid (plane strain in 2D): SpaceDim x SpaceDim, real. With d = x - y, r = |d|,
/// d^ = d / r and nu = lambda / (2 (lambda + mu)) the Poisson ratio:
/// - value: Kelvin's solution U = [(3 - 4 nu) I + d^ d^T] / (16 pi mu (1 - nu) r) in 3D and
///   [-(3 - 4 nu) log(r) I + d^ d^T] / (8 pi mu (1 - nu)) in 2D, the displacement at x of a unit force at y; symmetric;
/// - normal_y: T, whose entry (i, j) is component j of the traction at y, on the normal n_y, of the displacement
///   U(. - x) e_i of a unit force at x: the double layer, as in u(x) = integral of U t - T u in a medium whose normal
///   points out of it;
/// - normal_x: T', whose entry (i, j) is component i of the traction at x, on the normal n_x, of the displacement
///   U(. - y) e_j: the adjoint double layer.
/// Throws std::invalid_argument for mu <= 0, a bulk modulus lambda + 2 mu / SpaceDim <= 0, and the parts gradient_x and
/// normals.
template <class T, int SpaceDim>
class Lame {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "Lame: SpaceDim is 2 or 3");

 public:
  using Scalar = T;
  Lame(T lambda, T mu, KernelPart part = KernelPart::value);
  T lambda() const noexcept { return lambda_; }
  T mu() const noexcept { return mu_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return SpaceDim; }
  int cols() const noexcept { return SpaceDim; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const;
  friend bool operator==(const Lame& a, const Lame& b) noexcept {
    return a.lambda_ == b.lambda_ && a.mu_ == b.mu_ && a.part_ == b.part_;
  }

 private:
  T lambda_, mu_;
  KernelPart part_;
};

/// Stokes flow of viscosity mu: SpaceDim x SpaceDim, real, the limit nu = 1/2 of Lame. value: the Stokeslet
/// [I + d^ d^T] / (8 pi mu r) in 3D and [-log(r) I + d^ d^T] / (4 pi mu) in 2D, the velocity at x of a unit force at y;
/// normal_y: the stresslet 3 (d^ . n_y) d^ d^T / (4 pi r^2) in 3D and (d^ . n_y) d^ d^T / (pi r) in 2D, the traction
/// (with the pressure) at y of the flow of a unit force at x; normal_x: the traction at x, -3 (d^ . n_x) d^ d^T /
/// (4 pi r^2) in 3D and -(d^ . n_x) d^ d^T / (pi r) in 2D. Throws std::invalid_argument for mu <= 0 and the parts
/// gradient_x and normals.
template <class T, int SpaceDim>
class Stokes {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "Stokes: SpaceDim is 2 or 3");

 public:
  using Scalar = T;
  explicit Stokes(T viscosity, KernelPart part = KernelPart::value);
  T viscosity() const noexcept { return mu_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return SpaceDim; }
  int cols() const noexcept { return SpaceDim; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<T> values) const;
  friend bool operator==(const Stokes& a, const Stokes& b) noexcept {
    return a.mu_ == b.mu_ && a.part_ == b.part_;
  }

 private:
  T mu_;
  KernelPart part_;
};

/// Time-harmonic elastodynamics in an isotropic solid (plane strain in 2D): SpaceDim x SpaceDim, complex. The Green
/// tensor U = [G_s I + grad grad (G_s - G_p) / k_s^2] / mu, with G_s and G_p the Helmholtz kernels of the shear and
/// pressure wavenumbers k_s = omega sqrt(rho / mu) and k_p = omega sqrt(rho / (lambda + 2 mu)), and the parts value,
/// normal_y and normal_x as for Lame, to which it tends at low frequency. The coefficients may be complex (a damped
/// solid), and the decay is the smaller imaginary part of the two wavenumbers. Throws std::invalid_argument for a
/// frequency <= 0 (Lame is the static case), mu = 0, lambda + 2 mu = 0, a density of 0, and the parts gradient_x and
/// normals.
template <class T, int SpaceDim>
class Navier {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "Navier: SpaceDim is 2 or 3");

 public:
  using Scalar = std::complex<T>;
  Navier(std::complex<T> lambda, std::complex<T> mu, std::complex<T> density, T frequency,
         KernelPart part = KernelPart::value);
  std::complex<T> lambda() const noexcept { return lambda_; }
  std::complex<T> mu() const noexcept { return mu_; }
  std::complex<T> shear_wavenumber() const noexcept { return ks_; }
  std::complex<T> pressure_wavenumber() const noexcept { return kp_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return SpaceDim; }
  int cols() const noexcept { return SpaceDim; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<std::complex<T>> values) const;
  friend bool operator==(const Navier& a, const Navier& b) noexcept {
    return a.lambda_ == b.lambda_ && a.mu_ == b.mu_ && a.ks_ == b.ks_ && a.kp_ == b.kp_ && a.part_ == b.part_;
  }

 private:
  std::complex<T> lambda_, mu_, ks_, kp_;
  KernelPart part_;
};

/// The dyadic Green function of Maxwell's equations in 3D, (I + grad grad / k^2) G with G = exp(i k r) / (4 pi r),
/// 3 x 3, complex: the electric field at x of a unit current element at y is i omega mu times it. It is hypersingular,
/// so it serves the potentials, away from the interfaces; the operators on the interfaces use the scalar Helmholtz
/// kernel with surface divergences. The part gradient_x gives its curl, the matrix of the cross product with grad_x G
/// (strongly singular): the magnetic field of the current element. Throws std::invalid_argument for k = 0 and the parts
/// normal_y, normal_x and normals.
template <class T>
class Maxwell {
 public:
  using Scalar = std::complex<T>;
  explicit Maxwell(std::complex<T> wavenumber, KernelPart part = KernelPart::value);
  std::complex<T> wavenumber() const noexcept { return k_; }
  KernelPart part() const noexcept { return part_; }
  int rows() const noexcept { return 3; }
  int cols() const noexcept { return 3; }
  KernelInfo<T> info() const noexcept;
  void operator()(const KernelPoints<T, 3>& p, MatrixOut<std::complex<T>> values) const;
  friend bool operator==(const Maxwell& a, const Maxwell& b) noexcept {
    return a.k_ == b.k_ && a.part_ == b.part_;
  }

 private:
  std::complex<T> k_;
  KernelPart part_;
};

namespace detail {

/// A real coefficient of a medium for a real kernel: its real part, which must be the whole of it.
template <class T, class S>
T real_coefficient(const S& value, const char* what) {
  if constexpr (std::is_arithmetic_v<S>) {
    return T(value);
  } else {
    if (value.imag() != 0)
      invalid_argument(std::string(what) + " of the medium is complex, and the kernel is real");
    return T(value.real());
  }
}

}  // namespace detail

/// The family of the Laplace kernel: the same kernel in every medium.
struct LaplaceFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Laplace<T, SpaceDim> kernel(const M&) const {
    return Laplace<T, SpaceDim>(part);
  }
};

/// The family of the Helmholtz kernel: the wavenumber of the medium of the term (M::wavenumber()).
struct HelmholtzFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Helmholtz<T, SpaceDim> kernel(const M& medium) const {
    return Helmholtz<T, SpaceDim>(std::complex<T>(medium.wavenumber()), part);
  }
};

/// The family of the modified Helmholtz kernel: the screening of the medium (M::screening(), real).
struct ModifiedHelmholtzFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  ModifiedHelmholtz<T, SpaceDim> kernel(const M& medium) const {
    return ModifiedHelmholtz<T, SpaceDim>(detail::real_coefficient<T>(medium.screening(), "modified_helmholtz: kappa"),
                                          part);
  }
};

/// The family of elastostatics: M::lame_lambda() and M::lame_mu(), real.
struct LameFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Lame<T, SpaceDim> kernel(const M& medium) const {
    return Lame<T, SpaceDim>(detail::real_coefficient<T>(medium.lame_lambda(), "lame: lambda"),
                             detail::real_coefficient<T>(medium.lame_mu(), "lame: mu"), part);
  }
};

/// The family of elastodynamics: M::lame_lambda(), M::lame_mu(), M::density() and M::frequency().
struct NavierFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Navier<T, SpaceDim> kernel(const M& medium) const {
    return Navier<T, SpaceDim>(std::complex<T>(medium.lame_lambda()), std::complex<T>(medium.lame_mu()),
                               std::complex<T>(medium.density()), T(medium.frequency()), part);
  }
};

/// The family of Stokes flow: M::viscosity(), real.
struct StokesFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Stokes<T, SpaceDim> kernel(const M& medium) const {
    return Stokes<T, SpaceDim>(detail::real_coefficient<T>(medium.viscosity(), "stokes: the viscosity"), part);
  }
};

/// The family of the dyadic function of Maxwell, in 3D: M::wavenumber().
struct MaxwellFamily {
  KernelPart part = KernelPart::value;
  template <class T, int SpaceDim, class M>
  Maxwell<T> kernel(const M& medium) const {
    static_assert(SpaceDim == 3, "fe::maxwell: the dyadic function of Maxwell is in 3D");
    return Maxwell<T>(std::complex<T>(medium.wavenumber()), part);
  }
};

inline LaplaceFamily laplace(KernelPart part = KernelPart::value) { return LaplaceFamily{part}; }
inline HelmholtzFamily helmholtz(KernelPart part = KernelPart::value) { return HelmholtzFamily{part}; }
inline ModifiedHelmholtzFamily modified_helmholtz(KernelPart part = KernelPart::value) {
  return ModifiedHelmholtzFamily{part};
}
inline LameFamily lame(KernelPart part = KernelPart::value) { return LameFamily{part}; }
inline NavierFamily navier(KernelPart part = KernelPart::value) { return NavierFamily{part}; }
inline StokesFamily stokes(KernelPart part = KernelPart::value) { return StokesFamily{part}; }
/// value: the dyadic function; gradient_x: its curl.
inline MaxwellFamily maxwell(KernelPart part = KernelPart::value) { return MaxwellFamily{part}; }

}  // namespace fe

#include "fe/bem/detail/kernels_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_BEM_KERNELS(T)                \
  extern template class Laplace<T, 2>;           \
  extern template class Laplace<T, 3>;           \
  extern template class Helmholtz<T, 2>;         \
  extern template class Helmholtz<T, 3>;         \
  extern template class ModifiedHelmholtz<T, 2>; \
  extern template class ModifiedHelmholtz<T, 3>; \
  extern template class Lame<T, 2>;              \
  extern template class Lame<T, 3>;              \
  extern template class Stokes<T, 2>;            \
  extern template class Stokes<T, 3>;            \
  extern template class Navier<T, 2>;            \
  extern template class Navier<T, 3>;            \
  extern template class Maxwell<T>;
FE_FOR_EACH_SCALAR(FE_DECLARE_BEM_KERNELS)
#undef FE_DECLARE_BEM_KERNELS
}  // namespace fe
#endif
