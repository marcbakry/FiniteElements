#pragma once
/// \file
/// Kernels of boundary integral operators: what a kernel gives (values at batches of pairs of points), the built-in
/// fundamental solutions of the Laplace and Helmholtz equations with their parts, and the families that build a kernel
/// from the medium of a term.
///
/// A kernel written by the user is any class with these members:
///   using Scalar = ...;                     // T or std::complex<T>
///   int rows() const; int cols() const;     // 1 x 1 scalar, SpaceDim x 1 vector, a x b matrix
///   fe::KernelInfo<T> info() const;
///   void operator()(const fe::KernelPoints<T, SpaceDim>& p, fe::MatrixOut<Scalar> values) const;
/// where values is (rows() cols()) x n, the matrix of pair j in column j, column-major. It may depend on x, y and the
/// normals in any way. A family is a callable that receives the medium of a term and returns its kernel.

#include <Eigen/Core>

#include <complex>
#include <cstdint>
#include <string>

#include "fe/bem/detail/bessel.hpp"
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
/// sense: it is written in a regularized form, such as Maue's form with surface curls.
enum class Singularity : std::uint8_t {
  none,    ///< smooth
  weak,    ///< like log r in 2D and 1/r in 3D
  strong,  ///< like 1/r in 2D and 1/r^2 in 3D (gradients and tractions), Cauchy principal values included
};

template <class T>
struct KernelInfo {
  Singularity singularity = Singularity::weak;
  /// |K(x, y)| <= C exp(-decay |x - y|) for large |x - y|: Im k for Helmholtz. A positive decay lets the assembly skip
  /// the pairs of cells whose distance makes the kernel negligible.
  T decay = 0;
  /// K(x, y) = K(y, x)^T with the normals swapped.
  bool symmetric = false;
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

 private:
  std::complex<T> k_;
  KernelPart part_;
};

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

inline LaplaceFamily laplace(KernelPart part = KernelPart::value) { return LaplaceFamily{part}; }
inline HelmholtzFamily helmholtz(KernelPart part = KernelPart::value) { return HelmholtzFamily{part}; }

}  // namespace fe

#include "fe/bem/detail/kernels_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_BEM_KERNELS(T)            \
  extern template class Laplace<T, 2>;     \
  extern template class Laplace<T, 3>;     \
  extern template class Helmholtz<T, 2>;   \
  extern template class Helmholtz<T, 3>;
FE_FOR_EACH_SCALAR(FE_DECLARE_BEM_KERNELS)
#undef FE_DECLARE_BEM_KERNELS
}  // namespace fe
#endif
