// The fast sums of the potentials (detail/ffm.hpp) by openffm, when the framework is configured with FE_USE_FFM;
// otherwise, there are none, and nothing here needs openffm. This is the only file that includes it, and the only one
// compiled with OpenMP, which openffm runs its threads on. The method: M. Aussal and M. Bakry, A Fast Free Memory
// Method for an Efficient Computation of Convolution Kernels, J. Comp. Math. 41 (6), pp. 1093-1116.

#if FE_USE_FFM
// Eigen's own products must not run on OpenMP here: the linker keeps one copy of them for the whole program, and the
// rest of the framework calls them from its own threads.
#define EIGEN_DONT_PARALLELIZE
#endif

#include "fe/bem/detail/ffm.hpp"

#if FE_USE_FFM

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

#include <openffm/ffm.hpp>
#include <openffm/ffmcplxhelmholtzkernel.hpp>
#include <openffm/ffmcplxhelmholtzkernel2d.hpp>
#include <openffm/ffmhelmholtzkernel.hpp>
#include <openffm/ffmlaplacekernel.hpp>
#include <openffm/ffmlaplacekernel2d.hpp>
#include <openffm/ffmoperatorkernel.hpp>

namespace fe::detail {
namespace {

using Complex = std::complex<double>;
using Points = openffm::Points<double>;  // 3 x n
constexpr double pi = 3.14159265358979323846;

/// The number of threads of OpenMP while it lives.
class Threads {
 public:
#ifdef _OPENMP
  explicit Threads(int count) : before_(omp_get_max_threads()) { omp_set_num_threads(count); }
  ~Threads() { omp_set_num_threads(before_); }
#else
  explicit Threads(int) {}
#endif
  Threads(const Threads&) = delete;
  Threads& operator=(const Threads&) = delete;

 private:
  int before_ = 1;
};

/// The points of a sum, in the unit `size`, a power of 2 that brings the largest extent of the clouds between 1/2 and
/// 1: openffm compares distances with absolute thresholds, up to 1e-6.
struct Clouds {
  Points targets, sources, normals;
  double size, extent;
  double tolerance;
  int threads;
};

/// The points in space, divided by `size`: the plane is z = 0.
Points in_space(const Eigen::Ref<const Matrix<double>>& points, double size = 1) {
  Points out = Points::Zero(3, points.cols());
  out.topRows(points.rows()) = points / size;
  return out;
}

double extent(const Eigen::Ref<const Matrix<double>>& points) {
  return points.cols() == 0 ? 0 : (points.rowwise().maxCoeff() - points.rowwise().minCoeff()).maxCoeff();
}

/// H_0(k r), and 0 for two points at the same place, where the sums of openffm by rows give NaN.
class Hankel : public openffm::FFMCplxHelmholtzKernel2d<double> {
  using Base = openffm::FFMCplxHelmholtzKernel2d<double>;

 public:
  using Base::Base;
  void rowSoA(const double* x, const double* y0, const double* y1, const double* y2, Eigen::Index n,
              Complex* out) const {
    Base::rowSoA(x, y0, y1, y2, n, out);
    for (Eigen::Index j = 0; j < n; ++j)
      if (x[0] == y0[j] && x[1] == y1[j] && x[2] == y2[j]) out[j] = 0;
  }
};

/// A Green function is a kernel G0 of openffm, at points in the unit `size`, times `factor`, plus `shift`.
struct Scaling {
  Complex factor;
  double shift = 0;
};

/// The sum for a kernel of openffm.
template <class Kernel>
class Sum final : public FastSum {
  static constexpr bool real = std::is_same_v<typename Kernel::value_type, double>;
  using Scalar = std::conditional_t<real, double, Complex>;
  using Ffm = openffm::FFM<double, Scalar, Kernel>;

 public:
  Sum(Clouds&& clouds, const Kernel& kernel, const Scaling& scaling)
      : clouds_(std::move(clouds)),
        kernel_(kernel),
        scaling_(scaling),
        ffm_(clouds_.targets, clouds_.sources, Points(3, 0), clouds_.normals, kernel, clouds_.tolerance) {}

  /// False if an interpolation stopped at the largest order of openffm, without reaching the tolerance.
  bool accurate() const {
    for (const auto& level : ffm_.getLevelsInfo())
      if (!level.highFrequency && level.order >= openffm::FFMLowFreq<double, Scalar, Kernel>::maxOrder) return false;
    return true;
  }

  void add(const Matrix<Complex>& q, Matrix<Complex>& v) const override {
    const Threads guard(clouds_.threads);
    if constexpr (real) {
      // The real and the imaginary parts as columns of one product; the second ones only if there are some.
      const Eigen::Index n = q.cols();
      const bool complex = q.imag().cwiseAbs().maxCoeff() > 0;
      Matrix<double> parts(q.rows(), complex ? 2 * n : n);
      parts.leftCols(n) = q.real();
      if (complex) parts.rightCols(n) = q.imag();
      const Matrix<double> sums = ffm_ * parts;
      v.real() += scaling_.factor.real() * sums.leftCols(n);
      if (complex) v.imag() += scaling_.factor.real() * sums.rightCols(n);
    } else {
      v += scaling_.factor * (ffm_ * q);
    }
    if (scaling_.shift != 0) v.rowwise() += (scaling_.shift * q.colwise().sum()).eval();
  }

  void remove(Index target, Index first, Index last, const Matrix<Complex>& q, Matrix<Complex>& v) const override {
    const double* x = clouds_.targets.col(target).data();
    for (Index j = first; j < last; ++j) {
      const double* y = clouds_.sources.col(j).data();
      Complex value;
      if constexpr (openffm::uses_source_normals_v<Kernel>)
        value = kernel_(x, y, nullptr, clouds_.normals.col(j).data());
      else
        value = kernel_(x, y);
      v.row(target) -= (scaling_.factor * value + scaling_.shift) * q.row(j);
    }
  }

 private:
  Clouds clouds_;
  Kernel kernel_;
  Scaling scaling_;
  Ffm ffm_;
};

template <class Kernel>
std::unique_ptr<FastSum> sum(Clouds&& c, const Kernel& kernel, const Scaling& scaling) {
  auto out = std::make_unique<Sum<Kernel>>(std::move(c), kernel, scaling);
  if (!out->accurate()) return nullptr;
  return out;
}

/// The parts of `scaling` times the Green function g in the unit `size` of the clouds.
template <int SpaceDim, class G0>
std::unique_ptr<FastSum> part(Clouds&& c, const G0& g, Scaling scaling, KernelPart part, int axis) {
  if (part != KernelPart::value) scaling = {scaling.factor / c.size, 0};  // a derivative
  switch (part) {
    case KernelPart::value:
      return sum(std::move(c), g, scaling);
    case KernelPart::normal_y:
      return sum(std::move(c), openffm::FFMDoubleLayer<G0>(g), scaling);
    case KernelPart::gradient_x:
      if (axis == 0) return sum(std::move(c), openffm::FFMGradX<G0, 0>(g), scaling);
      if (axis == 1) return sum(std::move(c), openffm::FFMGradX<G0, 1>(g), scaling);
      if constexpr (SpaceDim == 3) return sum(std::move(c), openffm::FFMGradX<G0, 2>(g), scaling);
      break;
    default:
      break;
  }
  return nullptr;
}

/// Whether openffm can interpolate a kernel of wavenumber k over the largest boxes that interact, half the extent of
/// the clouds: the interpolation of exp(i k r) on a box of edge e with n nodes per direction has an error of about
/// (|k| e / 4)^n / n!, for oscillations and decays. With more than 14 nodes, the sums cost more than they save.
bool interpolates(const Clouds& c, Complex k) {
  constexpr int nodes = 14;
  return nodes * std::log(std::abs(k) * c.extent / 8) - std::lgamma(nodes + 1.0) < std::log(c.tolerance);
}

/// The tolerance from which openffm expands the waves of a real wavenumber in 3D in plane waves, at any frequency.
/// Below, its expansions often fail its own checks, and it interpolates the waves.
constexpr double plane_waves = 1e-4;

}  // namespace

bool ffm_available() noexcept { return true; }

std::unique_ptr<FastSum> FastSum::make(const GreenFunction& green, int axis,
                                       const Eigen::Ref<const Matrix<double>>& targets,
                                       const Eigen::Ref<const Matrix<double>>& sources,
                                       const Eigen::Ref<const Matrix<double>>& normals, double tolerance, int threads) {
  const Threads guard(threads);
  const double widest = std::max(extent(targets), extent(sources));
  int exponent = 0;
  std::frexp(widest, &exponent);
  const double size = std::ldexp(1.0, exponent);
  Clouds c{
      in_space(targets, size), in_space(sources, size), in_space(normals), size, widest / size, tolerance, threads};
  const Complex k = green.wavenumber * size;
  const bool waves = k != 0.0;
  const bool expands = targets.rows() == 3 && k.imag() == 0 && tolerance >= plane_waves;
  if (waves && !expands && !interpolates(c, k)) return nullptr;
  if (targets.rows() == 3) {
    const Scaling scaling{1 / (4 * pi * size)};
    if (!waves) return part<3>(std::move(c), openffm::FFMLaplaceKernel<double>(), scaling, green.part, axis);
    if (k.imag() == 0)
      return part<3>(std::move(c), openffm::FFMHelmholtzKernel<double>(k.real()), scaling, green.part, axis);
    return part<3>(std::move(c), openffm::FFMCplxHelmholtzKernel<double>(k), scaling, green.part, axis);
  }
  if (!waves) {
    const double factor = -1 / (2 * pi);  // log r = log(r / size) + log(size)
    return part<2>(std::move(c), openffm::FFMLaplaceKernel2d<double>(), {factor, factor * std::log(size)}, green.part,
                   axis);
  }
  return part<2>(std::move(c), Hankel(k), {Complex(0, 0.25)}, green.part, axis);
}

}  // namespace fe::detail

#else

namespace fe::detail {

bool ffm_available() noexcept { return false; }

std::unique_ptr<FastSum> FastSum::make(const GreenFunction&, int, const Eigen::Ref<const Matrix<double>>&,
                                       const Eigen::Ref<const Matrix<double>>&, const Eigen::Ref<const Matrix<double>>&,
                                       double, int) {
  return nullptr;
}

}  // namespace fe::detail

#endif
