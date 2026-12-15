#pragma once
/// \file
/// The sums over all the sources that the Fast Free Memory method computes for the potentials, behind an interface that
/// does not show openffm: only src/ffm.cpp includes it, and only when the framework is configured with FE_USE_FFM.

#include <Eigen/Core>

#include <complex>
#include <memory>

#include "fe/bem/detail/green_function.hpp"
#include "fe/reference/types.hpp"

namespace fe::detail {

/// True if the framework was built with FE_USE_FFM.
bool ffm_available() noexcept;

/// The sums v(x_i) = sum over j of K(x_i, y_j) q_j for fixed targets and sources, K a part of a Green function: its
/// value, its derivative along the normals of the sources (normal_y), or its derivative along the axis `axis` of x
/// (gradient_x). A pair at the same point adds a finite value, which `remove` knows. In double, whatever the scalar of
/// the meshes.
class FastSum {
 public:
  /// Null when the FFM would not reach the tolerance, or at a cost that makes no sense: over more than a few
  /// wavelengths or decay lengths, except for waves without losses in 3D at tolerances of 1e-4 or more. targets and
  /// sources are SpaceDim x n; `normals` is empty or one per source. `threads`: a count from worker_count.
  static std::unique_ptr<FastSum> make(const GreenFunction& green, int axis,
                                       const Eigen::Ref<const Matrix<double>>& targets,
                                       const Eigen::Ref<const Matrix<double>>& sources,
                                       const Eigen::Ref<const Matrix<double>>& normals, double tolerance, int threads);
  virtual ~FastSum() = default;
  /// v += the sums, one column per column of q.
  virtual void add(const Matrix<std::complex<double>>& q, Matrix<std::complex<double>>& v) const = 0;
  /// Takes the part of the sources first, ..., last - 1 away from the row `target` of v, to rounding errors. Different
  /// targets may be treated at the same time.
  virtual void remove(Index target, Index first, Index last, const Matrix<std::complex<double>>& q,
                      Matrix<std::complex<double>>& v) const = 0;
};

}  // namespace fe::detail
