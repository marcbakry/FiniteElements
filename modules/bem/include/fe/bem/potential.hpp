#pragma once
/// \file
/// Post-processing: the potentials of the fields of the interfaces at any point (the representation formulas, written
/// like the operators), their evaluation without a matrix, and the medium that a point is in.

#include <complex>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fe/bem/assemble.hpp"
#include "fe/bem/boundary_operator.hpp"

namespace fe {

/// The potentials of the given fields: a sum of terms, each the integral over the interface of a field u of
/// K(x, y) product (A u)(y), with `components` values at each point x. The rules are those of the operators:
/// `quadrature`, for a point and a cell instead of two cells. Keeps the addresses of the model, the spaces and the
/// bases, which must outlive it. Move-only; read-only during evaluation.
template <class Scalar, class Model>
class Potential {
 public:
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  using ScalarType = Scalar;
  using Field = BoundaryField<T, SpaceDim>;

  /// Throws std::invalid_argument for the fields that a BoundaryOperator refuses, and for `components` below 1.
  Potential(const Model& model, std::vector<Field> fields, int components, const BemQuadrature& quadrature = {});

  Potential(Potential&&) noexcept = default;
  Potential& operator=(Potential&&) noexcept = default;
  Potential(const Potential&) = delete;
  Potential& operator=(const Potential&) = delete;
  ~Potential() = default;

  /// += c times the integral over the interface of field `field` of K(x, y) product (A u)(y), K and c from the medium
  /// on side `side` of that interface, with the normal at y out of that medium and the sign of the oriented fields, as
  /// in BoundaryOperator::add. K (A u) is added to the components row, row + 1, ... of the values. Any kernel is
  /// accepted, hypersingular ones included; there is no normal at x, and a kernel that reads it gets NaN. Throws
  /// std::invalid_argument for an operator that the space does not have, a field out of range, an explicit side whose
  /// medium has no field, and sizes that do not fit.
  template <class Kernel, class Coefficient = Scalar>
  Potential& add(int field, Operator op, Side side, Kernel&& kernel, Coefficient&& coefficient = Scalar(1),
                 Product product = Product::dot, int row = 0);

  const Model& model() const noexcept { return *model_; }
  const BemQuadrature& quadrature() const noexcept { return quadrature_; }
  int components() const noexcept { return components_; }
  int num_fields() const noexcept { return static_cast<int>(fields_.size()); }
  const Field& field(int i) const;
  /// The number of coefficients: the fields one after the other, as the columns of an operator with these trial fields.
  Index size() const noexcept { return offsets_.back(); }
  Index offset(int i) const;

  /// The terms, for the evaluation (their members on the test side are not used).
  const std::vector<detail::BemTerm<Scalar, T, SpaceDim>>& terms() const noexcept { return terms_; }

 private:
  const Model* model_ = nullptr;
  BemQuadrature quadrature_;
  int components_ = 1;
  std::vector<Field> fields_;
  std::vector<Index> offsets_;
  std::vector<detail::BemTerm<Scalar, T, SpaceDim>> terms_;
};

/// Deduces the model: auto p = fe::potential<std::complex<double>>(model, {{&p1}}, 1).
template <class Scalar, class Model>
Potential<Scalar, Model> potential(const Model& model,
                                   std::vector<BoundaryField<typename Model::Real, Model::space_dim>> fields,
                                   int components, const BemQuadrature& quadrature = {}) {
  return Potential<Scalar, Model>(model, std::move(fields), components, quadrature);
}

/// How the cells far from a point are summed; the cells close to it are always integrated one by one.
enum class Evaluation : std::uint8_t {
  dense,  ///< every point with every cell, without a matrix
  /// The Fast Free Memory method (openffm), for many points and cells. Only in a framework configured with FE_USE_FFM;
  /// throws std::invalid_argument otherwise. It serves the kernels of Laplace, Helmholtz and modified Helmholtz
  /// (values, double layers and gradients), and the others are summed densely. So are the waves when the points and the
  /// cells extend over more than about 3 wavelengths (or 18 decay lengths), where the method has no advantage, except
  /// in 3D, without losses, for a tolerance of 1e-4 or more.
  ffm,
};

struct EvaluationOptions {
  Evaluation method = Evaluation::dense;
  int threads = 1;  ///< 0: every hardware thread. The dense values are the same bits for any number of them.
  /// Relative accuracy of each sum of the FFM, over all the points. 1e-4 is about the accuracy of the default rules.
  /// Smaller ones cost several times more for waves, and leave the short ones to the dense sums.
  double tolerance = 1e-4;
};

/// values += the potentials of the coefficients X (potential.size() rows, one column per right side) at the points
/// (SpaceDim x n). values has components x n rows and X.cols() columns: component a of point j is at row
/// components j + a. Every point meets every cell, without a matrix, and the kernels are evaluated once for up to 32
/// columns of X.
///
/// A point may be anywhere. Close to a cell, the integral gets a polar rule around the closest point of the cell. On an
/// interface, each term gets its limit from the side of its medium, whatever the kernel: the close cells are evaluated
/// at three points at 1e-4 to 3e-4 times the size of a cell (1e-3 to 3e-3 in float) and extrapolated, and so are the
/// points closer than 1e-4 to the interface. The accuracy is therefore about the same at any distance, except for the
/// hypersingular kernels in float, which lose their digits next to an interface.
///
/// Throws std::invalid_argument for sizes that do not fit, and for a method that the framework was not built with.
template <class Scalar, class Model>
void evaluate(const Potential<Scalar, Model>& potential, PointsIn<typename Model::Real, Model::space_dim> points,
              Eigen::Ref<const Matrix<typename Potential<Scalar, Model>::ScalarType>> X,
              MatrixOut<typename Potential<Scalar, Model>::ScalarType> values, const EvaluationOptions& options = {});

/// The id of the medium of each point, from the winding numbers of the closed interfaces (the double layer of the
/// constant 1); -1 for a point on an interface. The normals of a closed interface may point out of the surface or into
/// it. The open interfaces do not separate media: when the model has no closed one, every point is in the medium with a
/// field of the first interface (the outside one if both have a field). Throws std::invalid_argument for a model
/// without interface, and for closed interfaces that cross or do not agree on the medium between them.
template <class Model>
std::vector<int> locate_media(const Model& model, PointsIn<typename Model::Real, Model::space_dim> points,
                              const EvaluationOptions& options = {});

}  // namespace fe

#include "fe/bem/detail/potential_impl.hpp"

/// The media of the precompiled formulations and of locate_media: calls MACRO(T, Medium).
#define FE_FOR_EACH_WAVE_MEDIUM(MACRO) \
  MACRO(float, Medium<float>)          \
  MACRO(float, Medium<std::complex<float>>) MACRO(double, Medium<double>) MACRO(double, Medium<std::complex<double>>)

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_POTENTIAL(S, T, DIM, M)                                                                          \
  extern template class Potential<S, BemModel<T, DIM, M>>;                                                          \
  extern template void evaluate<S, BemModel<T, DIM, M>>(const Potential<S, BemModel<T, DIM, M>>&, PointsIn<T, DIM>, \
                                                        Eigen::Ref<const Matrix<S>>, MatrixOut<S>,                  \
                                                        const EvaluationOptions&);
FE_FOR_EACH_BEM_OPERATOR(FE_DECLARE_POTENTIAL)
#undef FE_DECLARE_POTENTIAL
#define FE_DECLARE_LOCATE(T, M)                                                                              \
  extern template std::vector<int> locate_media<BemModel<T, 2, M>>(const BemModel<T, 2, M>&, PointsIn<T, 2>, \
                                                                   const EvaluationOptions&);                \
  extern template std::vector<int> locate_media<BemModel<T, 3, M>>(const BemModel<T, 3, M>&, PointsIn<T, 3>, \
                                                                   const EvaluationOptions&);
FE_FOR_EACH_WAVE_MEDIUM(FE_DECLARE_LOCATE)
#undef FE_DECLARE_LOCATE
}  // namespace fe
#endif
